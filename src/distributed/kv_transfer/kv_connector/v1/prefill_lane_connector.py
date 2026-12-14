# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PrefillLaneConnector (SM80 port): lane as an async KV load.

Port of upstream vLLM PR #71544's vllm/distributed/kv_transfer/kv_connector/
v1/prefill_lane_connector.py (Apache-2.0), narrowed to this fork: the jobs go
to the port's own PrefillLane (vllm/v1/lane/prefill.py) instead of upstream's
vllm/v1/worker/gpu/prefill_lane.py, and the DFlash2/TP1 matrix replaces the
upstream defaults. What is preserved exactly — and why prefix caching can
stay on:

- The request enters the NORMAL async-load path: get_num_new_matched_tokens
  returns the lane's token span, the scheduler allocates its blocks through
  allocate_slots(load_kv_async=True, delay_cache_blocks=True,
  skip_zeroing_group_ids=...) — prefix-cache hits, copy-on-write and zeroing
  are all handled by the main path exactly as for any external KV load. The
  lane is never a second block-allocation authority.
- extends_local_hits=True: a local hit may end inside a block; the lane
  prefills on top of the hit's state after the step's block copies, so the
  scheduler floors nothing and no CoW races the lane.
- The worker-side ready event: the lane's first chunk waits on an event
  recorded on the main stream after the step's zeroing and block copies, so
  the lane stream never races them (upstream's submit/take_finished pair).
- The request waits in WAITING_FOR_REMOTE_KVS (this fork's native async-load
  status) with its blocks reserved; when the lane reports it done the
  scheduler recomputes the tail and samples on the normal path. A failed job
  is reported back and the prompt is recomputed normally (no fail-stop at
  the scheduler level; the lane's internal failure still raises upstream).
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch

from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
    KVConnectorTransferResults,
    SupportsHMA,
)
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.forward_context import ForwardContext
    from vllm.v1.core.kv_cache_interface import KVCacheConfig
    from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig as _KCC  # noqa: F401
    from vllm.v1.request import Request
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

logger = init_logger(__name__)

# How long an idle step waits for the lane before returning, so an engine
# with only lane work does not spin. (from upstream)
_IDLE_WAIT_S = 0.005


@dataclass
class PrefillLaneMetadata(KVConnectorMetadata):
    jobs: list[Any] = field(default_factory=list)  # of scheduler.PrefillJob
    # Nothing else is scheduled this step.
    idle: bool = False


# A scheduler-side job record: the request, the lane's exclusive end, and the
# blocks the lane writes but the step must not zero (the lane zeroes them on
# its own stream, after the ready event). (upstream PrefillJob, scheduler side)
class PrefillJob:
    __slots__ = ("request", "end", "zero_block_ids", "new_req", "job_id")

    def __init__(self, request, end: int, zero_block_ids: list[int]):
        self.request = request
        self.end = end
        self.zero_block_ids = zero_block_ids
        # Filled by update_state_after_alloc once blocks exist.
        self.new_req: "NewRequestData | None" = None
        self.job_id: int = -1


class PrefillLaneConnector(KVConnectorBase_V1, SupportsHMA):
    def __init__(
        self,
        vllm_config: "VllmConfig",
        role: KVConnectorRole,
        kv_cache_config,
    ):
        super().__init__(vllm_config, role, kv_cache_config)
        lane_cfg = getattr(vllm_config, "prefill_lane_config", None)
        assert lane_cfg is not None and lane_cfg.enabled, (
            "PrefillLaneConnector requires --prefill-lane-config enabled"
        )
        lane_cfg.resolve()
        self.lane_cfg = lane_cfg
        self.block_size = vllm_config.cache_config.block_size
        # The minimum span the lane takes (fork: min_prompt_tokens; upstream:
        # two chunks).
        self.min_tokens = lane_cfg.min_prompt_tokens
        # The maximum span the lane takes in one job: the scheduler reserves
        # the whole span's blocks up front, so a span close to the KV pool
        # size would OOM allocation (P43: 374k-token needle, 'Cannot get 343
        # free blocks'). Beyond the cap the main path prefills the rest in
        # its own chunked steps.
        self.lane_max_tokens = 131072
        self.mamba_align = vllm_config.cache_config.mamba_cache_mode == "align"
        self.use_eagle = bool(
            getattr(vllm_config.speculative_config, "method", "") == "eagle"
        )
        # Scheduler side.
        self._pending: list[PrefillJob] = []
        self._busy = False
        # Set once a lane job fails; later prompts take the normal path.
        self._disabled = False
        # Worker side.
        self.lane: Any = None
        self._next_job_id = 0
        self._job_by_id: dict[int, PrefillJob] = {}
        self._lock = threading.Lock()

    # ==============================
    # Worker-side methods
    # ==============================

    def bind_model_runner(self, runner: "GPUModelRunner") -> None:
        """Create the lane from the main runner and finish its setup.

        Called at the end of the main runner's initialize_kv_cache, so the KV
        pools exist: create() builds the lane runner on the lane thread and
        finish_setup() binds the KV, warms every tier and freezes the scope.
        (The old gpu_worker KV-time hook is gone in connector mode.)
        """
        from vllm.v1.lane.prefill import PrefillLane

        self.lane = PrefillLane.create(runner, self._vllm_config)
        if self.lane is not None:
            if not self.lane.finish_setup():
                self.lane = None

    def start_load_kv(self, forward_context: "ForwardContext", **kwargs) -> None:
        """Submit this step's jobs to the lane thread.

        The ready event is recorded on the CURRENT (main) stream at this
        point — after the main runner's zeroing of new blocks and its block
        copies, before the forward. The lane's first chunk waits on it
        (upstream submit/loop semantics), so a lane stream write can never
        race the main stream's zero or CoW copy.
        """
        if not self.has_connector_metadata() or self.lane is None:
            return
        meta = self._get_connector_metadata()
        assert isinstance(meta, PrefillLaneMetadata)
        ready = torch.cuda.Event()
        ready.record()
        for job in meta.jobs:
            worker_job = job.new_req
            with self._lock:
                self._job_by_id[job.job_id] = job
            self.lane.submit_ready(
                job.job_id, worker_job, job.end, job.zero_block_ids, ready
            )

    def get_finished(
        self, finished_req_ids: set[str]
    ) -> tuple[set[str] | None, set[str] | None]:
        results = self.get_transfer_results(finished_req_ids)
        return None, results.finished_recving or None

    def get_transfer_results(
        self, finished_req_ids: set[str]
    ) -> KVConnectorTransferResults:
        idle = False
        try:
            meta = self._get_connector_metadata()
            idle = isinstance(meta, PrefillLaneMetadata) and meta.idle
        except Exception:  # noqa: BLE001
            pass
        if self.lane is None:
            return KVConnectorTransferResults(None, None)
        done_ids, failed_ids = self.lane.take_finished(
            _IDLE_WAIT_S if idle else 0.0
        )
        # Map lane job ids back to request ids for the connector framework.
        with self._lock:
            done_reqs = {
                self._job_by_id[j].request.request_id
                for j in done_ids
                if j in self._job_by_id
            }
            failed_reqs = {
                self._job_by_id[j].request.request_id
                for j in failed_ids
                if j in self._job_by_id
            }
            for j in list(done_ids) + list(failed_ids):
                self._job_by_id.pop(j, None)
        return KVConnectorTransferResults(
            finished_recving=done_reqs or None,
            failed_recving=failed_reqs or None,
        )

    def wait_for_layer_load(self, layer_name: str) -> None:
        pass

    def save_kv_layer(self, *args, **kwargs) -> None:
        pass

    def wait_for_save(self) -> None:
        pass

    # ==============================
    # Scheduler-side methods
    # ==============================

    @property
    def extends_local_hits(self) -> bool:
        # The lane prefills from the hit's state, after the step's copies.
        return True

    def get_num_new_matched_tokens(
        self, request: "Request", num_computed_tokens: int
    ) -> tuple[int | None, bool]:
        if (
            self._disabled
            or request.num_computed_tokens
            or request.mm_features
            or getattr(request, "prompt_embeds", None) is not None
            or request.sampling_params is None
            or request.sampling_params.prompt_logprobs is not None
        ):
            return 0, False
        end = self._lane_end(request)
        if end <= num_computed_tokens:
            return 0, False
        # A sub-block shared-prefix state the lane would not materialize:
        # the scheduler would have to CoW it for the main path; skip the lane
        # for this request entirely (upstream's junction check).
        junction = request.shared_prefix_boundary
        if (
            self.mamba_align
            and num_computed_tokens < junction < end
            and junction % self.block_size
        ):
            return 0, False
        num_tokens = end - num_computed_tokens
        if num_tokens < self.min_tokens:
            return 0, False
        # The scheduler allocates the whole span up front (delayed but
        # reserved): a span near the pool size would OOM the allocation.
        # Cap the span by cutting the END (start stays num_computed_tokens);
        # the main path computes the rest chunked. The capped end is kept
        # for update_state_after_alloc, which must advertise the same span.
        if num_tokens > self.lane_max_tokens:
            num_tokens = self.lane_max_tokens
        self._span_end = num_computed_tokens + num_tokens
        return num_tokens, True

    def _lane_end(self, request: "Request") -> int:
        """Where the lane stops: the main path computes the rest and samples,
        as after a full prefix hit. (upstream _lane_end, fork eagle rule)"""
        end = request.num_tokens - 1
        if self.mamba_align:
            block_size = self.block_size
            checkpoint = end - end % block_size
            if self.use_eagle:
                checkpoint = max(checkpoint - block_size, 0)
            end = min(end, checkpoint)
        return end

    def update_state_after_alloc(
        self, request: "Request", blocks, num_external_tokens: int
    ):
        """Register the job once the scheduler has allocated the blocks.

        The blocks include the prefix-cache hits and the lane's span; the
        main path already scheduled their zeroing/CoW per the normal
        async-load rules (skip_zeroing_group_ids exempts the loaded groups).
        The lane zeroes on its own stream the blocks it writes beyond any
        local hit — upstream's _zero_block_ids semantics, computed from the
        allocated blocks and the lane's start.
        """
        if num_external_tokens == 0:
            return
        end = getattr(self, "_span_end", None)
        if end is None:
            end = self._lane_end(request)
        self._span_end = None
        start = end - num_external_tokens
        new_req = self._build_new_req(request, blocks, start)
        zero_ids = self._zero_block_ids(blocks, start, end)
        job = PrefillJob(request, end, zero_ids)
        job.new_req = new_req
        with self._lock:
            job.job_id = self._next_job_id
            self._next_job_id += 1
            self._job_by_id[job.job_id] = job
        self._pending.append(job)

    def _build_new_req(self, request, blocks, start: int):
        from vllm.v1.core.sched.output import NewRequestData

        lane_block_ids = self._lane_block_ids(blocks, request)
        new_req = NewRequestData.from_request(
            request, lane_block_ids, request._all_token_ids
        )
        new_req.num_computed_tokens = start
        return new_req

    def _lane_block_ids(self, blocks, request):
        """Block ids the lane's runner sees. In align mode a request
        allocated in one go up to end has a real Mamba state block only where
        it ends; the null slots point at that running block. (upstream
        _lane_block_ids)"""
        from vllm.v1.kv_cache_interface import MambaSpec

        block_ids = blocks.get_block_ids()
        if not self.mamba_align:
            return block_ids
        lane_ids: list[list[int]] = []
        for group, group_blocks, ids in zip(
            self._kv_cache_config.kv_cache_groups,
            blocks.blocks,
            block_ids,
            strict=True,
        ):
            if not isinstance(group.kv_cache_spec, MambaSpec):
                lane_ids.append(list(ids))
                continue
            last = (self._lane_end_cached(request) - 1) // group.kv_cache_spec.block_size
            running = group_blocks[last]
            assert not running.is_null, "align mode allocates the end state block"
            lane_ids.append(
                [
                    running.block_id if i < last and block.is_null else block.block_id
                    for i, block in enumerate(group_blocks)
                ]
            )
        return tuple(lane_ids)

    def _lane_end_cached(self, request) -> int:
        return self._lane_end(request)

    def _zero_block_ids(self, blocks, start: int, end: int) -> list[int]:
        """Blocks the scheduler skipped zeroing because the lane writes them;
        the lane zeroes them itself before its first chunk. A block the hit
        ends inside is the request's copy-on-write block, already filled.
        (upstream _zero_block_ids; fork adds the null/running exclusions the
        port's align mode needs)"""
        if not self._kv_cache_config.needs_kv_cache_zeroing:
            return []
        from math import ceil

        from vllm.v1.kv_cache_interface import MambaSpec

        ids: list[int] = []
        for group, group_blocks in zip(
            self._kv_cache_config.kv_cache_groups, blocks.blocks, strict=True
        ):
            spec = group.kv_cache_spec
            if spec is None:
                continue
            block_size = spec.block_size
            lo, hi = ceil(start / block_size), ceil(end / block_size)
            if isinstance(spec, MambaSpec):
                running = group_blocks[-1].block_id if group_blocks else None
                ids.extend(
                    b.block_id
                    for b in group_blocks[lo:hi]
                    if not b.is_null and b.block_id != running
                )
            else:
                ids.extend(b.block_id for b in group_blocks[lo:hi] if not b.is_null)
        return ids

    def get_loaded_kv_cache_group_ids(self, request: "Request") -> tuple[int, ...]:
        """Groups whose blocks the lane writes: the main runner must not zero
        them (the lane zeroes them itself, after the ready event). The lane
        writes every group's blocks in its span."""
        return tuple(range(len(self._kv_cache_config.kv_cache_groups)))

    def build_connector_meta(
        self, scheduler_output: "SchedulerOutput"
    ) -> KVConnectorMetadata:
        self._busy = scheduler_output.total_num_scheduled_tokens > 0
        meta = PrefillLaneMetadata(jobs=self._pending, idle=not self._busy)
        self._pending = []
        return meta

    def request_finished(
        self, request: "Request", block_ids: list[int]
    ) -> tuple[bool, dict[str, Any] | None]:
        return False, None

    def request_finished_all_groups(
        self, request: "Request", block_ids: tuple[list[int], ...]
    ) -> tuple[bool, dict[str, Any] | None]:
        return False, None

    def update_connector_output(self, connector_output) -> None:
        """A failed lane job disables the connector; later prompts take the
        normal path (upstream semantics — no engine stop for a lane failure
        on the async-load path)."""
        if getattr(connector_output, "failed_recving", None) and not self._disabled:
            logger.warning(
                "Prefill lane failed on %s; disabling it, prompts are "
                "recomputed on the normal path.",
                sorted(connector_output.failed_recving),
            )
            self._disabled = True

    def set_disabled(self, disabled: bool) -> None:
        self._disabled = disabled or self._disabled

