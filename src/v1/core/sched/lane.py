# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scheduler side of the prefill lane (SM80 port).

SM80 port of ReVolta's vllm/v1/core/sched/lane.py (Apache-2.0), narrowed to
this fork: no host-KV slot lending (host_pool/geometry/spare dropped), no
EC/encoder handover, no multimodal lane, no replica-write hashing, no
metrics store. The state machine and its invariants are kept exactly:

- A request the lane takes gets its blocks on the normal allocation path
  (the scheduler allocates up to the job's end) and waits in
  WAITING_FOR_LANE outside the main batch; it is never preempted there.
- The job goes to the workers in SchedulerOutput.lane_jobs. Once the rank's
  report marks it finished, the request is promoted back to WAITING with
  num_computed_tokens = end; the main path computes the rest and samples.
- A job that fails on any rank stops the engine (update() raises).
- An aborted request keeps its blocks until its job settles.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, NoReturn

from vllm.logger import init_logger
from vllm.v1.core.sched.output import NewRequestData
from vllm.v1.lane import lane_unsupported_reason, prefill_lane_chunk_limits
from vllm.v1.lane.jobs import LaneJob, LaneReport, plan_chunks

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.core.kv_cache_interface import KVCacheBlocks
    from vllm.v1.request import Request, RequestStatus

logger = init_logger(__name__)


@dataclass
class _LaneJobState:
    job: LaneJob
    request: Request
    # The prefix cache hit the job starts from.
    start: int
    issued_at: float
    settled: bool = False
    aborted: bool = False
    settled_at: float = 0.0
    # Main-path steps that ran while the job was in flight.
    decode_steps: int = 0
    decode_time: float = 0.0


# admit(): the request waits for the lane (stays WAITING, keeps its place).
LANE_WAIT = -1


def lane_block_ids(
    blocks: "KVCacheBlocks",
    kv_cache_groups,
    end: int,
    mamba_align: bool,
) -> tuple[list[int], ...]:
    """Block IDs for a lane job.

    In align mode a request allocated in one go up to ``end`` has a real
    Mamba state block only where it ends; the slots before it are null. The
    main path advances such state chunk by chunk in its last block, and so
    does the lane: null state slots before the last one point at that block,
    which holds the running state between lane chunks. (from ReVolta; the
    760 fork's Qwen4 stack runs mamba_cache_mode=align.)
    """
    block_ids = blocks.get_block_ids()
    if not mamba_align:
        return block_ids
    from vllm.v1.kv_cache_interface import MambaSpec

    lane_ids: list[list[int]] = []
    for group, group_blocks, ids in zip(
        kv_cache_groups, blocks.blocks, block_ids, strict=True
    ):
        if not isinstance(group.kv_cache_spec, MambaSpec):
            lane_ids.append(ids)
            continue
        last = (end - 1) // group.kv_cache_spec.block_size
        running = group_blocks[last]
        assert not running.is_null, "align mode allocates the end state block"
        lane_ids.append(
            [
                running.block_id if i < last and block.is_null else block.block_id
                for i, block in enumerate(group_blocks)
            ]
        )
    return tuple(lane_ids)


@dataclass
class LaneStats:
    # Long prompts (at or above the threshold) that took the main path, by
    # reason.
    main_path: dict[str, int] = field(default_factory=dict)
    jobs: int = 0
    finished: int = 0
    failed: int = 0
    aborted: int = 0
    lane_tokens: int = 0
    lane_time: float = 0.0


class PrefillLaneScheduler:
    def __init__(
        self,
        vllm_config: "VllmConfig",
        *,
        mamba_align: bool,
        mamba_state_block_size: int,
        use_eagle: bool,
    ) -> None:
        # Set by the first failed job; the engine stops on it.
        self._stopping = False
        # The last long prompt admit left to the main path, and why.
        self._main_path_reason: tuple[str, str] | None = None
        self.config = vllm_config.prefill_lane_config
        self.min_prompt_tokens = self.config.min_prompt_tokens
        max_num_seqs = vllm_config.scheduler_config.max_num_seqs
        self.max_jobs = min(self.config.max_jobs or max_num_seqs, max_num_seqs)
        # The worker plans jobs with the restricted tier's chunk limit.
        self.chunk_limit = prefill_lane_chunk_limits(vllm_config)[0]
        self.mamba_align = mamba_align
        self.mamba_state_block_size = mamba_state_block_size
        # Blocks of taken (running or settled-but-kept) jobs the lane zeroes
        # itself; the scheduler filters them out of every step's zero list
        # until the job is dropped. (prefill-lane port, phase 4.2)
        self._active_zero_ids: list[int] = []
        self.use_eagle = use_eagle
        self.max_model_len = vllm_config.model_config.max_model_len
        self.jobs: dict[int, _LaneJobState] = {}
        self.job_of_request: dict[str, int] = {}
        self.stats = LaneStats()
        self._next_job_id = 0
        self._pending: list[LaneJob] = []
        self._last_step_at: float | None = None
        # The main path's periodic state checkpoint interval in align mode
        # (set by the scheduler). The lane keeps a state only at its end, so
        # it declines a job that spans one.
        self.retention_interval: int | None = None
        # Set by admit: the request waits for a lane slot.
        self.deferred = False
        self.unsupported_reason = lane_unsupported_reason(vllm_config)
        if self.unsupported_reason is not None:
            logger.warning(
                "Prefill lane is enabled but %s; every request takes the normal path.",
                self.unsupported_reason,
            )

    def lane_end(self, request: Request) -> int:
        """Exclusive end of the lane's tokens. The last prompt token is left
        to the main path, which samples. With Mamba align caching the lane
        stops at the last state checkpoint the normal path would cache."""
        end = request.num_tokens - 1
        if self.mamba_align:
            block_size = self.mamba_state_block_size
            checkpoint = end - end % block_size
            if self.use_eagle:
                checkpoint = max(checkpoint - block_size, 0)
            end = min(end, checkpoint)
        return end

    def admit(self, request: Request, num_computed_tokens: int) -> int | None:
        """The lane's end for a plain WAITING request; LANE_WAIT to keep it
        waiting for the lane (its place in the queue kept); None to keep it
        on the normal path, a long prompt counted by reason."""
        self._main_path_reason = None
        self.deferred = False
        if self.unsupported_reason is not None:
            return None
        end = self.lane_end(request)
        if end - num_computed_tokens < self.min_prompt_tokens:
            return None
        # Not supported in the lane: multimodal inputs, prompt embeddings,
        # pooling, prompt logprobs.
        if request.mm_features:
            return self._main_path(request, "multimodal")
        if getattr(request, "prompt_embeds", None) is not None:
            return self._main_path(request, "prompt embeddings")
        if request.sampling_params is None:
            return self._main_path(request, "pooling")
        if request.sampling_params.prompt_logprobs is not None:
            return self._main_path(request, "prompt logprobs")
        if self.mamba_align:
            # The normal path checkpoints the state at the shared prefix; the
            # lane only leaves the state at its end.
            block_size = self.mamba_state_block_size
            junction = request.shared_prefix_boundary // block_size * block_size
            if num_computed_tokens < junction < end:
                return self._main_path(request, "shared prefix boundary")
            interval = self.retention_interval
            if interval and (num_computed_tokens // interval + 1) * interval < end:
                return self._main_path(request, "retention interval")
        state_block_size = self.mamba_state_block_size if self.mamba_align else None
        if (
            plan_chunks(
                num_computed_tokens,
                end,
                limit=self.chunk_limit,
                state_block_size=state_block_size,
            )
            is None
        ):
            return self._main_path(request, "no chunk plan")
        if self._full():
            # Long prompts always take the lane: one waits for a lane slot
            # beside the queue (deferred), so later requests are still
            # admitted while it waits; it keeps its place for the next step.
            self.deferred = True
            return None
        return end

    def _main_path(self, request: Request, reason: str) -> int | None:
        """A long prompt the lane leaves to the main path: counted by
        ``scheduled_on_main_path`` once the main path admits it; admit's
        None."""
        self._main_path_reason = (request.request_id, reason)
        return None

    def scheduled_on_main_path(self, request: Request) -> None:
        """The scheduler admitted ``request`` to the main path: count the
        reason the lane gave for it, if it was a long prompt."""
        noted = self._main_path_reason
        self._main_path_reason = None
        if noted is not None and noted[0] == request.request_id:
            counts = self.stats.main_path
            counts[noted[1]] = counts.get(noted[1], 0) + 1

    def _full(self) -> bool:
        """Whether a job waits for the lane. Jobs every rank has reported no
        longer hold a lane slot, even while their requests wait to go back to
        the main path."""
        running = [state for state in self.jobs.values() if not state.settled]
        return len(running) >= self.max_jobs

    def issue(
        self,
        request: Request,
        block_ids: tuple[list[int], ...],
        end: int,
        kv_cache_groups=None,
        blocks: "KVCacheBlocks | None" = None,
    ) -> None:
        """Queue the job for the step being scheduled. The request's blocks
        are allocated and its num_computed_tokens is its prefix cache hit."""
        new_req = NewRequestData.from_request(
            request, block_ids, request._all_token_ids
        )
        zero_ids: list[int] = []
        if kv_cache_groups is not None and blocks is not None:
            zero_ids = self._zero_block_ids(
                blocks, kv_cache_groups,
                request.num_computed_tokens, end,
            )
        job = LaneJob(
            job_id=self._next_job_id,
            new_req=new_req,
            end=end,
            zero_block_ids=zero_ids,
        )
        self._next_job_id += 1
        self.jobs[job.job_id] = _LaneJobState(
            job=job,
            request=request,
            start=request.num_computed_tokens,
            issued_at=time.monotonic(),
        )
        self.job_of_request[request.request_id] = job.job_id
        self._pending.append(job)
        self.stats.jobs += 1

    def _zero_block_ids(
        self,
        blocks: "KVCacheBlocks",
        kv_cache_groups,
        start: int,
        end: int,
    ) -> list[int]:
        """The job's blocks the lane must zero itself: the blocks the job
        writes, held back from the step's ``new_block_ids_to_zero`` so the
        main runner (main stream) does not zero them while the lane writes
        them on the lane stream. Same split as upstream PR #71544's
        ``_zero_block_ids``: a block the prefix-cache hit ends inside is a
        copy-on-write block that is already filled and is excluded (hits are
        block-aligned, so ``start`` sits on a block edge and the block after
        it is the first unwritten one); the align-mode running state block
        (the null slots' target) is written chunk by chunk by the lane and
        must not be zeroed. (prefill-lane port, phase 4.2)"""
        from math import ceil

        from vllm.v1.kv_cache_interface import MambaSpec

        ids: list[int] = []
        for group, group_blocks in zip(
            kv_cache_groups, blocks.blocks, strict=True
        ):
            spec = group.kv_cache_spec
            block_size = spec.block_size
            lo = ceil(start / block_size)
            hi = ceil(end / block_size)
            if isinstance(spec, MambaSpec):
                # Align mode: every slot before the last points at the
                # running state block; the running block is shared state
                # advanced chunk by chunk — exclude it. Null slots (the
                # unbacked leading entries) share the pool's null block, an
                # id reused by every waiting request — zeroing it would wipe
                # unrelated requests' KV; and the zeroer skips Mamba layers
                # anyway.
                running = group_blocks[-1].block_id if group_blocks else None
                ids.extend(
                    b.block_id
                    for b in group_blocks[lo:hi]
                    if not b.is_null and b.block_id != running
                )
            else:
                ids.extend(
                    b.block_id
                    for b in group_blocks[lo:hi]
                    if not b.is_null
                )
        return ids

    def take_jobs(self) -> list[LaneJob]:
        """Jobs issued in this step. Their blocks are NOT in the step's
        ``new_block_ids_to_zero``: the scheduler filters them out and the
        lane zeroes them itself before its first chunk, on its own stream
        (a main-stream zero would race the lane's writes). (phase 4.2)"""
        jobs, self._pending = self._pending, []
        for job in jobs:
            self._active_zero_ids.extend(job.zero_block_ids)
        return jobs

    def zero_block_ids_of_pending_jobs(self) -> list[int]:
        """Blocks the not-yet-taken jobs of this step will write. The
        scheduler removes them from the step's zero list; the ids stay
        accounted until the job settles, so the filter covers every step
        the job's request spans. (prefill-lane port, phase 4.2)"""
        return self._active_zero_ids

    def _retire_zero_ids(self, job_id: int) -> None:
        """Drop a settled job's zero ids (job deleted from self.jobs)."""
        state = self.jobs.get(job_id)
        if state is None:
            return
        owned = set(state.job.zero_block_ids)
        if owned:
            self._active_zero_ids = [
                b for b in self._active_zero_ids if b not in owned
            ]

    def update(self, report: LaneReport | None) -> list[Request]:
        """Apply the reports the worker made. Returns the aborted requests
        whose blocks can be freed now."""
        now = time.monotonic()
        if self._last_step_at is not None:
            step_time = now - self._last_step_at
            for state in self.jobs.values():
                if not state.settled:
                    state.decode_steps += 1
                    state.decode_time += step_time
        self._last_step_at = now if self.jobs else None
        if not report:
            return []
        if report.failed:
            if self._stopping:
                logger.error(
                    "Prefill lane jobs %s also failed while the engine stops.",
                    sorted(report.failed),
                )
                return []
            self._stopping = True
            self._fail(report.failed)
        to_free = []
        for job_id in sorted(report.finished):
            # A step output can carry the same report twice (batch queue);
            # an id already promoted and dropped here is not an error.
            if job_id not in self.jobs:
                continue
            state = self.jobs[job_id]
            state.settled = True
            state.settled_at = now
            self.stats.finished += 1
            logger.info(
                "Prefill lane job %d settled: request %s, tokens [%d, %d), "
                "%.2f s in lane over %d main-path steps.",
                job_id,
                state.request.request_id,
                state.start,
                state.job.end,
                state.settled_at - state.issued_at,
                state.decode_steps,
            )
            if state.aborted:
                self._retire_zero_ids(job_id)
                del self.jobs[job_id]
                to_free.append(state.request)
        return to_free

    def settled(self, request: Request) -> bool:
        """Whether the rank reported the job of a request waiting for the
        lane: it holds its KV and can go back to the main path."""
        job_id = self.job_of_request.get(request.request_id)
        return job_id is not None and self.jobs[job_id].settled

    def promote(
        self, request: Request, kv_cache_manager
    ) -> "RequestStatus | None":
        """Return a request whose job this rank reported to the main path:
        the status it resumes with. None while the job is still running."""
        from vllm.v1.request import RequestStatus

        state = self.jobs[self.job_of_request[request.request_id]]
        if not state.settled:
            return None
        self._retire_zero_ids(state.job.job_id)
        del self.jobs[state.job.job_id]
        del self.job_of_request[request.request_id]
        kv_cache_manager.cache_blocks(request, state.job.end)
        request.num_computed_tokens = state.job.end
        return RequestStatus.WAITING

    def abort(self, request: Request) -> bool:
        """Drop an aborted request's job. True when its blocks must wait for
        the rank's report."""
        job_id = self.job_of_request.pop(request.request_id)
        state = self.jobs[job_id]
        self.stats.aborted += 1
        if not state.settled:
            state.aborted = True
            return True
        self._retire_zero_ids(job_id)
        del self.jobs[job_id]
        return False

    def _fail(self, job_ids: set[int]) -> NoReturn:
        """The engine stops: a lane job failure is a bug in the lane or a
        configuration it does not handle, not a fallback condition."""
        self.stats.failed += len(job_ids)
        details = []
        for job_id in sorted(job_ids):
            state = self.jobs.get(job_id)
            if state is not None:
                details.append(
                    f"job {job_id} (request {state.request.request_id}, "
                    f"tokens [{state.start}, {state.job.end}))"
                )
            else:
                details.append(f"job {job_id}")
        raise RuntimeError(
            "Prefill lane job(s) failed on the worker: "
            + "; ".join(details)
            + ". Restart without the lane (--prefill-lane-config with "
            "enabled false) to keep serving."
        )
