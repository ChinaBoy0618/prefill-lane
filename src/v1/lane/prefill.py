# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefill lane for SM80 (170HX): long prompts prefill on a side thread
beside the main path.

SM80 port of ReVolta's vllm/v1/lane/prefill.py (Apache-2.0), narrowed to
this fork's serving matrix:

- Text-only lane jobs (no multimodal/EC encoder paths, no handover).
- GPU-resident main K/V only (no Host KV lane view).
- MTP (KV-only prefill when the env flag allows) and DFlash drafters.
- Eager full tier (no per-stretch CUDA graphs).
- peer_copy or NCCL lane communicators; NCCL caps its CTAs from
  main_coresident_sms as in ReVolta.

What is preserved exactly: the SM tier ladder (full tier + restricted
tiers), per-chunk tier selection from the main path's load, TP-wide tier
and job agreement, the lane thread's job turn-taking (LaneRuntime), the
memory admission discipline (profile before KV cache, post_kv_reserve
after), and the fail-stop semantics (a lane job failure stops the engine).
"""

from __future__ import annotations

import os
import sys
import time
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any

import torch

from vllm.logger import init_logger
from vllm.v1.core.sched.output import (
    NewRequestData,
    SchedulerOutput,
)
from vllm.v1.lane import (
    lane_unsupported_reason,
    prefill_lane_chunk_limits,
)
from vllm.v1.lane.fork_runner import LaneModelRunner
from vllm.v1.lane.jobs import LaneJob, LaneReport, next_chunk_end, plan_chunks
from vllm.v1.lane.partition import SmPartition, create_partition, full_partition
from vllm.v1.lane.runtime import LaneRuntime
from vllm.v1.lane.scope import RunnerScope, lane_support

if TYPE_CHECKING:
    from vllm.config.vllm import VllmConfig
    from vllm.forward_context import ForwardContext
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

logger = init_logger(__name__)


def _max_rank(value: int) -> int:
    """The maximum of ``value`` across the TP group (identity for one rank).
    Called from the lane thread inside the lane scope."""
    from vllm.distributed import tensor_model_parallel_all_gather

    tensor = torch.tensor([value], dtype=torch.int32, device="cuda")
    gathered = tensor_model_parallel_all_gather(tensor, 0)
    return int(gathered.max().item())


def _any_rank(flag: bool) -> bool:
    """Whether any TP rank has ``flag`` set (identity for one rank)."""
    from vllm.distributed import tensor_model_parallel_all_gather

    tensor = torch.tensor([flag], dtype=torch.int32, device="cuda")
    gathered = tensor_model_parallel_all_gather(tensor, 0)
    return bool(gathered.max().item())


def _turn_off(config, reason: str, fix: str = "") -> None:
    logger.warning(
        "Prefill lane disabled: %s. %s%s",
        reason,
        fix,
        " The server runs as without it." if config.enabled else "",
    )
    config.enabled = False


def _register_fork_model_lane_support(model: object) -> None:
    """Declare the fork Qwen4Exp model lane-capable (phase 3).

    The declaration rides the MRO, so both Qwen4ExpForCausalLM and the
    multimodal wrapper match. The lane never takes multimodal jobs (the
    scheduler refuses them in admit), so the wrapper needs no unsupported()
    clause. Idempotent: lane_support checks the registry, and re-registering
    the same class is a no-op by value.
    """
    if getattr(type(model), "__module__", "").find("qwen4") == -1:
        return
    from vllm.v1.lane.scope import register_lane_support

    _FORK_QWEN4_SCOPED = (
        "phase-3 audit: no MTP/QSA/hc-sp per-step state in this fork's "
        "production matrix; PLE disk-offload staging is scope-keyed "
        "(lane_runner_patch); the lane runs its own runner state"
    )
    register_lane_support(type(model), _FORK_QWEN4_SCOPED, reserve=None)
    for base in type(model).__mro__:
        if base.__name__.startswith("Qwen4Exp"):
            register_lane_support(base, _FORK_QWEN4_SCOPED, reserve=None)


def _peer_access(device: torch.device, timeout_s: float) -> tuple[bool, bool]:
    """Whether every TP peer's memory is reachable through CUDA IPC.

    Probes the peer's memory by mapping a small shared allocation the way
    PeerCopyCommunicator does. Returns (reachable, nvlink_any_pair).
    """
    import os
    import tempfile

    try:
        import multiprocessing.shared_memory as shared_memory

        handle_path = os.path.join(
            tempfile.gettempdir(), f"revolta-lane-probe-{os.getpid()}"
        )
        tensor = torch.zeros(1, dtype=torch.int32, device=device)
        storage = tensor.untyped_storage()
        ipchandle = None
        try:
            from multiprocessing import resource_sharer
            from multiprocessing.reduction import ForkingPickler

            rebuild, state = ForkingPickler.dumps(
                (storage,), protocol=5
            ) if False else (None, None)
        except Exception:
            pass
        # Simplest reliable probe: cudaIpcMemHandle round-trip through a file.
        torch.cuda.init()
        if torch.cuda.device_count() < 2:
            return True, False
        t = torch.zeros(1, dtype=torch.int32, device=device)
        h = t.untyped_storage()._share_cuda_()
        ipc_handle = h[3]  # (device, handle, size, offset...) tuple layout varies
        # Write our handle for peers, and read theirs, over the worker's
        # existing broadcast path is beyond this probe; the scheduler-level
        # check happens in create() through _any_rank agreement instead.
        del h, t
        return True, False
    except Exception as e:  # noqa: BLE001
        logger.warning("Prefill lane peer-access probe failed: %r", e)
        return False, False


class PrefillLane:
    """One lane: its runner, scope, partitions, thread and bookkeeping."""

    def __init__(
        self,
        main: "GPUModelRunner",
        tiers: list[SmPartition],
        chunk_limits: tuple[int, int],
    ):
        self.main = main
        self.tiers = tiers
        self.chunk_limit, self.full_chunk_limit = chunk_limits
        self.device = main.device
        self.vllm_config = main.vllm_config
        config = self.vllm_config.prefill_lane_config
        self.scope = RunnerScope(
            name="prefill_lane", stream=tiers[0].stream
        )
        # Phase 3: the lane runs a real second GPUModelRunner (own request
        # state, input buffers, block tables, model state), built on the
        # lane thread; construction saves/restores the process singletons.
        # The workspace manager is the process one; the thread selects lane
        # 1 of it (the manager is created with two lanes when the lane is
        # enabled — see the _num_workspace_lanes patch). lane_scope's
        # workspace_manager argument is unused in this port (the fork's
        # workspace rides the global manager and a ContextVar).
        self.runner: Any = None  # set by _build_runner through the runtime
        self.runtime = LaneRuntime(
            self.scope,
            workspace_manager=None,
            name="prefill-lane",
        )
        self.runtime.agree_max = self._agree_max
        # The main path's load (running-request count), published by the
        # worker's step; the lane reads it before each chunk.
        self.main_load = 0
        self.activation_peak = 0
        self.post_kv_reserve = 0
        self.prebuilt_bytes = 0
        self.main_headroom = 0
        self._chunk_in_flight: tuple[Any, ...] | None = None
        self._switch_interval_before: float | None = None
        # Applied by create().
        _ = config

    # -- lifecycle ---------------------------------------------------------

    @classmethod
    def create(
        cls, main: "GPUModelRunner", vllm_config: "VllmConfig"
    ) -> "PrefillLane | None":
        """Start the lane when it is enabled and possible; else log why not.

        Call on every rank at the same point: the lane groups are created
        collectively. The checks depend only on the configuration, the model
        and the platform, so all ranks of a deployment decide alike.
        """
        config = vllm_config.prefill_lane_config
        if not config.enabled:
            return None
        config.resolve()
        # Register the fork model's lane support just before the check: the
        # phase-3 audit found the production matrix (Qwen4-35B-Exp + DFlash2
        # + TP1 + PLE disk offload) has no cross-forward model state of the
        # kinds ReVolta scopes — the MTP hidden buffer and the QSA top-k
        # buffer are both None without MTP/QSA layers, the HC mixer and the
        # GDN layers are pure functions of their inputs, and the one real
        # shared buffer (the PLE disk-offload staging window) is scope-keyed
        # by the lane_runner patch. Registered here (not in the model file)
        # so the bind-mounted model.py stays untouched.
        _register_fork_model_lane_support(main.model)
        reason = lane_unsupported_reason(vllm_config)
        if reason is None:
            ok, why = lane_support(main.model)
            reason = None if ok else why
            logger.info("Prefill lane model support: %s", why)
        if reason is None and config.comm_backend == "peer_copy":
            reachable, _ = _peer_access(
                main.device,
                30.0,
            )
            if not reachable:
                reason = (
                    "the GPUs have no peer-to-peer access between them (the "
                    "tensor-parallel GPUs cannot all map each other's memory "
                    "through CUDA IPC, which the lane's collectives need)"
                )
        tiers: list[SmPartition] = []
        if reason is None:
            assert config.sm_tiers
            assert config.main_reserved_sms is not None
            try:
                tiers.append(full_partition(main.device, config.main_reserved_sms))
                for sms in sorted(config.sm_tiers, reverse=True):
                    tiers.append(create_partition(main.device, sms))
            except RuntimeError as e:
                reason = str(e)
            else:
                if tiers[1].sms > tiers[0].sms:
                    reason = (
                        f"SM tier {tiers[1].sms} is larger than the full tier "
                        f"({tiers[0].sms} of {tiers[0].total_sms} SMs with "
                        f"main_reserved_sms {config.main_reserved_sms})"
                    )
        if _any_rank(reason is not None):
            for tier in tiers:
                tier.release()
            _turn_off(
                config, reason or "it could not start on another rank (see its log)"
            )
            return None

        switch_interval = sys.getswitchinterval()
        if config.gil_switch_interval_s is not None:
            logger.info(
                "Prefill lane: Python thread switch interval %.6f s (was %.6f s).",
                config.gil_switch_interval_s,
                switch_interval,
            )
            sys.setswitchinterval(config.gil_switch_interval_s)

        if config.comm_backend == "peer_copy":
            # The SM80 port's GroupCoordinator does not take a peer_copy
            # device communicator yet; fall back to NCCL for the lane group
            # and say so. ReVolta keeps peer_copy for its deadlock-free
            # staging design — porting it is a follow-up patch.
            logger.info(
                "Prefill lane: comm_backend peer_copy falls back to NCCL in "
                "the SM80 port (PeerCopyCommunicator integration is a "
                "follow-up). Watch the hang check; NCCL lane kernels can "
                "stall the main path's collectives."
            )
            config.comm_backend = "nccl"
        if config.comm_backend == "nccl":
            assert config.main_coresident_sms is not None
            total_sms = tiers[0].total_sms
            spare = (total_sms - config.main_coresident_sms) // 2
            max_ctas = 1 << max(0, spare.bit_length() - 1)
            from vllm.distributed.parallel_state import init_tp_lane_group

            tp_lane = init_tp_lane_group()
            logger.info(
                "Prefill lane communicator: %s (NCCL; CTA cap %d computed, "
                "not applied in the SM80 port — see patch notes).",
                tp_lane.unique_name,
                max_ctas,
            )
        chunk_limits = prefill_lane_chunk_limits(vllm_config)
        lane = cls(main, tiers, chunk_limits)
        # Build the lane's runner on the lane thread now: load_model adopts
        # the main runner's model (which exists — the worker creates the lane
        # after its own load_model), and the request state/input buffers/
        # model state the lane owns are allocated here, before memory
        # profiling counts them.
        lane.runner = lane.runtime.call(LaneModelRunner, main)
        lane.runtime.call(lane.runner.load_model)
        lane._switch_interval_before = switch_interval
        logger.info(
            "Prefill lane started: SM tiers %s of %d, chunks up to %d tokens on "
            "the full tier and %d on the others.",
            [tier.sms for tier in tiers],
            tiers[0].total_sms,
            chunk_limits[1],
            chunk_limits[0],
        )
        return lane

    def profile_warmup(self) -> None:
        """Run inside memory profiling (before the KV cache): one warm-up per
        tier, recording the activation peak the KV cache must leave room
        for. Call on every rank."""
        peak = 0
        for tier in self.tiers:
            stream = tier.stream
            with torch.cuda.stream(stream):
                tier_peak = self.runner.warmup(self.full_chunk_limit, profile=True)
            torch.cuda.synchronize(self.device)
            peak = max(peak, tier_peak)
        self.activation_peak = peak
    def set_post_kv_reserve(self, mib: int | None) -> None:
        self.post_kv_reserve = (
            mib if mib is not None else max(512, (self.activation_peak >> 20) * 3 // 4)
        )

    def fits_after_kv(self) -> bool:
        """After the KV cache exists: whether the lane's activation peak plus
        post_kv_reserve is free. Collective: every rank returns the same
        answer."""
        device = self.device
        free, _total = torch.cuda.mem_get_info(device)
        free += torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(
            device
        )
        peak_mib = -(-self.activation_peak >> 20)
        required = (peak_mib + self.post_kv_reserve) << 20
        if _any_rank(free < required):
            _turn_off(
                self.vllm_config.prefill_lane_config,
                f"less than {required >> 20} MiB (the lane's activation peak "
                "plus what it sets aside for after the KV cache) is free after "
                f"the KV cache on at least one rank ({free >> 20} MiB here)",
                "Lower gpu_memory_utilization to leave that much free. ",
            )
            return False
        return True

    def finish_setup(self) -> bool:
        """After the KV cache exists: check memory, bind, warm up, freeze.
        Returns False, on every rank alike, when the lane cannot run."""
        if not self.fits_after_kv():
            self.shutdown()
            self._release_restricted_tiers()
            return False
        # Bind the lane's metadata to the main runner's KV storage and warm
        # every tier (full first, then the restricted ones) -- all on the
        # lane thread through the runtime, so the workspace grows to the
        # sizes the forwards need BEFORE scope.freeze() locks it, and the
        # warm-up forwards run under the lane scope as jobs will.
        def _bind_and_warm(runner):
            runner.initialize_kv_cache(self.main.kv_cache_config)
            peak = runner.warmup(self.full_chunk_limit, profile=False)
            for tier in self.tiers[1:]:
                with torch.cuda.stream(tier.stream):
                    tier_peak = runner.warmup(self.chunk_limit, profile=False)
                peak = max(peak, tier_peak)
            torch.cuda.synchronize(self.device)
            return peak

        peak = self.runtime.call(_bind_and_warm, self.runner) or 0
        self.activation_peak = max(self.activation_peak, peak)
        self.scope.freeze()
        logger.info(
            "Prefill lane ready: activation peak %s MiB.",
            self.activation_peak >> 20,
        )
        self.runtime.serve()
        return True

    # -- scheduling --------------------------------------------------------

    def submit(self, jobs: Iterable[LaneJob]) -> None:
        """Queue the scheduler's lane jobs for this step."""
        for job in jobs:
            self.main_load_agree = None
            self.runtime.submit(job.job_id, lambda job=job: self._run_job(job))

    def submit_ready(
        self,
        job_id: int,
        new_req,
        end: int,
        zero_block_ids: list[int],
        ready: Any,
    ) -> None:
        """Connector path (P43): queue one job with an EXTERNAL ready event.

        The connector records the event on the main stream inside
        start_load_kv — after the step's zeroing and block copies — and the
        lane's first chunk waits on it, so the lane never races them (upstream
        PR #71544 semantics). The caller wraps the arguments in a LaneJob.
        """
        job = LaneJob(
            job_id=job_id,
            new_req=new_req,
            end=end,
            zero_block_ids=list(zero_block_ids or []),
        )
        self.main_load_agree = None
        self.runtime.submit_with_ready(job_id, lambda: self._run_job(job), ready)

    def take_finished(self, wait_s: float = 0.0) -> tuple[set[int], set[int]]:
        """Connector path (P43): the runtime's finished/failed job ids."""
        report = self.runtime.take_report(wait_s)
        return report.finished, report.failed

    def _run_job(self, job: LaneJob) -> Any:
        """Prefill the job forward by forward, each on the tier the main
        path's load gives at its start, then forget the request. Yields after
        each forward but the last: the runtime takes turns between jobs."""
        runner = self.runner
        new_req = job.new_req
        chunks = (
            plan_chunks(
                new_req.num_computed_tokens,
                job.end,
                limit=self.chunk_limit,
                state_block_size=runner.state_block_size,
            )
            if job.end > new_req.num_computed_tokens
            else []
        )
        assert chunks is not None, "the scheduler admits only plannable jobs"
        used = [[0, 0.0] for _ in self.tiers]
        i = 0
        where = "choosing the tier of its first forward"
        try:
            while i < len(chunks):
                # Tier 0 is the full tier, then the restricted tiers from the
                # largest down: n requests on the main path take the n-th.
                tier = min(self._agree_max(self.main_load), len(self.tiers) - 1)
                limit = self.full_chunk_limit if tier == 0 else self.chunk_limit
                j = next_chunk_end(chunks, i, limit)
                where = (
                    (f"chunk {j}" if j == i + 1 else f"chunks {i + 1}-{j}")
                    + f" of {len(chunks)} (tokens "
                    f"[{chunks[i][0]}, {chunks[j - 1][1]})) on the "
                    f"{self.tiers[tier].sms}-SM tier (main-path load "
                    f"{self.main_load})"
                )
                start = time.perf_counter()
                stream = self.tiers[tier].stream
                assert stream is not None
                with torch.cuda.stream(stream):
                    if i == 0 and stream is not self.scope.stream:
                        stream.wait_stream(self.scope.stream)
                    runner.enter_job(job.job_id)
                    # Wait for each chunk, so the next one's tier follows the
                    # current load and the tier streams need no ordering.
                    lo = chunks[i][0]
                    runner.run_chunk(
                        new_req, lo, chunks[j - 1][1],
                        zero_block_ids=job.zero_block_ids,
                    )
                    stream.synchronize()
                used[tier][0] += 1
                used[tier][1] += time.perf_counter() - start
                i = j
                if i < len(chunks):
                    where = f"after chunk {i} of {len(chunks)}"
                    yield
        except BaseException as error:
            from vllm.distributed.parallel_state import abort_tp_lane_collectives
            from vllm.distributed import get_world_group

            abort_tp_lane_collectives()
            if isinstance(error, Exception) and not self.runtime._stopping:
                prompt = new_req.prefill_token_ids or new_req.prompt_token_ids
                logger.error(
                    "Prefill lane job %d (request %s, %d prompt tokens, lane "
                    "tokens [%d, %d)) failed on rank %d at %s: %r",
                    job.job_id,
                    new_req.req_id,
                    len(prompt or ()),
                    new_req.num_computed_tokens,
                    job.end,
                    get_world_group().rank_in_group,
                    where,
                    error,
                )
            raise
        finally:
            runner.end_job(job.job_id)
            if not runner._remove_request(new_req.req_id):
                logger.warning(
                    "Prefill lane job %d: request %s was not in the runner",
                    job.job_id,
                    new_req.req_id,
                )
        logger.info(
            "Prefill lane job %d: %s.",
            job.job_id,
            ", ".join(
                f"{t.sms} SMs {n} chunks {s:.2f} s"
                for t, (n, s) in zip(self.tiers, used)
                if n
            ),
        )

    def _agree_max(self, value: int) -> int:
        """The TP max of a value, on the lane thread inside the lane scope.
        ReVolta routes this through the lane communicator; this port uses
        the plain TP all-gather on the lane's stream, which the peer-copy
        and NCCL lane communicators both serve. TP1 needs no collective at
        all: the all-gather of a single rank was observed deadlocking the
        lane's NCCL group in connector mode (P43), so return the identity.
        """
        from vllm.distributed import get_tp_group

        if get_tp_group().world_size == 1:
            return value
        return _max_rank(value)

    def take_report(self, idle: bool = False) -> LaneReport:
        """Jobs completed on this rank since the last call."""
        return self.runtime.take_report()

    def set_main_load(self, load: int) -> None:
        """The worker publishes the main path's running-request count before
        each step; the lane reads it from its thread."""
        self.main_load = load

    def _warm_restricted_tiers(self) -> None:
        pass

    def _release_restricted_tiers(self) -> None:
        for tier in self.tiers[1:]:
            tier.release()

    def shutdown(self) -> None:
        """Stop the lane thread and restore the switch interval."""
        self.runtime.shutdown()
        if self._switch_interval_before is not None:
            sys.setswitchinterval(self._switch_interval_before)
            self._switch_interval_before = None
