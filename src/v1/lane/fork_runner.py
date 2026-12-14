# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The 760 fork's lane model runner: a real second GPUModelRunner instance.

SM80 port of ReVolta's PrefillLaneRunner (vllm/v1/lane/prefill.py,
Apache-2.0), reshaped for this fork's GPUModelRunner: the fork pulls
process-singleton state (the offloader, the workspace manager, the
concurrency cap) into __init__, and its speculator's set_attn takes extra
arguments, so this subclass overrides the load/KV entry points instead of
mirroring the base __init__.

Ownership mirrors ReVolta: the lane runner has its OWN RequestState,
InputBuffers, BlockTables, model_state, attention groups and CUDA-graph
manager, and borrows the model object, the draft model object and the KV
cache storage from the main runner. Nothing the main path writes at a step
is written by the lane. Constructed on the lane thread (through
LaneRuntime.call), with the construction-time singleton save/restore
keeping the main path's registrations in place.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from vllm.logger import init_logger
from vllm.v1.worker.gpu.model_runner import GPUModelRunner

if TYPE_CHECKING:
    from vllm.config.vllm import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig

logger = init_logger(__name__)


class LaneModelRunner(GPUModelRunner):
    """The lane's model runner; runs only on the lane thread."""

    def __init__(self, main: "GPUModelRunner"):
        self.main = main
        # plan_chunks reads this before the KV-time branch refines it; the
        # main runner has it only after its own initialize_kv_cache, so the
        # lane copies whatever the main runner has now.
        self.state_block_size: int | None = getattr(main, "state_block_size", None)
        # Singletons the fork's GPUModelRunner.__init__ installs process-wide.
        # The main runner's stay in place (ReVolta's offloader trick, widened
        # to this fork's other __init__-time registrations).
        from vllm.model_executor.offloader import get_offloader, set_offloader
        import vllm.v1.worker.workspace as ws

        offloader = get_offloader()
        ws_manager = ws._manager
        try:
            super().__init__(main.vllm_config, main.device)
        finally:
            set_offloader(offloader)
            if ws._manager is not ws_manager:
                ws._manager = ws_manager
        # The fork sets decode_query_len in load_model; the lane adopts the
        # main runner's value (same speculator shape) and load_model below
        # re-derives it anyway.
        self.decode_query_len = main.decode_query_len

    # -- model --------------------------------------------------------------

    def load_model(self, *args: Any, **kwargs: Any) -> None:
        """Adopt the main runner's model; share the main runner's drafter.

        The lane's own speculator instance was built in __init__ (with the
        lane's request state) but its load_model never runs: it would build
        a second draft model and allocate the dense draft logits the lane
        never samples. Instead the speculator adopts the main runner's draft
        model object, and set_attn (during initialize_kv_cache) rebinds the
        speculator to the lane's model state, block tables and input
        buffers.
        """
        main = self.main
        self.model = main.model
        self.model_memory_usage = 0
        spec, main_spec = self.speculator, main.speculator
        if spec is not None and main_spec is not None:
            spec.model = main_spec.model
            spec.draft_attn_layer_names = main_spec.draft_attn_layer_names
            spec.supports_mm_inputs = False
        # Everything else the fork's load_model does for the target model
        # (model state, sampler) the lane lets run with model= so the loader
        # is skipped — except the speculator's load_model, which would build
        # a second draft model: hide the speculator from it.
        self.speculator = None
        try:
            super().load_model(model=self.model)
        finally:
            self.speculator = spec

    # -- KV cache -----------------------------------------------------------

    def initialize_kv_cache(
        self,
        kv_cache_config: "KVCacheConfig",
        is_profiling: bool = False,
        kv_cache_allocation_context: Any = None,
        extensible: bool = False,
    ) -> None:
        """Lane metadata for the main runner's KV cache storage.

        Deliberately NOT the fork's full initialize_kv_cache: that path
        mutates the shared compilation config (cudagraph mode resolution),
        registers the mamba SSU backend process-wide and builds connectors
        the lane does not use. This is ReVolta's init_kv_cache_from_main
        split for this fork: attention groups, block tables, the borrowed
        KV views and the speculator's attention rebinding, nothing else.
        """
        from vllm.config.compilation import CUDAGraphMode
        from vllm.v1.worker.gpu.attn_utils import init_attn_backend, init_kv_cache
        from vllm.v1.worker.gpu.block_table import BlockTables
        from vllm.v1.worker.gpu.cudagraph_utils import ModelCudaGraphManager
        from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator

        main = self.main
        self.kv_cache_config = kv_cache_config
        (
            self.attn_groups,
            attn_cg_support,
            self.kernel_block_sizes,
        ) = init_attn_backend(
            self.kv_cache_config,
            self.vllm_config,
            self.device,
        )
        kv_cache_groups = self.kv_cache_config.kv_cache_groups
        max_num_blocks_per_group = [
            g.block_table_width(self.vllm_config, self.max_model_len)
            for g in kv_cache_groups
        ]
        self.block_tables = BlockTables(
            block_sizes=[g.block_size for g in kv_cache_groups],
            max_num_reqs=self.max_num_reqs,
            max_num_batched_tokens=self.max_num_tokens,
            max_num_blocks_per_group=max_num_blocks_per_group,
            device=self.device,
            slot_mapping_enabled=[g.uses_slot_mapping for g in kv_cache_groups],
            dcp_sharded=[g.dcp_sharded for g in kv_cache_groups],
            sliding_window_reach=[g.sliding_window_reach for g in kv_cache_groups],
            cp_size=self.dcp_size,
            cp_rank=self.dcp_rank,
            cp_interleave=self.cp_interleave,
        )
        # The borrowed views: allocate_kv_cache builds the lane's per-layer
        # views into the main runner's backing buffer (one copy of KV).
        allocator = _main_kv_backing_allocator(main)
        kv_caches_dict = init_kv_cache(
            self.compilation_config.static_forward_context,
            self.kv_cache_config,
            self.device,
            self.kernel_block_sizes,
            self.vllm_config,
            block_tables=self.block_tables,
            attn_groups=(
                g
                for groups in self.attn_groups
                + getattr(self.speculator, "attn_groups", [])
                for g in groups
            ),
            allocate=allocator,
        )
        self.kv_caches = [
            cache
            for cache in kv_caches_dict.values()
            if cache.device == self.device
        ]
        # The lane runs eager (ReVolta's lane runner keeps NONE); the fork's
        # execute_model dispatches through this manager on every step.
        self.cudagraph_manager = ModelCudaGraphManager(
            self.vllm_config,
            self.device,
            CUDAGraphMode.NONE,
            decode_query_lens={1: 1},
        )
        self.model_state.set_kv_cache_config(self.kv_cache_config)
        self.model_state.initialize_kv_cache(self.kv_cache_config, self.block_tables)
        if isinstance(self.speculator, DraftModelSpeculator):
            self.speculator.set_attn(
                self.model_state,
                self.kv_cache_config,
                self.block_tables,
                self.input_buffers,
                self.attn_groups,
                self.kernel_block_sizes,
            )
            self.speculator.init_cudagraph_manager(CUDAGraphMode.NONE)
        if self.cache_config.mamba_cache_mode == "align":
            sizes = {
                g.kv_cache_spec.block_size
                for g in self.kv_cache_config.kv_cache_groups
                if type(g.kv_cache_spec).__name__ == "MambaSpec"
            }
            self.state_block_size = next(iter(sizes), None)
        # The lane zeroes its jobs' new blocks itself, on its own stream
        # (phase 4.2): build the zeroer here -- the fork builds it on the
        # main runner only (gpu_worker._init_kv_zero_meta), and execute_model
        # asserts the zeroer when a SchedulerOutput carries block ids.
        if kv_cache_config.needs_kv_cache_zeroing and self.kv_block_zeroer is None:
            from vllm.v1.worker.utils import KVBlockZeroer

            self.kv_block_zeroer = KVBlockZeroer(
                self.device,
                attn_groups_iter=(
                    g for groups in self.attn_groups for g in groups
                ),
                kernel_block_sizes=self.kernel_block_sizes,
                static_forward_context=(
                    self.compilation_config.static_forward_context
                ),
                num_blocks=kv_cache_config.num_blocks,
            )
            # JIT-compile the Triton zeroing kernel now, not inside the
            # first job's forward.
            self.kv_block_zeroer.warmup(kv_cache_config.num_blocks)

    # -- sampling -----------------------------------------------------------

    def sample_tokens(self, grammar_output: Any) -> Any:
        """The lane does not sample: its request returns to the main path,
        which computes the rest and samples. None keeps the worker's step
        logic from touching shared sampler state."""
        return None

    # -- lane execution -----------------------------------------------------

    def warmup(self, num_tokens: int, profile: bool) -> int:
        """One dummy lane forward of ``num_tokens`` tokens on the calling
        thread's current stream; returns the peak memory it reached (above
        current). Shaped like a lane chunk (one request), unlike the fork's
        _dummy_run, which spreads tokens over many requests and runs the
        draft's decode steps the lane never runs."""
        from vllm.v1.core.sched.output import SchedulerOutput

        torch.cuda.synchronize(self.device)
        before = torch.cuda.memory_allocated(self.device)
        torch.cuda.reset_peak_memory_stats(self.device)
        try:
            # Reserve the GDN prefill-checkpoint workspace before the dummy
            # forward: the fork's dummy attention metadata carries no
            # checkpoint plan, so the checkpoint path never allocates during
            # the warm-up and the first real chunk would grow the lane
            # workspace after it was locked. (prefill-lane port, phase 3.1)
            from vllm.v1.worker.workspace import current_workspace_manager

            for module in self.model.modules():
                spec = getattr(type(module), "_checkpoint_buffer_spec", None)
                if spec is None or not getattr(
                    module, "_exports_checkpoints", False
                ):
                    continue
                current_workspace_manager().get_simultaneous(
                    module._checkpoint_buffer_spec
                )
            # The fork's own dummy helper: splits the tokens across requests
            # and prepares dummy attention of the right (prefill) shape, so
            # the forward exercises the prefill kernels (and grows the lane
            # workspace to the sizes a real chunk needs).
            self._dummy_run(num_tokens, is_profile=profile)
        finally:
            torch.cuda.current_stream().synchronize()
        after = torch.cuda.memory_allocated(self.device)
        return torch.cuda.max_memory_allocated(self.device) - after

    def run_chunk(
        self, new_req: Any, lo: int, hi: int, zero_block_ids: list[int] | None = None
    ) -> None:
        """Prefill prompt tokens [lo, hi) of the job's request on the lane's
        own request state; the first chunk (lo at the job's start) adds the
        request. Mirrors ReVolta's PrefillLaneRunner.run_chunk.

        ``zero_block_ids`` (phase 4.2): the job's KV blocks, held back from
        the main path's step zero list by the scheduler; the first chunk
        zeroes them on the lane's stream before its forward, so the zero
        cannot race the lane's KV writes and is ordered before them."""
        from vllm.v1.core.sched.output import (
            CachedRequestData,
            SchedulerOutput,
        )

        req_id = new_req.req_id
        out = SchedulerOutput.make_empty()
        if lo == new_req.num_computed_tokens:
            out.scheduled_new_reqs = [new_req]
            if zero_block_ids:
                out.new_block_ids_to_zero = list(zero_block_ids)
        else:
            out.scheduled_cached_reqs = CachedRequestData(
                req_ids=[req_id],
                new_token_ids=[[]],
                new_block_ids=[None],
                num_computed_tokens=[lo],
                num_output_tokens=[0],
            )
        out.num_scheduled_tokens = {req_id: hi - lo}
        out.total_num_scheduled_tokens = hi - lo
        self.execute_model(out)
        self.sample_tokens(None)
        # sample_tokens is a no-op and never clears execute_model_state; the
        # lane drops it here so the state (and the hidden tensors it holds)
        # does not pile up across chunks.
        self.execute_model_state = None
        # Pin the request's num_computed_tokens on the GPU. The sampler's
        # postprocess advances num_computed_tokens.gpu by the number of
        # sampled tokens, and a lane chunk samples none, so without this the
        # GPU-side counter stays 0 and every later chunk computes its RoPE
        # positions from 0 — the KV of chunks 2+ lands at wrong positions
        # and attention degrades to garbage on long prompts (observed as
        # repeated-token output on a 35K-token needle; chunk 1 always
        # correct). The CPU shadow (num_computed_tokens_np) is kept correct
        # by update_requests; this mirrors it onto the tensor prepare_inputs
        # actually reads. (prefill-lane port, phase 4.1)
        req_index = self.req_states.req_id_to_index[req_id]
        self.req_states.num_computed_tokens.gpu[req_index] = hi

    def enter_job(self, job_id: int) -> None:
        """Per-job state switch. No host-KV view in this port."""

    def end_job(self, job_id: int) -> None:
        pass


def _main_kv_backing_allocator(main: "GPUModelRunner") -> "Any":
    """An allocate(size) that views the main runner's KV backing buffer.

    allocate_kv_cache builds every layer's view into one zeroed backing
    buffer per distinct size; the main runner's views' storages are those
    buffers. Dedupe by storage pointer and hand out uint8 views sized to the
    request (equal in the common case of one backing allocation).
    """
    buffers: list[torch.Tensor] = []
    seen: set[int] = set()
    for cache in main.kv_caches:
        if cache is None or cache.device.type != "cuda":
            continue
        storage = cache.untyped_storage()
        key = (storage.data_ptr(), storage.nbytes())
        if key in seen:
            continue
        seen.add(key)
        # One-byte-per-element uint8 view of the whole storage, which is what
        # allocate_kv_cache's allocate(size) contract returns views from. The
        # empty(0) allocation is never materialized: set_ repoints the tensor
        # at the borrowed storage, so no new device memory is touched.
        raw = torch.empty(0, dtype=torch.uint8, device=cache.device)
        raw.set_(storage, 0, (storage.nbytes(),))
        buffers.append(raw)
    if not buffers:
        raise RuntimeError("the main runner has no KV cache to borrow")

    def allocate(size: int) -> torch.Tensor:
        for buf in buffers:
            if buf.numel() >= size:
                return buf[:size] if buf.numel() != size else buf
        raise RuntimeError(
            f"the lane's KV cache needs {size} bytes; the main runner's "
            f"backing buffer(s) hold {sum(b.numel() for b in buffers)}"
        )

    return allocate
