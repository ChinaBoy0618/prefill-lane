# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefill lane config for the SM80 (170HX) port.

Trimmed from ReVolta's vllm/config/lane.py (Apache-2.0): the fields this
fork cannot reach are dropped (Host KV hot-pool share, EC/encoder, SM70
FP8/AWQ specifics, cuda_graphs for the full tier). What remains is the
scheduling/SM-partition core: enabled, thresholds, chunks, SM tiers,
comm backend, staging, and the memory reserve.

Resolution: fields left None take the values in _BUILTIN_DEFAULTS. The
model-profile layer (revolta_profiles) is not ported; pass values
explicitly via --prefill-lane-config '{"...": ...}'.
"""

from typing import Any, Literal

from pydantic import Field

from vllm.config.utils import config

# Keep in sync with vllm.v1.lane.jobs.MIN_LANE_CHUNK_TOKENS. Imported inline
# there would make config/lane.py pull in the whole v1 scheduler stack at
# import time (circular import through vllm.config.__init__).
MIN_LANE_CHUNK_TOKENS = 257

# Used where the user does not set a value.
_BUILTIN_DEFAULTS = {
    "enabled": False,
    "min_prompt_tokens": 4096,
    # With the lane on, the main path's largest step.
    "main_step_tokens": 4096,
    "sm_tiers": [48],
    "chunk_tokens": 2048,
    # None: max_num_batched_tokens.
    "chunk_tokens_full": None,
    # None: estimated from the lane's start-up activation peak.
    "post_kv_reserve_mib": None,
    "hang_timeout_s": 120.0,
    # None: 0 with comm_backend "peer_copy", 2 with "nccl".
    "main_reserved_sms": None,
    "main_coresident_sms": 0,
    # The lane thread and the main thread share the GIL. With Python's 5 ms
    # the lane's collectives can wait milliseconds per handover; 1e-4 keeps
    # both paths responsive (ReVolta's measured value).
    "gil_switch_interval_s": 1e-4,
    # None: max_num_seqs (no limit of the lane's own).
    "max_jobs": None,
    "comm_backend": "peer_copy",
    "peer_copy_staging_mib": 64,
}


@config
class PrefillLaneConfig:
    """Configuration for the same-GPU prefill lane.

    The scheduler hands the prefill of a long prompt to a second model runner
    on a side thread of the same worker. It shares the model, the drafter and
    the KV cache with the main runner. Before each chunk the lane picks an SM
    tier from the main path's load: all SMs but a few while the main path is
    idle, a smaller subset while it runs requests, so the decodes keep their
    full-GPU steps.
    """

    enabled: bool = False
    """Hand long prompts to the prefill lane. A lane job that fails while
    serving stops the engine (a bug in the lane, not a fallback condition)."""

    min_prompt_tokens: int = Field(default=4096, ge=MIN_LANE_CHUNK_TOKENS)
    """Smallest number of prompt tokens left to compute, after the prefix
    cache hit, for which a request takes the lane."""

    main_step_tokens: int = Field(default=4096, ge=1)
    """With the lane on, the largest step of the main path, in tokens: the
    scheduler issues at most this many per step, and the main path's memory
    profile runs a forward of this size, so the KV cache sets aside the main
    path's activations for it rather than for max_num_batched_tokens. Long
    prompts take the lane; the main path keeps decodes, prompts under
    min_prompt_tokens, and requests that stay off the lane."""

    sm_tiers: list[int] = Field(default_factory=lambda: [48])
    """SM counts of the restricted tiers, used while the main path runs
    requests; each is rounded to the device's partition granularity. With n
    requests on the main path the lane uses the n-th largest tier (the
    smallest once n exceeds the number of tiers). The full tier, used while
    the main path is idle, always exists (see main_reserved_sms); no
    restricted tier may be larger."""

    chunk_tokens: int = Field(default=2048, ge=MIN_LANE_CHUNK_TOKENS)
    """Largest number of tokens the lane runs in one forward on a restricted
    tier."""

    chunk_tokens_full: int | None = Field(default=None, ge=MIN_LANE_CHUNK_TOKENS)
    """Largest number of tokens the lane runs in one forward on the full tier
    (at least chunk_tokens); lane memory is reserved for it. None:
    max_num_batched_tokens."""

    main_reserved_sms: int | None = Field(default=None, ge=0)
    """SMs the lane leaves to the main path on every tier, the full tier
    included: the full tier is a partition of the other SMs, rounded down to
    the device's granularity, and no restricted tier may be larger. 0 runs
    the full tier as a plain stream on the whole GPU. None: 0 with
    comm_backend "peer_copy", 2 with "nccl"."""

    main_coresident_sms: int = Field(default=0, ge=0)
    """Most SMs one main-path kernel needs at once: a cooperative launch, or
    CTAs that wait for each other. The lane's NCCL kernels wait for the other
    ranks while they hold SMs, so each lane communicator is capped (nccl
    maxCTAs) at half of the SMs left over, rounded down to a power of two."""

    hang_timeout_s: float = Field(default=120.0, ge=0)
    """A lane chunk still running after this many seconds is taken as a hang
    (a chunk normally takes seconds): the worker logs where the lane stood
    and every thread's stack, then exits with an error instead of waiting for
    the engine's RPC timeout. 0 turns the check off."""

    comm_backend: Literal["nccl", "peer_copy"] = "peer_copy"
    """How the lane's cross-GPU collectives run. ``peer_copy`` copies through
    buffers the ranks share and synchronises the ranks on the CPU, so no lane
    kernel waits for another GPU and the lane cannot block the main path's
    collectives. ``nccl`` uses NCCL communicators of the lane's own; their
    kernels wait for the other ranks on the GPU and can deadlock with the
    main path's, so it is for comparison only. ``peer_copy`` needs peer
    access between the TP GPUs."""

    gil_switch_interval_s: float = Field(default=1e-4, gt=0)
    """Python thread switch interval (``sys.setswitchinterval``) the worker
    sets when the lane starts, and restores when the lane shuts down."""

    max_jobs: int | None = Field(default=None, ge=1)
    """Lane jobs in flight at the same time; the lane takes turns between
    them one forward at a time. Each job holds one of the scheduler's request
    slots, so max_num_seqs bounds them anyway; None leaves that as the only
    bound."""

    peer_copy_staging_mib: int = Field(default=64, ge=1)
    """With ``comm_backend="peer_copy"``: the size of one staging slot. Each
    GPU holds two slots for the TP group, allocated when the lane starts and
    kept until the worker exits. A larger payload is sent in several
    rounds."""

    post_kv_reserve_mib: int | None = Field(default=None, ge=0)
    """GPU memory set aside before the KV cache is sized, for what the lane
    needs only once the KV cache exists, beyond the activation peak memory
    profiling already counts. Every MiB here is taken from the KV cache.
    None: three quarters of the start-up activation peak, at least 512 MiB."""

    def resolve(self) -> None:
        """Fill the None fields from the built-in defaults. Explicit values
        are kept."""
        for name, default in _BUILTIN_DEFAULTS.items():
            if getattr(self, name, None) is None:
                setattr(self, name, default)
        if self.main_reserved_sms is None:
            self.main_reserved_sms = 0 if self.comm_backend == "peer_copy" else 2

    def check_limits(self, max_num_batched_tokens: int) -> None:
        """The one hard limit: a step or chunk cannot exceed
        max_num_batched_tokens, which sizes both runners' buffers."""
        for name in ("main_step_tokens", "chunk_tokens", "chunk_tokens_full"):
            value = getattr(self, name)
            if value is not None and value > max_num_batched_tokens:
                raise ValueError(
                    f"prefill_lane_config.{name}={value} is larger than "
                    f"max_num_batched_tokens={max_num_batched_tokens}, which "
                    "sizes the main path's and the lane's buffers: raise "
                    "max_num_batched_tokens or lower the value"
                )

    def threshold_for_main_step(self, max_num_seqs: int, draft_tokens: int) -> int:
        """The lane threshold for the main step: the prompt the main path
        reads in two steps beside a full batch of decodes (each with its
        draft tokens)."""
        decode = max_num_seqs * (1 + draft_tokens)
        return max(MIN_LANE_CHUNK_TOKENS, 2 * (self.main_step_tokens - decode))
