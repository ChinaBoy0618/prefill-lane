# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Execution lanes: a second forward pass running beside the main one.

SM80 (170HX) port of ReVolta's vllm/v1/lane package. Everything that must
behave differently inside a lane goes through ``vllm.v1.lane.scope``; see
that module for the rules.

Differences from ReVolta (all narrowing, no new behaviour):

- The support matrix this fork can serve with the lane: Qwen4-35B-A3B style
  models (the ``qwen3_dflash`` drafter family), MTP and DFlash draft
  methods, OffloadingConnector only, no multimodal lane jobs, no Host KV,
  no EC/encoder handover, no SM70-specific FP8/AWQ paths, and no full-tier
  CUDA graphs (``cuda_graphs`` stays off; NVLink-only optimization there).
- ``lane_unsupported_reason`` returns the first blocking condition, mirroring
  ReVolta's contract; the checks that need the loaded model or the device
  live in the worker (green-context probe), not here.
"""

import vllm.envs as envs
from vllm.v1.lane.jobs import MIN_LANE_CHUNK_TOKENS


def lane_unsupported_reason(vllm_config) -> str | None:
    """Why this configuration cannot run the prefill lane, or None.

    Only conditions the configuration decides. The scheduler and the worker
    both use this; the worker adds the checks that need the loaded model and
    the device (model declaration, SM partition probe).
    """
    transfer = vllm_config.kv_transfer_config
    if transfer is not None and transfer.kv_connector not in (
        "OffloadingConnector",
        "PrefillLaneConnector",
    ):
        return (
            "KV connectors other than the OffloadingConnector are not "
            "supported by the lane (SM80 port: only OffloadingConnector)"
        )
    if vllm_config.scheduler_config.max_num_seqs < 2:
        # A lane job takes a request slot, so the only one would go to it.
        return "max_num_seqs is under 2 (a lane job takes a request slot)"
    if prefill_lane_chunk_limits(vllm_config)[0] < MIN_LANE_CHUNK_TOKENS:
        return (
            f"lane chunks would be under {MIN_LANE_CHUNK_TOKENS} tokens "
            "(max_num_batched_tokens or prefill_lane_config.chunk_tokens too small)"
        )
    spec = vllm_config.speculative_config
    if spec is None:
        return None
    method = getattr(spec, "method", None)
    # The lane prefills only the draft's context: MTP writes its K/V without
    # drafting when the env flag below is set; DFlash projects and stores its
    # context K/V (context_kv_only).
    if method not in ("mtp", "dflash"):
        return (
            f"draft method {method!r} is not supported by the lane "
            "(MTP and DFlash only)"
        )
    if method == "mtp" and not getattr(envs, "VLLM_MTP_KV_ONLY_PREFILL", False):
        return "the lane needs KV-only MTP draft prefill"
    return None


def prefill_lane_chunk_tokens(vllm_config) -> int:
    """Tokens in the largest prefill-lane chunk (the full tier's), or 0
    while the lane cannot run.

    Lane buffers that must exist before memory profiling are sized from
    this value.
    """
    config = vllm_config.prefill_lane_config
    if not config.enabled or lane_unsupported_reason(vllm_config) is not None:
        return 0
    return prefill_lane_chunk_limits(vllm_config)[1]


def prefill_lane_chunk_limits(vllm_config) -> tuple[int, int]:
    """Largest lane chunk on a restricted tier and on the full tier.

    Jobs are planned with the restricted one: the full tier only merges
    planned chunks, so the scheduler and the worker must both use it."""
    max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
    config = vllm_config.prefill_lane_config
    chunk = min(config.chunk_tokens, max_tokens)
    full = config.chunk_tokens_full
    if full is None:
        full = max_tokens
    return chunk, max(min(full, max_tokens), chunk)
