#!/usr/bin/env python3
"""Apply the prefill-lane semantic patches to the installed vllm tree.

Usage (inside the container):
    python3 /path/to/patches/apply_patches.py [--dry-run]

VLLM_DIR may be overridden via the environment (defaults to the vLLM docker
image layout): VLLM_DIR=/opt/vllm-src/vllm apply_patches.py

Idempotent: each anchor is skipped if its replacement is already present.
Every (old, new) pair must match exactly once; on mismatch the script exits
non-zero without touching anything (all-or-nothing per file, applied on
success only).
"""

import argparse
import importlib.util
import os
import shutil
import sys
from pathlib import Path

VLLM_DIR = Path(os.environ.get(
    "VLLM_DIR",
    "/usr/local/lib/python3.12/dist-packages/vllm",
))
PATCH_DIR = Path(__file__).resolve().parent


def load_anchors(name: str):
    spec = importlib.util.spec_from_file_location(name, PATCH_DIR / f"{name}_data.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.ANCHORS


def load_anchors_range(name: str, lo: int, hi: int):
    """Anchors [lo, hi) of the named patch data (per-file slices)."""
    return load_anchors(name)[lo:hi]


def apply(file_rel: str, anchors, dry_run: bool) -> str:
    path = VLLM_DIR / file_rel
    text = path.read_text(encoding="utf-8")
    status = []
    result = text
    for i, (old, new) in enumerate(anchors):
        if new in result and old not in result:
            status.append(f"  anchor {i}: already applied")
            continue
        count = result.count(old)
        if count != 1:
            raise SystemExit(
                f"{file_rel} anchor {i}: expected exactly 1 occurrence, "
                f"found {count} — aborting, file unchanged"
            )
        result = result.replace(old, new)
        status.append(f"  anchor {i}: replaced")
    if result != text and not dry_run:
        backup = path.with_suffix(path.suffix + ".bak-pre-lane")
        if not backup.exists():
            shutil.copy2(path, backup)
        path.write_text(result, encoding="utf-8")
    return f"{file_rel}:\n" + "\n".join(status)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    jobs = [
        (
            "forward_context.py",
            load_anchors("forward_context_patch"),
        ),
        (
            "distributed/parallel_state.py",
            load_anchors("parallel_state_patch"),
        ),
        (
            "config/__init__.py",
            load_anchors_range("config_lane_patch", 0, 2),
        ),
        (
            "config/vllm.py",
            load_anchors_range("config_lane_patch", 2, 4),
        ),
        (
            "v1/core/sched/output.py",
            load_anchors("sched_output_patch"),
        ),
        (
            "engine/arg_utils.py",
            load_anchors("engine_args_patch"),
        ),
        (
            "models/qwen4_exp/nvidia/ngram_embedding.py",
            load_anchors_range("lane_runner_patch", 1, 4),
        ),
        (
            "model_executor/layers/fused_moe/runner/shared_experts.py",
            load_anchors("moe_shared_patch"),
        ),
        (
            "v1/worker/gpu_worker.py",
            load_anchors_range("connector_lane_patch", 0, 1),
        ),
        (
            "distributed/kv_transfer/kv_connector/factory.py",
            load_anchors_range("connector_lane_patch", 1, 2),
        ),
        (
            "v1/worker/gpu/kv_connector.py",
            load_anchors_range("connector_lane_patch", 2, 3),
        ),
        (
            "v1/worker/gpu/model_runner.py",
            load_anchors_range("connector_lane_patch", 3, 4),
        ),
        (
            "v1/core/sched/scheduler.py",
            load_anchors_range("connector_lane_patch", 4, 6),
        ),
        (
            "v1/core/kv_cache_manager.py",
            load_anchors_range("connector_lane_patch", 6, 8),
        ),
        (
            "v1/core/kv_cache_coordinator.py",
            load_anchors_range("connector_lane_patch", 8, 10),
        ),
    ]
    for rel, anchors in jobs:
        print(apply(rel, anchors, args.dry_run))
    print("done" + (" (dry-run)" if args.dry_run else ""))


if __name__ == "__main__":
    main()
