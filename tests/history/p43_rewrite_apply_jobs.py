# -*- coding: utf-8 -*-
"""P43 final form of apply_patches.py jobs list: connector-mode only.
Removes the scheduler-side manual routing (scheduler_wiring, gpu_worker
submit/poll, outputs lane_report, lane_runner's gpu_worker KV-time setup)
that the PrefillLaneConnector replaces; keeps the base + model-side patches.
Line-based rewrite (CRLF preserved)."""
import io

path = r"C:\Users\Administrator\Documents\project\170hx-qwen4-sm80-patches\prefill-lane\patches\apply_patches.py"
src = io.open(path, encoding="utf-8", newline="").read()

lines = src.split("\r\n")
jobs_i = next(i for i, l in enumerate(lines) if l.strip() == "jobs = [")
end_i = next(i for i in range(jobs_i, len(lines)) if lines[i] == "    ]")

new_jobs = [
    "    jobs = [",
    "        (",
    '            "forward_context.py",',
    '            load_anchors("forward_context_patch"),',
    "        ),",
    "        (",
    '            "distributed/parallel_state.py",',
    '            load_anchors("parallel_state_patch"),',
    "        ),",
    "        (",
    '            "config/__init__.py",',
    '            load_anchors_range("config_lane_patch", 0, 2),',
    "        ),",
    "        (",
    '            "config/vllm.py",',
    '            load_anchors_range("config_lane_patch", 2, 4),',
    "        ),",
    "        (",
    '            "v1/core/sched/output.py",',
    '            load_anchors("sched_output_patch"),',
    "        ),",
    "        (",
    '            "engine/arg_utils.py",',
    '            load_anchors("engine_args_patch"),',
    "        ),",
    "        (",
    '            "models/qwen4_exp/nvidia/ngram_embedding.py",',
    '            load_anchors_range("lane_runner_patch", 1, 4),',
    "        ),",
    "        (",
    '            "model_executor/layers/fused_moe/runner/shared_experts.py",',
    '            load_anchors("moe_shared_patch"),',
    "        ),",
    "        (",
    '            "distributed/kv_transfer/kv_connector/factory.py",',
    '            load_anchors_range("connector_lane_patch", 0, 1),',
    "        ),",
    "        (",
    '            "v1/worker/gpu/kv_connector.py",',
    '            load_anchors_range("connector_lane_patch", 1, 2),',
    "        ),",
    "        (",
    '            "v1/worker/gpu/model_runner.py",',
    '            load_anchors_range("connector_lane_patch", 2, 3),',
    "        ),",
    "        (",
    '            "v1/core/sched/scheduler.py",',
    '            load_anchors_range("connector_lane_patch", 3, 5),',
    "        ),",
    "        (",
    '            "v1/core/kv_cache_manager.py",',
    '            load_anchors_range("connector_lane_patch", 5, 7),',
    "        ),",
    "        (",
    '            "v1/core/kv_cache_coordinator.py",',
    '            load_anchors_range("connector_lane_patch", 7, 9),',
    "        ),",
    "    ]",
]
lines[jobs_i:end_i + 1] = new_jobs
io.open(path, "w", encoding="utf-8", newline="").write("\r\n".join(lines))
print("apply_patches rewritten to connector-mode jobs")
