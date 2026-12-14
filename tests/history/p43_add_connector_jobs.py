# -*- coding: utf-8 -*-
"""P43: add connector_lane_patch jobs to apply_patches.py — line-based
insertion before the closing bracket of the jobs list (CRLF preserved)."""
import io

path = r"C:\Users\Administrator\Documents\project\170hx-qwen4-sm80-patches\prefill-lane\patches\apply_patches.py"
src = io.open(path, encoding="utf-8", newline="").read()

lines = src.split("\r\n")
# Find the jobs-list terminator: the first line that is exactly "    ]"
# after the "jobs = [" marker.
try:
    jobs_i = next(i for i, l in enumerate(lines) if l.strip() == "jobs = [")
    end_i = next(i for i in range(jobs_i, len(lines)) if lines[i] == "    ]")
except StopIteration:
    raise SystemExit("jobs list markers not found")

block = [
    '        (',
    '            "distributed/kv_transfer/kv_connector/factory.py",',
    '            load_anchors_range("connector_lane_patch", 0, 1),',
    '        ),',
    '        (',
    '            "v1/worker/gpu/kv_connector.py",',
    '            load_anchors_range("connector_lane_patch", 1, 2),',
    '        ),',
    '        (',
    '            "v1/worker/gpu/model_runner.py",',
    '            load_anchors_range("connector_lane_patch", 2, 3),',
    '        ),',
    '        (',
    '            "v1/core/sched/scheduler.py",',
    '            load_anchors_range("connector_lane_patch", 3, 5),',
    '        ),',
    '        (',
    '            "v1/core/kv_cache_manager.py",',
    '            load_anchors_range("connector_lane_patch", 5, 7),',
    '        ),',
    '        (',
    '            "v1/core/kv_cache_coordinator.py",',
    '            load_anchors_range("connector_lane_patch", 7, 9),',
    '        ),',
]
lines[end_i:end_i] = block
io.open(path, "w", encoding="utf-8", newline="").write("\r\n".join(lines))
print("apply_patches now has connector_lane jobs (line-based)")
