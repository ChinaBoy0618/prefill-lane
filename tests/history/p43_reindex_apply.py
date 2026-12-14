# -*- coding: utf-8 -*-
"""P43.2b v2: reindex connector_lane ranges (LF-tolerant) and add the
gpu_worker job (anchor 0)."""
import io

path = r"C:\Users\Administrator\Documents\project\170hx-qwen4-sm80-patches\prefill-lane\patches\apply_patches.py"
src = io.open(path, encoding="utf-8", newline="").read()

# 1) shift ranges: do it on LF-normalized text then restore CRLF at save.
crlf = "\r\n" in src
body = src.replace("\r\n", "\n")

pairs = [
    ('load_anchors_range("connector_lane_patch", 0, 1)',
     'load_anchors_range("connector_lane_patch", 1, 2)'),
    ('load_anchors_range("connector_lane_patch", 1, 2)',
     'load_anchors_range("connector_lane_patch", 2, 3)'),
    ('load_anchors_range("connector_lane_patch", 2, 3)',
     'load_anchors_range("connector_lane_patch", 3, 4)'),
    ('load_anchors_range("connector_lane_patch", 3, 5)',
     'load_anchors_range("connector_lane_patch", 4, 6)'),
    ('load_anchors_range("connector_lane_patch", 5, 7)',
     'load_anchors_range("connector_lane_patch", 6, 8)'),
    ('load_anchors_range("connector_lane_patch", 7, 9)',
     'load_anchors_range("connector_lane_patch", 8, 10)'),
]
# Sequential replace would cascade (0,1)->(1,2) then old (1,2)->... Use
# placeholder tokens to avoid collisions.
for i, (old, new) in enumerate(pairs):
    body = body.replace(old, f"__P43T{i}__")
for i, (old, new) in enumerate(pairs):
    body = body.replace(f"__P43T{i}__", new)

# 2) insert the gpu_worker job before the factory job.
lines = body.split("\n")
factory_i = next(i for i, l in enumerate(lines) if "factory.py" in l)
job_lines = [
    '        (',
    '            "v1/worker/gpu_worker.py",',
    '            load_anchors_range("connector_lane_patch", 0, 1),',
    '        ),',
]
lines[factory_i - 1:factory_i - 1] = job_lines
body = "\n".join(lines)

out = body.replace("\n", "\r\n") if crlf else body
io.open(path, "w", encoding="utf-8", newline="").write(out)
print("reindexed + gpu_worker job added")
