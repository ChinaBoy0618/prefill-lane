"""Standalone probe: does the outputs.py anchor match in THIS container?"""
import sys

sys.path.insert(0, "/tmp/lane-patches")
from apply_patches import load_anchors  # noqa: E402

anchors = load_anchors("scheduler_wiring_patch")[10:11]
old, new = anchors[0]
text = open(
    "/usr/local/lib/python3.12/dist-packages/vllm/v1/outputs.py", encoding="utf-8"
).read()
print("anchor repr head:", repr(old[:80]))
print("in file:", old in text, "count:", text.count(old))
