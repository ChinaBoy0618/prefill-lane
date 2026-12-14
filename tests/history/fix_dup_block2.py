"""Remove the duplicate (no-wrapper) KV-time lane block by line surgery.

The probe's gpu_worker.py currently has two consecutive lane-setup blocks;
the first (older, without the workspace/inference wrappers) must go, and
the doubled leading comments collapsed. Works on line numbers detected by
marker counts rather than exact text.
"""
import ast
from pathlib import Path

p = Path(
    "/usr/local/lib/python3.12/dist-packages/vllm/v1/worker/gpu_worker.py"
)
lines = p.read_text().split(chr(10))

# find every line index that opens a lane_cfg block
starts = [
    i for i, ln in enumerate(lines)
    if ln.startswith("        lane_cfg = getattr(self.vllm_config")
]
print("lane_cfg blocks at lines:", [s + 1 for s in starts])
assert len(starts) == 2, "expected exactly two lane_cfg blocks"

# the first block runs from its comment header to the line before the
# second block's comment header. Find the comment header of block 2: walk
# back from starts[1] over contiguous comment lines.
j = starts[1]
while lines[j - 1].lstrip().startswith("#"):
    j -= 1
header2 = j
# block 1's header: walk back from starts[0] over contiguous comment lines
k = starts[0]
while lines[k - 1].lstrip().startswith("#"):
    k -= 1
header1 = k

# sanity: block 1 spans [header1, header2)
block = lines[header1:header2]
assert any("lane.finish_setup()" in ln for ln in block), "block 1 has no finish_setup"
assert not any("inference_mode(False)" in ln for ln in block), (
    "block 1 unexpectedly has the wrapper; refusing to delete"
)

del lines[header1:header2]
text = chr(10).join(lines)
ast.parse(text)
p.write_text(text)
print(
    "removed lines",
    header1 + 1,
    "to",
    header2,
    "; finish_setup calls:",
    text.count("lane.finish_setup()"),
)
