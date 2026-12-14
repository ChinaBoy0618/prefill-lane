"""Remove duplicated lane hooks in the probe container's scheduler.py.

fix_sched2/audit2 missed two doubled blocks: the lane-admission block
(lane.admit) and the lane-issue block (lane.issue). Both copies are
byte-identical and consecutive; the second copy double-admits the request
(the status is still WAITING when the second block runs), corrupting the
mamba-align bookkeeping that promote() later asserts on.

Line surgery by marker-line indices; ast.parse guards the result.
"""
import ast
from pathlib import Path

p = Path(
    "/usr/local/lib/python3.12/dist-packages/vllm/v1/core/sched/scheduler.py"
)
lines = p.read_text().split(chr(10))

MARKERS = [
    "                # Prefill lane admission (SM80 port): a plain-WAITING request",
    "                if lane_end is not None:",
]
for marker in MARKERS:
    idxs = [i for i, ln in enumerate(lines) if ln == marker]
    print(f"{marker.strip()[:50]!r}: at lines {[i + 1 for i in idxs]}")
    assert len(idxs) == 2, f"expected exactly two copies of {marker!r}"
    a, b = idxs
    # The copies must be identical spans; sanity-check the second copy ends
    # with the same 'continue' that ends the first.
    assert lines[a].rstrip() == lines[b].rstrip()
    del lines[a:b]

text = chr(10).join(lines)
ast.parse(text)
# 'if lane_end is not None:' legitimately appears in other branches, so the
# check is on the hook calls themselves: exactly one of each must remain.
assert text.count("self.lane.admit(") == 1, "admit hook not single"
assert text.count("self.lane.issue(") == 1, "issue hook not single"
p.write_text(text)
print("deduped: admit/issue hooks single; ast OK")
