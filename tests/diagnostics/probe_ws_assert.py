"""Instrument the workspace growth assert to print both shapes.

Prints the requested allocation's shape/dtype and the existing entry's
shape/dtype at the qwen_gdn checkpoint buffer call site, so the 320MB vs
2048MB mismatch is pinned to actual dimensions.
"""
import ast
from pathlib import Path

p = Path("/usr/local/lib/python3.12/dist-packages/vllm/v1/worker/workspace.py")
t = p.read_text()

# Find the growth-not-allowed raise inside get_simultaneous/get_workspace.
import re

m = re.search(
    r"(raise AssertionError\(\n\s+f?\"Workspace growth is not allowed[^\n]*\n?[^)]*\))",
    t,
)
if m is None:
    # fall back: locate by message substring
    idx = t.find("Workspace growth is not allowed")
    assert idx != -1, "growth message not found"
    # print surrounding for manual anchor capture
    print("ANCHOR-CONTEXT:")
    print(t[idx - 400 : idx + 300])
    raise SystemExit(1)
print("found raise at", m.start())
print(t[m.start() - 500 : m.start() + 200])
