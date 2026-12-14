# -*- coding: utf-8 -*-
"""H2 fix-up tolerant of CRLF: zero ids must ride only the first chunk."""
import io

path = r"C:\Users\Administrator\Documents\project\170hx-qwen4-sm80-patches\prefill-lane\src\vllm\v1\lane\fork_runner.py"
src = io.open(path, encoding="utf-8", newline="").read()

old = "if lo == new_req.num_computed_tokens and zero_block_ids:"
new = "if lo == 0 and zero_block_ids:"
n = src.count(old)
assert n == 1, "anchor count: %d" % n
src = src.replace(old, new)
io.open(path, "w", encoding="utf-8", newline="").write(src)
print("H2 zero-gate fixed (lo == 0)")
