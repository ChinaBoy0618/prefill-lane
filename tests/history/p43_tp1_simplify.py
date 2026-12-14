# -*- coding: utf-8 -*-
"""P43.5b: drop the get_tp_size reference (not imported; world_size==1
suffices for the TP1 production matrix)."""
import io

path = r"C:\Users\Administrator\Documents\project\170hx-qwen4-sm80-patches\prefill-lane\src\vllm\v1\lane\prefill.py"
src = io.open(path, encoding="utf-8", newline="").read()

old = """        from vllm.distributed import get_world_size

        if get_world_size() == 1 or get_tp_size() == 1:
            return value
        return _max_rank(value)"""
new = """        from vllm.distributed import get_world_size

        if get_world_size() == 1:
            return value
        return _max_rank(value)"""

n = src.count(old)
if n != 1:
    old = old.replace("\n", "\r\n")
    new = new.replace("\n", "\r\n")
    n = src.count(old)
assert n == 1, "anchor count: %d" % n
src = src.replace(old, new)
io.open(path, "w", encoding="utf-8", newline="").write(src)
print("TP1 shortcut simplified")
