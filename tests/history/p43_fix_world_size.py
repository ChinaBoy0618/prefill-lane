# -*- coding: utf-8 -*-
"""P43.7: fix the TP1 shortcut — this fork's vllm.distributed has no
get_world_size; use get_tp_group().world_size."""
import io

path = r"C:\Users\Administrator\Documents\project\170hx-qwen4-sm80-patches\prefill-lane\src\vllm\v1\lane\prefill.py"
src = io.open(path, encoding="utf-8", newline="").read()

old = """        from vllm.distributed import get_world_size

        if get_world_size() == 1:
            return value
        return _max_rank(value)"""
new = """        from vllm.distributed import get_tp_group

        if get_tp_group().world_size == 1:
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
print("TP1 shortcut now uses get_tp_group().world_size")
