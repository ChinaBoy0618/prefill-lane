# -*- coding: utf-8 -*-
"""P43.5: TP1 shortcut for _agree_max — skip the NCCL all-gather (single
rank max is the identity; the lane group's NCCL collective was observed
deadlocking against the main thread in connector mode)."""
import io

path = r"C:\Users\Administrator\Documents\project\170hx-qwen4-sm80-patches\prefill-lane\src\vllm\v1\lane\prefill.py"
src = io.open(path, encoding="utf-8", newline="").read()

old = """    def _agree_max(self, value: int) -> int:
        \"\"\"The TP max of a value, on the lane thread inside the lane scope.
        ReVolta routes this through the lane communicator; this port uses
        the plain TP all-gather on the lane's stream, which the peer-copy
        and NCCL lane communicators both serve.\"\"\"
        return _max_rank(value)"""
new = """    def _agree_max(self, value: int) -> int:
        \"\"\"The TP max of a value, on the lane thread inside the lane scope.
        ReVolta routes this through the lane communicator; this port uses
        the plain TP all-gather on the lane's stream, which the peer-copy
        and NCCL lane communicators both serve. TP1 needs no collective at
        all: the all-gather of a single rank was observed deadlocking the
        lane's NCCL group in connector mode (P43), so return the identity.
        \"\"\"
        from vllm.distributed import get_world_size

        if get_world_size() == 1 or get_tp_size() == 1:
            return value
        return _max_rank(value)"""

n = src.count(old)
if n != 1:
    old = old.replace("\n", "\r\n")
    new = new.replace("\n", "\r\n")
    n = src.count(old)
assert n == 1, "anchor count: %d" % n
src = src.replace(old, new)
# add the get_tp_size import hint inside the function to avoid top-level
src = src.replace(
    "        from vllm.distributed import get_world_size\n\n        if get_world_size() == 1 or get_tp_size() == 1:",
    "        from vllm.distributed import get_tp_size, get_world_size\n\n        if get_world_size() == 1 or get_tp_size() == 1:",
)
io.open(path, "w", encoding="utf-8", newline="").write(src)
print("TP1 agree_max shortcut applied")
