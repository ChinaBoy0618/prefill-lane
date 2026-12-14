# -*- coding: utf-8 -*-
"""P43.4: drop the _busy gate in get_num_new_matched_tokens (fork matrix:
min_prompt_tokens=4096 already scopes the lane; an idle step between
requests otherwise flips busy off and the next long prompt takes the main
path — observed in P43Q/R probe). Keep the flag updated for metadata."""
import io

path = r"C:\Users\Administrator\Documents\project\170hx-qwen4-sm80-patches\prefill-lane\src\vllm\distributed\kv_transfer\kv_connector\v1\prefill_lane_connector.py"
src = io.open(path, encoding="utf-8", newline="").read()

old = """        if (
            self._disabled
            or not self._busy
            or request.num_computed_tokens"""
new = """        if (
            self._disabled
            or request.num_computed_tokens"""

n = src.count(old)
if n != 1:
    old = old.replace("\n", "\r\n")
    new = new.replace("\n", "\r\n")
    n = src.count(old)
assert n == 1, "anchor count: %d" % n
src = src.replace(old, new)
io.open(path, "w", encoding="utf-8", newline="").write(src)
print("busy gate dropped (lane picks up regardless of idle steps)")
