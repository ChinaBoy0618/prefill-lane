# -*- coding: utf-8 -*-
"""Revert the H2 probe: restore the formal cached-branch run_chunk (P42
final form). H2 verdict recorded: all-new_reqs path also FAILs."""
import io

path = r"C:\Users\Administrator\Documents\project\170hx-qwen4-sm80-patches\prefill-lane\src\vllm\v1\lane\fork_runner.py"
src = io.open(path, encoding="utf-8", newline="").read()

old = """        req_id = new_req.req_id
        out = SchedulerOutput.make_empty()
        # H2 probe: EVERY chunk re-adds the request through the new_reqs path
        # (fork's add_requests removes and re-adds cleanly), never the cached
        # branch. If the 2-chunk needle passes, the cached branch is the
        # corrupting path; if it still fails, chunk-boundary state is.
        out.scheduled_new_reqs = [new_req]
        new_req.num_computed_tokens = lo
        if lo == 0 and zero_block_ids:
            out.new_block_ids_to_zero = list(zero_block_ids)"""
new = """        req_id = new_req.req_id
        out = SchedulerOutput.make_empty()
        if lo == new_req.num_computed_tokens:
            out.scheduled_new_reqs = [new_req]
            if zero_block_ids:
                out.new_block_ids_to_zero = list(zero_block_ids)
        else:
            out.scheduled_cached_reqs = CachedRequestData(
                req_ids=[req_id],
                new_token_ids=[[]],
                new_block_ids=[None],
                num_computed_tokens=[lo],
                num_output_tokens=[0],
            )"""

# tolerate CRLF
n = src.count(old)
if n != 1:
    old = old.replace("\n", "\r\n")
    new = new.replace("\n", "\r\n")
    n = src.count(old)
assert n == 1, "H2 anchor count: %d" % n
src = src.replace(old, new)
io.open(path, "w", encoding="utf-8", newline="").write(src)
print("H2 probe reverted to formal cached branch")
