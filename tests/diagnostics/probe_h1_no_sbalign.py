#!/usr/bin/env python3
"""H1 probe: neutralize the lane's mamba state-block chunk alignment
(run plan_chunks with state_block_size=None -> 8192-token bounds).
If the 800-sentence needle passes, the mamba checkpoint slot advance is
the corrupting path; if it still fails, mamba chunking is exonerated."""
PATH = "/usr/local/lib/python3.12/dist-packages/vllm/v1/lane/prefill.py"
src = open(PATH).read()

OLD = """        chunks = (
            plan_chunks(
                new_req.num_computed_tokens,
                job.end,
                limit=self.chunk_limit,
                state_block_size=runner.state_block_size,
            )
            if job.end > new_req.num_computed_tokens
            else []
        )"""
NEW = """        chunks = (
            plan_chunks(
                new_req.num_computed_tokens,
                job.end,
                limit=self.chunk_limit,
                state_block_size=None,
            )
            if job.end > new_req.num_computed_tokens
            else []
        )"""
assert OLD in src, "plan_chunks anchor not found"
if "state_block_size=None," not in src:
    src = src.replace(OLD, NEW)
    open(PATH, "w").write(src)
    print("H1 probe injected (state_block_size=None)")
else:
    print("already present")
