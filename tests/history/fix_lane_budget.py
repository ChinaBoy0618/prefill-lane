"""Lane admit must allocate the full lane_end, not the token-budget chunk.

The scheduler clips num_new_tokens to request_token_budget (8192) after the
lane admitted the request for [computed, lane_end). The clip starves the
lane's block allocation: only 8192 tokens of mamba/null slots exist when the
job finishes, so promote's cache_blocks(end) slices past the block list and
hits cache_full_blocks' mask-length assert. Lane tokens are computed on the
lane thread; they never consume the main path's per-step token budget
(ReVolta semantics), so skip the clip when lane_end is set.
"""
import ast
from pathlib import Path

p = Path(
    "/usr/local/lib/python3.12/dist-packages/vllm/v1/core/sched/scheduler.py"
)
t = p.read_text()
OLD = """                    num_new_tokens = min(num_new_tokens, request_token_budget)
                    if num_new_tokens <= 0 and self.lane is not None:"""
NEW = """                    # Prefill lane: the job's tokens are computed on the lane
                    # thread and their blocks were committed at admission; the
                    # main path's per-step token budget does not apply to them.
                    # (prefill-lane port, phase 3)
                    if lane_end is None:
                        num_new_tokens = min(num_new_tokens, request_token_budget)
                    if num_new_tokens <= 0 and self.lane is not None:"""
assert t.count(OLD) == 1, "budget clip anchor not single"
t = t.replace(OLD, NEW, 1)
ast.parse(t)
p.write_text(t)
print("lane budget-clip skip installed (ast OK)")
