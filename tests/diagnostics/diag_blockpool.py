"""Temporarily enrich the cache_full_blocks assert with diagnostics.

The probe hits:
    assert block_mask is None or len(block_mask) == len(new_full_blocks)
in MambaManager's promote-time cache_blocks. Replace it with a raising
version that prints the manager's state, so the next run shows why the
mask length and the sliced blocks disagree. Probe-only; revert by
re-running this script after flipping REVERT.
"""
import ast
from pathlib import Path

p = Path("/usr/local/lib/python3.12/dist-packages/vllm/v1/core/block_pool.py")
t = p.read_text()
OLD = "        assert block_mask is None or len(block_mask) == len(new_full_blocks)\n"
NEW = (
    "        if block_mask is not None and len(block_mask) != len(new_full_blocks):\n"
    "            raise AssertionError(\n"
    "                f'DIAG mask={len(block_mask)} new_full={len(new_full_blocks)} "
    "num_cached={num_cached_blocks} num_full={num_full_blocks} "
    "blocks_list={len(blocks)} block_size={block_size} "
    "req={request.request_id} prompt={request.num_prompt_tokens} "
    "computed={request.num_computed_tokens} "
    "hashes={len(request.block_hashes)}')\n"
)
if OLD in t:
    t = t.replace(OLD, NEW, 1)
elif "DIAG mask=" not in t:
    raise SystemExit("anchor not found")
else:
    print("already instrumented; reverting")
    t = t.replace(NEW, OLD, 1)
ast.parse(t)
p.write_text(t)
print("block_pool.py updated (ast OK)")
