"""Remove the probe's diagnostic instrumentation.

Reverts the two probe-only edits:
- block_pool.py: DIAG assert -> original plain assert
- single_type_kv_cache_manager.py: _trace_len calls + hook definition
"""
import ast
from pathlib import Path

bp = Path("/usr/local/lib/python3.12/dist-packages/vllm/v1/core/block_pool.py")
t = bp.read_text()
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
OLD = "        assert block_mask is None or len(block_mask) == len(new_full_blocks)\n"
if "DIAG mask=" in t:
    t = t.replace(NEW, OLD, 1)
    ast.parse(t)
    bp.write_text(t)
    print("block_pool: DIAG assert reverted")
else:
    print("block_pool: already clean")

mp = Path(
    "/usr/local/lib/python3.12/dist-packages/vllm/v1/core/single_type_kv_cache_manager.py"
)
mt = mp.read_text()
changed = False
if "_trace_len(self, request.request_id, \"cache_blocks\")\n" in mt:
    mt = mt.replace(
        "            _trace_len(self, request.request_id, \"cache_blocks\")\n", "", 1
    )
    changed = True
if '_trace_len(self, request_id, f"remove_range[' in mt:
    line = [
        ln
        for ln in mt.split(chr(10))
        if "_trace_len(self, request_id, f\"remove_range[" in ln
    ][0]
    mt = mt.replace(line + chr(10), "", 1)
    changed = True
if '_trace_len(self, request_id, f"alloc_new tokens={num_tokens}")' in mt:
    line = [
        ln
        for ln in mt.split(chr(10))
        if "_trace_len(self, request_id, f\"alloc_new tokens=" in ln
    ][0]
    mt = mt.replace(line + chr(10), "", 1)
    changed = True
# Remove the hook definition block (from 'def _trace_len' up to the class def).
if "def _trace_len(" in mt:
    lines = mt.split(chr(10))
    start = next(i for i, ln in enumerate(lines) if ln.startswith("def _trace_len("))
    # The hook ends right before 'class SingleTypeKVCacheManager(ABC):'.
    end = next(
        i
        for i in range(start, len(lines))
        if lines[i].startswith("class SingleTypeKVCacheManager(ABC):")
    )
    del lines[start:end]
    mt = chr(10).join(lines)
    changed = True
if changed:
    ast.parse(mt)
    mp.write_text(mt)
    print("mamba manager: trace hooks removed (ast OK)")
else:
    print("mamba manager: already clean")
