"""Trace which call shrinks the mamba request's block list.

Wraps MambaManager methods that touch req_to_blocks with logging of the
list length per call, for the failing request only. The probe run then
shows the exact transition 25 -> 11.
"""
import ast
from pathlib import Path

p = Path(
    "/usr/local/lib/python3.12/dist-packages/vllm/v1/core/single_type_kv_cache_manager.py"
)
t = p.read_text()

HOOK = '''
_REQ_TRACE_ID = None
def _trace_len(mgr, request_id, where):
    if _REQ_TRACE_ID is None:
        return
    blocks = mgr.req_to_blocks.get(request_id)
    if blocks is None:
        return
    import sys
    print(
        f"TRACE {where} len={len(blocks)} req={request_id[-8:]} "
        f"cached={mgr.num_cached_block.get(request_id)}",
        flush=True,
    )
'''

METHODS = [
    (
        "    def allocate_new_blocks(\n        self, request_id: str, num_tokens: int, num_tokens_main_model: int\n    ) -> list[KVCacheBlock]:\n        if self.mamba_cache_mode != \"align\":",
        "    def allocate_new_blocks(\n        self, request_id: str, num_tokens: int, num_tokens_main_model: int\n    ) -> list[KVCacheBlock]:\n        if self.mamba_cache_mode != \"align\":",
    ),
]

# Insert trace calls right after the align-mode guard inside cache_blocks
# (line ~2579) and inside _remove_blocks_in_range.
old_cache = '''        if self.mamba_cache_mode == "align":
            chunk_range = self._req_chunk_ranges.pop(request.request_id, None)'''
new_cache = '''        if self.mamba_cache_mode == "align":
            _trace_len(self, request.request_id, "cache_blocks")
            chunk_range = self._req_chunk_ranges.pop(request.request_id, None)'''
assert old_cache in t, "cache_blocks anchor missing"
t = t.replace(old_cache, new_cache, 1)

old_rm = '''        blocks = self.req_to_blocks.get(request_id, [])
        first_block = max(first_block, self._num_retired_blocks.get(request_id, 0))
        last_block = min(last_block, len(blocks))'''
new_rm = '''        blocks = self.req_to_blocks.get(request_id, [])
        _trace_len(self, request_id, f"remove_range[{first_block},{last_block})")
        first_block = max(first_block, self._num_retired_blocks.get(request_id, 0))
        last_block = min(last_block, len(blocks))'''
assert old_rm in t, "remove anchor missing"
t = t.replace(old_rm, new_rm, 1)

old_alloc = '''            num_tokens = num_tokens_main_model
            req_blocks: list[KVCacheBlock] = self.req_to_blocks[request_id]'''
new_alloc = '''            num_tokens = num_tokens_main_model
            req_blocks: list[KVCacheBlock] = self.req_to_blocks[request_id]
            _trace_len(self, request_id, f"alloc_new tokens={num_tokens}")'''
assert old_alloc in t, "alloc anchor missing"
t = t.replace(old_alloc, new_alloc, 1)

# Hook definition at module level, before the first class.
anchor = "class SingleTypeKVCacheManager(ABC):"
assert anchor in t
t = t.replace(anchor, HOOK + "\n\n" + anchor, 1)
# Set the trace id lazily: any request id ending in the probe's marker. We
# trace every request; volume is small in the probe.
ast.parse(t)
p.write_text(t)
print("trace hooks installed (ast OK)")
