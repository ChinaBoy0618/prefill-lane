from pathlib import Path

p = Path("/tmp/trace_mamba_blocks.py")
t = p.read_text()
old = """_REQ_TRACE_ID = None
def _trace_len(mgr, request_id, where):
    if _REQ_TRACE_ID is None:
        return"""
new = """def _trace_len(mgr, request_id, where):"""
assert old in t, "guard anchor not found"
t = t.replace(old, new, 1)
p.write_text(t)
print("trace guard removed")
