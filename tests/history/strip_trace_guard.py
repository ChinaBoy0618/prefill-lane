from pathlib import Path

p = Path(
    "/usr/local/lib/python3.12/dist-packages/vllm/v1/core/single_type_kv_cache_manager.py"
)
t = p.read_text()
t = t.replace("_REQ_TRACE_ID = None\n", "", 1)
t = t.replace("    if _REQ_TRACE_ID is None:\n        return\n", "", 1)
assert "_REQ_TRACE_ID" not in t, "guard still present"
import ast

ast.parse(t)
p.write_text(t)
print("guard stripped (ast OK)")
