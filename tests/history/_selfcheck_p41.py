import ast
from pathlib import Path

ft = Path(
    "/usr/local/lib/python3.12/dist-packages/vllm/v1/lane/fork_runner.py"
).read_text()
assert "phase 4.1" in ft, "nct fix missing"
assert ft.count("num_computed_tokens.gpu[req_index] = hi") == 1, "pin wrong count"
ast.parse(ft)
import vllm  # noqa: E402

print("783-P41 SELF-CHECK OK")
