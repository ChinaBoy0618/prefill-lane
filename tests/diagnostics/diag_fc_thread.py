"""Add thread name to the forward-context assert for the A/B race.

Probe-only diagnostic: prints the current thread name/ident when the
forward context is missing, distinguishing main-path threads from the lane
runtime thread.
"""
import ast
from pathlib import Path

p = Path("/usr/local/lib/python3.12/dist-packages/vllm/forward_context.py")
t = p.read_text()
OLD = '''    assert _forward_context_get() is not None, (
        "Forward context is not set. "
        "Please use `set_forward_context` to set the forward context."
    )
'''
NEW = '''    if _forward_context_get() is None:
        import threading as _th

        print(
            f"FC-DIAG thread={_th.current_thread().name} "
            f"ident={_th.get_ident()} in_lane={_forward_context_in_lane.get()} "
            f"var={_forward_context_var.get() is not None} "
            f"global={_forward_context_global is not None}",
            flush=True,
        )
    assert _forward_context_get() is not None, (
        "Forward context is not set. "
        "Please use `set_forward_context` to set the forward context."
    )
'''
assert t.count(OLD) == 1, "assert anchor"
t = t.replace(OLD, NEW, 1)
ast.parse(t)
p.write_text(t)
print("fc diag installed (ast OK)")
