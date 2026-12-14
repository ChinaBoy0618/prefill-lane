"""Trace every set/reset of the global forward context.

Prints on each _forward_context_set that writes None to the global from a
non-lane thread, with a two-frame caller snippet, so the A/B race's
"context cleared" culprit is identifiable.
"""
import ast
from pathlib import Path

p = Path("/usr/local/lib/python3.12/dist-packages/vllm/forward_context.py")
t = p.read_text()
OLD = '''def _forward_context_set(value: ForwardContext | None) -> None:
    if _forward_context_in_lane.get():
        _forward_context_var.set(value)
    else:
        global _forward_context_global
        _forward_context_global = value
'''
NEW = '''def _forward_context_set(value: ForwardContext | None) -> None:
    if _forward_context_in_lane.get():
        _forward_context_var.set(value)
    else:
        global _forward_context_global
        if value is None and _forward_context_global is not None:
            import sys as _s
            import threading as _th

            _f = _s._getframe(1)
            _c1 = _f.f_code.co_name
            _f2 = _f.f_back
            _c2 = _f2.f_code.co_name if _f2 else "?"
            print(
                f"FC-CLEAR thread={_th.current_thread().name} "
                f"by {_c1} <- {_c2} (had a value)",
                flush=True,
            )
        _forward_context_global = value
'''
assert t.count(OLD) == 1, "set anchor"
t = t.replace(OLD, NEW, 1)
ast.parse(t)
p.write_text(t)
print("fc clear-trace installed (ast OK)")
