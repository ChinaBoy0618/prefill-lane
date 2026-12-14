"""Add a diagnostic print before the locked-workspace growth assert.

Prints the requested buffer shape/dtype and the existing entry's, plus the
workspace manager's configured max_num_seqs context. Probe-only; the raise
stays (fail-stop preserved).
"""
import ast
from pathlib import Path

p = Path("/usr/local/lib/python3.12/dist-packages/vllm/v1/worker/workspace.py")
t = p.read_text()
OLD = """            if self._locked:
                raise AssertionError(
                    f"Workspace is locked but allocation from '{get_caller_info()}' "
                    f"requires {required_bytes / _MB:.2f} MB, current size is "
                    f"{current_size / _MB:.2f} MB. "
                    "Workspace growth is not allowed after locking."
                )
"""
NEW = """            if self._locked:
                import sys as _sys

                _req_shape = None
                _req_dtype = None
                try:
                    _spec = _kwargs_or_shape = None
                    # best-effort: pull the spec from the caller frame
                    import inspect as _inspect

                    _frame = _sys._getframe(1)
                    for _name, _val in _frame.f_locals.items():
                        if isinstance(_val, tuple) and _val and isinstance(_val[0], tuple):
                            _spec = _val
                            break
                    if _spec is not None:
                        _req_shape, _req_dtype = _spec[0], _spec[1]
                except Exception:
                    pass
                print(
                    f"WS-DIAG req_bytes={required_bytes} cur_bytes={current_size} "
                    f"req_shape={_req_shape} req_dtype={_req_dtype} "
                    f"num_ubatches={getattr(self, 'num_ubatches', '?')} "
                    f"num_lanes={getattr(self, 'num_lanes', '?')} "
                    f"caller={get_caller_info()}",
                    flush=True,
                )
                raise AssertionError(
                    f"Workspace is locked but allocation from '{get_caller_info()}' "
                    f"requires {required_bytes / _MB:.2f} MB, current size is "
                    f"{current_size / _MB:.2f} MB. "
                    "Workspace growth is not allowed after locking."
                )
"""
assert t.count(OLD) == 1, "assert anchor not single"
t = t.replace(OLD, NEW, 1)
ast.parse(t)
p.write_text(t)
print("ws assert diag installed (ast OK)")
