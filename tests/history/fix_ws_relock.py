"""Patch the already-applied lane KV-time hook in the 783 build container.

Replaces the unconditional unlock/re-lock with an is_locked()-guarded
re-lock: on this fork the main runner locks the workspace at the end of
capture_model (after this hook), so an unconditional re-lock locked the
workspace before capture and marlin_locks could not be allocated on the
capture stream (assert). All-or-nothing with ast guard.
"""
import ast
from pathlib import Path

p = Path(
    "/usr/local/lib/python3.12/dist-packages/vllm/v1/worker/gpu_worker.py"
)
t = p.read_text()

OLD = """                    if lane is not None:
                        _ws.unlock_workspace()
                        try:
                            lane.finish_setup()
                        finally:
                            _ws.lock_workspace()
"""
NEW = """                    if lane is not None:
                        # Re-lock only if it was locked on entry: on this
                        # fork the main runner locks at the end of
                        # capture_model, AFTER this hook; an unconditional
                        # re-lock locked the workspace before capture and
                        # capture-stream allocations (marlin_locks) then hit
                        # the locked-workspace assert. (phase 3.1)
                        was_locked = _ws.current_workspace_manager().is_locked()
                        if was_locked:
                            _ws.unlock_workspace()
                        try:
                            lane.finish_setup()
                        finally:
                            if was_locked:
                                _ws.lock_workspace()
"""
assert t.count(OLD) == 1, f"hook anchor count={t.count(OLD)}"
t = t.replace(OLD, NEW, 1)
ast.parse(t)
p.write_text(t)
print("gpu_worker hook: guarded re-lock installed (ast OK)")
