"""Print the waiting queue right after schedule()'s requeue block.

TL-TAIL fires once per schedule() call: prints the first few waiting
entries with their status names, proving whether the WAITING_FOR_LANE
request is re-queued at the end of the admission pass.
"""
import ast
from pathlib import Path

s = Path("/usr/local/lib/python3.12/dist-packages/vllm/v1/core/sched/scheduler.py")
t = s.read_text()
OLD = """            if step_skipped_waiting:
                self.waiting.prepend_requests(step_skipped_waiting)
"""
NEW = """            if step_skipped_waiting:
                self.waiting.prepend_requests(step_skipped_waiting)
            try:
                _w = []
                for _i, _r in enumerate(self.waiting):
                    if _i >= 4:
                        break
                    _w.append((_r.request_id[-6:], _r.status.name))
                print(
                    f"TL-TAIL skipped={len(step_skipped_waiting)} "
                    f"waiting={_w}",
                    flush=True,
                )
            except Exception as _e:
                print("TL-TAILERR", repr(_e)[:80], flush=True)
"""
assert t.count(OLD) == 1, "requeue anchor"
t = t.replace(OLD, NEW, 1)
ast.parse(t)
s.write_text(t)
print("tail probe installed (ast OK)")
