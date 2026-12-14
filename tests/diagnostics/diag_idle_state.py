"""Print scheduler queue state whenever the engine goes idle.

TL-IDLE fires from _process_input_queue's idle branch: prints waiting
queue heads (status names), lane jobs' settled flags, and running count.
This pins where a WAITING_FOR_LANE request sits when the engine idles.
"""
import ast
from pathlib import Path

c = Path("/usr/local/lib/python3.12/dist-packages/vllm/v1/engine/core.py")
t = c.read_text()
OLD = """            if self.input_queue.empty():
                # Drain aborts queue; all aborts are also processed via input_queue.
                with self.aborts_queue.mutex:
                    self.aborts_queue.queue.clear()
"""
NEW = """            if self.input_queue.empty():
                try:
                    _sch = self.scheduler
                    _w = list(getattr(_sch, "waiting", []))[:4]
                    _jobs = getattr(getattr(_sch, "lane", None), "jobs", {}) or {}
                    print(
                        "TL-IDLE running=%d waiting=%d %s lane_jobs=%s" % (
                            len(getattr(_sch, "running", [])),
                            len(getattr(_sch, "waiting", [])),
                            [
                                (r.request_id[-6:], r.status.name)
                                for r in _w
                            ],
                            {
                                jid: (
                                    st.settled,
                                    st.request.request_id[-6:],
                                )
                                for jid, st in _jobs.items()
                            },
                        ),
                        flush=True,
                    )
                except Exception as _e:
                    print("TL-IDLERR", repr(_e)[:80], flush=True)
                # Drain aborts queue; all aborts are also processed via input_queue.
                with self.aborts_queue.mutex:
                    self.aborts_queue.queue.clear()
"""
assert t.count(OLD) == 1, "idle anchor"
t = t.replace(OLD, NEW, 1)
ast.parse(t)
c.write_text(t)
print("idle-state probe installed (ast OK)")
