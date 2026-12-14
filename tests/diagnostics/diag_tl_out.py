"""Probe the poll hook's output object identity and report attachment.

TL-OUT prints per poll: output type/None-ness and whether lane_report
sticks. TL-UPD prints per scheduler update: what report (if any) arrived.
"""
import ast
from pathlib import Path

w = Path("/usr/local/lib/python3.12/dist-packages/vllm/v1/worker/gpu_worker.py")
t = w.read_text()
OLD = """            output = self.model_runner.execute_model(
                scheduler_output, intermediate_tensors
            )
            output = self._prefill_lane_poll(scheduler_output, output)
"""
NEW = """            output = self.model_runner.execute_model(
                scheduler_output, intermediate_tensors
            )
            output = self._prefill_lane_poll(scheduler_output, output)
            logger.info(
                "TL-OUT type=%s has_report=%s",
                type(output).__name__ if output is not None else "None",
                (
                    getattr(output, "lane_report", None) is not None
                    if output is not None
                    else False
                ),
            )
"""
assert t.count(OLD) == 1, "poll call anchor"
t = t.replace(OLD, NEW, 1)
ast.parse(t)
w.write_text(t)

s = Path("/usr/local/lib/python3.12/dist-packages/vllm/v1/core/sched/scheduler.py")
t = s.read_text()
OLD2 = """        if self.lane is not None:
            # The worker reports finished lane jobs; promote happens in
            # _handle_blocked_waiting_request on the next scheduling pass.
            # A job that failed on the worker raises here (engine stops).
            self.lane.update(model_runner_output.lane_report)
"""
NEW2 = """        if self.lane is not None:
            # The worker reports finished lane jobs; promote happens in
            # _handle_blocked_waiting_request on the next scheduling pass.
            # A job that failed on the worker raises here (engine stops).
            _rep = model_runner_output.lane_report
            logger.info(
                "TL-UPD rep=%s settled_before=%s",
                (
                    None
                    if _rep is None
                    else (sorted(_rep.finished), sorted(_rep.failed))
                ),
                sorted(
                    jid
                    for jid, st in self.lane.jobs.items()
                    if st.settled
                ),
            )
            self.lane.update(_rep)
"""
assert t.count(OLD2) == 1, "update anchor"
t = t.replace(OLD2, NEW2, 1)
ast.parse(t)
s.write_text(t)
print("TL-OUT/TL-UPD probes installed (ast OK)")
