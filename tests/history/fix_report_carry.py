"""Fix the lost lane report when execute_model returns None (783 clean).

The poll hook consumes the runtime's report and rides it on the step's
output; when that output is None (a step with no main-path work) the report
is dropped though already consumed, so the scheduler never settles the job
and its request waits forever.

Fix: keep an unattached report on the worker and attach it on a later
poll's output. Merges a fresh report into a pending one; failed reports
still log fail-stop. Idempotent guard on the _pending_lane_report marker.
"""
import ast
from pathlib import Path

w = Path("/usr/local/lib/python3.12/dist-packages/vllm/v1/worker/gpu_worker.py")
t = w.read_text()

if "_pending_lane_report" in t:
    print("already patched")
    raise SystemExit(0)

OLD_INIT = """    def _prefill_lane_submit(self, scheduler_output: "SchedulerOutput") -> None:
"""
NEW_INIT = """    # A lane report taken from the runtime but not yet attached to any step
    # output (the step that finished the job may carry no main-path work, so
    # its execute_model returns None). Attached on the next poll instead.
    # (prefill-lane port, phase 3.1)
    _pending_lane_report: object | None = None

    def _prefill_lane_submit(self, scheduler_output: "SchedulerOutput") -> None:
"""
assert t.count(OLD_INIT) == 1, "init anchor"
t = t.replace(OLD_INIT, NEW_INIT, 1)

OLD_POLL = """        report = lane.take_report()
        if report.finished and output is not None:
            # Ride the step's ModelRunnerOutput back to the scheduler.
            try:
                output.lane_report = report
            except Exception:  # noqa: BLE001
                pass
        if report.failed:
            # Fail-stop: a lane job failure is a bug in the lane or a
            # configuration it does not handle (ReVolta semantics). The
            # scheduler raises on it in update_from_output.
            if output is not None:
                try:
                    output.lane_report = report
                except Exception:  # noqa: BLE001
                    pass
            logger.error(
                "Prefill lane job(s) %s failed; the engine will stop.",
                sorted(report.failed),
            )
        return output
"""
NEW_POLL = """        report = lane.take_report()
        # A None output cannot carry the report, and take_report already
        # consumed the runtime's queue: keep the report on the worker and
        # attach it to a later poll's output, or the job's settled signal is
        # lost and its request waits forever. (prefill-lane port, phase 3.1)
        pending = self._pending_lane_report
        if report:
            if pending is not None:
                pending.finished |= report.finished
                pending.failed |= report.failed
            else:
                pending = report
        if pending is not None and output is not None:
            try:
                output.lane_report = pending
                pending = None
            except Exception:  # noqa: BLE001
                pass
        self._pending_lane_report = pending
        if report.failed:
            # Fail-stop: a lane job failure is a bug in the lane or a
            # configuration it does not handle (ReVolta semantics). The
            # scheduler raises on it in update_from_output.
            logger.error(
                "Prefill lane job(s) %s failed; the engine will stop.",
                sorted(report.failed),
            )
        return output
"""
assert t.count(OLD_POLL) == 1, "poll anchor"
t = t.replace(OLD_POLL, NEW_POLL, 1)
ast.parse(t)
w.write_text(t)
print("lane report carry-over installed (ast OK)")
