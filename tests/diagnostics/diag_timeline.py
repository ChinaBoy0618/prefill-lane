"""Timeline probes across the lane job pipeline (probe-only).

Four one-line prints that make the scheduler->worker->runtime->report loop
observable in a concurrent run:
  TL-ISSUE  scheduler issues a lane job
  TL-TAKE   scheduler take_jobs returned N jobs
  TL-SUBMIT worker received lane_jobs and submitted them
  TL-REPORT worker take_report carried finished ids
"""
import ast
from pathlib import Path

# 1) scheduler.py: lane.issue
s = Path("/usr/local/lib/python3.12/dist-packages/vllm/v1/core/sched/scheduler.py")
t = s.read_text()
OLD1 = """                    self.lane.issue(
                        request,
                        lane_block_ids("""
NEW1 = """                    logger.info(
                        "TL-ISSUE req=%s end=%s",
                        request.request_id[-8:],
                        lane_end,
                    )
                    self.lane.issue(
                        request,
                        lane_block_ids("""
assert t.count(OLD1) == 1, "issue anchor"
t = t.replace(OLD1, NEW1, 1)
OLD2 = """        if self.lane is not None:
            scheduler_output.lane_jobs = self.lane.take_jobs()
"""
NEW2 = """        if self.lane is not None:
            scheduler_output.lane_jobs = self.lane.take_jobs()
            if scheduler_output.lane_jobs:
                logger.info(
                    "TL-TAKE n=%s ids=%s",
                    len(scheduler_output.lane_jobs),
                    [j.job_id for j in scheduler_output.lane_jobs],
                )
"""
assert t.count(OLD2) == 1, "take anchor"
t = t.replace(OLD2, NEW2, 1)
ast.parse(t)
s.write_text(t)

# 2) gpu_worker.py: submit hook
w = Path("/usr/local/lib/python3.12/dist-packages/vllm/v1/worker/gpu_worker.py")
t = w.read_text()
OLD3 = """        lane.submit(
            LaneJob(job_id=job.job_id, new_req=job.new_req, end=job.end)
            for job in scheduler_output.lane_jobs
        )
"""
NEW3 = """        logger.info(
            "TL-SUBMIT n=%s ids=%s",
            len(scheduler_output.lane_jobs),
            [j.job_id for j in scheduler_output.lane_jobs],
        )
        lane.submit(
            LaneJob(job_id=job.job_id, new_req=job.new_req, end=job.end)
            for job in scheduler_output.lane_jobs
        )
"""
assert t.count(OLD3) == 1, "submit anchor"
t = t.replace(OLD3, NEW3, 1)
OLD4 = """        report = lane.take_report()
        if report.finished and output is not None:
"""
NEW4 = """        report = lane.take_report()
        if report.finished or report.failed:
            logger.info(
                "TL-REPORT finished=%s failed=%s",
                sorted(report.finished),
                sorted(report.failed),
            )
        if report.finished and output is not None:
"""
assert t.count(OLD4) == 1, "report anchor"
t = t.replace(OLD4, NEW4, 1)
ast.parse(t)
w.write_text(t)

# 3) sched/lane.py: promote
l = Path("/usr/local/lib/python3.12/dist-packages/vllm/v1/core/sched/lane.py")
t = l.read_text()
OLD5 = """        del self.jobs[state.job.job_id]
        del self.job_of_request[request.request_id]
        kv_cache_manager.cache_blocks(request, state.job.end)
"""
NEW5 = """        logger.info(
            "TL-PROMOTE req=%s end=%s",
            request.request_id[-8:],
            state.job.end,
        )
        del self.jobs[state.job.job_id]
        del self.job_of_request[request.request_id]
        kv_cache_manager.cache_blocks(request, state.job.end)
"""
assert t.count(OLD5) == 1, "promote anchor"
t = t.replace(OLD5, NEW5, 1)
ast.parse(t)
l.write_text(t)
print("timeline probes installed (3 files, ast OK)")
