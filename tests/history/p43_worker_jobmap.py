# -*- coding: utf-8 -*-
"""P43.8: worker-side job-id -> request-id map. The worker connector is a
separate instance; update_state_after_alloc (scheduler side) never touches
its _job_by_id, so take_finished ids mapped to an empty set and the load
never reported finished. Build the map in start_load_kv from meta.jobs."""
import io

path = r"C:\Users\Administrator\Documents\project\170hx-qwen4-sm80-patches\prefill-lane\src\vllm\distributed\kv_transfer\kv_connector\v1\prefill_lane_connector.py"
src = io.open(path, encoding="utf-8", newline="").read()

old = """        ready = torch.cuda.Event()
        ready.record()
        for job in meta.jobs:
            worker_job = job.new_req
            self.lane.submit_ready(
                job.job_id, worker_job, job.end, job.zero_block_ids, ready
            )"""
new = """        ready = torch.cuda.Event()
        ready.record()
        for job in meta.jobs:
            worker_job = job.new_req
            with self._lock:
                self._job_by_id[job.job_id] = job
            self.lane.submit_ready(
                job.job_id, worker_job, job.end, job.zero_block_ids, ready
            )"""

n = src.count(old)
if n != 1:
    old = old.replace("\n", "\r\n")
    new = new.replace("\n", "\r\n")
    n = src.count(old)
assert n == 1, "anchor count: %d" % n
src = src.replace(old, new)
io.open(path, "w", encoding="utf-8", newline="").write(src)
print("worker-side job map now built in start_load_kv")
