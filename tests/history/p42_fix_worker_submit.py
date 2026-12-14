# -*- coding: utf-8 -*-
"""P42 fix: gpu_worker_patch_data._prefill_lane_submit must carry
zero_block_ids through the LaneJob it rebuilds for the lane thread."""
import io

path = r"C:\Users\Administrator\Documents\project\170hx-qwen4-sm80-patches\prefill-lane\patches\gpu_worker_patch_data.py"
with io.open(path, "r", encoding="utf-8") as f:
    src = f.read()

old = """        lane.submit(
            LaneJob(job_id=job.job_id, new_req=job.new_req, end=job.end)
            for job in scheduler_output.lane_jobs
        )
"""

new = """        lane.submit(
            LaneJob(
                job_id=job.job_id,
                new_req=job.new_req,
                end=job.end,
                zero_block_ids=job.zero_block_ids,
            )
            for job in scheduler_output.lane_jobs
        )
"""

assert src.count(old) == 1, "anchor not unique: %d" % src.count(old)
src = src.replace(old, new)
with io.open(path, "w", encoding="utf-8", newline="") as f:
    f.write(src)
print("OK: gpu_worker submit now carries zero_block_ids")
