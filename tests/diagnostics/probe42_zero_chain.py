#!/usr/bin/env python3
"""P42 diagnostic probe: inject prints into the 783 container to trace the
zero-id chain scheduler -> worker -> lane runner.
  SCHED-ZERO  : _get_new_block_ids_to_zero before/after lane filter
  LANE-ISSUE  : issue() zero_ids count for the job
  LANE-CHUNK1 : run_chunk first-chunk zero ids actually set on out
Run inside the container: python3 /tmp/probe42.py   (edits in place; .bak kept)
"""
import re
import shutil
from pathlib import Path

V = Path("/usr/local/lib/python3.12/dist-packages/vllm")

# --- 1) scheduler._get_new_block_ids_to_zero ----------------------------
p = V / "v1/core/sched/scheduler.py"
s = p.read_text()
old = """        if self.lane is not None and new_block_ids_to_zero:
            lane_owned = self.lane.zero_block_ids_of_pending_jobs()
            if lane_owned:
                lane_set = set(lane_owned)
                new_block_ids_to_zero = [
                    b for b in new_block_ids_to_zero if b not in lane_set
                ]
        return new_block_ids_to_zero or None"""
new = """        if self.lane is not None and new_block_ids_to_zero:
            lane_owned = self.lane.zero_block_ids_of_pending_jobs()
            print(
                f"P42-SCHED-ZERO raw={len(new_block_ids_to_zero)} "
                f"lane_owned={len(lane_owned)}",
                flush=True,
            )
            if lane_owned:
                lane_set = set(lane_owned)
                new_block_ids_to_zero = [
                    b for b in new_block_ids_to_zero if b not in lane_set
                ]
        return new_block_ids_to_zero or None"""
assert s.count(old) == 1, "sched anchor"
p.write_text(s.replace(old, new))
print("patched scheduler.py")

# --- 2) lane.issue -------------------------------------------------------
p = V / "v1/core/sched/lane.py"
s = p.read_text()
old = """        self._next_job_id += 1
        self.jobs[job.job_id] = _LaneJobState("""
new = """        self._next_job_id += 1
        print(
            f"P42-LANE-ISSUE job={job.job_id} n_zero={len(zero_ids)} "
            f"first5={zero_ids[:5]}",
            flush=True,
        )
        self.jobs[job.job_id] = _LaneJobState("""
assert s.count(old) == 1, "issue anchor"
p.write_text(s.replace(old, new))
print("patched lane.py")

# --- 3) fork_runner.run_chunk first chunk --------------------------------
p = V / "v1/lane/fork_runner.py"
s = p.read_text()
old = """            out.scheduled_new_reqs = [new_req]
            if zero_block_ids:
                out.new_block_ids_to_zero = list(zero_block_ids)"""
new = """            out.scheduled_new_reqs = [new_req]
            print(
                f"P42-CHUNK1 req={req_id} lo={lo} hi={hi} "
                f"n_zero={len(zero_block_ids or [])}",
                flush=True,
            )
            if zero_block_ids:
                out.new_block_ids_to_zero = list(zero_block_ids)"""
assert s.count(old) == 1, "chunk anchor"
p.write_text(s.replace(old, new))
print("patched fork_runner.py")
print("PROBE-DONE")
