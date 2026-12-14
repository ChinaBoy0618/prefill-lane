#!/usr/bin/env python3
"""P42 diagnostic probe v2: full id-list visibility for the zero chain.
  SCHED-RAW   : _get_new_block_ids_to_zero raw ids (per step, truncated)
  SCHED-STRIP : after take_jobs strip, final list set on SchedulerOutput
  LANE-ISSUE  : issue() full zero ids
  LANE-CHUNK1 : run_chunk first chunk
  MAIN-EXEC   : main runner execute_model zero list size
  LANE-EXEC   : lane runner execute_model zero list size
"""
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
                f"P42-SCHED-RAW n={len(new_block_ids_to_zero)} "
                f"ids={sorted(new_block_ids_to_zero)[:50]} "
                f"lane_owned_n={len(lane_owned)}",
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
print("patched scheduler.py (SCHED-RAW)")

# --- 1b) take_jobs strip visibility --------------------------------------
old = """        if self.lane is not None:
            scheduler_output.lane_jobs = self.lane.take_jobs()"""
new = """        if self.lane is not None:
            scheduler_output.lane_jobs = self.lane.take_jobs()
            if scheduler_output.new_block_ids_to_zero:
                owned = {
                    b
                    for job in scheduler_output.lane_jobs
                    for b in job.zero_block_ids
                }
                print(
                    f"P42-SCHED-STRIP owned_n={len(owned)} "
                    f"raw_n={len(scheduler_output.new_block_ids_to_zero)}",
                    flush=True,
                )
                if owned:
                    scheduler_output.new_block_ids_to_zero = [
                        b
                        for b in scheduler_output.new_block_ids_to_zero
                        if b not in owned
                    ]"""
assert s.count(old) == 1, "strip anchor"
p.write_text(s.replace(old, new))
print("patched scheduler.py (SCHED-STRIP)")

# --- 2) lane.issue full ids ----------------------------------------------
p = V / "v1/core/sched/lane.py"
s = p.read_text()
old = """        self._next_job_id += 1
        self.jobs[job.job_id] = _LaneJobState("""
new = """        self._next_job_id += 1
        print(
            f"P42-LANE-ISSUE job={job.job_id} n_zero={len(zero_ids)} "
            f"ids={sorted(zero_ids)[:60]}",
            flush=True,
        )
        self.jobs[job.job_id] = _LaneJobState("""
assert s.count(old) == 1, "issue anchor"
p.write_text(s.replace(old, new))
print("patched lane.py (ISSUE)")

# --- 3) main runner execute_model zero visibility ------------------------
p = V / "v1/worker/gpu/model_runner.py"
s = p.read_text()
old = """        if scheduler_output.new_block_ids_to_zero:
            assert self.kv_block_zeroer is not None
            self.kv_block_zeroer.zero_block_ids(scheduler_output.new_block_ids_to_zero)"""
new = """        if scheduler_output.new_block_ids_to_zero:
            assert self.kv_block_zeroer is not None
            print(
                f"P42-EXEC-ZERO n={len(scheduler_output.new_block_ids_to_zero)} "
                f"ids={sorted(scheduler_output.new_block_ids_to_zero)[:50]}",
                flush=True,
            )
            self.kv_block_zeroer.zero_block_ids(scheduler_output.new_block_ids_to_zero)"""
assert s.count(old) == 1, "main exec anchor"
p.write_text(s.replace(old, new))
print("patched model_runner.py (EXEC-ZERO)")

# --- 4) lane runner: tag its execute_model zeros -------------------------
p = V / "v1/lane/fork_runner.py"
s = p.read_text()
old = """            out.scheduled_new_reqs = [new_req]
            if zero_block_ids:
                out.new_block_ids_to_zero = list(zero_block_ids)"""
new = """            out.scheduled_new_reqs = [new_req]
            print(
                f"P42-CHUNK1 req={req_id} lo={lo} hi={hi} "
                f"n_zero={len(zero_block_ids or [])} "
                f"ids={sorted(zero_block_ids or [])[:60]}",
                flush=True,
            )
            if zero_block_ids:
                out.new_block_ids_to_zero = list(zero_block_ids)"""
assert s.count(old) == 1, "chunk anchor"
p.write_text(s.replace(old, new))
print("patched fork_runner.py (CHUNK1)")

print("PROBE2-DONE")
