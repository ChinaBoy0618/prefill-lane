"""Fix duplicate worker lane hooks and duplicate lane reports.

1) gpu_worker.py defines _prefill_lane_submit/_prefill_lane_poll twice; the
   later (older) definitions shadow the newer ones and its submit is a no-op
   (self.prefill_lane does not exist). Remove the second pair.
2) lane.py's update() raises KeyError when the same finished job_id arrives
   twice (step_with_batch_queue can ride one report on two step outputs).
   Skip finished ids that are gone (already promoted), fail loudly for
   unknown failed ids.
"""
import ast
from pathlib import Path

gw = Path(
    "/usr/local/lib/python3.12/dist-packages/vllm/v1/worker/gpu_worker.py"
)
t = gw.read_text()
lines = t.split(chr(10))

# Find every 'def _prefill_lane_submit(' occurrence.
starts = [i for i, ln in enumerate(lines) if ln.startswith("    def _prefill_lane_submit(")]
assert len(starts) == 2, f"expected two submit defs, got {len(starts)}"
# The second def runs to the first 'def take_draft_token_ids(' after it.
second = starts[1]
end = next(
    i for i in range(second + 1, len(lines))
    if lines[i].startswith("    def take_draft_token_ids(")
)
# Sanity: the shadowed block must contain the bad self.prefill_lane access.
block = lines[second:end]
assert any("self.prefill_lane" in ln for ln in block), "unexpected block shape"
del lines[second:end]
t2 = chr(10).join(lines)
assert t2.count("def _prefill_lane_submit(") == 1
assert t2.count("def _prefill_lane_poll(") == 1
ast.parse(t2)
gw.write_text(t2)
print("gpu_worker: shadowed hooks removed")

lane = Path("/usr/local/lib/python3.12/dist-packages/vllm/v1/core/sched/lane.py")
lt = lane.read_text()
OLD = """        for job_id in sorted(report.finished):
            state = self.jobs[job_id]"""
NEW = """        for job_id in sorted(report.finished):
            # A step output can carry the same report twice (batch queue);
            # an id already promoted and dropped here is not an error.
            if job_id not in self.jobs:
                continue
            state = self.jobs[job_id]"""
assert lt.count(OLD) == 1, "lane update anchor not single"
lt = lt.replace(OLD, NEW, 1)
ast.parse(lt)
lane.write_text(lt)
print("lane.update: duplicate-report guard installed (ast OK)")
