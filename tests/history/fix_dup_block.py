import ast
from pathlib import Path

p = Path(
    "/usr/local/lib/python3.12/dist-packages/vllm/v1/worker/gpu_worker.py"
)
t = p.read_text()
NL = chr(10)
old_block = NL.join([
    '        # Prefill lane full setup (SM80 port, phase 3): the lane runner',
    "        # is built here, on the main thread but through the runtime's lane",
    "        # thread (call), and binds to the just-created KV cache. Lazy",
    "        # creation on the first execute_model would be too late: a lane job",
    "        # can arrive with lane_jobs already set on that first step.",
    '        lane_cfg = getattr(self.vllm_config, "prefill_lane_config", None)',
    "        if lane_cfg is not None and lane_cfg.enabled:",
    "            from vllm.v1.lane.prefill import PrefillLane",
    "",
    '            lane = getattr(self, "_prefill_lane", None)',
    "            if lane is None:",
    "                lane = PrefillLane.create(self.model_runner, self.vllm_config)",
    "                if lane is not None:",
    "                    self._prefill_lane = lane",
    "            if lane is not None:",
    "                lane.finish_setup()",
    "",
    "        # Prefill lane full setup (SM80 port, phase 3): the lane runner",
]) + NL
new_head = "        # Prefill lane full setup (SM80 port, phase 3): the lane runner"
assert old_block in t, "old block (no-wrapper version) not found"
t = t.replace(old_block, new_head, 1)
ast.parse(t)
p.write_text(t)
print("old KV-time block removed; finish_setup calls:", t.count("lane.finish_setup()"))
