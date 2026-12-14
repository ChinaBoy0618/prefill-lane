# -*- coding: utf-8 -*-
"""P43.1: connector bind_model_runner must run the lane's finish_setup
(KV binding + warmup + freeze + serve) — the old gpu_worker KV-time hook is
gone in connector mode."""
import io

path = r"C:\Users\Administrator\Documents\project\170hx-qwen4-sm80-patches\prefill-lane\src\vllm\distributed\kv_transfer\kv_connector\v1\prefill_lane_connector.py"
src = io.open(path, encoding="utf-8", newline="").read()

old = """    def bind_model_runner(self, runner: "GPUModelRunner") -> None:
        \"\"\"Create the lane from the main runner (worker init, after KV).\"\"\"
        from vllm.v1.lane.prefill import PrefillLane

        self.lane = PrefillLane.create(runner, self._vllm_config)"""
new = """    def bind_model_runner(self, runner: "GPUModelRunner") -> None:
        \"\"\"Create the lane from the main runner and finish its setup.

        Called at the end of the main runner's initialize_kv_cache, so the KV
        pools exist: create() builds the lane runner on the lane thread and
        finish_setup() binds the KV, warms every tier and freezes the scope.
        (The old gpu_worker KV-time hook is gone in connector mode.)
        \"\"\"
        from vllm.v1.lane.prefill import PrefillLane

        self.lane = PrefillLane.create(runner, self._vllm_config)
        if self.lane is not None:
            if not self.lane.finish_setup():
                self.lane = None"""

n = src.count(old)
if n != 1:
    old = old.replace("\n", "\r\n")
    new = new.replace("\n", "\r\n")
    n = src.count(old)
assert n == 1, "anchor count: %d" % n
src = src.replace(old, new)
io.open(path, "w", encoding="utf-8", newline="").write(src)
print("bind_model_runner now finishes lane setup")
