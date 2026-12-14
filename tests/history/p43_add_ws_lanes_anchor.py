# -*- coding: utf-8 -*-
"""P43.2: add the workspace-lanes anchor (from lane_runner_patch anchor 0)
to connector_lane_patch_data.py — the connector build path still needs the
workspace manager to have a second lane, and the gpu_worker patch set that
up before. Inserted right before the factory anchor."""
import io

path = r"C:\Users\Administrator\Documents\project\170hx-qwen4-sm80-patches\prefill-lane\patches\connector_lane_patch_data.py"
src = io.open(path, encoding="utf-8", newline="").read()

old = """    # ---- factory.py: register the connector -------------------------------"""
new = """    # ---- gpu_worker.py: a second workspace lane for the prefill lane ------
    # (moved from lane_runner_patch anchor 0: the connector build path needs
    # the workspace manager to have lane 1 before the lane thread selects it)
    (
        '''def _num_workspace_lanes(vllm_config: VllmConfig) -> int:
    spec_config = vllm_config.speculative_config
    return (
        2 if spec_config is not None and spec_config.uses_separate_workspace_lane else 1
    )''',
        '''def _num_workspace_lanes(vllm_config: VllmConfig) -> int:
    spec_config = vllm_config.speculative_config
    lanes = (
        2 if spec_config is not None and spec_config.uses_separate_workspace_lane else 1
    )
    # The prefill lane's thread selects lane 1 (lane_scope); give the
    # manager a second independent workspace set for it. (prefill-lane
    # port, phase 3)
    lane_config = getattr(vllm_config, "prefill_lane_config", None)
    if lane_config is not None and lane_config.enabled:
        lanes = max(lanes, 2)
    return lanes''',
    ),
    # ---- factory.py: register the connector -------------------------------"""

n = src.count(old)
if n != 1:
    old = old.replace("\n", "\r\n")
    new = new.replace("\n", "\r\n")
    n = src.count(old)
assert n == 1, "anchor count: %d" % n
src = src.replace(old, new)
# Reindex: now anchors 0 = workspace lanes, 1 = factory, ... shift all jobs
# by +1 in apply_patches.py.
io.open(path, "w", encoding="utf-8", newline="").write(src)
print("connector_lane_patch now has the workspace-lanes anchor (10 anchors)")
