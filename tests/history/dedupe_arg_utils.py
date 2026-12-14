#!/usr/bin/env python3
"""One-shot dedupe of the arg_utils double-patch on the probe container."""
from pathlib import Path

p = Path(
    "/usr/local/lib/python3.12/dist-packages/vllm/engine/arg_utils.py"
)
t = p.read_text()

d1 = "            prefill_lane_config=self.prefill_lane_config,\n"
i1 = t.find(d1)
i2 = t.find(d1, i1 + 1)
assert i1 != -1 and i2 != -1, "ctor dup not found"
t = t[:i2] + t[i2 + len(d1):]

d2 = (
    '        vllm_kwargs["prefill_lane_config"]["type"] = optional_type(json.loads)\n'
    '        vllm_group.add_argument(\n'
    '            "--prefill-lane-config", **vllm_kwargs["prefill_lane_config"]\n'
    "        )\n"
)
i1 = t.find(d2)
i2 = t.find(d2, i1 + 1)
assert i1 != -1 and i2 != -1, "cli dup not found"
t = t[:i2] + t[i2 + len(d2):]

p.write_text(t)
print("dedup ok")
