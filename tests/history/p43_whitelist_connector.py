# -*- coding: utf-8 -*-
"""P43: the lane must accept its own connector (PrefillLaneConnector) —
lane_unsupported_reason's connector whitelist is extended."""
import io

path = r"C:\Users\Administrator\Documents\project\170hx-qwen4-sm80-patches\prefill-lane\src\vllm\v1\lane\__init__.py"
src = io.open(path, encoding="utf-8", newline="").read()

old = """    transfer = vllm_config.kv_transfer_config
    if transfer is not None and transfer.kv_connector != "OffloadingConnector":"""
new = """    transfer = vllm_config.kv_transfer_config
    if transfer is not None and transfer.kv_connector not in (
        "OffloadingConnector",
        "PrefillLaneConnector",
    ):"""

n = src.count(old)
if n != 1:
    old = old.replace("\n", "\r\n")
    new = new.replace("\n", "\r\n")
    n = src.count(old)
assert n == 1, "anchor count: %d" % n
src = src.replace(old, new)
io.open(path, "w", encoding="utf-8", newline="").write(src)
print("lane whitelist extended for PrefillLaneConnector")
