# -*- coding: utf-8 -*-
"""P43 fix-ups for prefill_lane_connector.py:
1. move the dataclass import to the top (metadata uses field at class-def time)
2. drop the ugly tail import
"""
import io

path = r"C:\Users\Administrator\Documents\project\170hx-qwen4-sm80-patches\prefill-lane\src\vllm\distributed\kv_transfer\kv_connector\v1\prefill_lane_connector.py"
src = io.open(path, encoding="utf-8", newline="").read()

old1 = "import threading\nfrom typing import TYPE_CHECKING, Any"
new1 = "import threading\nfrom dataclasses import dataclass, field\nfrom typing import TYPE_CHECKING, Any"
assert src.count(old1) == 1
src = src.replace(old1, new1)

old2 = "\n\n# dataclass import for the metadata\nfrom dataclasses import dataclass, field  # noqa: E402\n"
assert old2 in src, "tail import anchor"
src = src.replace(old2, "\n")

io.open(path, "w", encoding="utf-8", newline="").write(src)
print("connector fix-ups applied")
