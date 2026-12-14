# -*- coding: utf-8 -*-
"""P43.6: remove the no-op bind_connector_metadata override — it swallows
the agent's metadata bind, so has_connector_metadata() stays False on the
worker and jobs are never submitted (P43S probe)."""
import io

path = r"C:\Users\Administrator\Documents\project\170hx-qwen4-sm80-patches\prefill-lane\src\vllm\distributed\kv_transfer\kv_connector\v1\prefill_lane_connector.py"
src = io.open(path, encoding="utf-8", newline="").read()

old = """    def bind_connector_metadata(self, metadata) -> None:
        # Default agent binding is fine; nothing extra to stage.
        pass

"""
new = ""

n = src.count(old)
if n != 1:
    old = old.replace("\n", "\r\n")
    new = new.replace("\n", "\r\n")
    n = src.count(old)
assert n == 1, "anchor count: %d" % n
src = src.replace(old, new)
io.open(path, "w", encoding="utf-8", newline="").write(src)
print("no-op bind override removed")
