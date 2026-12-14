# -*- coding: utf-8 -*-
"""P43.3: start_load_kv must tolerate steps without bound metadata (the
agent's post_forward may fire before any metadata bind on idle/empty steps;
upstream relies on has_connector_metadata)."""
import io

path = r"C:\Users\Administrator\Documents\project\170hx-qwen4-sm80-patches\prefill-lane\src\vllm\distributed\kv_transfer\kv_connector\v1\prefill_lane_connector.py"
src = io.open(path, encoding="utf-8", newline="").read()

old = """        meta = self._get_connector_metadata()
        assert isinstance(meta, PrefillLaneMetadata)
        if self.lane is None:
            return"""
new = """        if not self.has_connector_metadata() or self.lane is None:
            return
        meta = self._get_connector_metadata()
        assert isinstance(meta, PrefillLaneMetadata)"""

n = src.count(old)
if n != 1:
    old = old.replace("\n", "\r\n")
    new = new.replace("\n", "\r\n")
    n = src.count(old)
assert n == 1, "anchor count: %d" % n
src = src.replace(old, new)
io.open(path, "w", encoding="utf-8", newline="").write(src)
print("start_load_kv now metadata-safe")
