#!/usr/bin/env python3
"""P43T: minimal worker-side probe — why has_connector_metadata() is False."""
PATH = "/usr/local/lib/python3.12/dist-packages/vllm/distributed/kv_transfer/kv_connector/v1/prefill_lane_connector.py"
src = open(PATH).read()
assert "P43T" not in src

OLD = """        if not self.has_connector_metadata() or self.lane is None:
            return"""
NEW = """        print(
            f"P43T load lane={'set' if self.lane else 'None'} "
            f"meta={self._connector_metadata!r:.120} "
            f"agent_disabled={getattr(self, '_KV_CONNECTOR_AGENT', None) is None}",
            flush=True,
        )
        if not self.has_connector_metadata() or self.lane is None:
            return"""
assert OLD in src
src = src.replace(OLD, NEW)
open(PATH, "w").write(src)
print("P43T injected")
