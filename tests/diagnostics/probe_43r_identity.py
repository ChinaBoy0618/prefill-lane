#!/usr/bin/env python3
"""P43 diag3 (fresh): Q with instance id + R on build_connector_meta."""
PATH = "/usr/local/lib/python3.12/dist-packages/vllm/distributed/kv_transfer/kv_connector/v1/prefill_lane_connector.py"
src = open(PATH).read()
assert "P43Q" not in src and "P43R" not in src, "base must be clean"

OLD = """        if (
            self._disabled
            or not self._busy
            or request.num_computed_tokens
            or request.mm_features"""
NEW = """        print(
            f"P43Q pick id={id(self) % 100000} disabled={self._disabled} "
            f"busy={self._busy} nct={request.num_computed_tokens} "
            f"n_tokens={request.num_tokens}",
            flush=True,
        )
        if (
            self._disabled
            or not self._busy
            or request.num_computed_tokens
            or request.mm_features"""
assert OLD in src
src = src.replace(OLD, NEW)

OLD2 = """        self._busy = scheduler_output.total_num_scheduled_tokens > 0"""
NEW2 = """        self._busy = scheduler_output.total_num_scheduled_tokens > 0
        print(
            f"P43R build id={id(self) % 100000} busy={self._busy} "
            f"total={scheduler_output.total_num_scheduled_tokens}",
            flush=True,
        )"""
assert src.count(OLD2) == 1
src = src.replace(OLD2, NEW2)
open(PATH, "w").write(src)
print("P43Q+R injected")
