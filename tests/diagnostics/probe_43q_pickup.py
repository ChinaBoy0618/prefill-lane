#!/usr/bin/env python3
"""P43 diag2: print every connector scheduler-side call (why no pickup)."""
PATH = "/usr/local/lib/python3.12/dist-packages/vllm/distributed/kv_transfer/kv_connector/v1/prefill_lane_connector.py"
src = open(PATH).read()

OLD = """        if (
            self._disabled
            or not self._busy
            or request.num_computed_tokens
            or request.mm_features"""
NEW = """        print(
            f"P43Q pick? disabled={self._disabled} busy={self._busy} "
            f"nct={request.num_computed_tokens} mm={bool(request.mm_features)} "
            f"n_tokens={request.num_tokens}",
            flush=True,
        )
        if (
            self._disabled
            or not self._busy
            or request.num_computed_tokens
            or request.mm_features"""
assert OLD in src, "anchor"
if "P43Q" not in src:
    src = src.replace(OLD, NEW)
    open(PATH, "w").write(src)
    print("P43Q injected")
else:
    print("already present")
