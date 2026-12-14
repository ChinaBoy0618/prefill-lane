#!/usr/bin/env python3
"""P43 diag: print the vllm_config.prefill_lane_config the connector sees."""
PATH = "/usr/local/lib/python3.12/dist-packages/vllm/distributed/kv_transfer/kv_connector/v1/prefill_lane_connector.py"
src = open(PATH).read()

OLD = """        lane_cfg = getattr(vllm_config, "prefill_lane_config", None)
        assert lane_cfg is not None and lane_cfg.enabled, ("""
NEW = """        lane_cfg = getattr(vllm_config, "prefill_lane_config", None)
        print(
            f"P43D lane_cfg={lane_cfg!r} "
            f"enabled={getattr(lane_cfg, 'enabled', None)!r} "
            f"cfg_type={type(vllm_config).__name__}",
            flush=True,
        )
        assert lane_cfg is not None and lane_cfg.enabled, ("""
assert OLD in src, "anchor"
src = src.replace(OLD, NEW)
open(PATH, "w").write(src)
print("P43D injected")
