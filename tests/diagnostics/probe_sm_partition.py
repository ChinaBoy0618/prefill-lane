#!/usr/bin/env python3
"""Probe green-context SM partitioning on this GPU (sm_80 probe).

Runs inside the canary container against GPU4. ReVolta only verified
(7,0) in VERIFIED_CAPABILITIES; this tells us whether cuDevSmResourceSplit
works on GA100 and what granularity it has. Read-only probe; no engine.
"""
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import torch


def probe():
    if not torch.cuda.is_available():
        print("CUDA unavailable")
        return 1
    torch.cuda.init()
    dev = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(dev)
    print(f"device: {props.name} sm_{props.major}{props.minor} "
          f"{props.multi_processor_count} SMs")

    # The driver-level probe lives in vllm.v1.lane.partition; it needs
    # cuda-python bindings (cuda.bindings.driver), which the image ships.
    from vllm.v1.lane.partition import (
        SmGranularity,
        create_partition,
        full_partition,
        sm_granularity,
    )

    g = sm_granularity(props.major)
    print(f"granularity(min={g.min_count}, step={g.step})")

    results = []
    for sms in (80, 64, 48, 32, 24, 16):
        try:
            p = create_partition(dev, sms)
            results.append((sms, p.sms))
            p.release()
        except Exception as e:  # noqa: BLE001
            results.append((sms, f"FAIL: {type(e).__name__}: {e}"))
    for want, got in results:
        print(f"  requested {want:3d} -> got {got}")

    fp = full_partition(dev, 0)
    print(f"full partition: {fp.sms} of {fp.total_sms} SMs")
    fp.release()
    print("PROBE OK")
    return 0


if __name__ == "__main__":
    sys.exit(probe())
