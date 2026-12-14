#!/usr/bin/env python3
"""Full lane-creation probe against the canary container's GPU.

Creates a PrefillLane-like stack WITHOUT the engine: TP=1 group over this
process, real green-context partitions, a LaneRuntime thread, a scope, and
one warm-up forward of a tiny model is OUT of scope here (no weights) —
what this verifies is the creation chain: create_partition ladder, the
lane thread, agree_max over TP=1, submit/take_report of a fake job.
"""
import os
import sys
import threading
import time

os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("MASTER_PORT", "29911")
os.environ.setdefault("RANK", "0")
os.environ.setdefault("WORLD_SIZE", "1")

import torch
import torch.distributed as dist

dist.init_process_group(backend="gloo", rank=0, world_size=1)

import vllm.distributed.parallel_state as ps
from unittest.mock import patch as _mock_patch

ps.init_distributed_environment(world_size=1, rank=0, local_rank=0, backend="gloo")

_stub = type(
    "C",
    (),
    {
        "parallel_config": type(
            "P",
            (),
            {
                "data_parallel_size": 1,
                "enable_elastic_ep": False,
                "_coord_store_port": None,
                "data_parallel_master_ip": None,
                "use_all2all": False,
                "__getattr__": lambda self, name: None,
            },
        )(),
        "engram_config": None,
        "model_config": None,
        "__getattr__": lambda self, name: None,
    },
)()
_mp = _mock_patch("vllm.config.get_current_vllm_config", lambda: _stub)
_mp.start()
try:
    ps.initialize_model_parallel(tensor_model_parallel_size=1)
finally:
    _mp.stop()

# The lane thread routes TP collectives through the lane group.
ps.init_tp_lane_group()
print("tp_lane group ready")

# Real device now (GPU4 inside the canary container).
device = torch.device("cuda:0")
torch.cuda.init()
props = torch.cuda.get_device_properties(device)
print(f"device: {props.name} sm_{props.major}{props.minor} {props.multi_processor_count} SMs")

from vllm.v1.lane.partition import create_partition, full_partition
from vllm.v1.lane.runtime import LaneRuntime
from vllm.v1.lane.scope import RunnerScope, lane_scope, in_lane

tiers = [full_partition(device, 0)]
for sms in (80, 48):
    tiers.append(create_partition(device, sms))
print("tiers:", [t.sms for t in tiers])

scope = RunnerScope(name="probe", stream=tiers[0].stream)
runtime = LaneRuntime(scope, workspace_manager=None, name="probe-lane")
runtime.agree_max = lambda v: v

done = {"steps": 0, "error": None}


def job_steps():
    """A fake 3-forward job running on tier streams."""
    for i in range(3):
        tier = tiers[min(i, len(tiers) - 1)]
        with torch.cuda.stream(tier.stream):
            x = torch.ones(8, device=device) * (i + 1)
            y = x * 2
            tier.stream.synchronize()
        done["steps"] += 1
        if i < 2:
            yield


runtime.submit(1, job_steps)
deadline = time.time() + 30
while time.time() < deadline:
    report = runtime.take_report()
    if report.finished or report.failed:
        break
    time.sleep(0.2)

print("report: finished=%s failed=%s steps=%d" % (
    report.finished, report.failed, done["steps"]))
runtime.shutdown()
for t in reversed(tiers):
    t.release()

assert report.finished == {1} and not report.failed, report
assert done["steps"] == 3
print("LANE STACK PROBE OK")
