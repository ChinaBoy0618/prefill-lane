import os
import threading

os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("MASTER_PORT", "29879")
os.environ.setdefault("RANK", "0")
os.environ.setdefault("WORLD_SIZE", "1")

import torch.distributed as dist

dist.init_process_group(backend="gloo", rank=0, world_size=1)

import vllm.v1.lane.scope as scope
import vllm.v1.lane.prefill as pl
import vllm.v1.lane.runtime as rt
import vllm.distributed.parallel_state as ps

print("imports OK: scope/prefill/runtime/parallel_state")
print("abort hook:", hasattr(ps, "abort_tp_lane_collectives"))

# lane_jobs field on SchedulerOutput
from vllm.v1.core.sched.output import SchedulerOutput

so = SchedulerOutput.make_empty()
print("lane_jobs default:", so.lane_jobs)
assert so.lane_jobs is None
so.lane_jobs = []
print("lane_jobs settable: True")

# PrefillLaneConfig integration
from vllm.config import PrefillLaneConfig

cfg = PrefillLaneConfig(enabled=True, sm_tiers=[48], chunk_tokens=2048)
cfg.resolve()
print("config resolved:", cfg.enabled, cfg.sm_tiers, cfg.comm_backend,
      cfg.main_reserved_sms)
assert cfg.main_reserved_sms == 0  # peer_copy default
cfg2 = PrefillLaneConfig(comm_backend="nccl")
cfg2.resolve()
assert cfg2.main_reserved_sms == 2
print("nccl default main_reserved_sms: 2 OK")

# chunk planner
from vllm.v1.lane.jobs import plan_chunks

chunks = plan_chunks(0, 10000, limit=2048)
print("chunks(0,10000,2048):", len(chunks), "first:", chunks[0], "last:", chunks[-1])
assert all(hi - lo >= 257 for lo, hi in chunks)

# gpu_worker patch surface
import inspect
import vllm.v1.worker.gpu_worker as gw

print("Worker has prefill_lane prop:", hasattr(gw.Worker, "prefill_lane"))
print("Worker has _prefill_lane_submit:", hasattr(gw.Worker, "_prefill_lane_submit"))
print("Worker has _prefill_lane_poll:", hasattr(gw.Worker, "_prefill_lane_poll"))

print("ALL OK")
