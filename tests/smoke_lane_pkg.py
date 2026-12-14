import os
import threading

os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("MASTER_PORT", "29877")
os.environ.setdefault("RANK", "0")
os.environ.setdefault("WORLD_SIZE", "1")

import torch.distributed as dist

dist.init_process_group(backend="gloo", rank=0, world_size=1)

import vllm.v1.lane.scope as scope
import vllm.distributed.parallel_state as ps

# world group + TP group over 1 rank
# The container has GPUs, but keep the smoke CPU-only: gloo worlds avoid
# NCCL init. init_distributed_environment(backend="gloo").
ps.init_distributed_environment(
    world_size=1, rank=0, local_rank=0, backend="gloo"
)

from unittest.mock import patch as _mock_patch

# VllmConfig() would try to infer the device type (NVML is unusable in this
# docker-exec session), so hand initialize_model_parallel a stub config.
# The import inside the function resolves through the vllm.config package.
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
                # any attribute the parallel init reads defaults to None/0/1
                "__getattr__": lambda self, name: {
                    "use_all2all": False,
                }.get(name, None),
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

lane_group = ps.init_tp_lane_group()
print("tp_lane group initialized:", lane_group is not None)

results = {}


def body():
    s = scope.RunnerScope(name="smoke")
    try:
        with scope.lane_scope(s, workspace_manager=None):
            results["in_lane"] = scope.in_lane()
            results["name"] = scope.scope_key()
            # collectives route: get_tp_group must resolve without error in lane
            g = ps.get_tp_group()
            results["tp_group_ok"] = g is not None
        results["after"] = scope.in_lane()
        results["tp_group_after"] = ps.get_tp_group() is not None
    except Exception as e:  # noqa: BLE001
        results["error"] = repr(e)


t = threading.Thread(target=body)
t.start()
t.join()
print("scope smoke:", results)
assert "error" not in results, results
assert results["in_lane"] is True
assert results["after"] is False
assert results["tp_group_ok"] is True
assert results["tp_group_after"] is True
print("ALL OK")
