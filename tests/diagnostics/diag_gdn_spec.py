"""Print the checkpoint buffer spec from both runner instances.

Hooks two points:
1) warmup_prefill_kernels' get_simultaneous: print spec rows/dtype and the
   instance id + scheduler max_num_seqs.
2) The failing checkpoint path (qwen_gdn_linear_attn.py:2265): same print.
"""
import ast
from pathlib import Path

gdn = Path(
    "/usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py"
)
t = gdn.read_text()

OLD1 = """        if self._exports_checkpoints:
            # Size the workspace while profiling; it is locked afterwards.
            current_workspace_manager().get_simultaneous(self._checkpoint_buffer_spec)
"""
NEW1 = """        if self._exports_checkpoints:
            # Size the workspace while profiling; it is locked afterwards.
            _spec = self._checkpoint_buffer_spec
            import torch as _torch

            _bytes = int(_torch.Size(_spec[0]).numel()) * _spec[1].itemsize
            print(
                f"WS-RESERVE id={id(self)%100000} shape={_spec[0]} "
                f"dtype={_spec[1]} bytes={_bytes} "
                f"max_num_seqs={self.vllm_config.scheduler_config.max_num_seqs}",
                flush=True,
            )
            current_workspace_manager().get_simultaneous(_spec)
"""
assert t.count(OLD1) == 1, "reserve anchor"
t = t.replace(OLD1, NEW1, 1)

OLD2 = """        (checkpoint_state,) = current_workspace_manager().get_simultaneous(
            self._checkpoint_buffer_spec
        )
"""
NEW2 = """        _spec2265 = self._checkpoint_buffer_spec
        print(
            f"WS-REQ id={id(self)%100000} shape={_spec2265[0]} "
            f"dtype={_spec2265[1]} "
            f"max_num_seqs={self.vllm_config.scheduler_config.max_num_seqs}",
            flush=True,
        )
        (checkpoint_state,) = current_workspace_manager().get_simultaneous(
            _spec2265
        )
"""
assert t.count(OLD2) == 1, "req anchor"
t = t.replace(OLD2, NEW2, 1)
ast.parse(t)
gdn.write_text(t)
print("gdn spec probes installed (ast OK)")
