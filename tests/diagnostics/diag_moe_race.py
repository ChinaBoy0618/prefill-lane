"""Instrument the MoE shared+fused add to identify the racing buffers.

Before the add, print shapes, data_ptrs, and the calling thread, only when
the shapes mismatch (the race signature), so the culprit allocation point
can be identified.
"""
import ast
from pathlib import Path

p = Path(
    "/usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/fused_moe/runner/moe_runner.py"
)
t = p.read_text()
OLD = """            result = fused_output if fused_add_done else (shared_output + fused_output)
"""
NEW = """            if shared_output.shape != fused_output.shape:
                import threading as _th

                print(
                    f"MOE-RACE thread={_th.current_thread().name} "
                    f"shared={tuple(shared_output.shape)}@{shared_output.data_ptr():#x} "
                    f"fused={tuple(fused_output.shape)}@{fused_output.data_ptr():#x} "
                    f"layer={self._encode_layer_name()} "
                    f"is_reduced={fused_output_is_reduced}",
                    flush=True,
                )
            result = fused_output if fused_add_done else (shared_output + fused_output)
"""
assert t.count(OLD) == 1, "add anchor"
t = t.replace(OLD, NEW, 1)
ast.parse(t)
p.write_text(t)
print("moe race probe installed (ast OK)")
