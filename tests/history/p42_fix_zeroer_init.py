# -*- coding: utf-8 -*-
"""P42 fix, edit 3/3: fork_runner.initialize_kv_cache builds the lane's
KVBlockZeroer (the fork only builds it on the main runner)."""
import io

path = r"C:\Users\Administrator\Documents\project\170hx-qwen4-sm80-patches\prefill-lane\src\vllm\v1\lane\fork_runner.py"
with io.open(path, "r", encoding="utf-8") as f:
    src = f.read()

old = """        if self.cache_config.mamba_cache_mode == "align":
            sizes = {
                g.kv_cache_spec.block_size
                for g in self.kv_cache_config.kv_cache_groups
                if type(g.kv_cache_spec).__name__ == "MambaSpec"
            }
            self.state_block_size = next(iter(sizes), None)

    # -- sampling -----------------------------------------------------------
"""

new = """        if self.cache_config.mamba_cache_mode == "align":
            sizes = {
                g.kv_cache_spec.block_size
                for g in self.kv_cache_config.kv_cache_groups
                if type(g.kv_cache_spec).__name__ == "MambaSpec"
            }
            self.state_block_size = next(iter(sizes), None)
        # The lane zeroes its jobs' new blocks itself, on its own stream
        # (phase 4.2): build the zeroer here -- the fork builds it on the
        # main runner only (gpu_worker._init_kv_zero_meta), and execute_model
        # asserts the zeroer when a SchedulerOutput carries block ids.
        if kv_cache_config.needs_kv_cache_zeroing and self.kv_block_zeroer is None:
            from vllm.v1.worker.utils import KVBlockZeroer

            self.kv_block_zeroer = KVBlockZeroer(
                self.device,
                attn_groups_iter=(
                    g for groups in self.attn_groups for g in groups
                ),
                kernel_block_sizes=self.kernel_block_sizes,
                static_forward_context=(
                    self.compilation_config.static_forward_context
                ),
                num_blocks=kv_cache_config.num_blocks,
            )
            # JIT-compile the Triton zeroing kernel now, not inside the
            # first job's forward.
            self.kv_block_zeroer.warmup(kv_cache_config.num_blocks)

    # -- sampling -----------------------------------------------------------
"""

assert src.count(old) == 1, "anchor not unique: %d" % src.count(old)
src = src.replace(old, new)
with io.open(path, "w", encoding="utf-8", newline="") as f:
    f.write(src)
print("OK: KVBlockZeroer init inserted into fork_runner.initialize_kv_cache")
