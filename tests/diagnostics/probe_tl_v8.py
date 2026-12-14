#!/usr/bin/env python3
"""TL-V8: correct-slot metadata dump before each lane forward.
seq_lens[0..1] (batch-ordered), num_blocks per group, first block ids of the
request's block-table row, and the input_block_tables copy."""
PATH = "/usr/local/lib/python3.12/dist-packages/vllm/v1/lane/fork_runner.py"
src = open(PATH).read()

OLD = """        out.num_scheduled_tokens = {req_id: hi - lo}
        out.total_num_scheduled_tokens = hi - lo
        self.execute_model(out)
        self.sample_tokens(None)"""
NEW = """        out.num_scheduled_tokens = {req_id: hi - lo}
        out.total_num_scheduled_tokens = hi - lo
        try:
            _idx = self.req_states.req_id_to_index[req_id]
            _sl = self.input_buffers.seq_lens
            _sl01 = [int(x) for x in _sl[:2].tolist()]
            _nb = self.block_tables.num_blocks
            _nbg = [int(_nb.gpu[g][_idx].item()) for g in range(len(_nb.gpu))]
            _row = self.block_tables.block_tables[0].gpu[_idx][:6].tolist()
            _inrow = self.block_tables.input_block_tables[0][_idx][:6].tolist()
            print(
                f"TL-V8 pre-chunk=[{lo},{hi}) idx={_idx} sl01={_sl01} "
                f"num_blocks={_nbg} row0={_row} in_row0={_inrow}",
                flush=True,
            )
        except Exception as _e:
            print(f"TL-V8 err={_e!r}", flush=True)
        self.execute_model(out)
        self.sample_tokens(None)"""
assert OLD in src, "anchor"
if "TL-V8" not in src:
    src = src.replace(OLD, NEW)
    open(PATH, "w").write(src)
    print("TL-V8 injected")
else:
    print("already present")
