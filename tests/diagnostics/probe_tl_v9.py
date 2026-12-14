#!/usr/bin/env python3
"""TL-V9: block-table row visibility around each lane execute_model.
Reads row0 of group 0 before AND after execute_model, plus the staged
queue length, to pinpoint where the row gets lost (apply never landed
vs. cleared between chunks)."""
PATH = "/usr/local/lib/python3.12/dist-packages/vllm/v1/lane/fork_runner.py"
src = open(PATH).read()

OLD = """        out.num_scheduled_tokens = {req_id: hi - lo}
        out.total_num_scheduled_tokens = hi - lo
        self.execute_model(out)
        self.sample_tokens(None)"""
NEW = """        out.num_scheduled_tokens = {req_id: hi - lo}
        out.total_num_scheduled_tokens = hi - lo
        def _t9(tag):
            try:
                _row = self.block_tables.block_tables[0].gpu[255][:6].tolist()
                _staged = self.block_tables.block_tables[0]._staged_write_len
                _nb = int(self.block_tables.num_blocks.np[0][255])
                print(f"TL-V9 {tag} row0={_row} staged={_staged} nb={_nb}", flush=True)
            except Exception as _e:
                print(f"TL-V9 {tag} err={_e!r}", flush=True)
        _t9(f"pre[{lo},{hi})")
        self.execute_model(out)
        self.sample_tokens(None)
        _t9(f"post[{lo},{hi})")"""
assert OLD in src, "anchor"
if "TL-V9" not in src:
    src = src.replace(OLD, NEW)
    open(PATH, "w").write(src)
    print("TL-V9 injected")
else:
    print("already present")
