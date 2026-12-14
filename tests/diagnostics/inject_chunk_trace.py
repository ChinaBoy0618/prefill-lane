#!/usr/bin/env python3
"""Diag probe v5: per-chunk attention metadata — seq_lens and the request's
block-table row (via block_tables.block_table_np if present). Confirms
whether the KV addressing advances with the chunks.
"""
PATH = "/usr/local/lib/python3.12/dist-packages/vllm/v1/lane/fork_runner.py"
src = open(PATH).read()

OLD = '''        out.num_scheduled_tokens = {req_id: hi - lo}
        out.total_num_scheduled_tokens = hi - lo
        self.execute_model(out)
        self.sample_tokens(None)'''
NEW = '''        out.num_scheduled_tokens = {req_id: hi - lo}
        out.total_num_scheduled_tokens = hi - lo
        self.execute_model(out)
        self.sample_tokens(None)
        try:
            _idx = self.req_states.req_id_to_index[req_id]
            _sl = self.input_buffers.seq_lens
            _sl0 = int(_sl[_idx].item())
            _bt = getattr(self.block_tables, "block_table_np", None)
            _btg = getattr(self.block_tables, "block_table", None)
            _row = None
            if _bt is not None:
                _row = _bt[_idx]
            elif _btg is not None:
                _row = _btg[_idx].cpu().numpy()
            _nb = int((_row != 0).sum()) if _row is not None else -1
            _last = int(_row[_nb - 1]) if _nb and _nb > 0 else -1
            print(
                f"TL-V5 chunk=[{lo},{hi}) seq_len={_sl0} blocks={_nb} last_blk={_last}",
                flush=True,
            )
        except Exception as _e:
            print(f"TL-V5 err={_e!r}", flush=True)'''

if "TL-V5" not in src:
    assert OLD in src, "run_chunk anchor not found"
    src = src.replace(OLD, NEW)
    open(PATH, "w").write(src)
    print("probe v5 injected")
else:
    print("probe already present")
