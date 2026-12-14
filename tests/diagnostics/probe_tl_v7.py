#!/usr/bin/env python3
"""TL-V7: print the lane forward's attention metadata BEFORE execute_model,
per chunk: seq_lens[req], query_start_loc, num_computed_tokens.gpu, and the
block-table row length. Catches a broken metadata path on chunks 2+."""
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
            _sl0 = int(_sl[_idx].item())
            _nct = int(self.req_states.num_computed_tokens.gpu[_idx].item())
            _qsl = getattr(self.input_buffers, "query_start_loc", None)
            _q = [int(x) for x in _qsl[:3].tolist()] if _qsl is not None else None
            _np = getattr(self.req_states.num_computed_tokens, "np", None)
            _nct_cpu = int(_np[_idx]) if _np is not None else -1
            print(
                f"TL-V7 pre-chunk=[{lo},{hi}) idx={_idx} seq_len={_sl0} "
                f"nct_gpu={_nct} nct_cpu={_nct_cpu} qsl={_q}",
                flush=True,
            )
        except Exception as _e:
            print(f"TL-V7 err={_e!r}", flush=True)
        self.execute_model(out)
        self.sample_tokens(None)"""
assert OLD in src, "anchor"
if "TL-V7" not in src:
    src = src.replace(OLD, NEW)
    open(PATH, "w").write(src)
    print("TL-V7 injected")
else:
    print("already present")
