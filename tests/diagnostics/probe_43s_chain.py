#!/usr/bin/env python3
"""P43S: end-to-end probe of the job chain: alloc -> meta -> load -> submit."""
PATH = "/usr/local/lib/python3.12/dist-packages/vllm/distributed/kv_transfer/kv_connector/v1/prefill_lane_connector.py"
src = open(PATH).read()
assert "P43S" not in src

# (a) update_state_after_alloc
OLD = """        if num_external_tokens == 0:
            return
        end = self._lane_end(request)"""
NEW = """        print(f"P43S alloc n={num_external_tokens}", flush=True)
        if num_external_tokens == 0:
            return
        end = self._lane_end(request)"""
assert OLD in src
src = src.replace(OLD, NEW)

# (b) build_connector_meta jobs count
OLD = """        meta = PrefillLaneMetadata(jobs=self._pending, idle=not self._busy)
        self._pending = []"""
NEW = """        meta = PrefillLaneMetadata(jobs=self._pending, idle=not self._busy)
        print(f"P43S meta jobs={len(meta.jobs)}", flush=True)
        self._pending = []"""
assert OLD in src
src = src.replace(OLD, NEW)

# (c) start_load_kv entry
OLD = """        if not self.has_connector_metadata() or self.lane is None:
            return"""
NEW = """        print(
            f"P43S load lane={'set' if self.lane else 'None'} "
            f"meta_bound={self.has_connector_metadata()}",
            flush=True,
        )
        if not self.has_connector_metadata() or self.lane is None:
            return"""
assert OLD in src
src = src.replace(OLD, NEW)

# (d) submit
OLD = """        ready = torch.cuda.Event()
        ready.record()
        for job in meta.jobs:"""
NEW = """        print(f"P43S submit n={len(meta.jobs)}", flush=True)
        ready = torch.cuda.Event()
        ready.record()
        for job in meta.jobs:"""
assert OLD in src
src = src.replace(OLD, NEW)
open(PATH, "w").write(src)
print("P43S injected")
