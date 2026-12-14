# Design notes

Why the lane exists, and why it is shaped the way it is. The full
debugging campaign (three redesigns, ~25 bugs) lives in `docs/bug-ledger.md`.

## The problem

vLLM's engine is single-threaded around `execute_model`. A chunked prefill
and decode steps interleave on the same SM set, so a long prompt (say 374K
tokens, ~30 s of prefill) makes every concurrent decode stream stall or
spike in time-between-tokens. Chunked prefill *bounds* the per-step cost
but decode still pays for every chunk.

ReVolta's answer: partition the GPU with **CUDA green contexts** and give
long prefills their own SM set and their own model runner. Decode and
prefill then genuinely run side by side.

## Why a second full runner (and not a second stream)

The first two iterations tried to run lane chunks through the main
runner's machinery. That collides everywhere:

- `input_buffers` / req_states are shared per-runner, not per-stream;
- MoE layers keep per-instance output slots (`_output[idx] is None` assert)
  — a decode step's async slot and a lane chunk's synchronous slot fight;
- cudagraph capture/pools assume one consumer.

So the lane gets a real `GPUModelRunner` subclass (`fork_runner.py`) on its
own thread, with:

- **borrowed KV backing** — the lane allocates KV pages from the main
  runner's `_main_kv_backing_allocator`, zero-copy;
- **a private `torch.cuda.MemPool`** — activation buffers never alias the
  main path's graph pool (this fixed the MoE fused_output race);
- **scoped model-state slots** — shared_experts' per-instance output slot
  is branched by `in_lane()` so both runners can hold outputs at once.

## Why a KV connector (P43) and not a scheduler route (P41/P42)

The lane must coexist with **prefix caching**. With a hand-rolled routing
path, lane-owned blocks and pc-managed blocks are two authorities over the
same block table: the main stream zeroes a block while the lane is writing
it, or the lane's blocks get recycled as prefix hits — outputs corrupt
stochastically (nondeterministic garbage tokens: `!ductduct...`).

Upstream vLLM PR #71544 already solved "async KV load with skip-zeroing
groups" for disaggregated prefill. The P43 port makes the lane *look like*
an async KV load:

- `PrefillLaneConnector.get_num_new_matched_tokens()` reports the whole
  prompt as pending async tokens;
- the scheduler takes its native `delay_cache_blocks` +
  `skip_zeroing_group_ids` path (lane blocks are exempt from main-path
  zeroing; the lane zeroes them itself before first use);
- `start_load_kv()` actually spawns the lane job; `get_finished()` reports
  chunks as they land, so the request resumes like any async-loaded one.

This is the architecture that passed: cold matrix (zero prefix overlap),
pc-hit, 374K needle, and concurrency — all green.

## Chunking and SM tiers

- Prompts below `min_prompt_tokens` never enter the lane (short prefills
  don't stall decode long enough to matter, and lane round-trips have
  overhead).
- Chunk boundaries align to the model's state-block size (2048 for Qwen4
  hybrid GDN / mamba checkpoint pages). `chunk_tokens_full` governs the
  wide tier; lane chunks don't consume the main path's token budget.
- `sm_tiers` picks the green-context SM count. On a 106-SM 170HX, tier 80
  leaves 26 SMs for decode — decode TBT stays at baseline while the lane
  chews prefill at ~3× real-time.

## Green contexts on sm_80

170HX granularity: minimum 4 SMs per partition, step 2. `partition.py`
builds the green-context config via the CUDA driver API and validates the
achieved SM set by reading `%smid` from a probe kernel. The lane runner's
stream is created from the green context; the main runner is untouched.

## Known costs

- The lane's private MemPool pins its activation peak (~6.4 GiB on
  Qwen4-35B-A3B). The validated serving matrix caps the KV pool
  (`--kv-cache-memory=19G`) and `--max-num-seqs=256`; without the cap the
  engine OOMs at startup (KV VMM commit / cuGraphInstantiate).
- TP>1 untested. `parallel_state` has a TP1 fast path (identity agree) —
  multi-rank green contexts are open work.
