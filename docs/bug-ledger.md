# Bug ledger

Every bug hit while building the lane, in campaign order. Kept because
each one cost a debugging round; if you port this to another fork, expect
the same classes of failure. Fix scripts live in `tests/history/`,
probes in `tests/diagnostics/`.

## Phase 1 — full lane runner (P41)

| # | Bug | Fix |
|---|---|---|
| 1 | Lane activation memory leaked into util accounting | pin util for canary sizing |
| 2 | mamba blocks < max_num_seqs → KV commit OOM | seqs=32 minimum for canary |
| 3 | marlin_locks workspace assert — fork lock_workspace at capture end conflicts with PIECEWISE capture | `--enforce-eager` for canary (unrelated to lane) |
| 4 | KV pool fully reserved → startup OOM | `--kv-cache-memory` halved |
| 5 | `torch.empty(nbytes)` materializes then `set_` — double allocation | allocate `empty(0)` as pure view |
| 6 | Scheduler admitted lane blocks twice (admit + issue dedupe gap) | hook-counted assertion, dedupe |
| 7 | **Token-budget clip truncated lane chunks** — broke the promote mask. Lane tokens don't consume the main path's token budget (ReVolta semantics) | clip guarded `if lane_end is None:` |
| 8 | gpu_worker had submit/poll defined twice (second silently shadowed first) | dedupe pass with duplicate-def detector |
| 9 | Concurrent hang — execute_model returned None on no-main-work steps, poll consumed the report but never mounted it → settled signal lost | `_pending_lane_report` carry-over in gpu_worker |

## Phase 2 — shared-state isolation (P42)

| # | Bug | Fix |
|---|---|---|
| 10 | MoE runner shared buffer race — lane fused_output landed in the main path's graph-pool block (MOE-RACE probe evidence) | private `torch.cuda.MemPool` for the lane |
| 11 | shared_experts instance slot fight — decode async slot vs lane synchronous forward on the same `_output[idx]` | branch forward()/output by `in_lane()` → lane-private slot (both ends) |
| 12 | fork `lock_workspace` unconditionally re-locked at lane hook → capture stream deadlocked | `is_locked()` guard |
| 13 | dummy-weights warmup skips GDN checkpoint buffer reservation (growth assert) | explicit `get_simultaneous` before warmup |
| 14 | `scope.py` called `use_thread_local_forward_context()` bare — contextmanager never entered → lane forward polluted global context | `ExitStack.enter_context` |

## Phase 3 — prefix cache × lane (the hard one)

| # | Bug | Fix |
|---|---|---|
| 15 | Long-prompt outputs corrupt — lane chunks never advance `num_computed_tokens.gpu` (lane doesn't sample) → chunk 2+ computed positions from 0, RoPE garbage | pin nct at chunk end |
| 16 | **Prefix-cache × lane cross-stream zeroing race** — main stream zeroes blocks the lane is writing. Nondeterministic corruption; 4-arm matrix isolated it (lane+pc=FAIL always, lane+nopc=PASS) | superseded by P43 |
| 17 | mamba null-slot (id=0) zeroed as an attention block | `is_null` + running-state exclusion |
| 18 | issue-step filter dropped the zero window (order of `_get_new_block_ids_to_zero` vs `take_jobs`) | strip at the mount point |
| 19 | apply_patches anchor index drift after anchors changed | re-index + dry-run verify |

## Phase 4 — connector mode (P43, current)

| # | Bug | Fix |
|---|---|---|
| 20 | connector config whitelist rejected the new connector | whitelist entry |
| 21 | bind hook missed `finish_setup` | bind both |
| 22 | workspace lanes count still 1 | lanes = 2 |
| 23 | empty-step metadata bind crashed | guard on empty steps |
| 24 | busy-gate flipped lane-ready off on idle steps | drop the gate |
| 25 | **no-op `bind_connector_metadata` override swallowed the worker bind** | remove override |
| 26 | **TP1 agree_max via NCCL deadlocked** (single rank, collective never satisfied) | identity fast-path when world_size==1 |
| 27 | worker-side job map empty → finished never reported | worker-side job map |
| 28 | **span cap** — 374K prompt pre-allocated the whole span, pool OOM. Cap must truncate the span end; truncating the count misaligns chunks | cap end-span |

## Anti-patterns the campaign disproved

- "PASS" on repeated prompts was **prefix-cache hits**, not lane success —
  cold-matrix testing (`tests/benchmarks/needle_cold_matrix.py`: randomized
  filler, zero cross-request prefix overlap) is mandatory.
- `/v1/completions` (raw) output continuing training-corpus text is
  **template absence, not model corruption** — verify via chat API only.
- Print-probes and logger lines go to different buffers; align by time
  window, not line order.
- The per-file all-or-nothing patcher with exact-once anchors
  (`patches/apply_patches.py`) caught several of the above at apply time
  instead of runtime.
