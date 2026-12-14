# prefill-lane

**Concurrent prefill and decode on commodity GPUs — no second GPU, no Megatron, no speculative-decode trickery.**

`prefill-lane` is a port of the ReVolta prefill-lane architecture to the [canoziia/vllm-sm80](https://github.com/canoziia/vllm-sm80) fork of vLLM, developed and validated on **NVIDIA CMP 170HX** mining cards (sm_80, 80 GB, 106–122 SMs) serving **Qwen4-35B-A3B (FP8)**.

A long prompt normally blocks the decode path: while the engine chews through a 374K-token prefill, every concurrent request stalls. `prefill-lane` partitions the GPU's SMs with CUDA green contexts and runs long-prompt prefill on a **second model runner on a side thread**, so decode keeps producing tokens while prefill proceeds in parallel — same GPU, disjoint SM sets.

## Results (validated on 760-box, 2× CMP 170HX)

| Scenario | Baseline (lane OFF) | With prefill-lane |
|---|---|---|
| 374K-token needle-in-haystack prefill | 32.4 s | **31.2 s** (16 chunks on lane, 9.78 s lane time) |
| 24K prompt TTFT, single stream | 1.77 s | 1.75 s (±1%) |
| Concurrent: 1 long prefill + 24 decode streams | decode stalls | **decode median TBT unchanged (x1.0)** |
| Prefix caching × lane | incompatible (both break) | **coexist** |

The headline is the third row: with the lane, a 9–10 second long prefill no longer freezes every other request on the machine. Decode time-between-tokens stays at baseline while the prefill completes.

## How it works

```
                 ┌────────────────────────────────────────────┐
                 │                CUDA GPU (sm_80)             │
                 │  ┌──────────────────┐  ┌─────────────────┐ │
   decode ────▶  │  │  main runner     │  │  lane runner    │ │
   (all sizes)   │  │  ~all SMs        │  │  green ctx SMs  │ │
                 │  └──────────────────┘  └─────────────────┘ │
   long prefill ─┼────────────────────▶│                      │
                 └────────────────────────────────────────────┘
```

1. **SM partitioning** (`src/v1/lane/partition.py`): CUDA green contexts carve the GPU into two disjoint SM sets at 170HX granularity (min 4, step 2). The lane gets a fixed tier (e.g. 80 SMs out of 106).
2. **Second runner** (`src/v1/lane/fork_runner.py`): a real `GPUModelRunner` subclass on a side thread, borrowing the main runner's KV backing allocator (zero-copy), with its own `torch.cuda.MemPool` so activation buffers never collide with the main path (§MoE race fix).
3. **Lane as a KV connector** (`src/distributed/kv_transfer/kv_connector/v1/prefill_lane_connector.py`): the lane rides vLLM's native async-KV-load path (upstream PR #71544 semantics) instead of a hand-rolled scheduler route — this is what makes prefix caching coexist with the lane.
4. **Zeroing handshake**: lane-owned blocks are stripped from the main path's zero list and zeroed by the lane itself (`LaneJob.zero_block_ids`), eliminating the cross-stream zeroing race that corrupted outputs in earlier iterations.

Full design rationale, the bug ledger (9 porting bugs + the MoE buffer race + the zeroing race), and the acceptance matrix live in `docs/`.

## Repository layout

```
src/                     New Python modules, laid out to overlay the vLLM tree
  config/lane.py             PrefillLaneConfig (engine args)
  v1/lane/                   The lane itself
    partition.py                 CUDA green-context SM partitioning
    fork_runner.py               Second GPUModelRunner (KV backing zero-copy)
    runtime.py                   Lane thread + job loop
    jobs.py                      Scheduler↔lane messages
    scope.py                     Lane↔shared-model-state isolation surface
    prefill.py                   Lane lifecycle (thread spawn, model load)
  v1/core/sched/lane.py      Scheduler-side state machine (connector mode)
  distributed/kv_transfer/.../prefill_lane_connector.py
                             Lane as async KV load (PR #71544 semantics)
  distributed/device_communicators/peer_copy.py
                             Non-blocking collectives (no kernel waits on a peer)

patches/                 Semantic patches to existing vLLM files (anchor-based)
  apply_patches.py           All-or-nothing, idempotent, exact-once anchor patcher
  *_patch_data.py            (old, new) anchor pairs per file
  forward-context-threadlocal.patch
                             Forward context must be thread-local (lane thread)

docker/                  Dockerfile overlaying src/+patches/ onto the base image
tests/                   Everything we ran, kept for reproducibility
  build/                     Image builds (784 = P43 connector mode, current)
  benchmarks/                Needle-in-haystack (incl. cold-matrix), A/B concurrency
  diagnostics/               The probe suite that localized every bug
  deploy-examples/           Production cutover / canary launch scripts (site-specific)
  history/                   Point-in-time fix scripts from the debugging campaign
  smoke_full.py, smoke_lane_pkg.py, test_repo.py
fork-ref/                Reference copies of fork files the lane interacts with
```

## Requirements

- Linux, NVIDIA driver ≥ 550, CUDA 12.x
- An sm_80 GPU (A100, A800, CMP 170HX, …). Green-context SM granularity: min 4, step 2.
- The **canoziia/vllm-sm80** fork (vLLM 0.34.0rc1.dev897+g9c1d45c21 base), or any vLLM tree close enough that all patch anchors match — `apply_patches.py` verifies this and refuses to touch anything on mismatch.
- Prefix caching is optional but supported (that was the hard part).

## Install

The lane is an overlay: pure-Python files copied over the vLLM tree plus anchor patches applied to existing files. No compilation.

```bash
# 1. Overlay the new modules onto the installed vLLM tree
#    (inside a container based on canoziia/vllm-sm80, adjust VLLM_DIR for your layout)
export VLLM_DIR=/usr/local/lib/python3.12/dist-packages/vllm
cp -r src/* "$VLLM_DIR"/

# 2. Apply the semantic patches (all-or-nothing; safe to re-run)
python3 patches/apply_patches.py

# 3. Smoke-check the import graph
python3 -c "import vllm.v1.lane.prefill, vllm.config; print('lane overlay OK')"
```

Docker equivalent — see `docker/Dockerfile.prefill-lane`:

```bash
tar czf lane-src.tar.gz -C src .
docker build -t localhost/vllm-prefill-lane:latest -f docker/Dockerfile.prefill-lane .
```

## Usage

The lane is OFF by default. Enable it per engine:

```bash
vllm serve /path/to/model \
  --kv-transfer-config '{"kv_connector":"PrefillLaneConnector","kv_role":"kv_both"}' \
  --prefill-lane-config '{"enabled": true, "sm_tiers": [80], "chunk_tokens": 2048, "chunk_tokens_full": 8192, "main_step_tokens": 2048, "min_prompt_tokens": 4096}'
```

- `sm_tiers`: green-context SM count the lane may use (170HX: 106 available → tier 80 leaves headroom for decode).
- `min_prompt_tokens`: prompts shorter than this never enter the lane (short prefills are cheap; the lane's value is overlap).
- `chunk_tokens` / `chunk_tokens_full`: prefill chunking inside the lane. Actual chunk boundaries align to the model's state-block size (2048 for Qwen4 hybrid GDN).

Verify it engaged: send a prompt > `min_prompt_tokens` and watch the engine log for lane job admission, or run `tests/benchmarks/ab_concurrent.py` — it fails if decode TBT degrades while a long prefill is in flight.

## Status & limitations

- **Validated**: TP=1, Qwen4-35B-A3B-FP8 + DFlash2 speculative decoding, prefix caching on, 200–800-token and 374K-token prompts, 1-long+24-decode concurrency, 21 h soak.
- **TP>1**: untested. The lane partitions SMs on one GPU; TP4 would need per-rank green contexts (the code has a TP1 fast path that bypasses NCCL agree — porting is open work).
- **Known cost**: the lane's private MemPool pins its activation peak (~6.4 GiB on Qwen4-35B); size `--kv-cache-memory`/`--max-num-seqs` accordingly (see `tests/deploy-examples/` for the validated matrix).
- sm_70/sm_90 ReVolta features (FP8 tiers, Host KV hot-pool share, cuda-graphed full tier) are **not ported**.

## Provenance

- Architecture: **ReVolta** — prefill lanes via CUDA green contexts (the ported files carry SPDX headers from its Apache-2.0 sources; see `NOTICE`).
- Base: [canoziia/vllm-sm80](https://github.com/canoziia/vllm-sm80) × [vllm-project/vllm](https://github.com/vllm-project/vllm) @ 9c1d45c21.
- Async-KV-load semantics: upstream vLLM PR #71544.
- Developed on a 2× CMP 170HX production box ("760"), 2026-12-10 → 12-14.

## License

Apache-2.0. `src/config/lane.py` and parts of `src/v1/lane/` are trimmed from ReVolta's Apache-2.0 code; see `NOTICE`.
