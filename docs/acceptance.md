# Acceptance matrix

What "the lane works" means, and the runs that demonstrated it. Hardware:
2x NVIDIA CMP 170HX (sm_80, 106/120 SM), Qwen4-35B-A3B-FP8 + DFlash2
speculative decoding (nspec=3), prefix caching ON, vLLM fork base
0.34.0rc1.dev897+g9c1d45c21.

Each row ran against a live engine on port :5804/:5805 (per-GPU) or the
canary :5809. Scripts referenced here are in `tests/`.

| # | Test | Script | Criterion | Result |
|---|---|---|---|---|
| 1 | Package import smoke | tests/smoke_lane_pkg.py | imports resolve | PASS |
| 2 | Full-engine smoke | tests/smoke_full.py | 200 OK, sane output | PASS |
| 3 | Cold short prompts (200/800/1500) | tests/benchmarks/needle_cold_matrix.py | no corruption, zero prefix overlap | PASS |
| 4 | Prefix-cache-hit prompt | cold matrix variant with shared prefix | no corruption | PASS |
| 5 | 374K-token needle-in-haystack (3 secrets, 10/50/90% depth) | tests/benchmarks/needle_bisect.py, needle_per_engine.py | 3/3 secrets retrieved | PASS (31.2 s vs 32.4 s baseline) |
| 6 | Long-prompt lane engagement | tests/fire_lane_request.py | lane admits job, chunks > 1 | PASS (16 chunks, 9.78 s lane time) |
| 7 | Concurrency: 1 long prefill + 24 decode | tests/benchmarks/ab_concurrent.py | decode TBT <= 1.1x baseline during prefill | PASS (med 0.58 s, x1.0 of baseline) |
| 8 | A/B lane ON vs OFF, single stream | tests/benchmarks/ab_canary.py | TTFT parity | PASS (1.75 s vs 1.77 s) |
| 9 | Soak | 21 h production traffic | no engine errors, no corruption | PASS |

## Cold-matrix discipline

Rows 3-5 use needle_cold_matrix.py, which randomizes filler text so no
two requests share a prefix. Earlier acceptance rounds passed on repeated
prompts that were actually served by the prefix cache - the lane never
ran. Any lane acceptance test must be cold, or it proves nothing.

## Reproducing

The engine must be up with the lane enabled (see README / tests/deploy-examples/).
Ports and endpoints are constants at the top of each script; the scripts
were written against this deployment (chat template, DFlash2 drafter) and
assume an OpenAI-compatible /v1/chat/completions endpoint.
