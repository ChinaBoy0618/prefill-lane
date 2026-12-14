#!/usr/bin/env python3
"""Phase-3 probe: start a dummy-weights engine with the lane enabled.

Runs the full init chain (LaneModelRunner construction, load_model adopt,
initialize_kv_cache borrow, restricted-tier warm-ups, freeze) at tiny
memory, then serves one tiny request and exits. Goal: prove the lane
runner path executes; not a performance test.
"""
import json
import subprocess
import sys

cmd = [
    "/usr/local/bin/vllm", "serve", "/app/models/Qwen4-35B-A3B-FP8-Abliterated-Exp",
    "--host=0.0.0.0", "--port=5819", "--served-model-name=qwen4-35b",
    "--trust-remote-code", "--tensor-parallel-size=1",
    "--kv-cache-memory=17825794048", "--max-num-seqs=32", "--max-model-len=32768",
    "--load-format", "dummy",
    "--disable-custom-all-reduce",
    "--enforce-eager",
    "--speculative-config", json.dumps({
        "method": "dflash",
        "model": "/app/models/Qwen4-35B-A3B-Dflash2-FP8",
        "num_speculative_tokens": 3,
    }),
    "--compilation-config", json.dumps({"mode": "NONE"}),
    "--engram-config", json.dumps({"disk_offload": True}),
    "--prefill-lane-config", json.dumps({
        "enabled": True,
        "sm_tiers": [80],
        "chunk_tokens": 2048,
        "chunk_tokens_full": 8192,
        "main_step_tokens": 2048,
        "min_prompt_tokens": 4096,
    }),
]
sys.exit(subprocess.call(cmd))
