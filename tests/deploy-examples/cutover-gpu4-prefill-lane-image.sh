#!/usr/bin/env bash
# Rebuild qwen4-vllm-ablit-gpu4 on the prefill-lane image (12-11).
# Same serving params as the current production container (read from
# docker inspect on 12-10), image swapped to localhost/vllm-sm80-prefill-lane:782.
# The lane is OFF (image default) — behavior identical to the old image.
# Rollback: bash rollback-gpu4-to-engram.sh (recreates on engram-direct:782).
set -euo pipefail

NAME=qwen4-vllm-ablit-gpu4
IMAGE=localhost/vllm-sm80-prefill-lane:782

docker rm -f "$NAME" 2>/dev/null || true

docker run -d --name "$NAME" \
  --gpus '"device=4"' \
  --shm-size 20g \
  -p 5804:5804 \
  -v /mnt/data/hq-170hx/prod/dflash2-canary/patch/model.py:/usr/local/lib/python3.12/dist-packages/vllm/models/qwen4_exp/nvidia/model.py:ro \
  -v /mnt/data/hq-170hx/prod/qwen4-sm80/qwen4.py:/usr/local/lib/python3.12/dist-packages/vllm/parser/qwen4.py:ro \
  -v /mnt/data/hq-170hx/prod/qwen4-sm80/qwen4_parser_plugin.py:/qwen4_parser_plugin.py:ro \
  -v /mnt/data/hq-170hx/prod/qwen4-sm80/hf_renderer_qwen4.py:/usr/local/lib/python3.12/dist-packages/vllm/renderers/hf.py:ro \
  -v /mnt/nvme-model/hq-models/qwen4-chat-template.jinja:/qwen4-chat-template.jinja:ro \
  -v /mnt/data/hq-170hx/prod/dflash2-canary/patch/config.py:/usr/local/lib/python3.12/dist-packages/vllm/model_executor/models/config.py:ro \
  -v /mnt/data/hq-170hx/prod/dflash2-canary/patch/qwen3_dflash2.py:/usr/local/lib/python3.12/dist-packages/vllm/model_executor/models/qwen3_dflash2.py:ro \
  -v /mnt/nvme-model/hq-models:/app/models \
  -v /mnt/data/hq-170hx/prod/qwen4-sm80/mamba_hybrid.py:/usr/local/lib/python3.12/dist-packages/vllm/v1/worker/gpu/model_states/mamba_hybrid.py:ro \
  "$IMAGE" \
  /app/models/Qwen4-35B-A3B-FP8-Abliterated-Exp \
  --host=0.0.0.0 --port=5804 \
  --served-model-name=qwen4-35b \
  --trust-remote-code \
  --tensor-parallel-size=1 \
  --gpu-memory-utilization=0.95 \
  --max-model-len=800000 \
  --chat-template=/qwen4-chat-template.jinja \
  --disable-custom-all-reduce \
  --speculative-config '{"method":"dflash","model":"/app/models/Qwen4-35B-A3B-Dflash2-FP8","num_speculative_tokens":3}' \
  --enable-auto-tool-choice \
  --tool-call-parser qwen4 \
  --reasoning-parser qwen4 \
  --reasoning-parser-plugin /qwen4_parser_plugin.py \
  --reasoning-effort-map '{"minimal":"low","medium":"high","max":"xhigh"}' \
  --override-generation-config '{"skip_special_tokens": false}' \
  --enable-prompt-tokens-details \
  --compilation-config '{"mode":"VLLM_COMPILE","cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --engram-config '{"disk_offload": true}' \
  --prefill-lane-config '{"enabled": true, "sm_tiers": [80], "chunk_tokens": 2048, "chunk_tokens_full": 8192, "main_step_tokens": 2048, "min_prompt_tokens": 4096}'

echo "gpu4 production rebuilt on $IMAGE (lane ON): $NAME on :5804"
