#!/usr/bin/env bash
set -euo pipefail
: "${PROVIDER:?set PROVIDER}"
: "${REGION:?set REGION}"
: "${GPU_SKU:?set GPU_SKU}"
MODEL="${MODEL:-Qwen/Qwen3-8B}"
python benchmark.py \
  --base-url http://127.0.0.1:8000/v1 \
  --model "$MODEL" --provider "$PROVIDER" --region "$REGION" --gpu-sku "$GPU_SKU" \
  --dataset-jsonl data/squad_v1_validation_500.jsonl \
  --profiles short_qa document_qa --rates 0.5 1 2 \
  --repetitions 3 --duration 300 --max-requests 1000 \
  --warmup-requests 10 --max-tokens 96 --telemetry
