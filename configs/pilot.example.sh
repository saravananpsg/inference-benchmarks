#!/usr/bin/env bash
set -euo pipefail
# On the provider GPU VM from benchmarks/squad directory.
# First start a pinned vLLM server on localhost:8000 and copy the frozen SQuAD JSONL here.
: "${PROVIDER:?set PROVIDER, e.g. runpod}"
: "${REGION:?set REGION, e.g. us-east}"
: "${GPU_SKU:?set GPU_SKU, e.g. H100-80GB-SXM}"
MODEL="${MODEL:-Qwen/Qwen3-8B}"
python benchmark.py \
  --base-url http://127.0.0.1:8000/v1 \
  --model "$MODEL" \
  --provider "$PROVIDER" --region "$REGION" --gpu-sku "$GPU_SKU" \
  --dataset-jsonl data/squad_v1_validation_500.jsonl \
  --profiles short_qa --rates 0.2 --repetitions 1 \
  --duration 180 --max-requests 40 --warmup-requests 5 \
  --max-tokens 96 --telemetry
