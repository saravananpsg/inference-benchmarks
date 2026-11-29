# Inference Benchmarks: SQuAD provider-local benchmark

**Run on a Linux GPU VM at each provider, not in Colab.** The load generator and vLLM server run on the **same provisioned GPU instance**; no public endpoint is required. This is an initial provider pilot, not SLO certification. **SQuAD JSONL is mandatory: no embedded QA, DOC or DOC_QA samples are used.**

Providers: CoreWeave, Nebius, Lambda, Crusoe, RunPod, Vast.ai. Use an Ubuntu-based GPU VM with working NVIDIA drivers, Python 3.10+, sufficient disk, and GPU access.

## 1. Clone and install benchmark client

```bash
git clone https://github.com/saravananpsg/inference-benchmarks.git
cd inference-benchmarks
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
nvidia-smi
```

Set up vLLM in the **serving environment** compatible with provider GPU/driver. Prefer a **pinned container image digest** shared across providers, or a pinned vLLM version in a separate virtualenv. `vllm` must be installed separately; it is not part of the lightweight benchmark client requirements.

## 2. Freeze one dataset for every provider

Run once on your development machine, and commit the **same** `data/squad_v1_validation_500.jsonl` if permitted by its license, or put it in an access-controlled versioned artifact store. Alternatively distribute the same file to each provider via secure copy. Do not regenerate independently and assume equivalence.

```bash
python prepare_squad.py --count 500 --seed 42 --output data/squad_v1_validation_500.jsonl
sha256sum data/squad_v1_validation_500.jsonl
```

Record the SHA256 in the results manifest; confirm it matches on every provider. Never include answer fields in the prompt.

## 3. Launch model server ON the provider GPU VM

Use your pinned vLLM environment. Example CLI (review `vllm serve --help` for your installed version):

```bash
vllm serve Qwen/Qwen3-8B \
  --host 127.0.0.1 --port 8000 \
  --max-model-len 8192
```

Use the **same exact weight revision, tokenizer, quantization, prompt template and decoding settings** across providers. Qwen3 reasoning configuration can change output and latency; explicitly keep reasoning behavior consistent. Start vLLM in a separate terminal/session. Do **not** expose port 8000 publicly.

```bash
curl -s http://127.0.0.1:8000/v1/models
```

## 4. Phase 1: short QA pilot, low offered rate

```bash
python benchmark.py \
  --base-url http://127.0.0.1:8000/v1 \
  --model Qwen/Qwen3-8B \
  --provider runpod --region YOUR_REGION --gpu-sku YOUR_GPU \
  --instance-type YOUR_INSTANCE --tenancy dedicated \
  --dataset-jsonl data/squad_v1_validation_500.jsonl \
  --profiles short_qa --rates 0.2 \
  --repetitions 1 --duration 180 --max-requests 40 \
  --warmup-requests 5 --max-tokens 96 --telemetry
```

Set provider metadata to actual instance values. One 180-second run at 0.2 RPS will schedule roughly 36 requests, so tail latency is *descriptive*, not a confident P95 SLO verdict.

## 5. Phase 2: short + document QA

```bash
python benchmark.py \
  --base-url http://127.0.0.1:8000/v1 \
  --model Qwen/Qwen3-8B \
  --provider runpod --region YOUR_REGION --gpu-sku YOUR_GPU \
  --dataset-jsonl data/squad_v1_validation_500.jsonl \
  --profiles short_qa document_qa \
  --rates 0.5 1 2 --repetitions 3 \
  --duration 300 --max-requests 1000 \
  --warmup-requests 10 --max-tokens 96 --telemetry
```

Produces 18 measured runs per provider and up to 108 across 6 providers, subject to equivalence and exclusions.

## 6. Save outputs (do not commit full benchmark runs)

`results/<provider>_<timestamp>/` contains `requests.csv`, `summary.csv`, `summary.json`, `metadata.json`, telemetry JSONL and metadata checksum. Archive and move them to your benchmark registry or versioned object storage. The results folder is gitignored; raw request texts and metadata may be sensitive.

## What to validate before ranking providers

- Same model revision, tokenizer, dataset SHA256, prompt/decoding config, vLLM version, server flags, and GPU variant when comparing provider performance.
- Actual instance GPU count/tenancy, clocks/power limit, memory, driver, region, storage and host CPU; multi-GPU vs single-GPU comparisons are separate configuration classes.
- Record model boot time, exact GPU instance billed rate and minimum charge; cost must use **full instance price** and measured billing duration.
- Pilot captures client-side TTFT / E2E, TPOT only when server includes exact streamed completion-token usage; monitor token coverage. EM/F1 uses SQuAD normalized answer spans (not a general QA-quality guarantee).
- Streaming latency measured locally on provider VM excludes cross-region end-user network latency; measured GPU telemetry is local `nvidia-smi`.
- Current load-generator concurrency semaphore may delay launches under saturation; do not certify maximum throughput or SLO without validating achieved offered load, queue growth, repeatability and sample sizes.
- `document_qa` uses two additional SQuAD passages, not a calibrated 4096-token workload. Report actual prompt-token distribution before comparing.

## Troubleshooting

- `/v1/models` fails: vLLM not ready or incorrect port.
- HTTP 400 from chat/completions: check model name and chat template / streaming usage options.
- GPU not visible: check driver, container GPU permissions, `nvidia-smi`.
- Missing TPOT or output TPS: backend did not emit streamed usage token counts.
- OOM: lower model/context or use a GPU with sufficient memory; record as infeasible rather than silently changing configuration on one provider.

## Dataset-only enforcement (updated)

The benchmark **requires** `--dataset-jsonl` and fails before running or billing an experiment if the file is missing, empty, malformed, contains duplicate IDs or invalid records. The old `QA`, `DOC`, `DOC_QA` and `build_requests` demo-fallback code has been removed. Both profiles use SQuAD questions, contexts and reference answers; document QA adds a seeded selection of distractor contexts. The SQuAD dataset is **not** auto-downloaded at benchmark runtime.

Run tests before renting a GPU:

```bash
python -m unittest discover -s tests -v
python benchmark.py --model Qwen/Qwen3-8B --provider runpod  # fails as dataset is required
```

The small synthetic dataset in `tests/fixtures/sample_squad.jsonl` is only for unit tests, **not** provider benchmarking.
