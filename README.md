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

Use the **same exact weight revision, tokenizer, quantization, prompt template and decoding settings** across providers. Qwen3 reasoning configuration can change output and latency; use `--thinking off` for a consistent extractive-answer run or `--thinking on` only for a separately labeled reasoning experiment. Start vLLM in a separate terminal/session. Do **not** expose port 8000 publicly.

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
  --model-revision YOUR_MODEL_REVISION --runtime-version YOUR_VLLM_VERSION \
  --thinking off --hourly-cost YOUR_INSTANCE_RATE_USD \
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
  --model-revision YOUR_MODEL_REVISION --runtime-version YOUR_VLLM_VERSION \
  --thinking off --hourly-cost YOUR_INSTANCE_RATE_USD \
  --dataset-jsonl data/squad_v1_validation_500.jsonl \
  --profiles short_qa document_qa \
  --rates 0.5 1 2 --repetitions 3 \
  --duration 300 --max-requests 1000 \
  --warmup-requests 10 --max-tokens 96 --telemetry
```

Produces 18 measured runs per provider and up to 108 across 6 providers, subject to equivalence and exclusions.

### RunPod L40S example

Use this on a RunPod instance with a single NVIDIA L40S GPU. Replace every `YOUR_*` value with the actual deployment metadata.

```bash
python benchmark.py \
  --base-url http://127.0.0.1:8000/v1 \
  --model Qwen/Qwen3-8B \
  --model-revision YOUR_MODEL_REVISION \
  --runtime vllm \
  --runtime-version YOUR_VLLM_VERSION \
  --thinking off \
  --provider runpod \
  --region YOUR_RUNPOD_REGION \
  --gpu-sku L40S \
  --gpu-count 1 \
  --instance-type YOUR_RUNPOD_INSTANCE_TYPE \
  --tenancy dedicated \
  --hourly-cost YOUR_ACTUAL_INSTANCE_RATE_USD \
  --dataset-jsonl data/squad_v1_validation_500.jsonl \
  --profiles short_qa document_qa \
  --rates 0.5 1 2 \
  --repetitions 3 \
  --duration 300 \
  --max-requests 1000 \
  --warmup-requests 10 \
  --max-tokens 96 \
  --max-inflight 16 \
  --timeout 120 \
  --telemetry \
  --output-dir results
```

For a pilot with only a few requests, replace the profile/load/repetition matrix with `--profiles short_qa --rates 0.2 --repetitions 1 --duration 180 --max-requests 40 --warmup-requests 5`. Omit `--hourly-cost` when the billed instance rate is unknown; do not represent unknown pricing as `$0`.

## 6. Save and analyze outputs

`results/<provider>_<timestamp>/` contains `requests.csv`, `summary.csv`, `summary.json`, `metadata.json`, one frozen manifest per profile, telemetry JSONL, and a metadata checksum. The runner uses protocol `aicomputepilot-squad-v0.3`.

Raw benchmark results are not automatically excluded by `.gitignore`. Commit only results you intend to publish and review licensing, answer text, and metadata sensitivity before adding them. Archive private runs in a benchmark registry or versioned object storage.

After adding result folders, run all code cells in `notebooks/analyse_results.ipynb`. The notebook auto-discovers folders with `metadata.json` and `requests.csv`, separates profile/load/repetition rows, applies the comparability gate, and exports CSV summaries under `outputs/`.

## What to validate before ranking providers

- Same model revision, tokenizer, dataset SHA256, prompt/decoding config, vLLM version, server flags, and GPU variant when comparing provider performance.
- Actual instance GPU count/tenancy, clocks/power limit, memory, driver, region, storage and host CPU; multi-GPU vs single-GPU comparisons are separate configuration classes.
- Record model boot time, exact GPU instance billed rate and minimum charge; cost must use **full instance price** and measured billing duration.
- Pilot captures client-side TTFT / E2E, TPOT only when server includes exact streamed completion-token usage; monitor token coverage. EM/F1 is calculated only for normally completed responses (`finish_reason=stop`) and uses SQuAD normalized answer spans (not a general QA-quality guarantee). Truncated and reasoning-tagged responses are reported separately and excluded from normal-completion quality metrics.
- Streaming latency measured locally on provider VM excludes cross-region end-user network latency; measured GPU telemetry is local `nvidia-smi`.
- Current load-generator concurrency semaphore may delay launches under saturation; do not certify maximum throughput or SLO without validating achieved offered load, queue growth, repeatability and sample sizes.
- `document_qa` uses the configured number of additional SQuAD passages, not a calibrated 4096-token workload. Report actual prompt-token distribution before comparing.
- Prompts are frozen once per profile and reused across RPS levels and repetitions. The run writes `<profile>_manifest.json` for auditability.

## Troubleshooting

- `/v1/models` fails: vLLM not ready or incorrect port.
- HTTP 400 from chat/completions: check model name and chat template / streaming usage options.
- GPU not visible: check driver, container GPU permissions, `nvidia-smi`.
- Missing TPOT or output TPS: backend did not emit streamed usage token counts.
- OOM: lower model/context or use a GPU with sufficient memory; record as infeasible rather than silently changing configuration on one provider.
- Unknown pricing: omit `--hourly-cost` rather than passing `$0`; zero is not a safe representation of an unknown instance rate.
- Failed warm-up or exact model preflight: the runner exits before measured runs begin; fix serving configuration before retrying.

## Dataset-only enforcement (updated)

The benchmark **requires** `--dataset-jsonl` and fails before running or billing an experiment if the file is missing, empty, malformed, contains duplicate IDs or invalid records. The old `QA`, `DOC`, `DOC_QA` and `build_requests` demo-fallback code has been removed. Both profiles use SQuAD questions, contexts and reference answers; document QA adds a seeded selection of distractor contexts. The SQuAD dataset is **not** auto-downloaded at benchmark runtime.

Run tests before renting a GPU:

```bash
python -m unittest discover -s tests -v
python benchmark.py --dataset-jsonl tests/fixtures/sample_squad.jsonl --provider runpod --region unknown --gpu-sku unknown  # smoke-test setup; no benchmark server is required for argument validation
```

The small synthetic dataset in `tests/fixtures/sample_squad.jsonl` is only for unit tests, **not** provider benchmarking.
