#!/usr/bin/env python3
"""Portable OpenAI-compatible chat-completions streaming benchmark.

Metrics: client-side TTFT, request-level TPOT (only if streamed usage reports exact
output tokens), E2E, success/error rate, completed RPS, output-token throughput.
Also reports SQuAD normalized Exact Match and token F1; these do not replace broader quality evaluation.
"""
import argparse, asyncio, csv, hashlib, json, math, os, random, re, string, subprocess, time
from datetime import datetime, timezone
from pathlib import Path
import httpx

PROTOCOL = 'aicomputepilot-squad-v0.3'

def squad_normalize(s):
    s = s.lower()
    s = ''.join(ch for ch in s if ch not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return ' '.join(s.split())

def squad_scores(prediction, references):
    """SQuAD exact match and token F1 against multiple ground-truth aliases."""
    from collections import Counter
    refs = references or ['']
    pred_tokens = squad_normalize(prediction).split()
    def one(ref):
        ref_tokens = squad_normalize(ref).split()
        em = float(pred_tokens == ref_tokens)
        overlap = sum((Counter(pred_tokens) & Counter(ref_tokens)).values())
        if not pred_tokens or not ref_tokens:
            f1 = float(not pred_tokens and not ref_tokens)
        else:
            precision=overlap/len(pred_tokens)
            recall=overlap/len(ref_tokens)
            f1=2*precision*recall/(precision+recall) if precision+recall else 0.
        return em,f1
    scored=[one(r) for r in refs]
    return max(x[0] for x in scored),max(x[1] for x in scored)

def load_squad_dataset(path):
    """Load and validate SQuAD JSONL. Never fall back to synthetic prompts."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f'SQuAD dataset missing: {source}. Run prepare_squad.py first.')
    records = []
    for number, line in enumerate(source.read_text(encoding='utf-8').splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f'Invalid JSON on line {number}: {exc}') from exc
        required = ('id', 'question', 'context', 'answers')
        if any(k not in row for k in required):
            raise ValueError(f'SQuAD row {number} missing required keys: {required}')
        answers = row['answers']
        # Accept prepared JSONL answers as a list; also support original HF SQuAD shape.
        if isinstance(answers, dict):
            answers = answers.get('text')
        if not isinstance(answers, list) or not answers or not all(isinstance(x, str) and x.strip() for x in answers):
            raise ValueError(f'SQuAD row {number} has invalid answer references')
        if not all(isinstance(row[k], str) and row[k].strip() for k in ('id','question','context')):
            raise ValueError(f'SQuAD row {number} has empty/nonstring id, question or context')
        records.append({**row, 'answers': answers})
    if not records:
        raise ValueError(f'SQuAD dataset contains no examples: {source}')
    if len({r['id'] for r in records}) != len(records):
        raise ValueError('SQuAD dataset has duplicate example IDs')
    return records


def load_squad_requests(dataset, profile, count, seed, document_distractors=2):
    """Create repeatable workload prompts exclusively from the supplied SQuAD rows."""
    if profile not in ('short_qa', 'document_qa'):
        raise ValueError(f'Unknown profile: {profile}')
    if document_distractors < 0:
        raise ValueError('document_distractors must be nonnegative')
    if profile == 'document_qa' and len(dataset) <= document_distractors:
        raise ValueError('Not enough distinct SQuAD contexts for requested distractors')
    rng = random.Random(seed)
    out = []
    for i in range(count):
        index = i % len(dataset)
        entry = dataset[index]
        contexts = [entry['context']]
        if profile == 'document_qa' and document_distractors:
            others = [j for j in range(len(dataset)) if j != index]
            # Fixed order and fixed seed give identical context selection on every provider.
            contexts.extend(dataset[j]['context'] for j in rng.sample(others, k=document_distractors))
        context = '\n\n--- Additional document ---\n'.join(contexts)
        prompt = ('Answer the question using only the supplied context. '
                  'Return only the shortest answer span. If unanswerable, return \"unanswerable\".\n'
                  f'Context:\n{context}\n\nQuestion: {entry["question"]}\nAnswer:')
        out.append({'id':f'{entry["id"]}:{i}', 'prompt':prompt,
                    'reference_answer':entry['answers'][0],
                    'reference_answers':entry['answers']})
    return out

def percentile(values, q):
    if not values: return None
    a = sorted(values); pos = (len(a)-1)*q/100; lo = int(pos); hi = min(lo+1,len(a)-1)
    return a[lo] + (a[hi]-a[lo])*(pos-lo)

async def request_one(client, semaphore, endpoint, token, model, item, max_tokens, timeout_s, base_time, rep_id, profile, rate, thinking, scheduled_at=None):
    dispatched_at=time.perf_counter()
    async with semaphore:
        start = time.perf_counter()
        row = {'run_id':rep_id,'profile':profile,'offered_rps':rate,'request_id':item['id'],
               'request_start_offset_s':round(start-base_time,4),
               'scheduled_offset_s':round((scheduled_at-base_time),4) if scheduled_at is not None else None,
               'dispatch_offset_s':None,'client_queue_ms':None,'scheduler_lag_ms':None,
               'transport_ok':False,'generation_complete':False,'truncated':False,
               'reasoning_detected':False,'ok':False,
               'ttft_ms':None,'tpot_ms':None,'e2e_ms':None,'arrival_e2e_ms':None,
               'output_tokens':None,'input_tokens':None,'finish_reason':None,
               'error':None,'answer_text':'','reference_answer':item['reference_answer'],
               'qa_em':None,'qa_f1':None}
        if scheduled_at is not None:
            row['scheduler_lag_ms']=round(max(0,(dispatched_at-scheduled_at)*1000),3)
        row['dispatch_offset_s']=round((start-base_time),4)
        row['client_queue_ms']=round((start-dispatched_at)*1000,3)
        payload = {'model':model,'messages':[{'role':'user','content':item['prompt']}],
                   'temperature':0,'max_tokens':max_tokens,'stream':True,
                   'stream_options':{'include_usage':True}}
        if thinking == 'off':
            payload['chat_template_kwargs']={'enable_thinking':False}
        elif thinking == 'on':
            payload['chat_template_kwargs']={'enable_thinking':True}
        try:
            first = None; chunks = []; usage = None; finish_reason = None; completed_stream=False
            async with client.stream('POST',endpoint, json=payload,
                                     headers={'Authorization':f'Bearer {token}'},
                                     timeout=timeout_s) as res:
                res.raise_for_status()
                async for line in res.aiter_lines():
                    if not line.startswith('data:'): continue
                    data=line[5:].strip()
                    if data == '[DONE]':
                        completed_stream=True
                        break
                    try:
                        obj=json.loads(data)
                    except json.JSONDecodeError as exc:
                        raise ValueError(f'Invalid streamed JSON event: {data[:100]}') from exc
                    if obj.get('error'):
                        raise RuntimeError(str(obj['error'])[:200])
                    if obj.get('usage'): usage=obj['usage']
                    for choice in obj.get('choices',[]):
                        delta=choice.get('delta') or {}
                        text=delta.get('content')
                        if delta.get('reasoning_content') or delta.get('reasoning'):
                            row['reasoning_detected']=True
                        if text:
                            if first is None: first=time.perf_counter()
                            chunks.append(text)
                        if choice.get('finish_reason'): finish_reason=choice['finish_reason']
            end=time.perf_counter()
            row['e2e_ms']=round((end-start)*1000,3)
            row['ttft_ms']=round((first-start)*1000,3) if first is not None else None
            if usage:
                row['output_tokens']=usage.get('completion_tokens')
                row['input_tokens']=usage.get('prompt_tokens')
            row['answer_text']=''.join(chunks)
            row['reasoning_detected']=row['reasoning_detected'] or '<think>' in row['answer_text'] or '</think>' in row['answer_text']
            row['finish_reason']=finish_reason
            row['truncated']=finish_reason=='length'
            row['transport_ok']=bool(chunks) and first is not None and completed_stream
            row['generation_complete']=row['transport_ok'] and finish_reason=='stop'
            if row['generation_complete'] and 'reference_answers' in item:
                row['qa_em'], row['qa_f1'] = squad_scores(row['answer_text'], item['reference_answers'])
            row['ok']=row['transport_ok']
            if row['ok'] and isinstance(row['output_tokens'],int) and row['output_tokens']>1:
                row['tpot_ms']=round((end-first)*1000/(row['output_tokens']-1),3)
            if scheduled_at is not None:
                row['arrival_e2e_ms']=round((end-scheduled_at)*1000,3)
            if not row['transport_ok']: row['error']='incomplete_or_empty_stream'
        except Exception as exc:
            row['e2e_ms']=round((time.perf_counter()-start)*1000,3)
            row['error']=f'{type(exc).__name__}: {str(exc)[:220]}'
        return row

async def telemetry_sampler(path, stop_event, interval):
    fields='timestamp,name,uuid,memory.total,memory.used,utilization.gpu,utilization.memory,power.draw,power.limit,temperature.gpu'
    with open(path,'w',encoding='utf8') as f:
        while not stop_event.is_set():
            try:
                cmd=['nvidia-smi',f'--query-gpu={fields}','--format=csv,noheader,nounits']
                p=subprocess.run(cmd,capture_output=True,text=True,timeout=5)
                if p.returncode==0:
                    for line in p.stdout.splitlines():
                        f.write(json.dumps({'sampled_at':datetime.now(timezone.utc).isoformat(),
                                            'gpu':line})+'\n')
                    f.flush()
            except (FileNotFoundError, subprocess.TimeoutExpired): pass
            try: await asyncio.wait_for(stop_event.wait(),timeout=interval)
            except asyncio.TimeoutError: pass

async def execute(args):
    dataset = load_squad_dataset(args.dataset_jsonl)
    target=Path(args.output_dir); target.mkdir(parents=True,exist_ok=True)
    run_label=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    root=target/f'{args.provider}_{run_label}'; root.mkdir(exist_ok=True)
    endpoint=args.base_url.rstrip('/')+'/chat/completions' if args.base_url.rstrip('/').endswith('/v1') else args.base_url.rstrip('/')+'/v1/chat/completions'
    metadata={'started_utc':datetime.now(timezone.utc).isoformat(),
              'provider':args.provider,'region':args.region,'instance_type':args.instance_type,
              'gpu_sku':args.gpu_sku,'gpu_count':args.gpu_count,'tenancy':args.tenancy,
              'hourly_instance_cost_usd':args.hourly_cost,'model':args.model,
              'model_revision':args.model_revision,'runtime':args.runtime,
              'runtime_version':args.runtime_version,'thinking':args.thinking,'client_endpoint':args.base_url,
              'protocol':PROTOCOL,'seed':args.seed,'profiles':args.profiles,
              'rates':args.rates,'repetitions':args.repetitions,'duration_s':args.duration,
              'max_requests':args.max_requests,'max_tokens':args.max_tokens,
              'max_inflight':args.max_inflight,'warmup_requests':args.warmup_requests,
              'document_distractor_count':args.distractor_count,
              'traffic_arrivals':'Poisson process','cache_policy':'server default; must standardize externally',
              'quality_note':'EM/F1 over normally completed outputs; truncated output excluded',
              'dataset_path': args.dataset_jsonl,
              'dataset_sha256': hashlib.sha256(Path(args.dataset_jsonl).read_bytes()).hexdigest(),
              'dataset_examples':len(dataset)}
    try:
        p=subprocess.run(['nvidia-smi','--query-gpu=name,memory.total,driver_version,power.limit','--format=csv,noheader'],capture_output=True,text=True,timeout=5)
        metadata['local_gpu_info']=p.stdout.strip() if p.returncode==0 else None
    except Exception: metadata['local_gpu_info']=None
    (root/'metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf8')
    summaries=[]; all_rows=[]
    headers={'Authorization':f'Bearer {args.api_key}'}
    async with httpx.AsyncClient(limits=httpx.Limits(max_connections=args.max_inflight+5),headers=headers) as client:
        # Probe endpoint before beginning charged benchmark runs.
        models_url=args.base_url.rstrip('/')+'/models' if args.base_url.rstrip('/').endswith('/v1') else args.base_url.rstrip('/')+'/v1/models'
        try:
            response=await client.get(models_url,timeout=20)
            response.raise_for_status()
            model_names=[m.get('id') for m in response.json().get('data',[])]
            if args.model not in model_names:
                raise RuntimeError(f'Model {args.model} not offered by endpoint: {model_names}')
            print(f'Model endpoint: HTTP {response.status_code}; model verified')
        except Exception as exc:
            raise RuntimeError(f'Preflight failed: {exc}') from exc
        for profile in args.profiles:
            manifest=load_squad_requests(dataset,profile,args.max_requests+args.warmup_requests,
                                         args.seed,args.distractor_count)
            (root/f'{profile}_manifest.json').write_text(
                json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf8')
            for rate in args.rates:
                for rep in range(args.repetitions):
                    rid=f'{run_label}-{profile}-rps{rate}-rep{rep+1}'
                    seed=args.seed+(rep+1)*100003+int(rate*1000)
                    sem=asyncio.Semaphore(args.max_inflight)
                    # Warm-up sequentially, excluded from measurements.
                    for w in range(args.warmup_requests):
                        warmup_row=await request_one(client,sem,endpoint,args.api_key,args.model,
                            manifest[w],args.max_tokens,args.timeout,time.perf_counter(),rid,profile,rate,args.thinking)
                        if not warmup_row['transport_ok']:
                            raise RuntimeError(f'Warm-up request failed for {rid}: {warmup_row["error"]}')
                    stop=asyncio.Event()
                    sampler=asyncio.create_task(telemetry_sampler(root/f'{rid}_gpu.jsonl',stop,args.telemetry_interval)) if args.telemetry else None
                    rng=random.Random(seed)
                    t0=time.perf_counter(); tasks=[]; schedule=0.0; launched=0
                    # Open-loop offered arrivals, bounded by max_inflight to prevent client meltdown.
                    while launched<args.max_requests:
                        schedule += rng.expovariate(rate)
                        if schedule>args.duration: break
                        await asyncio.sleep(max(0,t0+schedule-time.perf_counter()))
                        tasks.append(asyncio.create_task(request_one(client,sem,endpoint,args.api_key,args.model,
                            manifest[args.warmup_requests+launched],args.max_tokens,args.timeout,t0,rid,profile,rate,
                            args.thinking,t0+schedule)))
                        launched+=1
                    rows=await asyncio.gather(*tasks) if tasks else []
                    elapsed=time.perf_counter()-t0
                    if sampler:
                        stop.set(); await sampler
                    all_rows+=rows; successful=[r for r in rows if r['ok']]
                    failures=len(rows)-len(successful)
                    tok=[r['output_tokens'] for r in successful if isinstance(r['output_tokens'],int)]
                    token_coverage=len(tok)/max(1,len(successful))
                    tpot=[r['tpot_ms'] for r in successful if r['tpot_ms'] is not None]
                    complete=[r for r in successful if r['generation_complete']]
                    summ={'run_id':rid,'profile':profile,'offered_rps':rate,'repetition':rep+1,
                          'scheduled_requests':launched,'successes':len(successful),'transport_successes':len(successful),
                          'generation_completions':len(complete),'truncated_responses':sum(r['truncated'] for r in successful),
                          'reasoning_responses':sum(r['reasoning_detected'] for r in successful),'failures':failures,
                          'error_rate':failures/max(1,launched),'elapsed_s':round(elapsed,3),
                          'achieved_rps':round(len(successful)/max(.001,elapsed),4),
                          'p50_ttft_ms':percentile([r['ttft_ms'] for r in successful if r['ttft_ms'] is not None],50),
                          'p95_ttft_ms':percentile([r['ttft_ms'] for r in successful if r['ttft_ms'] is not None],95),
                          'p50_tpot_ms':percentile(tpot,50),'p95_tpot_ms':percentile(tpot,95),
                          'p95_e2e_ms':percentile([r['e2e_ms'] for r in successful],95),
                          'p95_arrival_e2e_ms':percentile([r['arrival_e2e_ms'] for r in successful if r['arrival_e2e_ms'] is not None],95),
                          'p95_client_queue_ms':percentile([r['client_queue_ms'] for r in successful if r['client_queue_ms'] is not None],95),
                          'p95_scheduler_lag_ms':percentile([r['scheduler_lag_ms'] for r in successful if r['scheduler_lag_ms'] is not None],95),
                          'launch_rps':round(launched/max(args.duration,0.001),4),
                          'p50_input_tokens':percentile([r['input_tokens'] for r in successful if isinstance(r['input_tokens'],int)],50),
                          'p95_input_tokens':percentile([r['input_tokens'] for r in successful if isinstance(r['input_tokens'],int)],95),
                          'p50_output_tokens':percentile([r['output_tokens'] for r in successful if isinstance(r['output_tokens'],int)],50),
                          'p95_output_tokens':percentile([r['output_tokens'] for r in successful if isinstance(r['output_tokens'],int)],95),
                          'output_tokens_total_known':sum(tok),'token_count_coverage':round(token_coverage,3),
                          'qa_exact_match_pct':round(100*sum(r.get('qa_em',0) for r in complete)/len(complete),2) if complete else None,
                          'qa_token_f1_pct':round(100*sum(r.get('qa_f1',0) for r in complete)/len(complete),2) if complete else None,
                          'qa_scored_count':len(complete),
                          'output_tokens_per_s':round(sum(tok)/max(.001,elapsed),4) if token_coverage==1 and tok else None,
                          'validity_warnings':'; '.join(x for x,check in [
                              ('fewer than 200 successful samples',len(successful)<200),
                              ('reasoning present',any(r['reasoning_detected'] for r in successful)),
                              ('truncation present',any(r['truncated'] for r in successful)),
                              ('client queue > 25ms p95',(percentile([r['client_queue_ms'] for r in successful if r['client_queue_ms'] is not None],95) or 0)>25),
                              ('output token counts incomplete',token_coverage<1)] if check),
                          'notes':'Client-side timings. TPOT null if no exact usage metadata. Not statistically SLO-certified.'}
                    summaries.append(summ)
                    print(f"{rid}: {len(successful)}/{launched} success | p95 TTFT {summ['p95_ttft_ms']} ms | p95 E2E {summ['p95_e2e_ms']} ms | tokens/s {summ['output_tokens_per_s']}")
    with open(root/'requests.csv','w',newline='',encoding='utf8') as f:
        if all_rows:
            writer=csv.DictWriter(f,fieldnames=list(all_rows[0]));writer.writeheader();writer.writerows(all_rows)
    with open(root/'summary.csv','w',newline='',encoding='utf8') as f:
        if summaries:
            writer=csv.DictWriter(f,fieldnames=list(summaries[0]));writer.writeheader();writer.writerows(summaries)
    (root/'summary.json').write_text(json.dumps(summaries,indent=2),encoding='utf8')
    sha=hashlib.sha256((root/'metadata.json').read_bytes()).hexdigest()
    (root/'metadata.sha256').write_text(sha+'  metadata.json\n')
    print(f'\nSaved artifacts to: {root}')
    return root

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset-jsonl',required=True,help='Required prepared SQuAD JSONL from prepare_squad.py; no fallback dataset')
    p.add_argument('--distractor-count',type=int,default=2)
    p.add_argument('--base-url',default=os.getenv('BENCH_BASE_URL','http://127.0.0.1:8000/v1'))
    p.add_argument('--api-key',default=os.getenv('BENCH_API_KEY','EMPTY'))
    p.add_argument('--model',default=os.getenv('BENCH_MODEL','Qwen/Qwen3-8B'))
    p.add_argument('--model-revision',default='unknown')
    p.add_argument('--provider',required=True);p.add_argument('--region',required=True)
    p.add_argument('--gpu-sku',required=True);p.add_argument('--gpu-count',type=int,default=1)
    p.add_argument('--instance-type',default='unknown');p.add_argument('--tenancy',default='unknown')
    p.add_argument('--runtime',default='vllm');p.add_argument('--runtime-version',default='unknown')
    p.add_argument('--thinking',choices=['off','on','server-default'],default='off')
    p.add_argument('--hourly-cost',type=float,default=None,
                   help='Actual total instance cost per hour; omit when unknown')
    p.add_argument('--profiles',nargs='+',choices=['short_qa','document_qa'],default=['short_qa'])
    p.add_argument('--rates',nargs='+',type=float,default=[0.2]);p.add_argument('--repetitions',type=int,default=1)
    p.add_argument('--duration',type=float,default=60);p.add_argument('--max-requests',type=int,default=10)
    p.add_argument('--max-tokens',type=int,default=128);p.add_argument('--warmup-requests',type=int,default=2)
    p.add_argument('--max-inflight',type=int,default=16);p.add_argument('--timeout',type=float,default=120)
    p.add_argument('--seed',type=int,default=20261119)
    p.add_argument('--telemetry',action='store_true');p.add_argument('--telemetry-interval',type=float,default=2)
    p.add_argument('--output-dir',default='results')
    a=p.parse_args()
    if any(rate<=0 for rate in a.rates) or a.repetitions<1 or a.duration<=0 or a.max_inflight<1: p.error('Invalid rates or limits')
    if a.distractor_count < 0: p.error('--distractor-count must be >= 0')
    if a.hourly_cost is not None and a.hourly_cost < 0:
        p.error('--hourly-cost must be >= 0')
    try:
        load_squad_dataset(a.dataset_jsonl)
    except (ValueError, FileNotFoundError) as exc:
        p.error(str(exc))
    asyncio.run(execute(a))

if __name__=='__main__':main()
