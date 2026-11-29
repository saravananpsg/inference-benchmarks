#!/usr/bin/env python3
"""Create stable SQuAD v1.1 QA dataset subset (no answers in prompt)."""
import argparse, hashlib, json, random
from pathlib import Path
from datasets import load_dataset

p=argparse.ArgumentParser()
p.add_argument('--count',type=int,default=500)
p.add_argument('--seed',type=int,default=42)
p.add_argument('--output',default='data/squad_v1_validation_500.jsonl')
a=p.parse_args()
if a.count < 1: p.error('count must be >=1')
ds=load_dataset('rajpurkar/squad',split='validation')
# Stable sort by id first; then reproducibly sample.
rows=sorted((r for r in ds if r['answers']['text']),key=lambda r:r['id'])
rng=random.Random(a.seed); pick=rng.sample(rows,min(a.count,len(rows)))
pick.sort(key=lambda r:r['id'])
out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
with out.open('w',encoding='utf-8') as f:
    for r in pick:
        x={'id':r['id'],'context':r['context'],'question':r['question'], 'answers':r['answers']['text']}
        f.write(json.dumps(x,ensure_ascii=False)+'\n')
print(f'Wrote {len(pick)} examples: {out}')
print('SHA256:',hashlib.sha256(out.read_bytes()).hexdigest())
