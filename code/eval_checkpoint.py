"""Four seeded original-harness rounds, using both allocated cards."""
import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import subprocess
import sys

p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--out',type=Path,required=True)
a=p.parse_args(); a.out=a.out.resolve(); a.out.mkdir(parents=True,exist_ok=True)
root=Path(os.environ['TERMBENCH_ROOT']).resolve()
gpus=os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')
if len(gpus) != 2 or not all(gpus):
    raise SystemExit('Set CUDA_VISIBLE_DEVICES to the two allocated GPUs')

def run_split(split,gpu):
    for i in range(4):
        name=f'{split}_sample{i+1}'
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),PYTHONHASHSEED=str(i),
            PYTHONPATH=str(root)+os.pathsep+os.environ.get('PYTHONPATH',''))
        # runpy preserves the original harness while setting its RNG explicitly.
        code='import random, numpy as np, torch, runpy; random.seed('+str(i)+'); np.random.seed('+str(i)+'); torch.manual_seed('+str(i)+'); runpy.run_path("scripts/run_benchmark.py",run_name="__main__")'
        cmd=[sys.executable,'-c',code,'--name',name,'--split',f'tasks/{split}.jsonl',
             '--model',a.model,'--temperature','0.7','--max-new-tokens','384',
             '--max-turns','6','--batch','8','--out',str(a.out)]
        with (a.out/(name+'.log')).open('w') as f:
            subprocess.run(cmd,env=env,cwd=root,stdout=f,stderr=subprocess.STDOUT,check=True)
    rounds=[]
    for i in range(4):
        rows=[json.loads(s) for s in (a.out/f'{split}_sample{i+1}.episodes.jsonl').read_text().splitlines()]
        rounds.append({r['task_id']:bool(r['result']['passed']) for r in rows})
    ids=set(rounds[0]);assert all(set(r)==ids for r in rounds)
    assert len(ids)==(80 if split=='test' else 48)
    counts={k:sum(r[k] for r in rounds) for k in sorted(ids)}
    result=dict(questions=len(ids),samples_per_question=4,seeds=list(range(4)),
        first_sample_pass=sum(rounds[0].values())/len(ids),
        mean_pass_at_1=sum(counts.values())/(4*len(ids)),
        pass_at_4=sum(v>0 for v in counts.values())/len(ids),
        histogram={str(i):sum(v==i for v in counts.values()) for i in range(5)},
        all_four_failed=[k for k,v in counts.items() if not v])
    (a.out/f'{split}_metrics.json').write_text(json.dumps(result,indent=2))
    return result

with concurrent.futures.ThreadPoolExecutor(2) as pool:
    results=list(pool.map(lambda x:run_split(*x),[('test',gpus[0]),('hard_test',gpus[1])]))
print(json.dumps(dict(zip(['test','hard_test'],results)),indent=2))
