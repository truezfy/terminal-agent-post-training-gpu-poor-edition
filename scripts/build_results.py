"""Build tables and plots from the completed verl evaluation and training metrics."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / 'results/verl/runs'
CAMPAIGN = RUNS / 'campaign_20261206'
METHODS = [('base','0.8B Base'),('teacher9b','9B Teacher'),('sft','SFT'),
           ('grpo','GRPO'),('dr_grpo','Dr.GRPO'),('dapo','DAPO'),
           ('opd','OPD'),('self_distill','Self-distill'),('opd_then_dapo','OPD → DAPO')]

rows = []
for key, label in METHODS:
    for split, label_split in [('test','single'),('hard_test','composite')]:
        d = json.loads((CAMPAIGN / f'eval_{key}' / f'{split}_metrics.json').read_text(encoding='utf-8'))
        assert d['questions'] == (80 if split == 'test' else 48)
        hist = {int(k): v for k, v in d['histogram'].items()}
        assert sum(hist.values()) == d['questions'] and d['samples_per_question'] == 4
        successes = sum(k*v for k,v in hist.items())
        assert abs(successes / (4*d['questions']) - d['mean_pass_at_1']) < 1e-9
        assert abs((d['questions']-hist[0])/d['questions']-d['pass_at_4']) < 1e-9
        rows.append(dict(method=key,label=label,split=label_split,questions=d['questions'],
                         successes=successes,attempts=4*d['questions'],first_sample=d['first_sample_pass'],
                         mean_sampled=d['mean_pass_at_1'],pass_at_4=d['pass_at_4'],all_failed=hist[0]))

with (ROOT/'results/verl_summary.csv').open('w',encoding='utf-8',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'svg.fonttype':'none'})
fig, axes = plt.subplots(1, 2, figsize=(13, 5.8), sharey=True)
for ax, split, title in zip(axes, ('single','composite'), ('Single-operation tasks (n=80)','Composite tasks (n=48)')):
    rr = [r for r in rows if r['split']==split]
    y = list(range(len(rr)))
    ax.barh([v-0.18 for v in y],[100*r['mean_sampled'] for r in rr],height=.34,color='#2563a6',label='Mean sampled success')
    ax.barh([v+0.18 for v in y],[100*r['pass_at_4'] for r in rr],height=.34,color='#72b7a5',label='Observed pass@4')
    ax.set_yticks(y,[r['label'] for r in rr]); ax.set_xlim(0,110)
    ax.set_xlabel('Success rate (%)'); ax.set_title(title); ax.grid(axis='x',alpha=.18); ax.set_axisbelow(True)
    for i,r in enumerate(rr):
        ax.text(100*r['mean_sampled']+1,i-.18,f"{100*r['mean_sampled']:.1f}",va='center',fontsize=8)
        ax.text(100*r['pass_at_4']+1,i+.18,f"{100*r['pass_at_4']:.1f}",va='center',fontsize=8)
axes[0].invert_yaxis()
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.035),ncol=2,fontsize=9,frameon=False)
fig.suptitle('TermBench: verl training, four sampled attempts per task',fontweight='bold')
fig.text(.5,.01,'Development set informed sampling; unequal training compute; one run per method.',ha='center',fontsize=9)
fig.tight_layout(rect=(0,.075,1,.95))
for ext in ('png','svg'): fig.savefig(ROOT/f'figures/verl_results.{ext}',dpi=180)
plt.close(fig)

fig,axes=plt.subplots(2,4,figsize=(14,6.5)); axes=axes.flatten()
for ax, (key,label) in zip(axes,METHODS[2:]):
    path=RUNS/f'{key}_2gpu_v1'/'metrics.csv'
    with path.open(encoding='utf-8',newline='') as f: data=list(csv.DictReader(f))
    metric='train/loss' if key=='sft' else 'actor/loss'
    points=[(float(r['step']),float(r[metric])) for r in data if r.get('step') and r.get(metric)]
    if points: ax.plot(*zip(*points),color='#2563a6',lw=1.1)
    ax.set_title(label); ax.set_xlabel('Update step'); ax.set_ylabel(metric); ax.grid(alpha=.2)
axes[-1].axis('off')
fig.suptitle('Recorded training losses (different objectives; scales not directly comparable)',fontweight='bold')
fig.tight_layout(rect=(0,0,1,.94))
for ext in ('png','svg'): fig.savefig(ROOT/f'figures/training_loss.{ext}',dpi=180)
plt.close(fig)
print(f'Validated {len(rows)} evaluation records; wrote CSV and figures.')
