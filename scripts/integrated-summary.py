"""Summarize raw frame logs from Integrated. Run in the same directory."""
import csv, math, statistics, sys
from pathlib import Path

def read(path):
    with open(path,newline='') as f:
        return [{k:float(v) for k,v in r.items()} for r in csv.DictReader(f)]

def percentile(values,q):
    return sorted(values)[math.ceil(q*len(values))-1]

def summary(mode,block=1024):
    frames=read(f'integrated-{mode}.csv')
    ids={f['revision'] for f in frames}
    assert len(ids)==len(frames)
    credits={}
    if mode in ('cuda','budget'):
        for x in read(f'credits-{mode}.csv'):
            revision=x['revision']
            assert revision in ids
            credits[revision]=credits.get(revision,0)+x['gpu_ms']
        assert credits
        with open(f'budget-{mode}.csv','w',newline='') as f:
            writer=csv.writer(f)
            writer.writerow(['revision','time_s','frame_ms','acoustic_ms','over'])
            for r in frames:
                ms=credits.get(r['revision'],0)
                writer.writerow([int(r['revision']),r['time_s'],r['frame_ms'],ms,int(ms>1)])
    steady=[f for f in frames if f['time_s']>=0]
    assert len(steady)>1
    first,last=steady[0],steady[-1]
    span=last['time_s']-first['time_s']
    values=[r['frame_ms'] for r in steady]
    active=[credits[x['revision']] for x in steady if x['revision'] in credits]
    out=dict(mode=mode,seconds=span,frames=len(values),fps=1000/statistics.mean(values),
             mean_ms=statistics.mean(values),p95_ms=percentile(values,.95),p99_ms=percentile(values,.99),
             max_ms=max(values),hz=(last['updates']-first['updates'])/span,
             peak_KiB=max(r['rss_KiB'] for r in steady),cpu_pct_cumulative=last['cpu_pct'],
             max_age_ms=max(r['age_ms'] for r in steady))
    for name in ['direct_us','trace_us','age_ms']:
        out[name+'_sample_mean']=statistics.mean(r[name] for r in steady)
    for name in ['underruns','dsp_late','callback_late','discarded']:
        out[name]=int(last[name])
        out[name+'_steady']=int(last[name]-first[name])
    for i in range(4):
        pos=[r[f'c{i}'] for r in steady]
        steps=[(b-a)%1440000 for a,b in zip(pos,pos[1:])]
        out[f'cursor{i}_samples']=int(sum(steps))
        out[f'cursor{i}_off_block']=sum(v%block!=0 for v in steps)
    if credits:
        out.update(active=len(active),over=sum(v>1 for v in active),
                   max_gpu_ms=max(active,default=0),all_over=sum(v>1 for v in credits.values()))
    return out

args=sys.argv[1:]
block=int(args.pop()) if args and args[-1] in ['512','1024'] else 1024
for mode in args or ['cpu']:
    row=summary(mode,block)
    print(row)
    with Path(f'summary-{mode}.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=row)
        writer.writeheader()
        writer.writerow(row)
