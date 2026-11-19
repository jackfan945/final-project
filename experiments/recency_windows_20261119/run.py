"""Fixed recency candidates; preserve v3 target pool and all other settings."""
import csv,json,sys,hashlib
from pathlib import Path
from datetime import date,timedelta
from statistics import mean
from collections import defaultdict
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/exposure_compare_20261115_v3'))
import daily_v3 as core

VARIANTS=['tiered','window365','window730','decay365']
def state(rows,variant,cutoff):
    if not rows:raise ValueError('Empty training')
    a=np.array([[np.nan if x is None else x for x in r[2]] for r in rows],dtype=float)
    med=[]
    for col in a.T:
        v=np.sort(col[np.isfinite(col)]);med.append(float(v[len(v)//2]) if len(v) else 0.)
    a=np.where(np.isnan(a),np.array(med),a);avg=a.mean(axis=0);std=a.std(axis=0);std[std==0]=1
    x=np.column_stack([np.ones(len(rows)),np.clip((a-avg)/std,-5,5)])
    y=np.clip(np.array([r[3] for r in rows]),-.15,.15)
    if variant=='tiered':w=np.array([2 if r[1]>='2026-10-01' else 1.5 if r[1]>='2025-01-01' else 1 for r in rows])
    elif variant=='decay365':w=np.array([2**(-(date.fromisoformat(cutoff)-date.fromisoformat(r[1])).days/365) for r in rows])
    else:w=np.ones(len(rows))
    return dict(median=med,mean=avg.tolist(),std=std.tolist(),gram=((x.T*w)@x/w.sum()).tolist(),rhs=(x.T@(w*y)/w.sum()).tolist(),rows=len(rows))
def fit(training,variant,cutoff):
    days={'window365':365,'window730':730}.get(variant)
    if days:
        start=(date.fromisoformat(cutoff)-timedelta(days=days)).isoformat()
        training=[r for r in training if start<r[1]<=cutoff]
    rel,market=core.split_rows(training)
    return dict(config={'kind':'split','ridge':.1,'market_ridge':1.,'market_scale':1.,'decision_rule':'bounded'},relative=core.finish(state(rel,variant,cutoff),.1),market=core.finish(state(market,variant,cutoff),1.)),len(training)
def main():
    out=Path(__file__).parent/'results_strict';out.mkdir(exist_ok=False)
    folder=ROOT/'data/snapshots/pool_latest_20261119/merged';_,ids,_=core.template(ROOT/'sample_submission.csv');ids=set(ids)
    rows,files,_=core.build(folder,ids,[])
    bydate=defaultdict(list)
    for r in rows:bydate[r[1]].append(r)
    recent=list(csv.DictReader((ROOT/'experiments/pool_consistency_20261119/results_latest/daily_scores.csv').open(encoding='utf-8-sig')))
    runs=[('recent_daily',r['cutoff'],[r['date']]) for r in recent]
    for name,cutoff,start,end in core.FOLDS[:3]:runs.append((name,cutoff,[d for d in sorted(bydate) if start<=d<=end]))
    daily=[];cells=[];audits=[]
    for phase,cutoff,targets in runs:
        run_rows=core.build(folder,ids,targets,cutoff)[0] if phase=='recent_daily' else rows
        training=[r for r in run_rows if r[1]<=cutoff and r[3] is not None]
        for variant in VARIANTS:
            model,n=fit(training,variant,cutoff)
            core.write_json(out/f'{phase}_{cutoff}_{variant}_model.json',model)
            forecast=[(s,d,x,None) for s,d,x,y in run_rows if d in targets and s in ids]
            preds=core.decisions(forecast,model,ids)
            core.write_csv(out/f'{phase}_{cutoff}_{variant}_predictions.csv',preds,list(preds[0]))
            answers={(s,d):y for d in targets for s,_,x,y in bydate[d] if s in ids}
            dd=defaultdict(list)
            for r in preds:
                actual=answers[r['stock_id'],r['date']]
                if actual is None:continue
                c=dict(phase=phase,variant=variant,**r,actual_return=actual,contribution=(2*r['prediction']-1)*actual);cells.append(c);dd[r['date']].append(c)
            for dt,rr in dd.items():daily.append(dict(phase=phase,variant=variant,date=dt,cutoff=cutoff,cells=len(rr),score=mean(x['contribution'] for x in rr),up=sum(x['prediction'] for x in rr),all_up=mean(x['actual_return'] for x in rr)))
            if phase=='recent_daily' and variant=='tiered':
                baseline=next(r for r in recent if r['date']==targets[0]);assert abs(daily[-1]['score']-float(baseline['baseline50']))<1e-12
                cached=json.loads((ROOT/'experiments/pool_consistency_20261119/results_latest'/f'model_{targets[0]}.json').read_text())
                assert max(abs(a-b) for part in ['relative','market'] for a,b in zip(model[part]['coefficients'],cached[part]['coefficients']))<1e-10
            audits.append(dict(phase=phase,cutoff=cutoff,variant=variant,training_rows=n))
        print(phase,cutoff,flush=True)
    core.write_csv(out/'daily_scores.csv',daily,list(daily[0]));core.write_csv(out/'scored_predictions.csv',cells,list(cells[0]));core.write_json(out/'audit.json',dict(fits=audits,sources={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}))
    summary=[]
    for phase in sorted({r['phase'] for r in daily}):
        for v in VARIANTS:
            rr=[r for r in daily if r['phase']==phase and r['variant']==v];cc=[r for r in cells if r['phase']==phase and r['variant']==v]
            summary.append(dict(phase=phase,variant=v,days=len(rr),cells=len(cc),score=mean(r['contribution'] for r in cc),worst=min(r['score'] for r in rr),all_down=-mean(r['actual_return'] for r in cc)))
    core.write_csv(out/'summary.csv',summary,list(summary[0]));print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
