"""Predeclared leave-one-global-group-out refits using original v3 alignment."""
import csv,json,sys,hashlib,importlib.util
from pathlib import Path
from statistics import mean
ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('recency_fit',ROOT/'experiments/recency_windows_20261119/run.py');f=importlib.util.module_from_spec(spec);spec.loader.exec_module(f)
core,fit=f.core,f.fit
GROUPS={'no_us':(20,23),'no_asia':(23,25),'no_oi':(25,26)}
def remove(rows,variant):
    lo,hi=GROUPS[variant]
    return [(s,d,x[:lo]+[0.]*(hi-lo)+x[hi:],y) for s,d,x,y in rows]
def main():
    p=Path(__file__).parent;out=p/'results';out.mkdir(exist_ok=False)
    folder=ROOT/'data/snapshots/pool_latest_20261119/merged';_,ids,_=core.template(ROOT/'sample_submission.csv');ids=set(ids)
    days=list(csv.DictReader((ROOT/'experiments/pool_consistency_20261119/results_latest/daily_scores.csv').open(encoding='utf-8-sig')))
    answers={}
    for s in ids:
        for r in core.old.read_csv(folder/f'{s}.csv'):answers[s,r['date']]=core.valid_return(r)
    daily=[];details=[];audits=[]
    for day in days:
        dt,cutoff=day['date'],day['cutoff'];base,files,_=core.build(folder,ids,[dt],cutoff)
        for variant in ['baseline',*GROUPS]:
            rows=base if variant=='baseline' else remove(base,variant)
            training=[r for r in rows if r[1]<=cutoff and r[3] is not None];model,n=fit(training,'tiered',cutoff)
            if variant in GROUPS:
                lo,hi=GROUPS[variant]
                for part in ['relative','market']:assert all(abs(z)<1e-15 for z in model[part]['coefficients'][lo+1:hi+1])
            pred=core.decisions([(s,d,x,None) for s,d,x,y in rows if d==dt],model,ids);assert len(pred)==50
            core.write_json(out/f'{variant}_{dt}_model.json',model);core.write_csv(out/f'{variant}_{dt}_predictions.csv',pred,list(pred[0]))
            score=mean((2*r['prediction']-1)*answers[r['stock_id'],dt] for r in pred)
            if variant=='baseline':assert abs(score-float(day['baseline50']))<1e-12
            daily.append(dict(date=dt,cutoff=cutoff,variant=variant,score=score,delta=score-float(day['baseline50']),up=sum(r['prediction'] for r in pred),all_down=float(day['all_down'])))
            for r in pred:details.append(dict(variant=variant,**r,actual_return=answers[r['stock_id'],dt],contribution=(2*r['prediction']-1)*answers[r['stock_id'],dt]))
            audits.append(dict(date=dt,variant=variant,cutoff=cutoff,train_rows=n))
        print(dt,flush=True)
    core.write_csv(out/'daily_scores.csv',daily,list(daily[0]));core.write_csv(out/'scored_predictions.csv',details,list(details[0]))
    summary=[]
    for name,rr in [('full',daily),('old17',[r for r in daily if r['date']<='2026-11-13']),('last4',[r for r in daily if r['date']>='2026-11-16'])]:
        for variant in ['baseline',*GROUPS]:
            a=[r for r in rr if r['variant']==variant];summary.append(dict(window=name,variant=variant,days=len(a),score=mean(r['score'] for r in a),delta=mean(r['delta'] for r in a),worst=min(r['score'] for r in a),better=sum(r['delta']>1e-12 for r in a),worse=sum(r['delta']< -1e-12 for r in a)))
    core.write_json(out/'summary.json',summary);core.write_json(out/'audit.json',dict(fits=audits,groups=GROUPS,sources={str(x):hashlib.sha256(x.read_bytes()).hexdigest() for x in files},limits='Historical diagnostic on repeatedly inspected dates; original v3 date alignment retained, availability not established. No live submission.'))
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
