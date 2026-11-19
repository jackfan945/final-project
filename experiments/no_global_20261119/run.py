"""Ablation: remove all six global features and refit both models."""
import sys,csv,json,bisect,hashlib
from pathlib import Path
from datetime import date
from statistics import mean
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/recency_windows_20261119'))
import importlib.util
spec=importlib.util.spec_from_file_location('recency_fit',ROOT/'experiments/recency_windows_20261119/run.py')
recency=importlib.util.module_from_spec(spec);spec.loader.exec_module(recency)
core,fit=recency.core,recency.fit
def replace(rows,global_rows):
    return [(s,d,x[:20]+[0.]*6,y) for s,d,x,y in rows]

def main():
    p=Path(__file__).parent;out=p/'results';out.mkdir(exist_ok=False)
    folder=ROOT/'data/snapshots/pool_latest_20261119/merged';_,ids,_=core.template(ROOT/'sample_submission.csv');ids=set(ids)
    global_rows=[core.clean_row(r,True) for r in core.old.read_csv(folder/'global_data.csv')]
    days=list(csv.DictReader((ROOT/'experiments/pool_consistency_20261119/results_latest/daily_scores.csv').open(encoding='utf-8-sig')))
    answers={}
    for s in ids:
        for r in core.old.read_csv(folder/f'{s}.csv'):answers[s,r['date']]=core.valid_return(r)
    daily=[];details=[];audit=[]
    for day in days:
        dt,cutoff=day['date'],day['cutoff'];base,files,_=core.build(folder,ids,[dt],cutoff)
        candidate=replace(base,global_rows)
        assert [(s,d,y) for s,d,x,y in base]==[(s,d,y) for s,d,x,y in candidate]
        assert all(x[:20]==z[:20] for (_,_,x,_),(_,_,z,_) in zip(base,candidate))
        record={'date':dt,'cutoff':cutoff}
        for variant,rows in [('baseline',base),('no_global',candidate)]:
            training=[r for r in rows if r[1]<=cutoff and r[3] is not None];model,n=fit(training,'tiered',cutoff)
            pred=core.decisions([(s,d,x,None) for s,d,x,y in rows if d==dt],model,ids)
            assert len(pred)==50
            core.write_json(out/f'{variant}_{dt}_model.json',model)
            core.write_csv(out/f'{variant}_{dt}_predictions.csv',pred,list(pred[0]))
            score=mean((2*r['prediction']-1)*answers[r['stock_id'],dt] for r in pred)
            record[variant]=score;record[variant+'_up']=sum(r['prediction'] for r in pred)
            for r in pred:details.append(dict(variant=variant,**r,actual_return=answers[r['stock_id'],dt],contribution=(2*r['prediction']-1)*answers[r['stock_id'],dt]))
            if variant=='baseline':assert abs(score-float(day['baseline50']))<1e-12
        record['delta']=record['no_global']-record['baseline'];record['all_down']=-mean(answers[s,dt] for s in ids);daily.append(record)
        audit.append(dict(date=dt,cutoff=cutoff,removed_features=list(core.old.FEATURES[20:])))
        print(json.dumps(record),flush=True)
    core.write_csv(out/'daily_scores.csv',daily,list(daily[0]));core.write_csv(out/'scored_predictions.csv',details,list(details[0]))
    summary=[]
    for name,rr in [('full',daily),('old17',[r for r in daily if r['date']<='2026-11-13']),('last4',[r for r in daily if r['date']>='2026-11-16'])]:
        summary.append(dict(window=name,days=len(rr),baseline=mean(r['baseline'] for r in rr),candidate=mean(r['no_global'] for r in rr),delta=mean(r['delta'] for r in rr),all_down=mean(r['all_down'] for r in rr),better=sum(r['delta']>1e-12 for r in rr),worse=sum(r['delta']< -1e-12 for r in rr)))
    core.write_json(out/'summary.json',summary);core.write_json(out/'audit.json',dict(dates=audit,sources={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files},assumption='All six global features set to constant zero in training and inference; models refit. Original first20 stock/pool features retained. Labels <=cutoff. Retrospective diagnostic.'))
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
