import csv,json,sys
from pathlib import Path
from statistics import mean
from collections import defaultdict
from compare import core,target_rows,ROOT
p=Path(__file__).parent;out=p/'ablation_results';out.mkdir(exist_ok=False)
_,ids,_=core.template(ROOT/'sample_submission.csv')
folder=ROOT/'data/snapshots/pool_latest_20261119/merged'
days=list(csv.DictReader((p/'results_latest/daily_scores.csv').open(encoding='utf-8-sig')))
actual={}
for s in ids:
 for r in core.old.read_csv(folder/f'{s}.csv'):actual[s,r['date']]=core.valid_return(r)
allrows=[];details=[]
for day in days:
 dt=day['date'];_,rows,_=target_rows(folder,ids,dt,day['cutoff'])
 model=json.loads((p/'results_latest'/f'model_{dt}.json').read_text())
 for scale in [0.,.5,1.]:
  for rule in ['bounded','unbounded']:
   variant=f'market{scale:g}_{rule}'
   model['config']=dict(model['config'],market_scale=scale,decision_rule=rule)
   pred=core.decisions(rows,model,set(ids));assert len(pred)==50
   core.write_csv(out/f'{variant}_{dt}.csv',pred,list(pred[0]))
   score=mean((2*x['prediction']-1)*actual[x['stock_id'],dt] for x in pred)
   if scale==1 and rule=='bounded':assert abs(score-float(day['baseline50']))<1e-12
   allrows.append(dict(date=dt,variant=variant,score=score,up=sum(x['prediction'] for x in pred)))
   for x in pred:details.append(dict(variant=variant,**x,actual_return=actual[x['stock_id'],dt],contribution=(2*x['prediction']-1)*actual[x['stock_id'],dt]))
 print(dt,flush=True)
core.write_csv(out/'daily_scores.csv',allrows,list(allrows[0]));core.write_csv(out/'scored_predictions.csv',details,list(details[0]))
summary=[]
for window in ['full','old17','last4']:
 groups=defaultdict(list)
 for r in allrows:
  if window=='old17' and r['date']>'2026-11-13':continue
  if window=='last4' and r['date']<'2026-11-16':continue
  groups[r['variant']].append(r)
 for v,rr in groups.items():summary.append(dict(window=window,variant=v,days=len(rr),score=mean(x['score'] for x in rr),worst=min(x['score'] for x in rr),mean_up=mean(x['up'] for x in rr)))
core.write_csv(out/'summary.csv',summary,list(summary[0]));print(json.dumps(summary,indent=2))
