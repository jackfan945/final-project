"""Full Phase1 dates plus Oct1 onward proxy; daily forward refits."""
import sys,csv,json,hashlib,importlib.util,bisect
from pathlib import Path
from datetime import date
from statistics import mean
from collections import defaultdict
ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('us_alignment',ROOT/'experiments/us_alignment_20261119/run.py');u=importlib.util.module_from_spec(spec);spec.loader.exec_module(u);c=u.core

def baseline_global(hist,target,cutoff):
 vals=[]
 for col in c.old.GLOBAL:
  obs=[(r['date'],c.old.number(r,col)) for r in hist if r['date']<=cutoff and r['date']<target and c.old.number(r,col) is not None]
  if len(obs)<2 or (date.fromisoformat(target)-date.fromisoformat(obs[-1][0])).days>10:vals.append(None)
  else:vals.append((obs[-1][1]-obs[-2][1])/100000 if col=='TX_OI' else obs[-1][1]/obs[-2][1]-1)
 return vals

def main():
 p=Path(__file__).parent;out=p/'results';out.mkdir(exist_ok=False)
 folder=ROOT/'data/snapshots/pool_latest_20261119/merged';header,ids,phase1=c.template(ROOT/'sample_submission.csv');ids=set(ids)
 ans={}
 for s in ids:
  for r in c.old.read_csv(folder/f'{s}.csv'):ans[s,r['date']]=c.valid_return(r)
 available=sorted({d for s,d in ans if all(ans.get((k,d)) is not None for k in ids) and d not in c.CLOSED})
 requested=sorted(set(phase1)|{d for d in available if '2026-10-01'<=d<='2026-11-19'})
 targets=[d for d in requested if d in available];missing=[dict(date=d,valid_answers=sum(ans.get((s,d)) is not None for s in ids)) for d in requested if d not in available]
 full,files,_=c.build(folder,ids,requested)
 hist=[c.clean_row(r,True) for r in c.old.read_csv(folder/'global_data.csv')]
 candidate=u.replace(full,hist)
 cache={}
 for variant,rows in [('baseline',full),('us_same_csv_date',candidate)]:
  by=defaultdict(list)
  for r in rows:by[r[1]].append(r)
  cache[variant]=by
 old={r['date']:r for r in csv.DictReader((ROOT/'experiments/us_alignment_20261119/results/daily_scores.csv').open(encoding='utf-8-sig'))}
 daily=[];details=[];audits=[]
 for dt in targets:
  cutoff=max(d for d in available if d<dt);record=dict(date=dt,cutoff=cutoff,phase='phase1' if dt in phase1 else 'phase2_proxy')
  for variant in cache:
   by=cache[variant];training=[r for d,rr in by.items() if d<=cutoff for r in rr if r[3] is not None]
   # Retain original stock ordering and date ordering, avoiding numerical drift.
   training.sort(key=lambda r:(r[0],r[1]))
   forecast=[(s,d,x[:20]+baseline_global(hist,dt,cutoff),None) for s,d,x,y in by[dt] if s in ids] if variant=='baseline' else [(s,d,x[:20]+u.us_features(hist,dt)[0]+baseline_global(hist,dt,cutoff)[3:],None) for s,d,x,y in by[dt] if s in ids]
   model,n=u.fit(training,'tiered',cutoff)
   pred=c.decisions(forecast,model,ids);assert len(pred)==50
   c.write_json(out/f'{variant}_{dt}_model.json',model);c.write_csv(out/f'{variant}_{dt}_predictions.csv',pred,list(pred[0]))
   score=mean((2*r['prediction']-1)*ans[r['stock_id'],dt] for r in pred)
   record[variant]=score;record[variant+'_up']=sum(r['prediction'] for r in pred)
   for r in pred:details.append(dict(variant=variant,**r,actual_return=ans[r['stock_id'],dt],contribution=(2*r['prediction']-1)*ans[r['stock_id'],dt]))
   if dt in old:assert abs(score-float(old[dt][variant]))<1e-12,(dt,variant,'strict replay mismatch')
   audits.append(dict(date=dt,variant=variant,cutoff=cutoff,training_rows=n))
  record['delta']=record['us_same_csv_date']-record['baseline'];record['all_down']=-mean(ans[s,dt] for s in ids);daily.append(record)
  print(json.dumps(record),flush=True)
 c.write_csv(out/'daily_scores.csv',daily,list(daily[0]));c.write_csv(out/'scored_predictions.csv',details,list(details[0]))
 summary=[]
 windows={'full':daily,'phase1':[r for r in daily if r['phase']=='phase1'],'phase2_proxy':[r for r in daily if r['phase']=='phase2_proxy'],'competition_dates':[r for r in daily if r['date']>='2026-11-16']}
 for month in sorted({r['date'][:7] for r in daily}):windows[month]=[r for r in daily if r['date'].startswith(month)]
 for name,rr in windows.items():
  summary.append(dict(window=name,days=len(rr),baseline=mean(r['baseline'] for r in rr),candidate=mean(r['us_same_csv_date'] for r in rr),delta=mean(r['delta'] for r in rr),all_down=mean(r['all_down'] for r in rr),better=sum(r['delta']>1e-12 for r in rr),worse=sum(r['delta']< -1e-12 for r in rr)))
 c.write_json(out/'summary.json',summary);c.write_json(out/'audit.json',dict(fits=audits,missing_phase1_dates=missing,sources={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files},limits='Conditional same-CSV-day US premarket availability unproven. Phase1 is DAILY REFIT replay, not a static one-fit submission. Oct1 onward phase2 proxy not verified official session calendar. Historical repeated evaluation.'))
 print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
