"""Paired historical replay: only target-date feature aggregation pool changes."""
import argparse, csv, hashlib, json, sys
from pathlib import Path
from statistics import mean
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/exposure_compare_20261115_v3'))
import daily_v3 as core

def target_rows(folder, official, target, cutoff, full_pool=False):
    pool={p.stem for p in folder.glob('*.csv') if p.stem.isdigit()}
    if len(pool)!=100: raise ValueError('Expected exactly 100 input stocks')
    # Build all historical rows identically; synthesize unknown-date rows for
    # either official IDs (baseline) or all 100 IDs (candidate).
    rows,files,ages=core.build(folder,pool if full_pool else set(official),[target],cutoff)
    future=[(s,d,x,None) for s,d,x,y in rows if d==target]
    expected=pool if full_pool else set(official)
    if {r[0] for r in future}!=expected: raise ValueError('Incomplete feature pool')
    assert all(ages[s,target]<=cutoff<target for s in expected)
    return [r for r in rows if r[3] is not None and r[1]<=cutoff],future,files

def main():
    p=argparse.ArgumentParser();p.add_argument('--merged-dir',type=Path,required=True)
    p.add_argument('--start',default='2026-08-03');p.add_argument('--end',default='2026-08-31')
    p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
    _,ids,_=core.template(ROOT/'sample_submission.csv')
    raw={s:core.old.read_csv(a.merged_dir/f'{s}.csv') for s in ids}
    labels={s:{r['date']:core.valid_return(r) for r in rr} for s,rr in raw.items()}
    dates=sorted(d for d in labels[ids[0]] if all(labels[s].get(d) is not None for s in ids) and d not in core.CLOSED)
    targets=[d for d in dates if a.start<=d<=a.end]
    if not targets:raise ValueError('No complete scoring days')
    a.output_dir.mkdir(parents=True,exist_ok=False)
    config={'kind':'split','ridge':.1,'market_ridge':1.,'market_scale':1.,'decision_rule':'bounded'}
    daily=[];details=[]
    for target in targets:
        cutoff=max(d for d in dates if d<target)
        training,base,files=target_rows(a.merged_dir,ids,target,cutoff)
        training2,full,_=target_rows(a.merged_dir,ids,target,cutoff,True)
        assert training==training2,'Training must not change between arms'
        rel,market=core.split_rows(training)
        model={'config':config,'relative':core.finish(core.sufficient(rel),.1),'market':core.finish(core.sufficient(market),1.)}
        core.write_json(a.output_dir/f'model_{target}.json',model)
        row={'date':target,'cutoff':cutoff,'training_rows':len(training)}
        preds={}
        for variant,rows in [('baseline50',base),('consistent100',full)]:
            pred=core.decisions(rows,model,set(ids))
            assert len(pred)==50 and {x['stock_id'] for x in pred}==set(ids)
            # Persist unlabeled predictions before scoring.
            core.write_csv(a.output_dir/f'{variant}_{target}.csv',pred,list(pred[0]))
            preds[variant]={x['stock_id']:x['prediction'] for x in pred}
            for x in pred:
                actual=labels[x['stock_id']][target]
                details.append(dict(variant=variant,**x,actual_return=actual,contribution=(2*x['prediction']-1)*actual))
            row[variant]=mean((2*x['prediction']-1)*labels[x['stock_id']][target] for x in pred)
            row[variant+'_up']=sum(x['prediction'] for x in pred)
        row['all_up']=mean(labels[s][target] for s in ids);row['all_down']=-row['all_up']
        row['delta']=row['consistent100']-row['baseline50']
        row['changed_stocks']=sum(preds['baseline50'][s]!=preds['consistent100'][s] for s in ids)
        daily.append(row);print(json.dumps(row),flush=True)
    core.write_csv(a.output_dir/'daily_scores.csv',daily,list(daily[0]))
    core.write_csv(a.output_dir/'scored_predictions.csv',details,list(details[0]))
    core.write_json(a.output_dir/'summary.json',{'days':len(daily),'start':targets[0],'end':targets[-1],
        'means':{k:mean(r[k] for r in daily) for k in ['baseline50','consistent100','delta','all_up','all_down']},
        'improved_days':sum(r['delta']>1e-12 for r in daily),'worse_days':sum(r['delta']< -1e-12 for r in daily),
        'sources':{str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
        'limitations':'Retrospective diagnostic on downloaded data vintage; not untouched holdout or live performance. Same daily fit in both arms; only inference pool differs.'})
if __name__=='__main__':main()
