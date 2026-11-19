"""Compare only the exposure rule on identical, daily-refitted v2 coefficients."""
import argparse
import csv
import hashlib
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.dont_write_bytecode=True
import daily_v3 as core

BASE={"id":"split_shrink100","kind":"split","ridge":.1,"market_ridge":1.,"market_scale":1.}


def fit(rows):
    relative,market=core.split_rows(rows)
    return {"relative":core.finish(core.sufficient(relative),.1),
            "market":core.finish(core.sufficient(market),1.)}


def predictions(rows,models,ids,rule):
    # Evaluation labels are deliberately unavailable to the decision function.
    forecast=[(s,d,x,None) for s,d,x,r in rows]
    return core.decisions(forecast,{"config":dict(BASE,decision_rule=rule),**models},set(ids))


def save_submission(path,header,ids,pred):
    lookup={(r['stock_id'],r['date']):r['prediction'] for r in pred}
    required={(s,d) for s in ids for d in header[1:]}
    if len(pred)!=len(required) or set(lookup)!=required:raise ValueError('Incomplete prediction grid')
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(header)
        w.writerows([s]+[lookup[s,d] for d in header[1:]] for s in ids)


def evaluate(rows,models,ids,phase,train_end,output,daily,details):
    actual={(s,d):r for s,d,x,r in rows if s in ids and r is not None}
    for rule in ('bounded','unbounded'):
        pred=predictions(rows,models,ids,rule)
        by_day=defaultdict(list)
        for p in pred:
            key=p['stock_id'],p['date']
            if key not in actual:raise ValueError(f'Missing realized return for {key}')
            r=actual[key];contribution=(2*p['prediction']-1)*r
            by_day[p['date']].append((contribution,p['prediction'],r))
            details.append({**p,'phase':phase,'rule':rule,'train_end':train_end,'r':r,'score':contribution})
        for d,values in sorted(by_day.items()):
            if len(values)!=50:raise ValueError(f'{d}: incomplete panel')
            daily.append({'phase':phase,'date':d,'rule':rule,'train_end':train_end,'cells':50,
                          'score':sum(v[0] for v in values)/50,'up_count':sum(v[1] for v in values),
                          'all_up':sum(v[2] for v in values)/50,
                          'oracle':sum(abs(v[2]) for v in values)/50})
        core.write_json(output/f'{rule}_model.json',{'config':dict(BASE,decision_rule=rule),
                        'training_last_date':train_end,**models})
    return {rule:predictions(rows,models,ids,rule) for rule in ('bounded','unbounded')}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--merged-dir',type=Path,default=Path('data/merged'))
    p.add_argument('--phase1-template',type=Path,default=Path('sample_submission.csv'))
    p.add_argument('--daily-template',type=Path,default=Path('data/submissions/sample_submission.csv'))
    p.add_argument('--as-of',default='2026-11-13')
    p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args()
    if a.output_dir.exists():p.error('Use a NEW output directory')
    header,ids,phase_dates=core.template(a.phase1_template)
    next_header,next_ids,next_dates=core.template(a.daily_template)
    if len(phase_dates)!=84 or len(next_dates)!=1 or next_dates[0]<=a.as_of:raise ValueError('Wrong template dates')
    if set(next_ids)!=set(ids):raise ValueError('Daily stock universe differs')
    a.output_dir.mkdir(parents=True,exist_ok=False)
    rows,files,ages=core.build(a.merged_dir,set(ids),phase_dates+next_dates,cutoff=a.as_of)
    daily,details=[],[]
    phase_dir=a.output_dir/'phase1';phase_dir.mkdir()
    training=[r for r in rows if r[1]<'2026-06-01' and r[3] is not None]
    model=fit(training)
    phase_rows=[r for r in rows if r[1] in phase_dates]
    pp=evaluate(phase_rows,model,ids,'phase1',max(r[1] for r in training),phase_dir,daily,details)
    for rule,pred in pp.items():save_submission(phase_dir/f'{rule}_submission.csv',header,ids,pred)
    print('Phase 1 finished; training excludes Phase 1 labels.',flush=True)
    # October 1 is a documented local proxy window, not a claim about the
    # official start of Phase 2. November 16+ competition labels do not exist yet.
    dates=sorted({d for s,d,x,r in rows if '2026-10-01'<=d<=a.as_of and s in ids and r is not None})
    for d in dates:
        training=[r for r in rows if r[1]<d and r[3] is not None]
        target=[r for r in rows if r[1]==d]
        out=a.output_dir/'phase2_walkforward'/d;out.mkdir(parents=True)
        model=fit(training)
        evaluate(target,model,ids,'phase2_proxy',max(r[1] for r in training),out,daily,details)
        print(f'{d}: bounded={daily[-2]["score"]:+.8f} unbounded={daily[-1]["score"]:+.8f}',flush=True)
    summary=[]
    for phase in ('phase1','phase2_proxy'):
        for rule in ('bounded','unbounded'):
            group=[r for r in daily if r['phase']==phase and r['rule']==rule]
            scores=[r['score'] for r in group]
            summary.append({'phase':phase,'rule':rule,'days':len(group),'cells':50*len(group),
                            'mean_score':sum(scores)/len(scores),'total_score':sum(scores),
                            'worst_day':min(scores),'positive_days':sum(v>0 for v in scores),
                            'all_up_mean':sum(r['all_up'] for r in group)/len(group)})
    phase2={r['rule']:r for r in summary if r['phase']=='phase2_proxy'}
    winner=max(('bounded','unbounded'),key=lambda rule:phase2[rule]['mean_score'])
    daymap=defaultdict(dict)
    for r in daily:
        if r['phase']=='phase2_proxy':daymap[r['date']][r['rule']]=r['score']
    differences=[r['unbounded']-r['bounded'] for _,r in sorted(daymap.items())]
    rng=random.Random(17);sampled_means=[]
    for _ in range(2000):
        values=[]
        while len(values)<len(differences):
            i=rng.randrange(len(differences));values.extend(differences[(i+j)%len(differences)] for j in range(5))
        sampled_means.append(sum(values[:len(differences)])/len(differences))
    sampled_means.sort()
    for rule in ('bounded','unbounded'):
        core.write_json(a.output_dir/f'config_{rule}.json',dict(BASE,decision_rule=rule))
    core.write_json(a.output_dir/'recommended_config.json',dict(BASE,decision_rule=winner))
    core.write_csv(a.output_dir/'summary.csv',summary,list(summary[0]))
    core.write_csv(a.output_dir/'daily_scores.csv',daily,list(daily[0]))
    core.write_csv(a.output_dir/'predictions.csv',details,list(details[0]))
    live=a.output_dir/'next_prediction';live.mkdir()
    training=[r for r in rows if r[1]<=a.as_of and r[3] is not None]
    model=fit(training)
    for rule in ('bounded','unbounded'):
        pred=predictions([r for r in rows if r[1] in next_dates],model,next_ids,rule)
        save_submission(live/f'{rule}_submission.csv',next_header,next_ids,pred)
        core.write_json(live/f'{rule}_model.json',{'config':dict(BASE,decision_rule=rule),'as_of':a.as_of,**model})
        core.write_csv(live/f'{rule}_details.csv',pred,list(pred[0]))
    core.write_json(a.output_dir/'audit.json',{
        'as_of':a.as_of,'phase2_proxy_start':'2026-10-01','phase2_proxy_end':a.as_of,
        'phase2_competition_scored_days':0,'winner_on_proxy':winner,
        'unbounded_minus_bounded_block_bootstrap_95pct':[sampled_means[50],sampled_means[1949]],
        'changed_days':sum(abs(v)>1e-14 for v in differences),
        'note':'Local daily-refit proxy, not verified website leaderboard scores. Model settings have been studied on some historical dates already. Only exposure rule differs.',
        'sources':{str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
    })
    for r in summary:print(r,flush=True)
    print('Winner on Phase 2 proxy:',winner,flush=True)


if __name__=='__main__':main()
