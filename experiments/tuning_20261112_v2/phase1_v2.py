"""Refit the v2 model for Phase 1; never reuse a daily model fitted on its labels.

Default: train before Phase 1. Optional retrospective policy includes later
observations but still excludes Phase 1 targets. All outputs require a new dir.
"""
import argparse
import hashlib
import json
import sys
from datetime import date,timedelta
from pathlib import Path

sys.dont_write_bytecode=True
import daily_v2 as v2


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--merged-dir',type=Path,default=Path('data/merged'))
    p.add_argument('--template',type=Path,default=Path('sample_submission.csv'))
    p.add_argument('--config',type=Path,default=Path(__file__).parent/'results_v2/selected_config.json')
    p.add_argument('--as-of',required=True,help='Latest completed input day, YYYY-MM-DD')
    p.add_argument('--policy',choices=('forward','retrospective'),default='forward')
    p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args()
    if a.output_dir.exists():p.error('Choose a NEW output directory')
    header,ids,dates=v2.template(a.template)
    if len(dates)!=84:p.error('Phase 1 requires the 84-date template')
    start,end=min(dates),max(dates)
    cutoff=min(a.as_of,(date.fromisoformat(start)-timedelta(days=1)).isoformat()) if a.policy=='forward' else a.as_of
    # Truncate source vintage at as-of, while retaining Phase 1 history for
    # prior-date features. No Phase 1 return is used in fitting or decisions.
    if a.as_of<end:p.error('This replay runner requires source data covering the complete Phase 1 period')
    examples,files,_=v2.build(a.merged_dir,set(ids),dates,cutoff=a.as_of)
    training=[r for r in examples if r[3] is not None and r[1]<=cutoff and not start<=r[1]<=end]
    if not training:p.error('No eligible training rows')
    config=json.loads(a.config.read_text(encoding='utf-8'))
    if config['kind']=='split':
        centered,market=v2.split_rows(training)
        model={'config':config,'relative':v2.finish(v2.sufficient(centered),config['ridge']),
               'market':v2.finish(v2.sufficient(market),config['market_ridge'])}
    elif config['kind']=='pooled':
        model={'config':config,'pooled':v2.finish(v2.sufficient(training),config['ridge'])}
    else:p.error('Use a clean pooled or split v2 configuration')
    forecast=[(s,d,x,None) for s,d,x,r in examples if d in dates]
    pred=v2.decisions(forecast,model,set(ids))
    lookup={(r['stock_id'],r['date']):r for r in pred}
    expected={(s,d) for s in ids for d in dates}
    if len(pred)!=4200 or set(lookup)!=expected:raise ValueError('Missing/duplicate Phase 1 cells')
    a.output_dir.mkdir(parents=True,exist_ok=False)
    import csv
    with (a.output_dir/'submission.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(header)
        w.writerows([s]+[lookup[s,d]['prediction'] for d in dates] for s in ids)
    v2.write_json(a.output_dir/'model.json',model)
    v2.write_csv(a.output_dir/'prediction_details.csv',pred,list(pred[0]))
    actual={(s,d):r for s,d,x,r in examples if (s,d) in expected and r is not None}
    score=sum((2*lookup[k]['prediction']-1)*r for k,r in actual.items())/len(actual) if actual else None
    v2.write_json(a.output_dir/'audit.json',{
        'policy':a.policy,'input_as_of':a.as_of,'effective_training_cutoff':cutoff,
        'excluded_phase1_targets':[start,end],'train_rows':len(training),
        'training_last_date':max(r[1] for r in training),'config':config,
        'post_phase1_training_rows':sum(r[1]>end for r in training),
        'local_replay_score':score,'valid_scoring_cells':len(actual),
        'up_counts':{d:sum(lookup[s,d]['prediction'] for s in ids) for d in dates},
        'sources':{str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
        'limits':'Historical replay on current data vintage. V2 config was selected using some periods later than Phase 1. Not an untouched historical holdout or proof of live performance.',
    })
    print(f'Wrote {a.output_dir / "submission.csv"}; policy={a.policy}; fitted rows={len(training)}; cutoff={cutoff}')
    print(f'Local replay score={score}; labeled cells={len(actual)}')


if __name__=='__main__':main()
