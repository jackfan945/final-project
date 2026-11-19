"""Controlled v3 ablation: change only the daily market training target pool.

All paths must be new. Feature construction and decision logic are frozen v3.
"""
import argparse
import csv
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode=True
import v3_frozen as core

BASE_CONFIG={'id':'split_shrink100','kind':'split','ridge':.1,
             'market_ridge':1.,'market_scale':1.,'decision_rule':'bounded'}


def read_table(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.reader(f))


def official_history(answers,cutoff):
    history={}
    for stock,by_date in answers.items():
        for dt,y in by_date.items():
            if dt<=cutoff and y is not None:history.setdefault(dt,{})[stock]=y
    return history


def load_answers(folder,ids):
    return {s:{r['date']:core.valid_return(r) for r in core.old.read_csv(folder/f'{s}.csv')} for s in ids}


def target_rows(training, official_ids, official_returns=None):
    """Keep original all-stock X/row dates; replace only daily y with ID subset."""
    means=core.day_means(training)
    groups={}
    for stock,dt,x,y in training:
        if stock in official_ids and y is not None:groups.setdefault(dt,[]).append(y)
    all_rows=[];official_rows=[];coverage=[]
    for dt,(x,y) in sorted(means.items()):
        if y is None:continue
        observed=(groups.get(dt,[]) if official_returns is None else
                  [y for stock,y in official_returns.get(dt,{}).items() if stock in official_ids and y is not None])
        if not observed:raise ValueError(f'{dt}: no valid official-universe target')
        official_y=sum(observed)/len(observed)
        all_rows.append(('market',dt,x,y))
        official_rows.append(('market',dt,x,official_y))
        coverage.append({'date':dt,'official_labels':len(observed),'eligible_official_stock_rows':len(groups.get(dt,[])),
                         'all_pool_mean_return':y,'official_mean_return':official_y})
    return all_rows,official_rows,coverage


def fit_pair(training,official_ids,as_of,official_returns=None):
    if not training or any(r[1]>as_of or r[3] is None for r in training):
        raise ValueError('Training contains future or invalid targets')
    if official_returns is not None and any(dt>as_of for dt in official_returns):
        raise ValueError('Official market labels include future dates')
    centered,original_market=core.split_rows(training)
    market_all,market_official,coverage=target_rows(training,official_ids,official_returns)
    assert original_market==market_all
    relative=core.finish(core.sufficient(centered),BASE_CONFIG['ridge'])
    all_state=core.sufficient(market_all)
    official_state=core.sufficient(market_official)
    # Assertions enforce the single-variable experiment, including training
    # preprocessing, sample counts and weighted X'X (all independent of y).
    for field in ('median','mean','std','gram','rows'):
        if all_state[field]!=official_state[field]:
            raise AssertionError(f'Non-target change in market fit: {field}')
    pair={}
    for variant,state in [('v3_all',all_state),('v4_market50',official_state)]:
        pair[variant]={'config':BASE_CONFIG.copy(),'relative':relative,
                       'market':core.finish(state,BASE_CONFIG['market_ridge']),
                       'version':variant,'market_target_pool':100 if variant=='v3_all' else 'official_50',
                       'training_last_date':max(r[1] for r in training)}
    assert pair['v3_all']['relative']==pair['v4_market50']['relative']
    meta={'as_of':as_of,'training_last_date':max(r[1] for r in training),
          'stock_training_rows':len(training),'market_training_days':len(market_all),
          'official_labels_per_training_day':dict(sorted(Counter(r['official_labels'] for r in coverage).items())),
          'market_feature_preprocessing_and_gram_identical':True,'individual_model_identical':True,
          'only_change':'market training y: eligible all-pool mean -> available valid official-universe mean'}
    return pair,meta,coverage


def generate(target_rows_,pair,ids):
    # No outcome fields enter inference, and both variants get identical rows.
    unlabeled=[(s,d,x,None) for s,d,x,y in target_rows_]
    results={name:core.decisions(unlabeled,model,set(ids)) for name,model in pair.items()}
    for pred in results.values():
        if len(pred)!=50 or {r['stock_id'] for r in pred}!=set(ids):
            raise ValueError('Incomplete 50-stock prediction panel')
    return results


def save_variant(folder,model,pred,header,ids):
    folder.mkdir(parents=True,exist_ok=False)
    core.write_json(folder/'model.json',model)
    core.write_csv(folder/'prediction_details.csv',pred,list(pred[0]))
    lookup={r['stock_id']:r['prediction'] for r in pred}
    with (folder/'submission.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(header);w.writerows([s,lookup[s]] for s in ids)


def forecast(args):
    header,ids,dates=core.template(args.template)
    if len(dates)!=1 or dates[0]<=args.as_of:raise ValueError('Template date must be after as-of')
    rows,files,ages=core.build(args.merged_dir,set(ids),dates,cutoff=args.as_of)
    training=[r for r in rows if r[3] is not None and r[1]<=args.as_of]
    history=official_history(load_answers(args.merged_dir,ids),args.as_of)
    pair,meta,coverage=fit_pair(training,set(ids),args.as_of,history)
    predictions=generate([r for r in rows if r[1]==dates[0]],pair,ids)
    # Save selected variant directly in the new directory, ready for inspection.
    save_variant(args.output_dir,pair[args.variant],predictions[args.variant],header,ids)
    core.write_json(args.output_dir/'paired_baseline_model.json',pair['v3_all'])
    core.write_csv(args.output_dir/'market_training_targets.csv',coverage,list(coverage[0]))
    core.write_json(args.output_dir/'audit.json',{
        **meta,'forecast_date':dates[0],'variant':args.variant,
        'up_count':sum(r['prediction'] for r in predictions[args.variant]),
        'stock_source_dates':{s:ages[s,dates[0]] for s in ids},
        'source_hashes':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}})
    print(args.output_dir/'submission.csv',flush=True)


def compare(args):
    header,ids,_=core.template(args.universe_template)
    ids_set=set(ids)
    raw={s:core.old.read_csv(args.merged_dir/f'{s}.csv') for s in ids}
    answers={s:{r['date']:core.valid_return(r) for r in rows} for s,rows in raw.items()}
    available=sorted({d for a in answers.values() for d in a if d not in core.CLOSED
                      and all(answers[s].get(d) is not None for s in ids)})
    dates=[d for d in available if args.start<=d<=args.end]
    if not dates:raise ValueError('No complete labeled test dates')
    args.output_dir.mkdir(parents=True,exist_ok=False)
    daily=[];details=[];audits=[];source_hashes=None
    for target in dates:
        cutoff=max(d for d in available if d<target)
        rows,files,ages=core.build(args.merged_dir,ids_set,[target],cutoff=cutoff)
        if source_hashes is None:source_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
        training=[r for r in rows if r[3] is not None and r[1]<=cutoff]
        pair,meta,coverage=fit_pair(training,ids_set,cutoff,official_history(answers,cutoff))
        assert meta['training_last_date']<target
        assert all(ages[s,target]<=cutoff<target for s in ids)
        predictions=generate([r for r in rows if r[1]==target],pair,ids)
        day=args.output_dir/'daily_models'/target;day.mkdir(parents=True)
        core.write_csv(day/'market_training_targets.csv',coverage,list(coverage[0]))
        for variant,pred in predictions.items():
            save_variant(day/variant,pair[variant],pred,[header[0],target],ids)
        # Only after both submissions are generated and saved, use target answers.
        for variant,pred in predictions.items():
            contributions=[]
            for r in pred:
                actual=answers[r['stock_id']][target]
                contribution=(2*r['prediction']-1)*actual
                contributions.append(contribution)
                details.append({**r,'variant':variant,'input_cutoff':cutoff,
                                'training_last_date':meta['training_last_date'],
                                'actual_return':actual,'contribution':contribution})
            daily.append({'date':target,'variant':variant,'input_cutoff':cutoff,
                          'training_last_date':meta['training_last_date'],'cells':50,
                          'up_count':sum(r['prediction'] for r in pred),'score':sum(contributions)/50})
        core.write_json(day/'audit.json',{**meta,'target_date':target,
                        'stock_source_dates':{s:ages[s,target] for s in ids},
                        'target_feature_row_count':sum(r[1]==target for r in rows),
                        'prediction_universe_size':50,'target_labels_passed_to_prediction':False})
        audits.append(meta)
        print(f"{target}: v3={daily[-2]['score']:+.9f}, v4={daily[-1]['score']:+.9f}",flush=True)
    summary=[]
    for variant in ('v3_all','v4_market50'):
        group=[r for r in daily if r['variant']==variant];scores=[r['score'] for r in group]
        summary.append({'variant':variant,'days':len(group),'cells':50*len(group),
                        'mean_ar':sum(scores)/len(scores),'total_ar':sum(scores),
                        'worst_day':min(scores),'positive_days':sum(s>0 for s in scores)})
    differences=[daily[i+1]['score']-daily[i]['score'] for i in range(0,len(daily),2)]
    rng=random.Random(17);bootstrap=[]
    for _ in range(2000):
        sample=[]
        while len(sample)<len(differences):
            i=rng.randrange(len(differences));sample.extend(differences[(i+j)%len(differences)] for j in range(5))
        bootstrap.append(sum(sample[:len(differences)])/len(differences))
    bootstrap.sort()
    root=Path(__file__).absolute().parents[2]
    old_reference=root/'experiments/phase2_20261020_20261113_v3_strict_run02/daily_scores.csv'
    with old_reference.open(encoding='utf-8-sig') as f:old_scores={r['date']:float(r['score']) for r in csv.DictReader(f)}
    baseline_diffs={r['date']:r['score']-old_scores[r['date']] for r in daily if r['variant']=='v3_all' and r['date'] in old_scores}
    max_error=max(map(abs,baseline_diffs.values()),default=0.)
    if max_error>1e-12:raise AssertionError(f'Fresh v3 baseline differs from strict reference: {max_error}')
    core.write_csv(args.output_dir/'daily_scores.csv',daily,list(daily[0]))
    core.write_csv(args.output_dir/'scored_predictions.csv',details,list(details[0]))
    core.write_csv(args.output_dir/'summary.csv',summary,list(summary[0]))
    core.write_json(args.output_dir/'audit.json',{
        'start':args.start,'end':args.end,'target_dates':dates,'source_hashes':source_hashes,
        'configuration_fixed':BASE_CONFIG,'only_changed_variable':'market response universe',
        'individual_models_and_market_X_preprocessing_identical':True,
        'max_absolute_baseline_score_difference_vs_strict_v3_reference':max_error,
        'mean_paired_delta_v4_minus_v3':sum(differences)/len(differences),
        'positive_delta_days':sum(d>0 for d in differences),'negative_delta_days':sum(d<0 for d in differences),
        'five_day_block_bootstrap_95pct_delta':[bootstrap[50],bootstrap[1949]],
        'known_inference_pool_behavior':'Both preserve v3: all-stock training X means; 50-stock future target X means. Not corrected in this target-only ablation.',
        'missing_label_policy':'Mean over valid raw return labels from fixed official IDs, even if that stock lacks individual features. Missing target labels are not imputed; market X dates remain identical to v3.',
        'selection_limit':'Previously inspected historical window, not an untouched or prospective test'} )
    # A separate full-as-of fit provides new model files for future use.
    next_header,next_ids,next_dates=core.template(args.latest_template)
    if len(next_dates)!=1 or next_dates[0]<=args.end or set(next_ids)!=ids_set:
        raise ValueError('Latest template must match universe and have one later date')
    rows,files,ages=core.build(args.merged_dir,ids_set,next_dates,cutoff=args.end)
    training=[r for r in rows if r[3] is not None and r[1]<=args.end]
    pair,meta,coverage=fit_pair(training,ids_set,args.end,official_history(answers,args.end))
    predictions=generate([r for r in rows if r[1]==next_dates[0]],pair,next_ids)
    for variant,pred in predictions.items():
        dest=args.output_dir/'latest'/variant
        save_variant(dest,pair[variant],pred,next_header,next_ids)
        core.write_json(dest/'audit.json',{**meta,'forecast_date':next_dates[0],
                        'up_count':sum(r['prediction'] for r in pred),'variant':variant,
                        'stock_source_dates':{s:ages[s,next_dates[0]] for s in ids}})
    for row in summary:print(row,flush=True)
    print('Mean v4-v3 delta:',sum(differences)/len(differences),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    for command in ('compare','forecast'):
        q=sub.add_parser(command);q.add_argument('--merged-dir',type=Path,default=Path('data/merged'))
        q.add_argument('--output-dir',type=Path,required=True)
        if command=='compare':
            q.add_argument('--universe-template',type=Path,default=Path('sample_submission.csv'))
            q.add_argument('--latest-template',type=Path,default=Path('data/submissions/sample_submission.csv'))
            q.add_argument('--start',default='2026-10-20');q.add_argument('--end',default='2026-11-13')
        else:
            q.add_argument('--as-of',required=True);q.add_argument('--template',type=Path,required=True)
            q.add_argument('--variant',choices=('v3_all','v4_market50'),default='v4_market50')
    args=p.parse_args()
    if args.output_dir.exists():p.error('Choose a NEW output directory; existing files are preserved')
    compare(args) if args.command=='compare' else forecast(args)


if __name__=='__main__':main()
