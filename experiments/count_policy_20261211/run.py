"""Paired walk-forward comparison of count rules and short-sale ranking features."""
import argparse
import csv
import hashlib
import importlib.util
import json
import sys
from bisect import bisect_left, bisect_right
from collections import defaultdict
from datetime import date, datetime, time
from pathlib import Path
from statistics import mean

import numpy as np
from policy import features as policy_features, read_overrides, TAIPEI

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(ROOT/'experiments/up_count_workflows'))
import forecast as production
core = production.core


def design(rows):
    groups = defaultdict(list)
    for i,r in enumerate(rows):
        groups[r[1]].append(i)
    values = np.array([r[2] for r in rows],dtype=float)
    averages = np.empty_like(values)
    for indices in groups.values():
        block = values[indices]
        counts = np.isfinite(block).sum(0)
        averages[indices] = np.divide(np.nansum(block,0),counts,
                                      out=np.full(len(counts),np.nan),where=counts>0)
    return np.column_stack((values-averages,averages))


def global_features(series, target, cutoff):
    values=[]
    for col,(dates,obs) in series.items():
        i=bisect_right(dates,cutoff)
        value=np.nan
        if i>=2 and (date.fromisoformat(target)-date.fromisoformat(dates[i-1])).days<=10:
            a,b=obs[i-2:i]
            value=(b-a)/100000 if col=='TX_OI' else b/a-1
        values.append(value)
    return values


def breadth_features(raw, codes, globals_, targets):
    history, x, labels, tests = [], [], [], {}
    answers=defaultdict(dict)
    for s in codes:
        for row in raw[s]:
            r=core.valid_return(row)
            if r is not None and row['date'] not in core.CLOSED:
                answers[row['date']][s]=r
    complete=sorted(d for d in answers if len(answers[d])==50)
    for d in sorted(set(complete)|set(targets)):
        if len(history)>=5:
            cutoff,breadth,ret=history[-1]
            f=[breadth,mean(h[1] for h in history[-5:]),ret,mean(h[2] for h in history[-5:])]
            f.extend(global_features(globals_,d,cutoff))
            if d in targets:
                tests[d]=(len(x),f,cutoff)
            if d in answers and len(answers[d])==50:
                x.append(f)
                labels.append(sum(v>0 for v in answers[d].values())/50)
        if d in answers and len(answers[d])==50:
            actual=answers[d].values()
            history.append((d,sum(v>0 for v in actual)/50,mean(actual)))
    return np.asarray(x),np.asarray(labels),tests,answers


def market_k(x,y,test):
    med=np.nan_to_num(np.nanmedian(x,axis=0))
    x=np.where(np.isnan(x),med,x)
    avg,std=x.mean(0),x.std(0)
    std[std==0]=1
    test=(np.where(np.isnan(test),med,test)-avg)/std
    return int(np.floor(50*np.clip(production.mlp((x-avg)/std,y,test),0,1)+.5))


def logits(backend,x,y,w,test):
    if backend=='offline':
        from offline import logistic
        return logistic(x,y,w,test)
    from sklearn.linear_model import LogisticRegression
    model=LogisticRegression(C=10.,max_iter=200,tol=1e-8)
    model.fit(x,y,sample_weight=w)
    if max(model.n_iter_)>=200:
        raise RuntimeError('Logistic fit failed to converge')
    return model.decision_function(test)


def fit_counts(backend,x,y,recency,test):
    med=np.nan_to_num(np.nanmedian(x,axis=0))
    x=np.where(np.isnan(x),med,x)
    avg,std=x.mean(0),x.std(0)
    std[std==0]=1
    x=np.clip((x-avg)/std,-5,5)
    test=np.clip((np.where(np.isnan(test),med,test)-avg)/std,-5,5)
    scores,concentration={},{}
    for method,mag in [('linear',abs(y)),('sqrt',np.sqrt(abs(y)))]:
        w=recency*mag
        w/=w.sum()
        top=max(1,int(np.ceil(len(w)*.01)))
        concentration[method]=np.partition(w,-top)[-top:].sum()
        scores[method]=logits(backend,x,y>0,w,test)
    return scores,concentration


def raw_count(z, smooth):
    if smooth:
        return int(np.floor(np.exp(-np.logaddexp(0,-z)).sum()+.5))
    return int((z>=0).sum())


def tree_fit(backend):
    if backend=='offline':
        from offline import tree
        return tree
    spec=importlib.util.spec_from_file_location('production_tree',ROOT/'experiments/weighted_logistic_20261126/run.py')
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.tree_scores


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_table(path,rows):
    core.write_csv(path,rows,list(rows[0]))


def run(a):
    live = a.template is not None
    header,codes,dates=core.template(a.template or ROOT/'sample_submission.csv')
    if live and len(dates)!=1:
        raise ValueError('Forecast requires one official template date')
    if not live and a.as_of:
        raise ValueError('--as-of only applies to live prediction')
    if live and (not a.as_of or a.as_of>=dates[0]):
        raise ValueError('Supply the previous complete trading day as --as-of')
    def before_deadline():
        now=datetime.now(TAIPEI)
        if now>=datetime.combine(date.fromisoformat(dates[0]),time(8,30),TAIPEI):
            raise ValueError('Live forecast must be frozen before 08:30 Asia/Taipei')
    if live:
        from evaluate import FIRST_FIVE
        required = dict(zip(FIRST_FIVE, ('2026-12-11', *FIRST_FIVE[:-1])))
        if dates[0] in required and a.as_of != required[dates[0]]:
            raise ValueError(f'{dates[0]} requires complete data through {required[dates[0]]}')
        before_deadline()
    universe=set(json.loads((ROOT/'data/history/info.json').read_text(encoding='utf-8-sig'))['Top100@Y'])
    paths=sorted(p for p in a.merged_dir.glob('*.csv') if p.stem.isdigit())
    if {p.stem for p in paths}!=universe or not set(codes)<=universe:
        raise ValueError('Expected the project stock universe')
    if a.output.exists():
        raise FileExistsError(a.output)
    fit_tree=tree_fit(a.backend)
    end_day=a.as_of if live else a.end
    raw={p.stem:[r for r in core.old.read_csv(p) if r['date']<=end_day] for p in paths}
    sessions=sorted({r['date'] for rs in raw.values() for r in rs
                     if r['date'] not in core.CLOSED and core.usable_prices(r)})
    globals_path=a.merged_dir/'global_data.csv'
    globals_raw=[core.clean_row(r,True) for r in core.old.read_csv(globals_path) if r['date']<=end_day]
    series={}
    for col in core.old.GLOBAL:
        pairs=[(r['date'],core.old.number(r,col)) for r in globals_raw if core.old.number(r,col) is not None]
        series[col]=([d for d,_ in pairs],[v for _,v in pairs])
    wanted=dates if live else sorted(set(d for d in dates if d<=a.end)|{d for d in sessions if '2026-10-01'<=d<=a.end})
    xmarket,ymarket,market,answers=breadth_features(raw,codes,series,set(wanted))
    targets=[d for d in wanted if live or len(answers[d])==50]
    if not targets or (not live and (set(wanted)&set(dates))-set(targets)):
        raise ValueError('Incomplete Phase 1 or empty evaluation window')
    if live and market[dates[0]][2]!=a.as_of:
        raise ValueError('As-of lacks complete returns')
    print(f'Building features for {len(targets)} dates...',flush=True)
    rows,sources,ages=core.build(a.merged_dir,set(codes),targets,cutoff=a.as_of if live else None)
    past=sorted((r for r in rows if r[3] is not None and r[1]<=end_day),key=lambda r:r[1])
    train_dates=np.array([r[1] for r in past])
    weights=np.where(train_dates>='2026-10-01',2.,np.where(train_dates>='2025-01-01',1.5,1.))
    returns=np.clip([r[3] for r in past],-.15,.15)
    x=design(past)
    overrides=read_overrides(a.policy_csv, datetime.now(TAIPEI) if live else None)
    prices={s:{r['date']:float(r['etl:adj_close']) for r in rs if core.usable_prices(r)} for s,rs in raw.items()}
    def policy(r):
        s,d=r[:2]
        i=bisect_left(sessions,d)
        drop=np.nan
        if i>=2:
            prev,latest=(prices[s].get(t) for t in sessions[i-2:i])
            if prev and latest:
                drop=max(0.,1-latest/prev)
        return policy_features(d,s,drop,overrides)
    ptrain=np.asarray([policy(r)[:2] for r in past])
    restricted_dates=sorted(set(train_dates[ptrain[:,0]==1]))
    by_day=defaultdict(dict)
    for r in rows:
        if r[0] in codes and r[1] in market:
            by_day[r[1]][r[0]]=r
    del rows,past,raw
    source_hashes={p.name:digest(p) for p in sources}
    daily,details=[],[]
    for idx,d in enumerate(targets,1):
        n,mtest,cutoff=market[d]
        stop=train_dates.searchsorted(cutoff,side='right')
        assert train_dates[stop-1]<=cutoff<d
        g=global_features(series,d,cutoff)
        target=[]
        for s in sorted(codes):
            r=by_day[d][s]
            if ages[s,d]>cutoff:
                raise ValueError(f'Stock feature after cutoff: {s} {d}')
            target.append((s,d,list(r[2][:20])+g,None))
        test=design(target)
        y,w=returns[:stop],weights[:stop]
        base_scores=fit_tree(x[:stop],y,w,test)
        k_mlp=market_k(xmarket[:n],ymarket[:n],mtest)
        scores,top=fit_counts(a.backend,x[:stop],y,w,test)
        feature_rows=[policy(r) for r in target]
        ptr=np.array([r[:2] for r in feature_rows])
        has_policy=d>='2026-11-23' and np.isfinite(ptr[:,0]).all()
        if live and not has_policy:
            print('Policy snapshot unavailable for one or more stocks; only count candidates scored.',flush=True)
        if has_policy:
            ps=fit_tree(np.column_stack((x[:stop],ptrain[:stop])),y,w,np.column_stack((test,ptr)))
        stock=[r[0] for r in target]
        rank=lambda z: sorted(range(50),key=lambda i:(-z[i],stock[i]))
        order=rank(base_scores)
        configs={'mlp':(k_mlp,order)}
        counts_diag={}
        for name,method,smooth in [('A','linear',False),('B','linear',True),('C','sqrt',False)]:
            z=scores[method]
            for label,lo,hi in [('bound',10,40),('free',0,50)]:
                raw=raw_count(z,smooth)
                bound=lambda z: int(np.clip(raw_count(z,smooth),lo,hi))
                key=name+'_'+label
                configs[key]=(bound(z),order)
                counts_diag[key]=dict(raw_k=raw,near_boundary=int((abs(z)<=.1).sum()),
                                      minus_k=bound(z-.1),plus_k=bound(z+.1),top1_share=top[method])
        if has_policy:
            configs['policy_mlp']=(k_mlp,rank(ps))
        actual=None if live else np.array([answers[d][s] for s in stock])
        picks={key:set(ranked[:k]) for key,(k,ranked) in configs.items()}
        for key,(k,ranked) in configs.items():
            chosen=picks[key]
            assert len(chosen)==k
            added=chosen-picks['mlp']
            removed=picks['mlp']-chosen
            ar=None if live else float(np.mean([v if i in chosen else -v for i,v in enumerate(actual)]))
            delta=None if live else (sum(actual[i] for i in added)-sum(actual[i] for i in removed))*2/50
            if not live and key=='mlp':
                base_ar=ar
            if not live and abs(ar-base_ar-delta)>1e-12:
                raise AssertionError('Selection attribution mismatch')
            diag=counts_diag.get(key,{})
            daily.append(dict(date=d,cutoff=cutoff,model=key,k=k,raw_k=diag.get('raw_k',k),
                              ar=ar,delta_mlp=delta,actual_up=None if live else int((actual>0).sum()),
                              near_boundary=diag.get('near_boundary'),minus_k=diag.get('minus_k'),
                              plus_k=diag.get('plus_k'),top1_share=diag.get('top1_share'),
                              added=' '.join(sorted(stock[i] for i in added)),removed=' '.join(sorted(stock[i] for i in removed)),
                              restricted=int((ptr[:,0]==1).sum()),policy_unknown=int(np.isnan(ptr[:,0]).sum()),
                              train_restricted_days=bisect_right(restricted_dates,cutoff),train_rows=stop,
                              train_policy_known=int(np.isfinite(ptrain[:stop,0]).sum())))
        for i,s in enumerate(stock):
            details.append(dict(date=d,code=s,source_date=ages[s,d],tree=base_scores[i],
                                policy_tree=ps[i] if has_policy else None,
                                restricted=ptr[i,0],interaction=ptr[i,1],policy_basis=feature_rows[i][2],
                                logit_A=scores['linear'][i],logit_C=scores['sqrt'][i],
                                **{key:int(i in pick) for key,pick in picks.items()}))
        print(f'[{idx}/{len(targets)}] {d} MLP K={k_mlp}',flush=True)
    if live:
        before_deadline()
    a.output.mkdir(parents=True,exist_ok=False)
    write_table(a.output/'daily.csv',daily)
    core.write_csv(a.output/'predictions.csv',details,list(dict.fromkeys(k for r in details for k in r)))
    if live:
        for key,pick in picks.items():
            core.write_csv(a.output/(key+'.csv'),[{header[0]:s,d:int(stock.index(s) in pick)} for s in codes],header)
    else:
        from evaluate import summaries
        write_table(a.output/'summary.csv',summaries(daily))
    core.write_json(a.output/'audit.json',dict(kind='live' if live else 'replay',generated_at=datetime.now(TAIPEI).isoformat(),
                    prediction_sha256=digest(a.output/'predictions.csv'),
                    backend=a.backend,numpy=np.__version__,python=sys.version,targets=targets,merged_sha256=source_hashes,
                    policy_csv_sha256=digest(a.policy_csv) if a.policy_csv else None,
                    policy_covered_dates=[r['date'] for r in daily if r['model']=='policy_mlp'],
                    code_sha256={p.relative_to(ROOT).as_posix():digest(p) for p in [
                        HERE/'run.py', HERE/'offline.py', HERE/'histogram.cpp', HERE/'policy.py',
                        HERE/'evaluate.py', ROOT/'experiments/up_count_workflows/models.py',
                        Path(production.__file__),Path(core.__file__),Path(core.old.__file__),
                        ROOT/'experiments/weighted_logistic_20261126/run.py']},
                    phase1_dates=dates if not live else [],unscored=sorted(set(wanted)-set(targets))))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--merged-dir',type=Path,default=ROOT/'data/merged')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--backend',choices=['sklearn','offline'],default='sklearn')
    parser.add_argument('--end',default='2026-12-10')
    parser.add_argument('--template',type=Path,help='One-date official template for live predictions')
    parser.add_argument('--as-of',help='Most recent complete date for live predictions')
    parser.add_argument('--policy-csv',type=Path,help='date,code,restricted,announced_at,source')
    run(parser.parse_args())
