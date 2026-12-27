"""Analyze completed checkpoints without retraining. All AR figures are decimals."""
import argparse
import json
from pathlib import Path
import numpy as np
from run import ROOT, HERE, EXP, VARIANTS, SEEDS, LAST, PENDING, decisions, read, write, atomic, base

PERIODS={'phase1':('2026-06-01','2026-09-30'),'early':('2026-10-01','2026-11-13'),
         'competition':('2026-11-16',LAST),'recent':('2026-11-26',LAST),'all':('2026-06-01',LAST)}
REGIMES=['<= -2%','(-2%, -0.5%]','(-0.5%, +0.5%)','[+0.5%, +2%)','>= +2%']
PAIRS={'B-A':[ -1,1,0,0],'C-A':[-1,0,1,0],'D-B':[0,-1,0,1],'D-C':[0,0,-1,1],
       'D-A':[-1,0,0,1],'interaction':[1,-1,-1,1]}


def regime(v):
    return REGIMES[0 if v<=-.02 else 1 if v<=-.005 else 2 if v<.005 else 3 if v<.02 else 4]


def ranks(v):
    _,ix,n=np.unique(v,return_inverse=True,return_counts=True)
    return (n.cumsum()-(n-1)/2)[ix]


def corr(x,y):
    if np.ptp(x)==0 or np.ptp(y)==0:
        return None
    return np.corrcoef(x,y)[0,1]


def score(day,g,seed=17,zero=False):
    p,k,flag=decisions(day,g,seed,zero)
    actual=day['actual']
    ar=None if actual is None else float((2*flag-1)@np.array(actual)/50)
    return p,k,flag,ar


def block_indices(n):
    # Non-circular moving block bootstrap, same sampled days for every contrast.
    starts=np.random.default_rng(17).integers(0,n-4,(5000,(n+4)//5))
    return (starts[:,:,None]+np.arange(5)).reshape(5000,-1)[:,:n]


def paired(delta,idx,days):
    order=np.argsort(-np.abs(delta),kind='stable')
    w,l=int((delta>1e-12).sum()),int((delta< -1e-12).sum())
    lo,hi=np.percentile(delta[idx].mean(1),[2.5,97.5])
    return dict(mean=delta.mean(),total=delta.sum(),wins=w,ties=len(delta)-w-l,losses=l,
                removed=' '.join(days[i]['date'] for i in order[:3]),
                drop1=delta[order[1:]].mean(),drop3=delta[order[3:]].mean(),ci_low=lo,ci_high=hi)


def rank_stats(day):
    y=np.array(day['actual'])
    orders=[np.argsort(-np.array(z),kind='stable') for z in day['scores']]
    out=[]
    for tag,z,o in zip(['plain','night'],day['scores'],orders):
        ret=y[o]
        row=dict(date=day['date'],tree=tag,ic=corr(ranks(z),ranks(y)),distinct=len(set(z)))
        for k in [5,10]:
            row.update({f'top{k}':ret[:k].mean(),f'bottom{k}':ret[-k:].mean(),
                        f'spread{k}':ret[:k].mean()-ret[-k:].mean(),
                        f'overlap{k}':len(set(orders[0][:k])&set(orders[1][:k]))/k,
                        f'overlap_bottom{k}':len(set(orders[0][-k:])&set(orders[1][-k:]))/k})
        row.update({f'Q{i+1}':v.mean() for i,v in enumerate(np.split(ret,5))})
        out.append(row)
    return out


def records(days,codes):
    daily,detail,ranking=[],[],[]
    for day in days:
        d=day['date']
        a=day['actual']
        pred={}
        for g in VARIANTS:
            p,k,flag,ar=score(day,g)
            pred[g]=flag
            daily.append(dict(date=d,model=g,cutoff=day['cutoff'],night=day['night'],regime=regime(day['night']),
                       breadth=p,k=k,actual_up=sum(v>0 for v in a) if a else None,
                       market=np.mean(a) if a else None,ar=ar,stock_rows=day['stock_rows'],market_days=day['market_days']))
        for i,s in enumerate(codes):
            detail.append(dict(date=d,code=s,tree=day['scores'][0][i],tree_night=day['scores'][1][i],
                          actual=a[i] if a else None,**{g:pred[g][i] for g in VARIANTS}))
        if a:
            ranking.extend(rank_stats(day))
    return daily,detail,ranking


def agg(days,ranking):
    summary,comparisons,robust,correlations,rankings=[],[],[],[],[]
    for period,(start,end) in PERIODS.items():
        ds=[d for d in days if start<=d['date']<=end]
        n=len(ds)
        idx=block_indices(n)
        x=np.array([d['night'] for d in ds])
        y=np.array([d['actual'] for d in ds])
        up=(y>0).sum(1)
        market=y.mean(1)
        for name,z in [('market',market),('breadth',up/50)]:
            correlations.append(dict(period=period,target=name,n=n,pearson=corr(x,z),spearman=corr(ranks(x),ranks(z))))
        for key in ['plain','night']:
            items=[r for r in ranking if r['tree']==key and start<=r['date']<=end]
            ic=np.array([r['ic'] for r in items if r['ic'] is not None])
            info=dict(period=period,tree=key,n=n,valid_ic=len(ic),mean_ic=ic.mean() if len(ic) else None,
                      icir=ic.mean()/ic.std(ddof=1) if len(ic)>1 and ic.std(ddof=1)>0 else None)
            info.update({k:np.mean([r[k] for r in items]) for k in list(items[0])[3:]})
            rankings.append(info)
        for seed in SEEDS:
            ars=np.array([[score(d,g,seed)[3] for g in VARIANTS] for d in ds])
            for j,g in enumerate(VARIANTS):
                ar=ars[:,j]
                counts=np.array([decisions(d,g,seed)[1] for d in ds])
                placebo=np.array([score(d,g,seed,True)[3] for d in ds])
                robust.append(dict(period=period,seed=seed,model=g,ar=ar.mean(),delta_A=(ar-ars[:,0]).mean(),
                              k_mae=abs(counts-up).mean(),zero_ar=placebo.mean(),delta_zero=(ar-placebo).mean()))
                if seed==17:
                    path=np.r_[0.,ar.cumsum()]
                    sd=ar.std(ddof=1)
                    summary.append(dict(period=period,model=g,n=n,mean_ar=ar.mean(),total=ar.sum(),sd=sd,
                              drawdown=(np.maximum.accumulate(path)-path).max(),positive=(ar>0).mean(),
                              mean_over_sd=ar.mean()/sd if sd else None,mae=abs(counts-up).mean(),
                              rmse=np.sqrt(((counts-up)**2).mean()),corr=corr(counts,up),
                              majority_hit=((counts>25)==(up>25)).mean(),market_hit=((counts>25)==(market>0)).mean(),
                              k0=(counts==0).sum(),k50=(counts==50).sum()))
            if seed==17:
                for contrast,coef in PAIRS.items():
                    comparisons.append(dict(period=period,contrast=contrast,**paired(ars@coef,idx,ds)))
    return summary,comparisons,robust,correlations,rankings


def parity(days,codes):
    previous={}
    for r in read(EXP/'beta_neutral_20261218/results01/predictions.csv'):
        previous.setdefault(r['date'],{})[r['code']]=r
    out=[]
    for day in days:
        if not day['actual']:
            continue
        old=previous[day['date']]
        y=np.array([float(old[s]['actual']) for s in codes])
        assert np.allclose(y,day['actual'],atol=1e-12,rtol=0)
        orig=np.array([float(old[s]['tree']) for s in codes])
        old_flags=np.array([int(old[s]['A']) for s in codes])
        p,k,flags,ar=score(day,'A')
        out.append(dict(date=day['date'],old_k=old_flags.sum(),new_k=k,changed=(flags!=old_flags).sum(),
                   old_ar=(2*old_flags-1)@y/50,new_ar=ar,
                   same_positions=(np.argsort(-orig,kind='stable')==np.argsort(-np.array(day['scores'][0]),kind='stable')).sum(),
                   max_score_diff=np.max(np.abs(orig-day['scores'][0]))))
    return out


def check(out,days,codes):
    assert len(days)==138 and days[-1]['date']==PENDING and days[-1]['actual'] is None
    for i,d in enumerate(days):
        assert d['cutoff']<d['date'] and (i==0 or d['cutoff']==days[i-1]['date'])
        assert np.shape(d['scores'])==(2,50) and np.isfinite(d['scores']).all()
        if i<137:
            assert len(d['actual'])==50 and np.isfinite(d['actual']).all()
        for seed in SEEDS:
            a,b,c,e=[decisions(d,g,seed) for g in VARIANTS]
            assert a[1]==c[1] and b[1]==e[1]
            for left,right in [(a,b),(c,e)]:
                assert np.sum(left[2]!=right[2])==abs(left[1]-right[1])
        if i==137:
            for g in VARIANTS:
                saved={r['id']:int(r[PENDING]) for r in read(out/'pending'/PENDING/g/'submission.csv')}
                assert saved==dict(zip(codes,decisions(d,g)[2]))
    assert len(set(codes))==50


def main(out):
    info=json.loads((out/'audit.json').read_text(encoding='utf-8'))
    codes=info['codes']
    days=[json.loads((out/'days'/f'{d}.json').read_text()) for d in info['targets']]
    check(out,days,codes)
    daily,detail,ranking=records(days,codes)
    metrics=agg(days,ranking)
    regimes=[]
    for label in REGIMES:
        for g in VARIANTS:
            rows=[r for r in daily if r['model']==g and r['regime']==label and r['ar'] is not None]
            regimes.append(dict(regime=label,model=g,n=len(rows),
                           mean_ar=np.mean([r['ar'] for r in rows]) if rows else None,
                           k_mae=np.mean([abs(r['k']-r['actual_up']) for r in rows]) if rows else None))
    raw=[json.loads((out/'raw'/f'{d}.json').read_text()) for d in [LAST,PENDING]]
    sensitive=[dict(txoi=value,**r) for value,block in [(0,raw),(-99571,days[-2:])] for r in records(block,codes)[0]]
    tables=dict(daily=daily,predictions=detail,ranking_daily=ranking,regimes=regimes,
                txoi_sensitivity=sensitive,parity=parity(days,codes))
    tables.update(zip(['summary','paired','robustness','correlations','ranking_analysis'],metrics))
    for name,rows in tables.items():
        path=out/(name+'.csv')
        if path.exists():
            if read(path)!=[{k:'' if v is None else str(v) for k,v in r.items()} for r in rows]:
                raise ValueError('Existing results differ: '+str(path))
        else:
            write(path,rows)
    print('Validated',len(days),'dates;',len(detail),'stock rows;',len(daily),'group-days')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    main(p.parse_args().output)
