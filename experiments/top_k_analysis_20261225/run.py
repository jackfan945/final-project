"""Reproduce the frozen 2026-12-25 Top K study. Requires NumPy and project inputs."""
import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = HERE.parent/'tree_mlp_night_20261218/results01'
sys.path.insert(0, str(HERE.parent/'exposure_compare_20261115_v3'))
import daily_v3 as core

KS = [1,3,5,10,15,25]
COSTS = [0,.002,.002798,.003425,.00485]
MODES = ['long','short','ls','ar']
PERIODS = {'all':(0,138),'phase1':(0,84),'early':(84,113),'competition':(113,138),
           'recent':(121,138),'extra':(138,140)}
SEED = 20261225
FILES = {}


def read(p):
    FILES[p.relative_to(ROOT).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    with p.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def write(p, rows):
    with p.open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def inputs():
    saved=defaultdict(dict)
    for r in read(SOURCE/'predictions.csv'):
        assert r['code'] not in saved[r['date']]
        saved[r['date']][r['code']]=r
    dates=sorted(saved)
    codes=sorted(saved[dates[0]])
    assert len(dates)==138 and len(codes)==50
    assert [dates[i] for i in (0,84,113,121,-1)]==['2026-06-01','2026-10-01','2026-11-16','2026-11-26','2026-12-18']
    old={(r['date'],r['model']):r for r in read(SOURCE/'daily.csv')}
    for d in dates:
        assert sorted(saved[d])==codes and old[d,'A']['cutoff']<d
    for d in ['2026-12-21','2026-12-22']:
        p=ROOT/'submissions/phase2'/d/'tree_mlp_01'
        sub={r['id']:r[d] for r in read(p/'submission.csv')}
        for r in read(p/'prediction_details.csv'):
            s=r['stock_id']
            assert r['date']==d and r['source_date']<d and sub[s]==r['prediction']
            saved[d][s]=dict(tree=r['expected_return'],A=r['prediction'])
        assert sorted(saved[d])==codes
        dates.append(d)
    a=[]
    for s in codes:
        rows=read(ROOT/f'data/merged/{s}.csv')
        assert len(set(r['date'] for r in rows))==len(rows)
        a.append({r['date']:core.valid_return(r) for r in rows if r['date'] not in core.CLOSED})
    valid={d:np.array([r[d] for r in a]) for d in sorted(a[0]) if all(r.get(d) is not None for r in a)}
    assert [d for d in valid if dates[0]<=d<=dates[-1]]==dates
    y=np.array([valid[d] for d in dates])
    beta=[]
    for i,d in enumerate(dates):
        for j,s in enumerate(codes):
            prev=saved[d][s].get('actual')
            if i<137:
                assert abs(float(prev)-y[i,j])<1e-12
        hist=[t for t in valid if t<d][-60:]
        assert len(hist)==60 and hist[-1]<d
        panel=np.stack([valid[t] for t in hist])
        m=panel.mean(1)
        m-=m.mean()
        beta.append(m@panel/(m@m))
    assert np.allclose(np.mean(beta,axis=1),1)
    def matrix(field,n):
        return np.array([[float(saved[d][s][field]) for s in codes] for d in dates[:n]])
    score=[matrix('tree',140),matrix('tree_night',138)]
    bases={}
    for name,n in [('A',140),('C',138)]:
        flags=matrix(name,n)
        assert np.isin(flags,[0,1]).all()
        bases[name+'1']=((2*flags-1)*y[:n]).mean(1)
        for i,d in enumerate(dates[:137]):
            assert abs(bases[name+'1'][i]-float(old[d,name]['ar']))<1e-12
    bases['up']=y.mean(1)
    bases['down']=-y.mean(1)
    tx=np.array([float(old[d,'A']['night']) for d in dates[:138]])
    return dates,codes,y,np.array(beta),score,bases,tx


def allocations(z,k,ties):
    if ties=='id':
        order=np.argsort(-z,axis=1,kind='stable')
        rank=np.argsort(order,axis=1)
        return (rank<k)*1.,(rank>=z.shape[1]-k)*1.
    def top(v):
        boundary=np.sort(v,axis=1)[:,[-k]]
        above=v>boundary
        same=v==boundary
        return above+same*((k-above.sum(1,keepdims=True))/same.sum(1,keepdims=True))
    return top(z),top(-z)


def weights(z,k,ties):
    l,s=allocations(z,k,ties)
    n=z.shape[1]
    assert np.allclose(l.sum(1),k) and np.allclose(s.sum(1),k)
    assert np.max(l+s)<1+1e-10
    return dict(long=l/k,short=-s/k,ls=(l-s)/(2*k),ar=(2*l-1)/n)


def ranks_and_random(z,y,rng):
    """Random order within each exact tie, independently per day and trial."""
    n=len(z)
    sims=np.empty((n,1000,4,len(KS)))
    rank=np.empty_like(y)
    expected=np.empty_like(y)
    freq=np.empty_like(y)
    values=np.empty_like(y)
    sizes=np.empty_like(y)
    for i,(scores,ret) in enumerate(zip(z,y)):
        order=np.argsort(-scores,kind='stable')
        v=scores[order]
        values[i]=v
        rank[i]=ret[order]
        boundaries=np.r_[0,np.flatnonzero(np.diff(v))+1,50]
        for a,b in zip(boundaries,boundaries[1:]):
            expected[i,a:b]=rank[i,a:b].mean()
            freq[i,a:b]=(rank[i,a:b]>0).mean()
            sizes[i,a:b]=b-a
        # Integer primary rank keeps distinct scores strictly ordered.
        bucket=np.cumsum(np.r_[0,np.diff(v)!=0])
        perm=np.argsort(bucket+rng.random((1000,50)),axis=1)
        paths=rank[i,perm]
        long=paths.cumsum(1)[:,np.array(KS)-1]/KS
        short=-paths[:,::-1].cumsum(1)[:,np.array(KS)-1]/KS
        sims[i]=np.stack([long,short,(long+short)/2,2*long*np.array(KS)/50-ret.mean()],axis=1)
    return sims,rank,expected,freq,values,sizes


def div(a,b):
    return a/b if b>1e-15 else None


def metrics(x,ar=False):
    mu=x.mean()
    sd=x.std(ddof=1)
    path=np.r_[0,x.cumsum()] if ar else np.r_[1,(1+x).cumprod()]
    peak=np.maximum.accumulate(path)
    draw=peak-path if ar else 1-path/peak
    return dict(mean=mu,sd=sd,win_rate=(x>1e-12).mean(),total=x.sum() if ar else path[-1]-1,
                max_dd=draw.max(),annual=None if ar or len(x)<20 else path[-1]**(252/len(x))-1,
                annual_vol=None if ar or len(x)<20 else sd*np.sqrt(252),
                sharpe=None if ar or len(x)<20 else div(mu*np.sqrt(252),sd),
                sortino=None if ar or len(x)<20 else div(mu*np.sqrt(252),np.sqrt(np.mean(np.minimum(x,0)**2))),
                profit_factor=div(x[x>0].sum(),-x[x<0].sum()))


def bounds(x,idx):
    return np.percentile(x[idx].mean(1),[2.5,97.5])


def main(out):
    if out.exists():
        raise FileExistsError(out)
    dates,codes,y,beta,scores,bases,tx=inputs()
    out.mkdir(parents=True)
    rng=np.random.default_rng(SEED)
    tables=defaultdict(list)
    for i,d in enumerate(dates):
        tables['baseline_daily'].append(dict(date=d,**{g:(v[i] if i<len(v) else None) for g,v in bases.items()}))
    for period,(a,b) in PERIODS.items():
        for g,x in bases.items():
            if len(x)>=b:
                tables['baselines'].append(dict(period=period,model=g,n=b-a,**metrics(x[a:b],True)))
    allret={}
    for name,z in zip('AC',scores):
        n=len(z)
        assert np.isfinite(z).all()
        sim,rank,expected,freq,values,sizes=ranks_and_random(z,y[:n],np.random.default_rng(SEED))
        for period,(a,b) in PERIODS.items():
            if n<b:
                continue
            for j in range(50):
                tables['ranking_analysis'].append(dict(tree=name,period=period,rank=j+1,
                    predicted=values[a:b,j].mean(),actual=expected[a:b,j].mean(),up=freq[a:b,j].mean(),
                    id_actual=rank[a:b,j].mean(),id_up=(rank[a:b,j]>0).mean(),avg_tie_size=sizes[a:b,j].mean()))
        for h,k in enumerate(KS):
            for method in ('fraction','id'):
                for j,(mode,w) in enumerate(weights(z,k,method).items()):
                    key=dict(tree=name,k=k,mode=mode,method=method)
                    x=(w*y[:n]).sum(1)
                    allret[name,k,mode,method]=x
                    ex=(w*beta[:n]).sum(1)
                    gross=abs(w).sum(1)
                    for i,d in enumerate(dates[:n]):
                        tables['daily'].append(dict(**key,date=d,value=x[i],beta=ex[i],net_weight=w[i].sum(),
                                   gross_weight=gross[i],active=(abs(w[i])>1e-12).sum()))
                    if k==25 and mode=='ar':
                        assert np.allclose(x,allret[name,25,'ls',method])
                    for period,(a,b) in PERIODS.items():
                        if n<b:
                            continue
                        p=dict(**key,period=period,n=b-a)
                        v=x[a:b]
                        m=bases['up'][a:b]
                        slope=div((m-m.mean())@v,(m-m.mean())@(m-m.mean()))
                        hit=None
                        if mode in ['long','short']:
                            hit=((w[a:b]*y[a:b]>0)*abs(w[a:b])).sum(1).mean()
                        tables['summary'].append(dict(**p,**metrics(v,mode=='ar'),direction_hit=hit,
                            active=(abs(w[a:b])>1e-12).sum(1).mean(),mean_abs_weight=gross[a:b].mean()))
                        tables['beta_analysis'].append(dict(**p,mean_beta=ex[a:b].mean(),mean_abs_beta=abs(ex[a:b]).mean(),
                            slope=slope,alpha=v.mean()-slope*m.mean() if slope is not None else None,
                            corr=div((m-m.mean())@v,np.linalg.norm(v-v.mean())*np.linalg.norm(m-m.mean())),
                            up_day=v[m>0].mean() if (m>0).any() else None,down_day=v[m<0].mean() if (m<0).any() else None))
                        if mode!='ar':
                            for cost in COSTS:
                                tables['cost_analysis'].append(dict(**p,cost=cost,break_even=v.mean(),**metrics(v-cost)))
                        if method=='fraction':
                            trials=sim[a:b,:,j,h].mean(0)
                            top=values[a:b,k-1]==values[a:b,k]
                            low=values[a:b,-k]==values[a:b,-k-1]
                            tables['tie_analysis'].append(dict(tree=name,k=k,mode=mode,period=period,n=b-a,
                                top_ties=top.sum(),bottom_ties=low.sum(),expected=v.mean(),mc_mean=trials.mean(),
                                mc_sd=trials.std(ddof=1),p05=np.percentile(trials,5),p95=np.percentile(trials,95),
                                positive=(trials>0).mean()))
                    for month in sorted(set(d[:7] for d in dates[:138])):
                        ix=[i for i,d in enumerate(dates[:138]) if d.startswith(month)]
                        tables['monthly'].append(dict(**key,month=month,n=len(ix),mean=x[ix].mean(),sum_daily=x[ix].sum()))
                    # Contribution measured in arithmetic return units. Keep K fixed
                    # where feasible. For 25+25 use equal sides of 24 after deletion.
                    winner=int(np.argmax((w[:138]*y[:138]).sum(0)))
                    zz=np.delete(z[:138],winner,axis=1)
                    yy=np.delete(y[:138],winner,axis=1)
                    kk=24 if k==25 and mode!='ar' else k
                    if k==25 and mode in ('long','short','ar'):
                        l,s=allocations(zz,k,method)
                        alt={'long':l/k,'short':-s/k,'ar':(2*l-1)/49}[mode]
                    else:
                        alt=weights(zz,kk,method)[mode]
                    v=x[:138]
                    tables['robustness'].append(dict(**key,mean=v.mean(),drop_best=np.sort(v)[:-1].mean(),
                        drop_best3=np.sort(v)[:-3].mean(),drop_tx_crash=v[tx>-.02].mean(),winner=codes[winner],
                        drop_winner=(alt*yy).sum(1).mean(),other_k=24 if k==25 and mode=='ls' else k))
    for period,(a,b) in list(PERIODS.items())[:-1]:
        n=b-a
        idx=(rng.integers(0,n-4,(5000,(n+4)//5))[:,:,None]+np.arange(5)).reshape(5000,-1)[:,:n]
        for (tree,k,mode,method),x in allret.items():
            v=x[a:b]
            refs={'zero':np.zeros(n),'K25':allret[tree,25,mode,method][a:b]}
            if tree=='C':
                refs['original_tree']=allret['A',k,mode,method][a:b]
            if mode=='ar':
                refs.update({g:u[a:b] for g,u in bases.items()})
            else:
                refs['cost_28']=np.full(n,.002798)
            for ref,u in refs.items():
                delta=v-u
                lo,hi=bounds(delta,idx)
                wins=(delta>1e-12).sum()
                losses=(delta< -1e-12).sum()
                tables['paired'].append(dict(period=period,tree=tree,k=k,mode=mode,method=method,
                    ref=ref,mean_delta=delta.mean(),low=lo,high=hi,wins=wins,ties=n-wins-losses,losses=losses,
                    drop_largest=np.delete(delta,np.argmax(abs(delta))).mean()))
    for file,rows in tables.items():
        write(out/(file+'.csv'),rows)
    with (out/'audit.json').open('x') as f:
        json.dump(dict(seed=SEED,numpy=np.__version__,hashes=FILES,dates=dates,codes=codes,
                       paired_dates=138,extra=dates[138:],mc=1000,bootstrap=5000,block=5),f,indent=2)
    print({k:len(v) for k,v in tables.items()})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    main(parser.parse_args().output)
