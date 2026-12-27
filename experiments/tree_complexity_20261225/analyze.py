"""Evaluate the full factorial study from clean checkpoints. No training here."""
import sys,csv,math
from pathlib import Path
from run import top,H,CONFIG,S,base
import numpy as np
sys.path.insert(0,str(H.parent))
from paired_stats_20261225 import PERIODS,paired,holm
O=Path(sys.argv[1])
def write(file,rows):
    with (O/(file+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
dates,codes,y,beta,_,bases,_=top.inputs()
days=dates[:138];y=y[:138];beta=beta[:138]
market=y.mean(1)
old=[r for r in top.read(S/'daily.csv') if r['model']=='A']
k=np.array([int(r['k']) for r in old])
periods={**PERIODS,'up':market>0,'down':market<0}
C=.002798
def rank(x):
    a=x[:,:,None]-x[:,None,:]
    return ((a>0)+.5*(a==0)).sum(2)
def calc(x,m):
    stat=top.metrics(x)
    b=np.cov(x,m)[0,1]/m.var(ddof=1)
    annual=(1+x).prod()**(252/len(x))-1
    stat.update(annual=annual,sharpe=x.mean()/x.std(ddof=1)*np.sqrt(252),sortino=top.div(x.mean()*np.sqrt(252),np.sqrt(np.mean(np.minimum(x,0)**2))),beta=b,alpha=x.mean()-b*m.mean(),calmar=top.div(annual,stat['max_dd']),worst5=np.convolve(x,np.ones(5),'valid').min() if len(x)>=5 else None)
    return stat
def key(a,j):return ('MSE','Pair')[a]+'-T'+str(j)
Z=np.empty((2,12,138,50))
diag=[]
features=list(base.core.old.FEATURES)
for i,d in enumerate(days):
    with np.load(O/'days'/(d+'.npz')) as archive:
        Z[:,:,i]=archive['scores']
        for a in (0,1):
            for j,depth,cap,minimum,it in CONFIG:
                trace=archive[f'm{a}t{j}']
                assert trace.shape==(it,64) and np.all(trace[:,32:].sum(1)==int(old[i]['stock_rows']))
                leaf=trace[:,32:]>0
                splits=trace[:,:32]
                size=leaf.sum(1)
                actual=np.floor(np.log2((leaf*np.arange(32)).max(1))).astype(int)
                assert max(size)<=cap and max(actual)<=depth and (size==(splits>0).sum(1)+1).all()
                diag.append(dict(date=d,model=key(a,j),depth=actual.mean(),hit_depth=(actual==depth).mean(),leaves=size.mean(),hit_cap=(size==cap).mean(),min_rows=trace[:,32:][leaf].min(),stop_depth=(splits==-1).sum(),stop_cap=(splits==-2).sum(),stop_small=(splits==-3).sum(),stop_no_gain_or_valid_split=(splits==-4).sum(),splits_relative=((splits>0)&(splits<=len(features))).sum(),splits_market=(splits>len(features)).sum()))
write('structure',diag)
daily=[];summary=[];costs=[];pred=[];pairs=[];grid={};vectors={}
idx,idy=np.triu_indices(50,1)
diff=y[:,idx]-y[:,idy]
truth=rank(y)
tl,ts=top.allocations(y,5,'fraction')
for a in (0,1):
    for j,depth,cap,minimum,it in CONFIG:
        name=key(a,j)
        z=Z[a,j]
        ranked=np.argsort(-z,kind='stable',axis=1)
        ranks=np.argsort(ranked,axis=1)
        pick=ranks<k[:,None]
        ar=((2*pick-1)*y).mean(1)
        long,short=top.allocations(z,5,'id')
        l=(long*y).sum(1)/5;s=-(short*y).sum(1)/5
        gross=(l+s)/2;net=gross-C
        f=(top.weights(z,5,'fraction')['ls']*y).sum(1)-C
        sim,_,_,_,v,_=top.ranks_and_random(z,y,np.random.default_rng(20261225))
        rnd=sim[:,:,2,2]-C
        vectors[name]=(net,ar)
        hist=[r for r in diag if r['model']==name]
        count=np.array([len(set(t)) for t in z])
        eff=np.array([2500/(t[:,None]==t).sum() for t in z])
        ic=np.array([np.corrcoef(u,w)[0,1] if u.std()>0 and w.std()>0 else np.nan for u,w in zip(rank(z),truth)])
        hit=(1+np.sign(diff)*np.sign(z[:,idx]-z[:,idy]))/2
        accuracy=(hit*(diff!=0)).sum(1)/(diff!=0).sum(1)
        gap=-np.diff(v,axis=1);sd=z.std(1,keepdims=True)
        rel=np.divide(gap,sd,out=np.zeros_like(gap),where=sd>0)
        metric=dict(long=l,short=s,gross=gross,AR=ar,distinct=count,effective=eff,top1=gap[:,0]==0,top5=gap[:,4]==0,bot5=gap[:,-5]==0,bot1=gap[:,-1]==0,boundary=(gap[:,[4,-5]]==0).mean(1),near001=(rel<.001).mean(1),near01=(rel<.01).mean(1),IC=ic,pair=accuracy,precision_top=(long*tl).sum(1)/5,precision_bottom=(short*ts).sum(1)/5,spread=2*gross,fraction=f,random=rnd.mean(1),est_beta=((long-short)*beta).sum(1)/10)
        if j==0:
            prev=[r for r in top.read(H.parent/'pairwise_ranking_20261225/results01/daily_portfolio.csv') if r['model']=='AB'[a]]
            assert all(abs(net[i]-float(q['net']))<1e-12 and abs(ar[i]-float(q['ar']))<1e-12 for i,q in enumerate(prev))
        for i,d in enumerate(days):
            daily.append(dict(date=d,cutoff=old[i]['cutoff'],model=name,net=net[i],**{t:u[i] for t,u in metric.items()}))
            for b,code in enumerate(codes):
                pred.append(dict(date=d,model=name,code=code,score=z[i,b],rank=ranks[i,b]+1,actual=y[i,b],weight=(long[i,b]-short[i,b])/10,K=k[i],predict=int(pick[i,b])))
        for price in top.COSTS:
            costs.append(dict(model=name,cost=price,**calc(gross-price,market)))
        for period,I in periods.items():
            row=dict(model=name,period=period,n=len(net[I]),depth=depth,leaves=cap,min_leaf=minimum,rounds=it,icir=top.div(np.nanmean(ic[I]),np.nanstd(ic[I],ddof=1)),ic_missing=np.isnan(ic[I]).sum(),**calc(net[I],market[I]),**{t:np.nanmean(u[I]) for t,u in metric.items()},random_p05=np.percentile(rnd[I].mean(0),5),random_p95=np.percentile(rnd[I].mean(0),95))
            grid[name,period]=row;summary.append(row)
        print(name,'done',flush=True)
for name,vs in vectors.items():
    family=name.split('-')[0]
    refs=[family+'-T0','Pair-T0']
    if family=='Pair':refs.append(name.replace('Pair','MSE'))
    if name.endswith('-T2'):refs.append(family+'-T1')
    if name.endswith('-T3'):refs.append(family+'-T2')
    for ref in dict.fromkeys(refs):
        if name==ref:continue
        for per,I in PERIODS.items():
            row=dict(model=name,ref=ref,period=per,holm='',AR_difference=(vs[1][I]-vectors[ref][1][I]).mean(),**paired(vs[0][I],vectors[ref][0][I],days[I]))
            pairs.append(row)
main=[q for q in pairs if q['ref']==q['model'].split('-')[0]+'-T0' and q['period']=='all']
assert len(main)==22
holm(main)
select=[]
for q in pairs:
    if q['period']!='all':continue
    x,y0=q['model'],q['ref']
    A,B=grid[x,'all'],grid[y0,'all']
    win=sum(grid[x,k]['mean']>grid[y0,k]['mean'] for k in ['phase1','early','competition'])
    criteria={c:A[c]>B[c] for c in ('mean','sharpe','IC','alpha','fraction','random')}
    criteria.update(tie=A['boundary']<=B['boundary'],periods=win>=2,removed=q['without']>0)
    select.append(dict(model=x,ref=y0,passed=all(criteria.values()),wins=win,**criteria))
for file,rows in [('predictions',pred),('daily',daily),('summary',summary),('paired',pairs),('selection',select),('costs',costs)]:write(file,rows)
