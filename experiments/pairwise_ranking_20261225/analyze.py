"""Run after all day checkpoints exist; historical answer files used only here."""
from run import top,H,S,base
from pathlib import Path
import numpy as np
import json,sys
O=Path(sys.argv[1])
days,codes,y,beta,scores,bases,_=top.inputs()
days=days[:138];y=y[:138];beta=beta[:138]
M=y.mean(1)
Z=np.array([np.load(O/'days'/f'{d}.npy') for d in days]).transpose(1,0,2)
old=[r for r in top.read(S/'daily.csv') if r['model']=='A']
assert days==[r['date'] for r in old]
k=np.array([int(r['k']) for r in old])
periods={key:np.arange(i,j) for key,(i,j) in top.PERIODS.items() if key!='extra'}
periods.update(up=np.where(M>0)[0],down=np.where(M<0)[0])
# Descriptive split by prior 20 observed market returns
vol=np.array([np.std(M[i-20:i]) if i>=20 else np.nan for i in range(len(M))])
periods.update(high=np.where(vol>=np.nanmedian(vol))[0],low=np.where(vol<np.nanmedian(vol))[0])
def sample(n):
    return (np.random.default_rng(17).integers(n-4,size=(5000,(n+4)//5,1))+np.arange(5)).reshape(5000,-1)[:,:n]
def stats(x,m):
    a=top.metrics(x)
    b=np.cov(x,m)[0,1]/m.var(ddof=1)
    a.update(alpha=x.mean()-b*m.mean(),beta=b,calmar=top.div(a['annual'],a['max_dd']) if a['annual']!=None else None)
    return a
def ranks(x):
    d=x[:,:,None]-x[:,None,:]
    return ((d>0)+.5*(d==0)).sum(2)
def prec(z,y):
    a,b=top.allocations(z,5,'id')
    c,d=top.allocations(y,5,'fraction')
    return (a*c).sum(1)/5,(b*d).sum(1)/5
def ties(v):return v[:,4]==v[:,5]
def mean(r):return np.nanmean(r)
def dd(x):
    p=np.r_[1.,(1+x).cumprod()]
    return (p/np.maximum.accumulate(p)-1)[1:]
c=.002798
tables={name:[] for name in 'predictions daily_portfolio summary ranking_metrics cost_analysis beta_analysis tie_analysis paired_comparison competition_ar'.split()}
def add(name,**kw):tables[name].append(dict(model=model,**kw))
net={};ar={};sim={};frac={}
for model,z in zip('ABCD',Z):
    sims,rs,ev,_,v,_=top.ranks_and_random(z,y,np.random.default_rng(20261225))
    sim[model]=sims[:,:,2,2]-c
    order=np.argsort(-z,kind='stable')
    rank=np.argsort(order)
    flags=rank<k[:,None]
    AR=ar[model]=((2*flags-1)*y).mean(1)
    if model=='A':assert np.allclose(AR,bases['A1'][:138],atol=1e-12,rtol=0)
    for K in top.KS:
        W=top.weights(z,K,'id')
        for strategy in ('long','short','ls'):
            raw=(W[strategy]*y).sum(1)
            for cost in top.COSTS:
                for extra in ([0,.0005,.001,.002] if cost==c and strategy!='long' else [0]):
                    x=raw-cost-extra*(.5 if strategy=='ls' else 1)
                    add('cost_analysis',K=K,strategy=strategy,cost=cost,extra_short=extra,breakeven=raw.mean(),**stats(x,M))
    W=top.weights(z,5,'id')
    L,T,G=[(W[q]*y).sum(1) for q in ('long','short','ls')]
    assert np.allclose(G,(L+T)/2)
    x=net[model]=G-c
    f=frac[model]=(top.weights(z,5,'fraction')['ls']*y).sum(1)-c
    assert abs(sim[model].mean()-f.mean())<.0002
    lb,sb=[(W[q]*beta).sum(1) for q in ('long','short')]
    a,b=np.triu_indices(50,1)
    dif=y[:,a]-y[:,b]
    hit=(1+np.sign(dif)*np.sign(z[:,a]-z[:,b]))/2
    pa=(hit*(dif!=0)).sum(1)/(dif!=0).sum(1)
    wa=(hit*abs(dif)).sum(1)/abs(dif).sum(1)
    ic=np.array([np.corrcoef(i,j)[0,1] if np.std(i)*np.std(j)>0 else np.nan for i,j in zip(ranks(y),ranks(z))])
    pl,ps=prec(z,y)
    Q=ev.reshape(138,5,10).mean(2)
    for i,d in enumerate(days):
        for j,s in enumerate(codes):
            add('predictions',date=d,code=s,score=z[i,j],actual=y[i,j],rank=rank[i,j]+1,weight=W['ls'][i,j],K=k[i],up=int(flags[i,j]))
        add('daily_portfolio',date=d,long=L[i],short=T[i],gross=G[i],net=x[i],market=M[i],ar=AR[i],ic=ic[i],weighted_accuracy=wa[i],accuracy=pa[i],fraction=f[i],distinct=len(set(z[i])),cutoff=old[i]['cutoff'])
    for key,I in periods.items():
        u=x[I];m=M[I];common=dict(period=key,n=len(I))
        lo,hi=top.bounds(u,sample(len(I))) if key not in ['up','down','high','low'] else (None,None)
        add('summary',**common,gross=G[I].mean(),long=L[I].mean(),short=T[I].mean(),lo=lo,hi=hi,drop5=np.sort(u)[:-5].mean(),**stats(u,m))
        add('beta_analysis',**common,long_beta=lb[I].mean(),short_beta=-sb[I].mean(),predicted_beta=(lb[I]+sb[I]).mean()/2,**stats(u,m))
        add('competition_ar',**common,**top.metrics(AR[I],True))
        add('ranking_metrics',**common,ic=mean(ic[I]),icir=mean(ic[I])/np.nanstd(ic[I],ddof=1),undefined=np.isnan(ic[I]).sum(),pair=pa[I].mean(),weighted=wa[I].mean(),precision_top=pl[I].mean(),precision_bottom=ps[I].mean(),spread=2*G[I].mean(),monotonic=(np.diff(Q[I].mean(0))<=0).all(),**{f'q{j+1}':r for j,r in enumerate(Q[I].mean(0))})
        r=sim[model][I].mean(0)
        add('tie_analysis',**common,distinct=np.mean([len(set(z[i])) for i in I]),top=ties(v[I]).mean(),bottom=ties(-v[I,::-1]).mean(),size_top=(v[I]==v[I,4,None]).sum(1).mean(),size_bottom=(v[I]==v[I,-5,None]).sum(1).mean(),id=u.mean(),fraction=f[I].mean(),random=r.mean(),p05=np.percentile(r,5),p95=np.percentile(r,95))
for model,other in ('BA','CA','DA','CB','DB','CD'):
    for key,I in list(periods.items())[:5]:
        diff=net[model][I]-net[other][I]
        extreme=np.argmax(abs(diff))
        lo,hi=top.bounds(diff,sample(len(I)))
        random=(sim[model][I]-sim[other][I]).mean(0)
        add('paired_comparison',other=other,period=key,delta=diff.mean(),sum_daily=diff.sum(),wins=(diff>1e-12).sum(),ties=(abs(diff)<=1e-12).sum(),losses=(diff< -1e-12).sum(),excluded=days[I[extreme]],without=np.delete(diff,extreme).mean(),block_low=lo,block_high=hi,rolling_win=(np.convolve(diff,np.ones(5),'valid')>1e-12).mean(),fraction=(frac[model][I]-frac[other][I]).mean(),random=random.mean(),random_win=(random>0).mean(),ar=(ar[model][I]-ar[other][I]).mean())
for name,rows in tables.items():top.write(O/(name+'.csv'),rows)
(O/'answers.json').write_text(json.dumps(top.FILES,indent=2))
