import run as r
import numpy as np
from pathlib import Path
import sys,json
sys.path.insert(0,str(r.E))
from paired_stats_20261225 import PERIODS,paired
O=Path(sys.argv[1])
r.prepare()
days=r.dates
def collect():
    data={}
    for d in days:
        with np.load(O/'days'/(d+'.npz')) as a:
            for name in a.files:data.setdefault(name,[]).append(a[name])
    return {key:np.stack(value) for key,value in data.items()}
data=collect()
k=data['k']
p=data['p']
raw=data['q']
trig=data['trig'][:,0]
seedk=r.count(p[:,:,0])
assert k.shape==(138,9,71) and ((k>=0)&(k<=50)).all()
assert np.all(k[~trig,5:,0]==k[~trig,:1,0])
natural=k[:,:,0]
y=(r.stock>0).sum(1)
ar=r.ar_curve[np.arange(138)[:,None],natural]
dif=abs(k[:,:,1:]-k[:,:,:1]).reshape(138,9,10,7)
def measure(u,v):
    x=u.ravel()
    return dict(scenarios=x.size,mean=x.mean(),p95=np.percentile(x,95),maximum=x.max(),ge5=(x>=5).mean(),ge10=(x>=10).mean(),ge20=(x>=20).mean(),endpoints=((v==0)|(v==50)).mean())
rows=[];daily=[];summary=[];pairs=[];stress=[]
for j in range(9):
    name='M'+str(j)
    for i,d in enumerate(days):
        daily.append(dict(date=d,cutoff=r.old[d]['cutoff'],model=name,trigger=int(trig[i]),K=natural[i,j],actual=y[i],AR=ar[i,j],raw=raw[i,j,0] if j<5 else raw[i,0,0],seed_sd=seedk[i].std(),seed_range=np.ptp(seedk[i]),**{f'K0_{s}':v for s,v in zip(r.seeds,seedk[i])}))
    for f,col in enumerate(r.names):
        v=k[:,j,1+f*7:8+f*7]
        for l,case in enumerate(['all']+r.shocks):
            z=slice(None) if l==0 else l-1
            rows.append(dict(model=name,feature=col,shock=case,**measure(dif[:,j,f,z],v[:,z])))
    for key,I in PERIODS.items():
        a=ar[I,j];b=ar[I,0]
        e=natural[I,j]-y[I]
        pairs.append(dict(model=name,period=key,**paired(a,b,days[I])))
        summary.append(dict(model=name,period=key,MAE=abs(e).mean(),RMSE=np.sqrt((e**2).mean()),extreme=(abs(natural[I,j]-25)>=20).mean(),AR=a.mean(),total=a.sum(),worst5=min(np.convolve(a,np.ones(5),'valid')),trigger=trig[I].sum(),**measure(dif[I,j],k[I,j,1:])))
    for key,I in [('trigger',trig),('ordinary',~trig),('disagree',np.ptp(seedk,1)>=10),('extreme',abs(natural[:,0]-25)>=20)]:
        if I.any():stress.append(dict(model=name,group=key,n=I.sum(),AR=ar[I,j].mean(),delta=(ar[I,j]-ar[I,0]).mean(),MAE=abs(natural[I,j]-y[I]).mean()))
for key,table in [('sensitivity',rows),('daily',daily),('paired',pairs),('summary',summary),('groups',stress)]:r.write(O/(key+'.csv'),table)
cases=[]
for i,d in enumerate(days):
    for f,col in enumerate(r.names):
        for u,kind in enumerate(r.shocks):
            j=f*7+u+1
            cases.append(dict(date=d,feature=col,case=kind,old=data['tests'][i,0,f],new=data['tests'][i,j,f],trigger=int(data['trig'][i,j]),**{f'M{a}':v for a,v in enumerate(k[i,:,j])}))
r.write(O/'stress_tests.csv',cases)
audit=[]
for i,d in enumerate(days):
    for f,col in enumerate(r.names):
        x=data['tests'][i,0,f];sig=data['scale'][i,f]
        source=data['sources'][i,f]
        assert source<=r.old[d]['cutoff']<d
        audit.append(dict(date=d,feature=col,source=source,age=(r.date.fromisoformat(d)-r.date.fromisoformat(source)).days,value=x,robust_z=(x-data['mu'][i,f])/sig if sig else '',flag=int(data['bad'][i,0,f]),same_previous=int(x==r.X[r.N[d]-1,f])))
r.write(O/'features.csv',audit)
quality=[]
for col in r.names[4:]:
    ds,vs=r.series[col]
    assert ds==sorted(set(ds))
    quality.append(dict(feature=col,observations=len(vs),missing=len(r.glob)-len(ds),zero=vs.count(0),repeat=sum(np.diff(vs)==0),missing_dates=' '.join(a['date'] for a in r.glob if a[col]=='')))
r.write(O/'source_checks.csv',quality)
# A single contaminated daily feature row in each month; do not feed future answers back to t.
selected=[9]+list(np.argsort(-dif[:,0,:9].mean((0,2)))[:2])
track=[]
for i,d in enumerate(days):
    if i>0 and days[i-1][:7]==d[:7]:continue
    n=r.N[d]
    for f in selected:
        for kind in ('zero','z+10'):
            shocked=data['tests'][i,1+f*7+r.shocks.index(kind),f]
            for lag in range(6):
                t=days[i+lag];end=r.N[t]
                test=data['tests'][i+lag,0].copy()
                x=r.X[:end].copy()
                if lag==0:test[f]=shocked
                else:x[n,f]=shocked
                v=int(r.count(r.model(x,r.Y[:end],test)))
                if lag==0:assert v==k[i,0,1+f*7+r.shocks.index(kind)]
                ref=natural[i+lag,0]
                track.append(dict(start=d,date=t,feature=r.names[f],shock=kind,lag=lag,base=ref,K=v,delta=v-ref,abs_delta=abs(v-ref)))
    print(d,'persistence complete',flush=True)
r.write(O/'persistence.csv',track)
print('All MLP checks passed')
