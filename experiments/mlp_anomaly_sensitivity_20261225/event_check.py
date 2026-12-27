"""Compare all practical defenses when a raw OI observation is zero."""
import run as r
import numpy as np
from pathlib import Path
import sys
O=Path(sys.argv[1]);r.prepare()
ds,v=r.series['TX_OI']
v=v.copy();v[ds.index('2026-12-16')]=0.
x,y,t,_=r.base.breadth_features(r.raw,r.codes,dict(r.series,TX_OI=(ds,v)),set(r.dates[-2:]))
rows=[]
for d in r.dates[-2:]:
    n,z,cut=t[d];z=np.array(z)
    train=x[:n]
    bad=r.flags(z,*r.stats(train))
    assert bad[-1]
    mask=r.mask[:n].copy()
    if d=='2026-12-18':
        mask[-1]=r.flags(train[-1],*r.stats(train[:-1]))
    p=np.array([r.model(train,y[:n],z,0,s) for s in r.seeds])
    k0=int(r.count(p[0]))
    ks=[k0]+[int(r.count(r.model(train,y[:n],z,i,bad=bad,trainmask=mask))) for i in range(1,5)]
    ks.extend([np.clip(k0,10,40),(k0+26)//2,int(r.count(np.median(p))),25])
    idx=r.dates.index(d)
    with np.load(O/'days'/(d+'.npz')) as day:
        for j,k in enumerate(ks):
            clean=day['k'][j,0]
            rows.append(dict(date=d,model='M'+str(j),K_zero=k,K_fixed=clean,shift=k-clean,AR_zero=r.ar_curve[idx,k],AR_fixed=r.ar_curve[idx,clean]))
    print(d,ks,flush=True)
r.write(O/'event_defenses.csv',rows)
