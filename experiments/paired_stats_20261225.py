"""All comparisons are on the same dates. Input x is candidate less baseline."""
import numpy as np
from functools import lru_cache
PERIODS={'all':slice(138),'phase1':slice(84),'early':slice(84,113),'competition':slice(113,138),'recent':slice(121,138)}
@lru_cache(None)
def indices(n):
    return (np.random.default_rng(17).integers(n-4,size=(5000,(n+4)//5,1))+np.arange(5)).reshape(5000,-1)[:,:n]
def paired(a,b,days):
    x=a-b
    dif=x[indices(len(x))].mean(1)
    lo,hi=np.percentile(dif,[2.5,97.5])
    p=(1+np.count_nonzero(abs(dif-x.mean())>=abs(x.mean())))/5001
    extreme=np.argmax(abs(x))
    r=np.convolve(x,np.ones(5),'valid')
    return dict(n=len(x),delta=x.mean(),wins=sum(x>1e-12),ties=sum(abs(x)<=1e-12),losses=sum(x< -1e-12),
                lo=lo,hi=hi,p=p,removed=days[extreme],without=np.delete(x,extreme).mean(),
                rolling_win=(r>1e-12).mean(),worst_delta5=min(r),
                drop5=np.sort(a)[:-5].mean(),reference_drop5=np.sort(b)[:-5].mean())
def holm(rows):
    adjusted=0.
    for j,r in enumerate(sorted(rows,key=lambda r:r['p'])):
        adjusted=max(adjusted,min(1.,(len(rows)-j)*r['p']))
        r['holm']=adjusted
