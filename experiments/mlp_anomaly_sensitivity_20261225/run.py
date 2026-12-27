"""MLP-only experiment. Run with single-threaded BLAS on the archived snapshot."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
from pathlib import Path
import json,sys,time,csv,argparse,hashlib,multiprocessing as mp
from bisect import bisect_right
from datetime import date
H=Path(__file__).resolve().parent
E=H.parent
sys.path[:0]=[str(E/'count_policy_20261211'),str(E/'tree_mlp_night_20261218')]
import importlib.util
spec=importlib.util.spec_from_file_location('policy_run',E/'count_policy_20261211/run.py')
base=importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
import seeded
core=base.core
S=E/'tree_mlp_night_20261218/results01'
folder=E.parent/'data/experiments/txoi_20261218/merged'
names=['breadth1','breadth5','return1','return5',*core.old.GLOBAL]
seeds=[17,42,87,123,2026]
shocks=['zero','missing','stale','z+5','z-5','z+10','z-10']

def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def write(p,rows):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def robust(a):
    m=np.nanmedian(a,0)
    s=1.4826*np.nanmedian(abs(a-m),0)
    return m,np.where(s>0,s,np.nanstd(a,0))
def stats(x):
    return np.array([robust(a[np.isfinite(a)][-252:]) for a in x.T]).T
def flags(x,m,s):
    return ~np.isfinite(x)|(abs(x-m)>=(5.-1e-12)*s)&((s>0)|(x!=m))
def setup():
    global dates,codes,old,X,Y,info,series,mask,raw,glob,N,targets,stock
    info=json.loads((S/'audit.json').read_text())
    assert all(base.digest(folder/f)==h for f,h in info['sources'].items())
    dates=info['targets'];codes=info['codes']
    old={r['date']:r for r in read(S/'daily.csv') if r['model']=='A'}
    raw={s:core.old.read_csv(folder/(s+'.csv')) for s in codes}
    glob=[core.clean_row(r,True) for r in core.old.read_csv(folder/'global_data.csv')]
    series={}
    for col in names[4:]:
        pairs=[(r['date'],float(r[col])) for r in glob if r[col]!='']
        series[col]=([d for d,v in pairs],[v for d,v in pairs])
    X,Y,targets,answers=base.breadth_features(raw,codes,series,set(dates))
    N={d:targets[d][0] for d in dates}
    assert all(targets[d][2]==old[d]['cutoff']<d and N[d]==int(old[d]['market_days']) for d in dates)
    assert all(np.allclose(targets[d][1],X[N[d]],equal_nan=True) for d in dates[:-1])
    mask=np.zeros_like(X,bool)
    for n in range(30,len(Y)):mask[n]=flags(X[n],*stats(X[:n]))
    stock=np.array([float(r['actual']) for r in read(E/'pairwise_ranking_20261225/results01/predictions.csv') if r['model']=='A']).reshape(138,50)
    for i,d in enumerate(dates[:-1]):assert np.allclose(stock[i],[answers[d][s] for s in codes])
def model(x,y,test,method=0,seed=17,bad=None,trainmask=None):
    if method==1:x,test=x[:,:-1],test[...,:-1]
    if method==2:
        lo,hi=np.nanpercentile(x,[1,99],axis=0)
        x=np.clip(x,lo,hi);test=np.clip(test,lo,hi)
    if method==4:
        x=np.where(mask[:len(x)] if trainmask is None else trainmask,np.nan,x)
        test=np.where(bad,np.nan,test)
    med=np.nan_to_num(np.nanmedian(x,0))
    x=np.where(np.isnan(x),med,x)
    avg,sd=robust(x) if method==3 else (x.mean(0),x.std(0))
    sd[sd==0]=1
    test=(np.where(np.isnan(test),med,test)-avg)/sd
    return seeded.mlp((x-avg)/sd,y,test,seed)
def count(p):
    return np.floor(50*np.clip(p,0,1)+.5).astype(int)
def event():
    output=[]
    for d in dates[-2:]:
        n=N[d]
        for kind in ['fixed','zero','missing','stale','median','remove']:
            dates0,v=series['TX_OI']
            a=dates0.index('2026-12-16')
            values=v.copy();dd=dates0.copy()
            assert v[a]==-99571
            if kind=='zero':values[a]=0
            if kind=='missing':del values[a];del dd[a]
            if kind=='stale':values[a]=v[a-1]
            if kind=='median':values[a]=v[a-1]+np.median(np.diff(v[a-61:a]))
            new=dict(series,TX_OI=(dd,values))
            x,y,tests,_=base.breadth_features(raw,codes,new,set(dates[-2:]))
            assert np.array_equal(Y,y) and n==tests[d][0]
            for part in (['both'] if kind in ['remove','fixed'] else ['both','input','history']):
                z=np.array((targets if part=='history' else tests)[d][1])
                p=model((X if part=='input' else x)[:n],Y[:n],z,int(kind=='remove'))
                k=int(count(p));idx=dates.index(d)
                ar=ar_curve[idx,k]
                output.append(dict(date=d,scenario=kind,channel=part,raw=p,p=np.clip(p,0,1),K=k,changed=abs(k-int(old[d]['k'])),actual=(stock[idx]>0).sum(),AR=ar))
                if part=='both' and kind in ('fixed','zero'):
                    expected={'fixed':[30,21],'zero':[46,0]}[kind][idx-136]
                    assert k==expected,(d,kind,k,expected)
    return output
def changes(d):
    n=N[d];_,vec,cut=targets[d]
    z=np.array(vec)
    mu,scale=stats(X[:n])
    tests=[z];trigger=[False];sources=[]
    oi=False
    for j,col in enumerate(names):
        vals=[0.,np.nan,X[n-1,j]]
        if j>=4:
            ds,arr=series[col]
            pos=bisect_right(ds,cut)-1
            assert ds[pos]<=cut
            oi|=j==9 and arr[pos]==0
            skip=np.nan if (date.fromisoformat(d)-date.fromisoformat(ds[pos-1])).days>10 else ((arr[pos-1]-arr[pos-2])/1e5 if j==9 else arr[pos-1]/arr[pos-2]-1)
            vals=[-arr[pos-1]/1e5 if j==9 else skip,skip,0.]
            sources.append(ds[pos])
        else:sources.append(cut)
        vals.extend(mu[j]+scale[j]*np.array([5,-5,10,-10]))
        for kind,val in zip(shocks,vals):
            row=z.copy();row[j]=np.clip(val,0,1) if j<2 else val
            tests.append(row)
            trigger.append(kind=='missing' or (kind=='zero' and j>=4))
    tests=np.array(tests)
    bad=flags(tests,mu,scale)
    trig=bad.any(1)|np.array(trigger)|oi
    return tests,bad,trig,sources,mu,scale
def daily(d):
    n=N[d];a=X[:n];b=Y[:n]
    tests,bad,trig,sources,mu,scale=changes(d)
    p=np.stack([model(a,b,tests,0,s) for s in seeds])
    q=np.stack([p[0]]+[model(a,b,tests,i,bad=bad) for i in range(1,5)])
    k0=count(p[0])
    k=np.vstack([count(q),*[np.where(trig,j,k0) for j in [np.clip(k0,10,40),(k0+26)//2,count(np.median(p,axis=0)),np.full_like(k0,25)]]])
    assert k[0,0]==int(old[d]['k']),(d,k[0,0],old[d]['k'])
    assert np.max(abs(np.clip(p[:,0],0,1)-list(json.loads((S/'days'/(d+'.json')).read_text())['fits']['plain'].values())))<1e-9
    temp=out/(d+'.tmp.npz')
    np.savez_compressed(temp,k=k,p=p,q=q,tests=tests,bad=bad,trig=trig,sources=sources,mu=mu,scale=scale)
    temp.replace(out/(d+'.npz'))
    return d
def prepare():
    global ar_curve
    setup()
    score=np.array([float(r['tree']) for r in read(S/'predictions.csv')]).reshape(138,50)
    ret=np.take_along_axis(stock,np.argsort(-score,axis=1,kind='stable'),1)
    ar_curve=np.c_[-ret.mean(1),2*ret.cumsum(1)/50-ret.mean(1)[:,None]]
    assert all(abs(ar_curve[i,int(old[d]['k'])]-float(old[d]['ar']))<1e-12 for i,d in enumerate(dates[:-1]))
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--resume',action='store_true')
    ap.add_argument('--jobs',type=int,default=3)
    a=ap.parse_args()
    prepare()
    out=a.output/'days'
    out.mkdir(parents=True,exist_ok=a.resume)
    audit=a.output/'audit.json'
    manifest=dict(sources=info['sources'],numpy=np.__version__,files={str(f):base.digest(f) for f in [H/'run.py',Path(seeded.__file__),Path(base.__file__),S/'predictions.csv',S/'daily.csv',E/'pairwise_ranking_20261225/results01/predictions.csv']})
    if audit.exists():assert json.loads(audit.read_text())==manifest
    else:audit.write_text(json.dumps(manifest,indent=2))
    print('Checking event')
    write(a.output/'event.csv',event())
    print('Event OK')
    todo=[d for d in dates if not (out/(d+'.npz')).exists()]
    t=time.time()
    with mp.get_context('fork').Pool(a.jobs) as pool:
        for n,d in enumerate(pool.imap_unordered(daily,todo),1):
            print(n,d,'ETA seconds',round((time.time()-t)*(len(todo)-n)/n),flush=True)
