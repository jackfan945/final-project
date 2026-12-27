import sys,os,json,time,ctypes,hashlib,subprocess,argparse,multiprocessing as mp,importlib.util
from pathlib import Path
import numpy as np
import bins
from verify import check
H=Path(__file__).resolve().parent
R=H.parents[1]
S=H.parent/'tree_mlp_night_20261218/results01'
def module(folder,name):
    p=H.parent/folder
    sys.path.insert(0,str(p))
    spec=importlib.util.spec_from_file_location(name,p/'run.py')
    obj=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj
base=module('count_policy_20261211','base')
top=module('top_k_analysis_20261225','top')
def ptr(a):
    assert a.flags.c_contiguous
    return ctypes.c_void_p(a.ctypes.data)
def fit(i):
    d=dates[i]
    stop=np.searchsorted(ds,cut[d],side='right')
    assert ds[stop-1]<=cut[d]<d and stop==sizes[d]
    ends=np.r_[0,np.flatnonzero(ds[1:stop]!=ds[:stop-1])+1,stop].astype('i')
    b,f=bins.tree(x[:stop],y[:stop],w[:stop],tests[d])
    sc=np.zeros((4,50))
    for mode in range(4):
        lib.forecast_tree(mode,len(ends)-1,ptr(ends),int(stop),x.shape[1],50,*map(ptr,[b,f,y,w,sc[mode]]))
        if mode==0:
            assert np.allclose(sc[0],ref[i],atol=1e-11,rtol=0),(d,np.max(abs(sc[0]-ref[i])))
            assert np.array_equal(np.argsort(sc[0],kind='stable'),np.argsort(ref[i],kind='stable'))
    assert np.isfinite(sc).all()
    tmp=out/(d+'.tmp.npy')
    np.save(tmp,sc)
    tmp.replace(out/(d+'.npy'))
    return d
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--resume',action='store_true')
    ap.add_argument('--jobs',type=int,default=8)
    a=ap.parse_args()
    out=a.output/'days'
    out.mkdir(parents=True,exist_ok=a.resume)
    so=a.output.resolve()/'ranking.so'
    subprocess.run(['g++','-O3','-march=native','-fPIC','-shared','-ffp-contract=off',str(H/'ranking.cpp'),'-o',str(so)],check=True)
    lib=ctypes.CDLL(str(so))
    check(lib,ptr)
    folder=R/'data/experiments/txoi_20261218/merged'
    audit=json.loads((S/'audit.json').read_text())
    assert all(base.digest(folder/n)==h for n,h in audit['sources'].items())
    dates=audit['targets']; codes=audit['codes']
    old=[r for r in top.read(S/'daily.csv') if r['model']=='A']
    cut={r['date']:r['cutoff'] for r in old}
    sizes={r['date']:int(r['stock_rows']) for r in old}
    ref=np.array([float(r['tree']) for r in top.read(S/'predictions.csv')]).reshape(-1,50)
    manifest=dict(hashes={str(p):base.digest(p) for p in [H/'run.py',H/'bins.py',H/'ranking.cpp',so,S/'audit.json',S/'predictions.csv',S/'daily.csv',Path(base.__file__),Path(base.core.__file__),Path(base.core.old.__file__)]},numpy=np.__version__,cut=cut)
    meta=a.output/'audit.json'
    if meta.exists():assert json.loads(meta.read_text())==manifest
    else:meta.write_text(json.dumps(manifest,indent=2))
    print('Building panel',flush=True)
    rows,_,ages=base.core.build(folder,set(codes),dates,cutoff=cut[dates[-1]])
    train=sorted([r for r in rows if r[3]!=None],key=lambda r:r[1])
    ds=np.array([r[1] for r in train])
    x=base.design(train)
    y=np.clip([r[3] for r in train],-.15,.15)
    w=np.where(ds>='2026-10-01',2.,np.where(ds>='2025-01-01',1.5,1.))
    lookup={(s,d):v for s,d,v,_ in rows if (s,d) in ages}
    gl=[base.core.clean_row(r,True) for r in base.core.old.read_csv(folder/'global_data.csv')]
    series={}
    for col in base.core.old.GLOBAL:
        pairs=[(r['date'],float(r[col])) for r in gl if r[col]!='']
        series[col]=([d for d,v in pairs],[v for d,v in pairs])
    tests={}
    for d in dates:
        assert all(ages[s,d]<=cut[d] for s in codes)
        g=base.global_features(series,d,cut[d])
        tests[d]=base.design([(s,d,list(lookup[s,d][:20])+g,None) for s in codes])
    del rows,train,lookup
    todo=[i for i,d in enumerate(dates) if not (out/(d+'.npy')).exists()]
    start=time.time()
    pilots=[i for i in [0,113,137] if i in todo]
    n=138-len(todo); initial=n
    with mp.get_context('fork').Pool(a.jobs) as pool:
        for group in [pilots,[i for i in todo if i not in pilots]]:
            for day in pool.imap_unordered(fit,group):
                n+=1
                t=time.time()-start
                print(n,day,round(t,1),'sec ETA',round(t*(138-n)/(n-initial)),flush=True)
