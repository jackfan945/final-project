"""Paired TX return study. Launch from the project root with --output NEW_DIR."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
import argparse
from bisect import bisect_right
from collections import defaultdict
import csv
import hashlib
import importlib.util
import json
import multiprocessing as mp
from pathlib import Path
import platform
import sys
import time
import zipfile

import numpy as np
from seeded import mlp

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
EXP=ROOT/'experiments'
POLICY=EXP/'count_policy_20261211'
sys.path[:0]=[str(POLICY),str(EXP/'night_session_20261123_v5')]
import night_data as nd
spec=importlib.util.spec_from_file_location('policy_replay',POLICY/'run.py')
base=importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
core=base.core
SEEDS=(17,42,87,123,2026)
LAST='2026-12-17'
PENDING='2026-12-18'
VARIANTS={'A':(0,'plain'),'B':(0,'night'),'C':(1,'plain'),'D':(1,'night')}


def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def write(p,rows):
    core.write_csv(p,rows,list(rows[0]))


def atomic(p,obj):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf-8')
    tmp.replace(p)


def nights(folder):
    rows,bad,manifest=[],[],{}
    for p in sorted(folder.rglob('*.csv')):
        raw=p.read_bytes()
        manifest[str(p.relative_to(folder))]=hashlib.sha256(raw).hexdigest()
        z=folder/(p.stem+'.zip')
        if z.exists():
            with zipfile.ZipFile(z) as archive:
                if archive.read(p.name)!=raw:
                    raise ValueError(f'ZIP differs from {p}')
            manifest[z.name]=base.digest(z)
        valid,rejected=nd.csv_rows(raw,p.name)
        rows.extend(valid)
        bad.extend(rejected)
    sessions=nd.front_contracts(rows)
    return sessions,{d:nd.feature_values(r,d)[0] for d,r in sessions.items()},manifest,bad


def prepare(folder,codes,targets,end,night,backend):
    files=sorted(p for p in folder.glob('*.csv') if p.stem.isdigit())
    expected=set(json.loads((ROOT/'data/history/info.json').read_text(encoding='utf-8-sig'))['Top100@Y'])
    if {p.stem for p in files}!=expected or not set(codes)<=expected:
        raise ValueError('Stock universe mismatch')
    raw={p.stem:[r for r in core.old.read_csv(p) if r['date']<=end] for p in files if p.stem in codes}
    gl=[core.clean_row(r,True) for r in core.old.read_csv(folder/'global_data.csv') if r['date']<=end]
    series={}
    for col in core.old.GLOBAL:
        pairs=[(r['date'],float(r[col])) for r in gl if r[col]!='']
        series[col]=([d for d,v in pairs],[v for d,v in pairs])
    mx,my,tests,answers=base.breadth_features(raw,codes,series,set(targets))
    days=sorted(d for d in answers if len(answers[d])==50)[5:]
    assert len(days)==len(my) and all(d in night for d in days+targets)
    mn=np.array([night[d] for d in days])
    del raw
    rows,_,ages=core.build(folder,set(codes),targets,cutoff=end)
    # Use exactly the same stock rows in the two tree fits.
    excluded=sorted({r[1] for r in rows if r[3] is not None and r[1] not in night})
    train=sorted((r for r in rows if r[3] is not None and r[1]<=end and r[1] in night),key=lambda r:r[1])
    dates=[r[1] for r in train]
    x=base.design(train)
    y=np.clip([r[3] for r in train],-.15,.15)
    w=np.array([2. if d>='2026-10-01' else 1.5 if d>='2025-01-01' else 1. for d in dates])
    nx=np.column_stack((x,[night[d] for d in dates]))
    lookup={(s,d):feat for s,d,feat,_ in rows if (s,d) in ages}
    panels={}
    actual={}
    for d in targets:
        n,market,cut=tests[d]
        stop=bisect_right(dates,cut)
        assert days[n-1]==cut<d and dates[stop-1]<=cut and (stop==len(dates) or dates[stop]>cut)
        assert all(ages[s,d]<=cut for s in codes)
        g=base.global_features(series,d,cut)
        test=base.design([(s,d,list(lookup[s,d][:20])+g,None) for s in codes])
        panels[d]=(cut,stop,n,test,market,night[d])
        if d<=end:
            actual[d]=[answers[d][s] for s in codes]
    return (base.tree_fit(backend),x,nx,y,w,mx,my,mn,panels),actual,excluded


def scale(x,test):
    med=np.nan_to_num(np.nanmedian(x,axis=0))
    x=np.where(np.isnan(x),med,x)
    avg,sd=x.mean(0),x.std(0)
    sd[sd==0]=1
    return (x-avg)/sd,(np.where(np.isnan(test),med,test)-avg)/sd


def fit_day(d):
    tree,x,nx,y,w,mx,my,mn,panels=STATE
    cut,stop,n,test,market,night=panels[d]
    scores=[tree(x[:stop],y[:stop],w[:stop],test),
            tree(nx[:stop],y[:stop],w[:stop],np.column_stack((test,np.full(len(test),night))))]
    a,b=scale(mx[:n],np.array(market))
    c,e=scale(np.column_stack((mx[:n],mn[:n])),np.r_[market,night])
    assert np.allclose(c[:,:-1],a) and np.allclose(e[:-1],b)
    fits={}
    for key,u,v in [('plain',a,b),('night',c,e),('zero',np.column_stack((a,np.zeros(n))),np.r_[b,0.])]:
        fits[key]={str(seed):float(np.clip(mlp(u,my[:n],v,seed),0,1)) for seed in SEEDS}
    return dict(date=d,cutoff=cut,stock_rows=stop,market_days=n,night=night,
                scores=[z.tolist() for z in scores],fits=fits)


def decisions(day,group,seed=17,zero=False):
    tree,count=VARIANTS[group]
    p=day['fits']['zero' if zero else count][str(seed)]
    k=int(50*p+.5)
    order=np.argsort(-np.array(day['scores'][tree]),kind='stable')
    flags=np.zeros(50,dtype=int)
    flags[order[:k]]=1
    return p,k,flags


def emit(folder,day,codes,template):
    header,ordered,dates=core.template(template)
    assert dates==[day['date']] and sorted(ordered)==codes
    for group in VARIANTS:
        p,k,flags=decisions(day,group)
        path=folder/group
        path.mkdir(parents=True,exist_ok=False)
        write(path/'submission.csv',[{header[0]:s,dates[0]:int(flags[codes.index(s)])} for s in ordered])
        atomic(path/'audit.json',dict(date=dates[0],cutoff=day['cutoff'],group=group,k=k,
               predicted_breadth=p,night_return=day['night'],tree_night=group in 'CD',mlp_night=group in 'BD'))


def sweep(folder,out,targets,codes,end,night,backend,workers,resume):
    global STATE
    STATE,actual,excluded=prepare(folder,codes,targets,end,night,backend)
    out.mkdir(exist_ok=resume)
    todo=[d for d in targets if not (out/(d+'.json')).exists()]
    start=time.monotonic()
    if workers>1:
        pool=mp.get_context('fork').Pool(workers)
        it=pool.imap_unordered(fit_day,todo)
    else:
        it=map(fit_day,todo)
    try:
        for i,day in enumerate(it,1):
            d=day['date']
            day['actual']=actual.get(d)
            atomic(out/(d+'.json'),day)
            elapsed=time.monotonic()-start
            print(f"[{i+len(targets)-len(todo)}/{len(targets)}] {d} saved, elapsed {elapsed:.0f}s, ETA {elapsed*(len(todo)-i)/i:.0f}s",flush=True)
    finally:
        if workers>1:
            pool.close()
            pool.join()
        del STATE
    return excluded


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--backend',choices=['offline','sklearn'],default='sklearn')
    parser.add_argument('--workers',type=int,default=1)
    args=parser.parse_args()
    if args.workers<1 or (args.workers>1 and 'fork' not in mp.get_all_start_methods()):
        parser.error('Use one worker on Windows')
    out=args.output
    out.mkdir(exist_ok=args.resume,parents=True)
    print('Reading TAIFEX files...',flush=True)
    sessions,night,manifest,bad=nights(ROOT/'data/latest/taifex')
    prev=read(EXP/'tx_long_20261125/results01/night_sessions.csv')
    for r in prev:
        s=sessions[r['trading_date']]
        assert r['contract']==s['contract'] and all(float(r[k])==s[k] for k in ('open','high','low','close','volume'))
    original=ROOT/'data/merged'
    folder=ROOT/'data/experiments/txoi_20261218/merged'
    temp=ROOT/f'templates/phase2/{PENDING}.csv'
    codes=sorted(core.template(temp)[1])
    targets=sorted({r['date'] for r in read(EXP/'beta_neutral_20261218/results01/daily.csv')})+[PENDING]
    assert len(targets)==138 and targets[-2]==LAST
    hashes={p.name:base.digest(p) for p in sorted(folder.glob('*.csv'))}
    assert all(base.digest(original/name)==h for name,h in hashes.items() if name!='global_data.csv')
    raw=read(original/'global_data.csv')
    fix=read(folder/'global_data.csv')
    assert len(raw)==len(fix) and [(a['date'],a['TX_OI'],b['TX_OI']) for a,b in zip(raw,fix) if a!=b]==[('2026-12-16','0.0','-99571.0')]
    assert all(dict(a,TX_OI=b['TX_OI'])==b for a,b in zip(raw,fix))
    info=dict(backend=args.backend,python=platform.python_version(),numpy=np.__version__,seeds=list(SEEDS),
              codes=codes,targets=targets,sources=hashes,taifex=manifest,raw_global=base.digest(original/'global_data.csv'),
              night_days=len(night),verified=len(prev),excluded_contract_rows=len(bad),
              availability='Assumed 07:00 Asia/Taipei by attribution date, signal 08:30. Not historical publication timestamps.',
              training='100 stocks / market target 50, prior complete date. Night appended once after design.',
              code={p.relative_to(EXP).as_posix():base.digest(p) for p in [HERE/'run.py',HERE/'seeded.py',POLICY/'run.py',POLICY/'offline.py',
                    EXP/'weighted_logistic_20261126/run.py',
                    POLICY/'histogram.cpp',Path(core.__file__),Path(core.old.__file__),Path(nd.__file__)]})
    if args.backend=='sklearn':
        import sklearn
        info['sklearn']=sklearn.__version__
    else:
        info['library']=base.digest(Path(os.environ['COUNT_POLICY_HIST_LIB']))
    if (out/'audit.json').exists():
        previous=json.loads((out/'audit.json').read_text(encoding='utf-8'))
        if previous!=info:
            raise ValueError('Inputs/backend changed. Use a new directory.')
    else:
        if any(out.iterdir()):
            raise ValueError('Cannot resume an unrelated directory')
        write(out/'night_sessions.csv',[sessions[d] for d in sorted(sessions)])
        if bad:
            write(out/'excluded_contracts.csv',bad)
        atomic(out/'audit.json',info)
    print('Building panels, then fitting daily models...',flush=True)
    excluded=sweep(folder,out/'days',targets,codes,LAST,night,args.backend,args.workers,args.resume)
    print('Original TX_OI sensitivity...',flush=True)
    sweep(original,out/'raw',targets[-2:],codes,LAST,night,args.backend,args.workers,args.resume)
    atomic(out/'coverage.json',dict(excluded_stock_dates=excluded))
    if not (out/'pending'/PENDING).exists():
        import tempfile
        with tempfile.TemporaryDirectory(dir=out) as staging:
            target=Path(staging)/PENDING
            emit(target,json.loads((out/'days'/f'{PENDING}.json').read_text()),codes,temp)
            (out/'pending').mkdir(exist_ok=True)
            target.rename(out/'pending'/PENDING)
    print('Daily fits complete. Run analyze.py for summary and plots.')


if __name__=='__main__':
    main()
