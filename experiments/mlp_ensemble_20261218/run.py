import argparse,hashlib,platform
from ensemble import *

PERIODS={'phase1':(0,84),'early':(84,113),'dev':(0,113),'competition':(113,137),
         'recent16':(121,137),'recent10':(127,137),'recent5':(132,137),'all':(0,137)}


def windows(x):
    return np.lib.stride_tricks.sliding_window_view(x,5).sum(-1)


def main(out):
    audit=load(SOURCE/'audit.json')
    codes=audit['codes']
    dates=audit['targets']
    files=[SOURCE/'days'/f'{d}.json' for d in dates]
    days=[load(p) for p in files]
    assert [d['date'] for d in days]==dates and len(days)==138
    assert [dates[i] for i in (0,84,113,121,136,137)]==['2026-06-01','2026-10-01','2026-11-16','2026-11-26','2026-12-17','2026-12-18']
    assert days[-1]['actual'] is None
    events,logs=evaluate(days,codes)
    keys=list(events[0][1])
    daily=[]
    ar={key:[] for key in keys}
    counts={key:[] for key in keys}
    actual=[]
    for d,(date,signals) in zip(days,events):
        y=d['actual']
        up=sum(v>0 for v in y) if y else None
        if y: actual.append(up)
        for key,(p,flags,std) in signals.items():
            a=(2*flags-1)@y/50 if y else None
            if y:
                ar[key].append(a)
                counts[key].append(flags.sum())
            daily.append(dict(date=date,model=key,cutoff=d['cutoff'],p=p,k=flags.sum(),seed_sd=std,actual_up=up,ar=a))
    ar={k:np.array(v) for k,v in ar.items()}
    assert len(actual)==137
    def nominate(amplified):
        options=[k for k in keys if ('x' in k)==amplified and k not in ['A1','B1','C1','D1']]
        return max(sorted(options),key=lambda k:windows(ar[k][:113]).mean())
    nominees=[nominate(False),nominate(True)]
    summary=[]; rolling=[]; robust=[]
    for label,(i,j) in PERIODS.items():
        ref=ar['A1'][i:j]
        rng=np.random.default_rng(17)
        idx=(rng.integers(0,j-i-4,(5000,(j-i+4)//5))[:,:,None]+np.arange(5)).reshape(5000,-1)[:,:j-i]
        for k in keys:
            x=ar[k][i:j]
            f=windows(x)
            diff=f-windows(ref)
            if label in ('all','competition'):
                rolling.extend(dict(period=label,model=k,start=dates[i+t],end=dates[i+t+4],ar=v,delta_A1=diff[t]) for t,v in enumerate(f))
            ks=np.array(counts[k][i:j])
            err=ks-actual[i:j]
            path=np.r_[0.,x.cumsum()]
            summary.append(dict(period=label,model=k,n=len(x),mean=x.mean(),total=x.sum(),sd=x.std(ddof=1),
                      drawdown=(np.maximum.accumulate(path)-path).max(),k_mean=ks.mean(),k_sd=ks.std(ddof=1),
                      k0=(ks==0).sum(),k50=(ks==50).sum(),mae=abs(err).mean(),rmse=np.sqrt((err**2).mean()),
                      mean5=f.mean(),median5=np.median(f),best5=max(f),worst5=min(f),p90=np.percentile(f,90),
                      p10=np.percentile(f,10),positive5=(f>0).mean(),above03=(f>.03).mean(),above05=(f>.05).mean(),
                      beat5=(diff>1e-12).mean(),windows=len(f)))
            for b in (['A1',k.split('x')[0]] if 'x' in k else ['A1']):
                delta=x-ar[b][i:j]
                order=np.argsort(-abs(delta),kind='stable')
                lo,hi=np.percentile(delta[idx].mean(1),[2.5,97.5])
                robust.append(dict(period=label,model=k,baseline=b,mean_delta=delta.mean(),
                         wins=(delta>1e-12).sum(),ties=(abs(delta)<=1e-12).sum(),losses=(delta< -1e-12).sum(),
                         removed=' '.join(dates[i+t] for t in order[:3]),drop1=delta[order[1:]].mean(),
                         drop3=delta[order[3:]].mean(),low=lo,high=hi))
    totals={r['model']:r for r in summary if r['period']=='competition'}
    gates={}
    for k in nominees:
        trim=next(r['drop1'] for r in robust if r['period']=='competition' and r['model']==k and r['baseline']=='A1')
        gates[k]=list(map(bool,[totals[k]['total']>totals['A1']['total'],ar[k][-16:].mean()>ar['A1'][-16:].mean(),
                                 totals[k]['beat5']>=.6,trim>0]))
    selected=max([k for k in nominees if all(gates[k])],key=lambda k:totals[k]['total'],default='A1')
    cfg=dict(selected=selected,nominees=nominees,criteria=['competition','recent16','beat5>=0.60','drop1'],passed=gates,
             exploratory=max(keys,key=lambda k:totals[k]['total']),seeds=SEEDS,history=20,temperature=.005,cap=.4)
    print(cfg)
    out.mkdir(parents=True,exist_ok=False)
    for name,rows in [('daily',daily),('summary',summary),('rolling_5day',rolling),('ensemble_weights',logs),('robustness',robust)]:
        write(out/(name+'.csv'),rows)
    dump(out/'selected_config.json',cfg)
    dump(out/'audit.json',dict(numpy=np.__version__,python=platform.python_version(),source=str(SOURCE.relative_to(ROOT)),
         input_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files+[SOURCE/'audit.json']},
         scored=len(actual),pending=dates[-1],seeds=SEEDS,bootstrap='5000 moving blocks of 5, seed 17',
         weight_cutoff='prior 20 complete days only; uniform for shorter history',selection='dev 113 before competition 24'))
    emit(out/'pending'/dates[-1],events[-1],codes,ROOT/f'templates/phase2/{dates[-1]}.csv')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    main(parser.parse_args().output)
