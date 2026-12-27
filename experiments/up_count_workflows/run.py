"""Replay both count policies on frozen results01 rankings."""
import argparse
import csv
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path
from statistics import mean
import numpy as np
from models import cart, market_logistic, mlp, ridge

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/exposure_compare_20261115_v3'))
import daily_v3 as core

def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def merged(name):
    base = read(ROOT/'data/merged'/name)
    group = 'global' if name=='global_data.csv' else 'market'
    recent = read(ROOT/'data/latest'/group/name)
    return [r for r in base if r['date']<='2026-11-26']+[r for r in recent if '2026-11-26'<r['date']<='2026-12-09']

def period(d):
    return 'phase1' if d<'2026-10' else 'early' if d<'2026-11-16' else 'competition' if d<'2026-11-27' else 'extension'

def bounded(k):
    return max(10,min(40,k))

def main(out):
    source=ROOT/'experiments/tree_depth3_vs_depth2/results01'
    ref={r['date']:r for r in read(source/'daily.csv') if r['rule']=='bounded'}
    ranks=defaultdict(list)
    for r in read(source/'predictions.csv'):
        if r['depth']=='2':
            ranks[r['date']].append((int(r['rank']),r['code'],float(r['score'])))
    codes={s for _,s,_ in ranks[min(ranks)]}
    answers=defaultdict(dict)
    for s in sorted(codes):
        for r in merged(s+'.csv'):
            v=core.valid_return(r)
            if v is not None and r['date'] not in core.CLOSED:
                answers[r['date']][s]=v
    glob=[core.clean_row(r,True) for r in merged('global_data.csv')]
    history=[]
    X=[]
    Y=[]
    thresholds=np.arange(-8,9)/4000
    past=[]
    output=[]
    pending=[]
    for d in sorted(set(ranks)|{d for d,v in answers.items() if len(v)==50}):
        actual=answers.get(d,{})
        full=len(actual)==50
        breadth=sum(v>0 for v in actual.values())/50 if full else None
        if len(history)>=5:
            cutoff=history[-1][0]
            obs=history[-5:]
            features=[obs[-1][1],mean(i[1] for i in obs),obs[-1][2],mean(i[2] for i in obs)]
            for col in core.old.GLOBAL:
                values=[(r['date'],core.old.number(r,col)) for r in glob if r['date']<=cutoff and core.old.number(r,col) is not None]
                value=np.nan
                if len(values)>=2 and (date.fromisoformat(d)-date.fromisoformat(values[-1][0])).days<=10:
                    a,b=values[-2][1],values[-1][1]
                    value=(b-a)/100000 if col=='TX_OI' else b/a-1
                features.append(value)
            if d in ranks:
                assert cutoff==ref[d]['cutoff'] and cutoff<d
                ranked=sorted(ranks[d])
                assert len(ranked)==len(codes)==50 and {s for _,s,_ in ranked}==codes
                scores=np.array([v for _,_,v in ranked])
                assert np.all(np.diff(scores)<=0)
                counts=(scores[:,None]>=thresholds).sum(0)
                decisions={'logistic':(int(ref[d]['k']),None),'top25':(25,None),'down':(0,None),'up':(50,None)}
                matrix=np.array(X)
                med=np.nanmedian(matrix,axis=0)
                med=np.nan_to_num(med)
                matrix=np.where(np.isnan(matrix),med,matrix)
                avg,std=matrix.mean(0),matrix.std(0)
                std[std==0]=1
                test=(np.where(np.isnan(features),med,features)-avg)/std
                train=(matrix-avg)/std
                for name,func in [('ridge',ridge),('cart',cart),('mlp',mlp),('market_logistic',market_logistic)]:
                    pred=func(train,np.array(Y),test)
                    if name == 'market_logistic':
                        market_probability = float(pred)
                    k=int(np.floor(50*np.clip(pred,0,1)+.5))
                    decisions[name+'_free']=(k,None)
                    decisions[name+'_bound']=(bounded(k),None)
                for j,tag in enumerate(['free','bound']):
                    kvec=counts if j==0 else np.clip(counts,10,40)
                    best=8
                    if len(past)>=30:
                        perf=np.mean([v[j] for v in past[-60:]],axis=0)
                        best=min(range(17),key=lambda i:(-round(perf[i],15),abs(i-8),i))
                    for name,i in [('zero',8),('cal',best)]:
                        decisions[name+'_'+tag]=(int(kvec[i]),thresholds[i])
                if full:
                    returns=np.array([actual[s] for _,s,_ in ranked])
                    curve=(-sum(returns)+2*np.r_[0.,np.cumsum(returns)])/50
                    assert abs(curve[int(ref[d]['k'])]-float(ref[d]['a']))<1e-12
                    past.append([curve[counts],curve[np.clip(counts,10,40)]])
                for name,(k,t) in decisions.items():
                    output.append(dict(date=d,period=period(d),cutoff=cutoff,model=name,k=k,market_probability=market_probability if name.startswith("market_logistic_") else None,threshold=t,actual_count=round(50*breadth) if full else None,ar=curve[k] if full else None))
                    if not full:
                        pending.extend(dict(date=d,model=name,code=s,prediction=int(rank<=k)) for rank,s,_ in ranked)
            if full:
                X.append(features)
                Y.append(breadth)
        if full:
            history.append((d,breadth,mean(actual.values())))
    daily={(r['date'],r['model']):r for r in output}
    summary=[]
    comparisons=[]
    for name in sorted({r['model'] for r in output}):
        for phase in ['phase1','early','competition','extension']:
            group=[r for r in output if r['model']==name and r['period']==phase and r['ar'] is not None]
            def compare(base):
                ds=[r['ar']-daily[r['date'],base]['ar'] for r in group]
                j=np.argmax(np.abs(ds))
                return dict(delta=mean(ds),wins=sum(v>1e-12 for v in ds),ties=sum(abs(v)<=1e-12 for v in ds),losses=sum(v< -1e-12 for v in ds),excluded=group[j]['date'],without_extreme=mean(ds[:j]+ds[j+1:]))
            summary.append(dict(model=name,period=phase,days=len(group),ar=mean(r['ar'] for r in group),mae=mean(abs(r['k']-r['actual_count']) for r in group),**compare('logistic')))
            if name in ['ridge_bound','cart_bound','mlp_bound','market_logistic_bound']:
                base=name.replace('bound','free')
                raw=[daily[r['date'],base]['k'] for r in group]
                comparisons.append(dict(model=name,period=phase,below10=sum(k<10 for k in raw),above40=sum(k>40 for k in raw),at10=raw.count(10),at40=raw.count(40),**compare(base)))
    out.mkdir(parents=True,exist_ok=False)
    for name,rows in [('daily',output),('summary',summary),('bounds',comparisons),('pending',pending)]:
        core.write_csv(out/(name+'.csv'),rows,list(rows[0]))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    main(parser.parse_args().output)
