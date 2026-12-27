"""Aggregate clipped breadth probabilities before rounding. No same-day labels."""
from pathlib import Path
import csv,json
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
SOURCE=HERE.parent/'tree_mlp_night_20261218/results01'
SEEDS=['17','42','87','123','2026']
GROUPS={'A':(0,'plain'),'B':(0,'night'),'C':(1,'plain'),'D':(1,'night')}
AMPLIFY=['A2','B2','C2','D2','H1','H2']


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path,rows):
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def dump(path,data):
    with path.open('x',encoding='utf-8') as f:
        json.dump(data,f,indent=2,ensure_ascii=False,allow_nan=False)


def weights(past):
    if len(past)<20:
        return np.full(5,.2)
    z=np.mean([v for _,v in past[-20:]],axis=0)/.005
    w=np.exp(z-z.max())
    clipped=np.zeros(5,bool)
    while True:
        if w[~clipped].sum()<1e-200:
            rest=z[~clipped]
            w[~clipped]=np.exp(rest-rest.max())
        w[~clipped]*=(1-.4*clipped.sum())/w[~clipped].sum()
        if max(w)<=.4:
            return w
        clipped|=w>.4
        w[clipped]=.4


def pick(order,p):
    flags=np.zeros(50,int)
    flags[order[:int(50*p+.5)]]=1
    return flags


def evaluate(days,codes):
    past={g:[] for g in GROUPS}
    logs=[]
    events=[]
    assert len(set(codes))==50 and codes==sorted(codes)
    for d in days:
        date=d['date']
        assert d['cutoff']<date and (not events or events[-1][0]<=d['cutoff'])
        orders=[np.argsort(-np.asarray(v),kind='stable') for v in d['scores']]
        assert np.shape(orders)==(2,50) and np.isfinite(d['scores']).all()
        probs={}
        for g,(j,name) in GROUPS.items():
            p=np.array([d['fits'][name][s] for s in SEEDS])
            assert np.all((p>=0)&(p<=1))
            h=past[g][-20:]
            w=weights(h)
            assert np.isclose(w.sum(),1) and max(w)<=.4 and all(t<date for t,_ in h)
            logs.append(dict(date=date,group=g,n=len(h),start=h[0][0] if h else '',end=h[-1][0] if h else '',
                             **dict(zip(SEEDS,w))))
            values=[p[0],p.mean(),np.median(p),np.sort(p)[1:-1].mean(),w@p]
            for i,v in enumerate(values,1):
                probs[g+str(i)]=(j,float(v),float(p.std()))
        for j in range(2):
            allp=[d['fits'][name][s] for name in ['plain','night'] for s in SEEDS]
            probs['H'+str(j+1)]=(j,(probs['A2'][1]+probs['B2'][1])/2,float(np.std(allp)))
        for key in AMPLIFY:
            j,p,std=probs[key]
            for mult in (1.25,1.5):
                probs[f'{key}x{mult:.2f}']=(j,float(np.clip(.5+mult*(p-.5),0,1)),std)
        assert len(probs)==34
        signals={key:(p,pick(orders[j],p),std) for key,(j,p,std) in probs.items()}
        events.append((date,signals))
        if d.get('actual') is not None:
            y=np.asarray(d['actual'])
            assert y.shape==(50,) and np.isfinite(y).all()
            for g,(j,name) in GROUPS.items():
                past[g].append((date,[(2*pick(orders[j],d['fits'][name][s])-1)@y/50 for s in SEEDS]))
    return events,logs


def emit(out,event,codes,template):
    date,signals=event
    with template.open(encoding='utf-8-sig') as f:
        head,*rows=csv.reader(f)
    assert head[1:]==[date] and sorted(r[0] for r in rows)==codes
    for name,(p,flags,_) in signals.items():
        folder=out/name
        folder.mkdir(parents=True,exist_ok=False)
        write(folder/'submission.csv',[{head[0]:r[0],date:int(flags[codes.index(r[0])])} for r in rows])
