import sys,csv,hashlib,json,zipfile,ctypes as ct
from pathlib import Path
from bisect import bisect_right
from array import array
from datetime import date
from collections import defaultdict
sys.dont_write_bytecode=True
root=Path.cwd()
sys.path.insert(0,str(root/'experiments/night_session_20261123_v5'))
import night_data as nd, v3_frozen as v
out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=False)
def table(name,rows):
    v.write_csv(out/name,rows,list(rows[0]))
raw=root/'data/latest/taifex'; rows=[];bad=[];manifest={}
for p in sorted(raw.rglob('*.csv')):
    data=p.read_bytes();manifest[str(p.relative_to(root))]=hashlib.sha256(data).hexdigest()
    if p.with_suffix('.zip').name in [z.name for z in raw.glob('*.zip')]:
        with zipfile.ZipFile(raw/p.with_suffix('.zip').name) as z:assert data==z.read(p.name)
    a,b=nd.csv_rows(data,str(p.relative_to(root)));rows.extend(a);bad.extend(b)
night=nd.front_contracts(rows)
nd.save(out,rows,manifest,bad)
with (root/'data/external/taifex/merged_1125/night_sessions.csv').open(encoding='utf-8-sig') as f:
    for r in csv.DictReader(f):
        assert r['contract']==night[r['trading_date']]['contract']
        assert all(float(r[k])==float(night[r['trading_date']][k]) for k in ['open','high','low','close','volume'])
nx={d:nd.feature_values(r,d) for d,r in night.items()}
folder=root/'data/merged';ids=set(v.template(root/'sample_submission.csv')[1])
answers={s:{r['date']:v.valid_return(r) for r in v.old.read_csv(folder/(s+'.csv'))} for s in ids}
valid=sorted(d for d in set.union(*(set(a) for a in answers.values())) if d not in v.CLOSED and all(a.get(d)!=None for a in answers.values()))
candidates=sorted(d for d in set(valid)|set(night) if '2025-01-01'<=d<='2026-11-24')
rawrows,_,ages=v.build(folder,ids,candidates)
train=[r for r in rawrows if r[3]!=None]
relative,market=v.split_rows(train)
panels=defaultdict(list)
for s,d,x,y in rawrows:
    if s in ids and (s,d) in ages:panels[d].append((s,d,x,None))
del rawrows,train
market_y={d:y for _,d,_,y in market}
lib=ct.CDLL(sys.argv[2]);P=ct.POINTER(ct.c_double)
lib.stats.argtypes=[P,ct.c_int,ct.c_int,P];lib.stats.restype=None
class Pool:
    def __init__(self,rs):
        self.ds=[];self.buf=array('d');self.d=len(rs[0][2])
        for _,d,x,y in sorted(rs,key=lambda r:r[1]):
            self.ds.append(d);self.buf.extend(float('nan') if a is None else a for a in x)
            self.buf.extend((y,2 if d>='2026-10-01' else 1.5 if d>='2025-01-01' else 1))
        self.ptr=ct.cast(self.buf.buffer_info()[0],P)
    def fit(self,cut,ridge):
        d=self.d;n=bisect_right(self.ds,cut);a=(ct.c_double*(3*d+(d+1)**2+d+1))()
        lib.stats(self.ptr,n,d,a);k=3*d
        return v.finish(dict(median=a[:d],mean=a[d:2*d],std=a[2*d:k],gram=[a[k+i*(d+1):k+(i+1)*(d+1)] for i in range(d+1)],rhs=a[-(d+1):],rows=n),ridge)
rel=Pool(relative);del relative
pools={'v3':Pool(market)}
for name,k in [('A',0),('B',1),('C',3)]:
    pools[name]=Pool([(s,d,x+nx[d][:k],y) for s,d,x,y in market if d in nx])
gl=[v.clean_row(r,True) for r in v.old.read_csv(folder/'global_data.csv')]
daily=[];detail=[];excluded=[]
for d in candidates:
    reason='missing official labels' if d not in valid else 'missing night' if d not in nx else 'incomplete v3 feature panel' if len(panels[d])!=50 else ''
    if reason:excluded.append(dict(date=d,reason=reason));continue
    cut=valid[valid.index(d)-1];panel=panels[d]
    if any(ages[s,d]>cut for s in ids):
        strict,_,_=v.build(folder,ids,[d],cutoff=cut);panel=[r for r in strict if r[1]==d];del strict
    else:
        gx=[]
        for col in v.old.GLOBAL:
            obs=[(r['date'],float(r[col])) for r in gl if r['date']<=cut and r[col]!='']
            val=None
            if len(obs)>1 and (date.fromisoformat(d)-date.fromisoformat(obs[-1][0])).days<=10:
                a,b=obs[-2][1],obs[-1][1];val=(b-a)/100000 if col=='TX_OI' else b/a-1
            gx.append(val)
        panel=[(s,d,x[:-len(gx)]+gx,None) for s,_,x,_ in panel]
    if len(panel)!=50:excluded.append(dict(date=d,reason='incomplete cutoff panel'));continue
    mx=v.day_means(panel)[d][0];rm=rel.fit(cut,.1)
    z={s:v.old.predict([a-b if a!=None and b!=None else None for a,b in zip(x,mx)],rm) for s,_,x,_ in panel}
    for name,pool in pools.items():
        sig=v.old.predict(mx+nx[d][:dict(v3=0,A=0,B=1,C=3)[name]],pool.fit(cut,1))
        ranked=sorted(ids,key=lambda s:(-(z[s]+sig),s));raw_up=sum(z[s]+sig>=0 for s in ids);up=max(10,min(40,raw_up))
        contrib=[]
        for i,s in enumerate(ranked):
            y=answers[s][d];pred=int(i<up);contrib.append((2*pred-1)*y)
            detail.append(dict(date=d,variant=name,id=s,prediction=pred,expected=z[s]+sig,actual=y))
        daily.append(dict(date=d,cutoff=cut,variant=name,market=sig,actual=market_y[d],raw_up=raw_up,up=up,ar=sum(contrib)/50))
    if len(daily)%240==0:print(d,flush=True)
table('daily.csv',daily);table('predictions.csv',detail);table('excluded.csv',excluded)
