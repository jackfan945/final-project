import csv,json,sys,hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
O=Path(sys.argv[1])
def read(name):
    with (O/(name+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
a=json.loads((O/'audit.json').read_text())
assert all(hashlib.sha256(Path(f).read_bytes()).hexdigest()==h for f,h in a['hashes'].items())
daily={(r['date'],r['model']):r for r in read('daily')}
assert len(daily)==3312
trades=defaultdict(list)
for r in read('predictions'):trades[r['date'],r['model']].append(r)
assert set(trades)==set(daily)
for key,row in daily.items():
    d,m=key; stocks=sorted(trades[key],key=lambda r:(-float(r['score']),r['code']))
    assert len(stocks)==len(set(t['code'] for t in stocks))==50
    assert d>row['cutoff']==a['cut'][d]
    ret=np.array([float(t['actual']) for t in stocks])
    for j,t in enumerate(stocks):
        assert int(t['rank'])==j+1 and float(t['weight'])==(.1 if j<5 else -.1 if j>=45 else 0.)
    k=int(stocks[0]['K'])
    assert abs((ret[:5].sum()-ret[-5:].sum())/10-.002798-float(row['net']))<1e-12
    assert abs((ret[:k].sum()-ret[k:].sum())/50-float(row['AR']))<1e-12
    assert float(row['distinct'])==len(set(float(t['score']) for t in stocks))
for r in read('summary'):
    if r['period']=='all':
        net=np.array([float(q['net']) for q in daily.values() if q['model']==r['model']])
        assert np.isclose((net+1).prod()-1,float(r['total']))
        assert len(net)==138
p=[r for r in read('paired') if r['holm']]
assert len(p)==22 and all(float(r['p'])<=float(r['holm'])<=1 for r in p)
print('24 models / 3312 daily portfolios / 165600 rows / Holm family OK')
