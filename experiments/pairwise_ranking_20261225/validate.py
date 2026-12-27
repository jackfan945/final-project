"""Independent checks using only standard-library CSV and saved input snapshots."""
import csv,math,sys,json,hashlib
from collections import defaultdict,Counter
from pathlib import Path
O=Path(sys.argv[1])
H=Path(__file__).resolve().parent
def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def same(x,y):assert math.isclose(float(x),float(y),abs_tol=1e-12),(x,y)
a=json.loads((O/'audit.json').read_text())
for f,h in a['hashes'].items():assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h
stock=defaultdict(list)
for r in read(O/'predictions.csv'):stock[r['model'],r['date']].append(r)
daily=read(O/'daily_portfolio.csv')
assert len(stock)==len(daily)==552
prior={(r['date'],r['code']):r for r in read(H.parent/'tree_mlp_night_20261218/results01/predictions.csv')}
for r in daily:
    key=r['model'],r['date']
    block=sorted(stock.pop(key),key=lambda t:(-float(t['score']),t['code']))
    assert r['cutoff']==a['cut'][key[1]]<key[1]
    assert len({t['code'] for t in block})==len(block)==50
    pnl=ar=0
    for j,t in enumerate(block):
        weight=.1 if j<5 else -.1 if j>=45 else 0.
        same(weight,t['weight'])
        assert int(t['rank'])==j+1 and int(t['up'])==int(j<int(t['K']))
        if key[0]=='A':
            q=prior[t['date'],t['code']]
            same(q['tree'],t['score'])
            same(q['A'],t['up'])
        pnl+=weight*float(t['actual'])
        ar+=(2*int(t['up'])-1)*float(t['actual'])/50
    same(pnl,r['gross']);same(pnl-.002798,r['net']);same(ar,r['ar'])
assert not stock
for row in read(O/'summary.csv'):
    if row['period']=='all':
        x=[float(r['net']) for r in daily if r['model']==row['model']]
        same(math.prod(1+t for t in x)-1,row['total'])
        same(sum(x)/138,row['mean'])
assert len(list((O/'figures').glob('*.png')))==12
print('Verified 27,600 positions, 552 daily portfolios, A scores and decisions, costs, AR, compounded totals and 12 figures.')
