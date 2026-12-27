from pathlib import Path
import sys,csv,json,hashlib
import numpy as np
O=Path(sys.argv[1])
def read(name):
    with (O/(name+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
audit=json.loads((O/'audit.json').read_text())
assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in audit['files'].items())
daily=read('daily')
assert len(daily)==138*9 and len(read('stress_tests'))==138*70
assert len(read('persistence'))==252
for r in daily:assert r['cutoff']<r['date'] and 0<=int(r['K'])<=50
for r in read('stress_tests'):
    if r['case'] in ('z+5','z-5','z+10','z-10') and not r['feature'].startswith('breadth'):
        assert r['trigger']=='1'
for r in read('event_defenses'):
    if r['model']=='M0':
        assert (r['K_zero'],r['K_fixed'])==(('46','30') if r['date']=='2026-12-17' else ('0','21'))
for row in read('summary'):
    if row['period']!='all':continue
    data=[r for r in daily if r['model']==row['model']]
    for k,v in [('MAE',np.mean([abs(int(r['K'])-int(r['actual'])) for r in data])),('AR',np.mean([float(r['AR']) for r in data]))]:
        assert abs(float(row[k])-v)<1e-12
    original={r['date']:int(r['K']) for r in data}
    delta=[abs(int(r[row['model']])-original[r['date']]) for r in read('stress_tests')]
    assert np.isclose(np.mean(delta),float(row['mean']))
print('Natural, stress, persistence and event checks passed')
