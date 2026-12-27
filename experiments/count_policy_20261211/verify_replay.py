"""Rescore stored predictions against prices, then compare using archived MLP counts."""
from pathlib import Path
import argparse
import csv
import json
import hashlib
from collections import defaultdict
from evaluate import read, summaries

ROOT=Path(__file__).resolve().parents[2]


def verify(folder, merged, output):
    audit=json.loads((folder/'audit.json').read_text())
    for name,h in audit['merged_sha256'].items():
        if hashlib.sha256((merged/name).read_bytes()).hexdigest()!=h:
            raise ValueError(f'Changed input: {name}')
    groups=defaultdict(list)
    for row in read(folder/'predictions.csv'):
        groups[row['date']].append(row)
    codes={r['code'] for r in next(iter(groups.values()))}
    prices={(r['date'],s):float(r['etl:adj_close'])/float(r['etl:adj_open'])-1 for s in codes
            for r in read(merged/(s+'.csv')) if r['date'] in groups}
    archived={r['date']:int(r['k']) for r in read(ROOT/'experiments/up_count_workflows/results01/daily.csv') if r['model']=='mlp_free'}
    tree={(r['date'],r['code']):float(r['score']) for r in read(ROOT/'experiments/tree_depth3_vs_depth2/results01/predictions.csv') if r['depth']=='2'}
    daily=read(folder/'daily.csv')
    other=[]
    max_error=0.
    same_tree=same_k=0
    for r in daily:
        d,m,k=r['date'],r['model'],int(r['k'])
        group=groups[d]
        assert len(group)==50 and {s['code'] for s in group}==codes
        assert all(s['source_date']<=r['cutoff']<d for s in group)
        flags=[int(s[m]) for s in group]
        assert set(flags)<={0,1} and sum(flags)==k
        ar=sum((2*f-1)*prices[d,s['code']] for f,s in zip(flags,group))/50
        max_error=max(max_error,abs(ar-float(r['ar'])))
        if d not in archived:
            continue
        if m=='mlp':
            same_tree+=all(abs(float(s['tree'])-tree[d,s['code']])<1e-12 for s in group)
            same_k+=k==archived[d]
        if m in ('mlp','policy_mlp'):
            k=archived[d]
            column='tree' if m=='mlp' else 'policy_tree'
            ranked=sorted(group,key=lambda s:(-float(s[column]),s['code']))
            ar=sum((1 if i<k else -1)*prices[d,s['code']] for i,s in enumerate(ranked))/50
        other.append(dict(date=d,model=m,k=k,ar=ar))
    assert max_error<1e-12
    expected=read(folder/'summary.csv')
    rebuilt=summaries(daily)
    assert len(expected)==len(rebuilt)
    for a,b in zip(expected,rebuilt):
        for key,v in b.items():
            assert abs(v-float(a[key]))<1e-12 if isinstance(v,(int,float)) else v==a[key]
    output.mkdir(parents=True,exist_ok=False)
    for name,rows in [('daily',other),('summary',summaries(other))]:
        with (output/(name+'.csv')).open('x',newline='',encoding='utf-8-sig') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    result=dict(verified_scores=len(daily),max_error=max_error,archive_dates=len(groups.keys()&archived.keys()),
                same_50_tree_scores=same_tree,same_mlp_k=same_k)
    (output/'verification.json').write_text(json.dumps(result,indent=2))
    print(result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('replay','merged-dir','output'):
        p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args()
    verify(a.replay,a.merged_dir,a.output)
