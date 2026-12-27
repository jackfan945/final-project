"""Verify the offline control against the saved 12/11 production forecast."""
from pathlib import PureWindowsPath
from run import ROOT, core, design, digest, market_k, breadth_features, tree_fit
import argparse
import csv
import json
import numpy as np
from pathlib import Path


def check(folder, out):
    saved=ROOT/'submissions/phase2/2026-12-11/tree_mlp_01'
    audit=json.loads((saved/'audit.json').read_text(encoding='utf-8-sig'))
    day,cutoff=audit['target'],audit['cutoff']
    expected=list(csv.DictReader((saved/'prediction_details.csv').open(encoding='utf-8-sig')))
    _,codes,_=core.template(saved/'submission.csv')
    rows,paths,_=core.build(folder,set(codes),[day],cutoff)
    if any(digest(folder/PureWindowsPath(name).name)!=h for name,h in audit['source_hashes'].items()):
        raise ValueError('Input hashes differ from the archived forecast')
    raw={s:core.old.read_csv(folder/(s+'.csv')) for s in codes}
    glob=[core.clean_row(r,True) for r in core.old.read_csv(folder/'global_data.csv')]
    series={}
    for col in core.old.GLOBAL:
        pairs=[(r['date'],core.old.number(r,col)) for r in glob if core.old.number(r,col) is not None]
        series[col]=([d for d,_ in pairs],[v for _,v in pairs])
    xm,ym,market,_=breadth_features(raw,codes,series,{day})
    n,test,last=market[day]
    k=market_k(xm[:n],ym[:n],test)
    assert last==cutoff
    train=sorted((r for r in rows if r[3] is not None and r[1]<=cutoff),key=lambda r:r[1])
    test=[r for r in rows if r[1]==day and r[0] in codes]
    y=np.clip([r[3] for r in train],-.15,.15)
    w=np.array([2. if r[1]>='2026-10-01' else 1.5 if r[1]>='2025-01-01' else 1. for r in train])
    scores=tree_fit('offline')(design(train),y,w,design(test))
    by_code={r[0]:z for r,z in zip(test,scores)}
    ranking=sorted(codes,key=lambda s:(-by_code[s],s))
    actual=[r['stock_id'] for r in expected]
    record=dict(date=day,verified_hashes=len(paths),training_rows=len(train),stored_rows=audit['stock_training_rows'],
                recomputed_k=k,stored_k=audit['up_count'],same_rank_positions=sum(a==b for a,b in zip(ranking,actual)),
                top_k_overlap=len(set(ranking[:k])&set(actual[:audit['up_count']])),
                max_score_difference=max(abs(by_code[r['stock_id']]-float(r['expected_return'])) for r in expected))
    core.write_json(out,record)
    print(record)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    check(ROOT/'data/merged',p.parse_args().output)
