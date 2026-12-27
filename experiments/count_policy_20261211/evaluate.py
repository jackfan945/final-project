"""Summarize paired AR or score the first five genuinely pre-open snapshots."""
import argparse
import csv
import hashlib
import json
from datetime import date, datetime, time
from pathlib import Path
from statistics import mean
from policy import TAIPEI

EPS=1e-12
PAIRS=[(f'{c}_{bound}',f'A_{bound}') for bound in ('bound','free') for c in ('B','C')]
PAIRS += [(f'{c}_{bound}','mlp') for bound in ('bound','free') for c in ('A','B','C')]
PAIRS += [('policy_mlp','mlp')]
CANDIDATES=('B_bound','C_bound','policy_mlp')
FIRST_FIVE=('2026-12-14','2026-12-15','2026-12-16','2026-12-17','2026-12-18')


def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def paired(rows,period):
    delta=[v-b for _,v,b in rows]
    j=max(range(len(delta)),key=lambda i:abs(delta[i]))
    kept=delta[:j]+delta[j+1:]
    return dict(period=period,days=len(rows),candidate_ar=mean(v for _,v,_ in rows),
                base_ar=mean(b for _,_,b in rows),mean_delta=mean(delta),sum_delta=sum(delta),
                wins=sum(v>EPS for v in delta),ties=sum(abs(v)<=EPS for v in delta),
                losses=sum(v< -EPS for v in delta),excluded=rows[j][0],
                without_extreme=mean(kept) if kept else None)


def summaries(daily,live=False):
    periods={'first_five':('0000','9999')} if live else {
        'phase1':('2026-06-01','2026-09-30'),'early':('2026-10-01','2026-11-15'),
        'competition':('2026-11-16','2026-12-10'),'policy':('2026-11-23','2026-12-10')}
    records={(r['date'],r['model']):r for r in daily}
    if len(records)!=len(daily):
        raise ValueError('Duplicate date/model')
    result=[]
    for period,(start,end) in periods.items():
        for candidate,base in PAIRS:
            if not live and candidate=='policy_mlp' and period!='policy':
                continue
            group=sorted((d,float(r['ar']),float(records[d,base]['ar'])) for (d,model),r in records.items()
                         if model==candidate and start<=d<=end)
            if group:
                result.append(dict(candidate=candidate,base=base,**paired(group,period)))
    return result


def score_forward(history,folders,merged,output):
    from run import core, digest, write_table
    history_audit=json.loads((history/'audit.json').read_text())
    if history_audit['kind']!='replay' or max(history_audit['targets'])>=FIRST_FIVE[0]:
        raise ValueError('Expected the frozen pre-forward replay')
    if datetime.now(TAIPEI)<datetime.combine(date.fromisoformat(FIRST_FIVE[-1]),time(13,30),TAIPEI):
        raise ValueError('Fifth prospective session has not closed')
    rows=[]
    seen=set()
    for folder in folders:
        audit=json.loads((folder/'audit.json').read_text())
        day,=audit['targets']
        if day in seen or audit['kind']!='live':
            raise ValueError('Expected distinct live dates')
        seen.add(day)
        timestamp=datetime.fromisoformat(audit['generated_at'])
        if (timestamp.tzinfo is None or timestamp>=datetime.combine(date.fromisoformat(day),time(8,30),TAIPEI)
                or datetime.fromisoformat(history_audit['generated_at'])>=timestamp):
            raise ValueError('Snapshot not frozen within the prospective window')
        if audit['backend']!=history_audit['backend'] or audit['code_sha256']!=history_audit['code_sha256']:
            raise ValueError('Replay and prospective settings differ')
        pred=read(folder/'predictions.csv')
        if digest(folder/'predictions.csv')!=audit['prediction_sha256']:
            raise ValueError('Snapshot predictions changed')
        _,ordered,_=core.template(folder/'mlp.csv')
        if len(pred)!=50 or {r['code'] for r in pred}!=set(ordered) or {r['date'] for r in pred}!={day}:
            raise ValueError('Invalid prospective stock universe')
        returns={}
        for s in ordered:
            source=[r for r in core.old.read_csv(merged/(s+'.csv')) if r['date']==day]
            returns[s]=core.valid_return(source[0]) if len(source)==1 else None
        if any(v is None for v in returns.values()):
            raise ValueError(f'Incomplete realized returns for {day}')
        for log in read(folder/'daily.csv'):
            model=log['model']
            flags=[int(r[model]) for r in pred]
            if (any(v not in (0,1) for v in flags) or sum(flags)!=int(log['k'])
                    or log['cutoff']>=day or log['date']!=day):
                raise ValueError('Snapshot labels/count inconsistent')
            ar=mean((2*v-1)*returns[r['code']] for r,v in zip(pred,flags))
            rows.append(dict(date=day,model=model,k=sum(flags),ar=ar))
    if seen!=set(FIRST_FIVE):
        raise ValueError('Need the first five pre-specified sessions (12/14 through 12/18)')
    summary=summaries(rows,live=True)
    hist=read(history/'summary.csv')
    eligible=[]
    for candidate in CANDIDATES:
        period='policy' if candidate=='policy_mlp' else 'competition'
        older=next((r for r in hist if r['period']==period and r['base']=='mlp' and r['candidate']==candidate),None)
        fresh=next((r for r in summary if r['base']=='mlp' and r['candidate']==candidate),None)
        if (older and fresh and float(older['mean_delta'])>0 and fresh['days']==5 and fresh['wins']>=3
                and fresh['mean_delta']>0 and fresh['without_extreme']>0):
            eligible.append((fresh['without_extreme'],candidate))
    output.mkdir(parents=True,exist_ok=False)
    write_table(output/'daily.csv',rows)
    write_table(output/'summary.csv',summary)
    core.write_json(output/'decision.json',dict(selected=max(eligible)[1] if eligible else 'mlp',
                    eligible=eligible,dates=sorted(seen),replay=str(history)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--history',type=Path,required=True)
    parser.add_argument('--snapshots',type=Path,nargs=5,required=True)
    parser.add_argument('--merged-dir',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    score_forward(args.history,args.snapshots,args.merged_dir,args.output)
