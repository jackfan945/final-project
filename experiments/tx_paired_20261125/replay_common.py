"""Re-fit the daily market component, reusing dated v3 relative-model fits."""
import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

sys.dont_write_bytecode = True
root = Path(__file__).resolve().parents[2]
previous = root / 'experiments/night_session_20261123_v5'
sys.path.insert(0, str(previous))
import night_v5 as experiment
from night_data import feature_values
core = experiment.core

def replay(output, nights):
    _, ids, _ = core.template(root/'sample_submission.csv')
    stock_ids = set(ids)
    historic = previous/'baseline_current_run01/daily_models'
    folders = {p.name:p/'v3' for p in historic.iterdir() if p.is_dir()}
    for d in ('2026-11-24','2026-11-25'):
        folders[d] = root/'submissions/phase2'/d/'v3_01'
    folder = root/'data/merged'
    # v3 constructs each feature using strictly earlier observations. Training
    # and scoring below slice by date; also verify forecast scores individually
    # against predictions made by physically truncated daily v3 fits.
    rows, _, ages = core.build(folder, stock_ids, sorted(folders))
    dates = {}
    for row in rows:
        if row[3] is not None:
            dates.setdefault(row[1], []).append(row)
    means = core.day_means([r for r in rows if r[3] is not None])
    history = [('market',d,*means[d]) for d in sorted(means)]
    daily = []
    details = []
    for d, saved in sorted(folders.items()):
        auditpath = saved/'audit.json' if (saved/'audit.json').exists() else saved.parent/'audit.json'
        audit = json.loads(auditpath.read_text(encoding='utf8'))
        cutoff = audit.get('input_cutoff',audit.get('as_of'))
        assert cutoff < d and all(ages[s,d] <= cutoff for s in ids)
        train = [r for r in history if r[1] <= cutoff]
        panel = [(s,t,x,None) for s,t,x,y in rows if t==d and s in stock_ids]
        assert {r[0] for r in panel} == stock_ids and len(panel)==50
        mx = core.day_means(panel)[d][0]
        model = json.loads((saved/'model.json').read_text())
        scores = core.decisions(panel,model,stock_ids)
        with (saved/'prediction_details.csv').open(encoding='utf-8-sig') as f:
            original = {r['stock_id']:float(r['expected_return']) for r in csv.DictReader(f)}
        error = max(abs(r['expected_return']-original[r['stock_id']]) for r in scores)
        if error >= 1e-12:
            strict,_,_ = core.build(folder, stock_ids, [d], cutoff=cutoff)
            panel = [r for r in strict if r[1]==d]
            train = [('market',t,x,y) for t,(x,y) in sorted(core.day_means([r for r in strict if r[3] is not None]).items())]
            mx = core.day_means(panel)[d][0]
            scores = core.decisions(panel,model,stock_ids)
            assert max(abs(r['expected_return']-original[r['stock_id']]) for r in scores)<1e-12, d
        fit = core.finish(core.sufficient(train),1.)
        base = core.old.predict(mx,fit)
        assert abs(base-core.old.predict(mx,model['market']))<1e-12
        signals = {'v3':base}
        if nights is not None:
            common = [row for row in train if row[1] in nights]
            assert common and common[-1][1] < d
            if d not in nights: raise ValueError('Unresolved target night '+d)
            for name,k in [('A',0),('B',1),('C',3)]:
                aug = [(s,t,x+(feature_values(nights[t],t)[:k] if t in nights else [None]*k),y) for s,t,x,y in common]
                fit = core.finish(experiment.sufficient(aug),1.)
                signals[name] = core.old.predict(mx+feature_values(nights[d],d)[:k],fit)
        actual = {s:y for s,t,x,y in dates.get(d,[])}
        for name,signal in signals.items():
            ranked = sorted([(r['stock_id'],r['expected_return']+(signal-base)) for r in scores],key=lambda p:(-p[1],p[0]))
            raw = sum(z>=0 for s,z in ranked)
            count = min(40,max(10,raw))
            contributions = []
            for i,(s,z) in enumerate(ranked):
                pred = int(i<count)
                if s in actual: contributions.append((2*pred-1)*actual[s])
                details.append(dict(date=d,variant=name,id=s,prediction=pred,expected_return=z,actual_return=actual.get(s)))
            daily.append(dict(date=d,cutoff=cutoff,variant=name,market_days=len(train) if name=='v3' else len(common),night_return=feature_values(nights[d],d)[0],market=signal,actual=means.get(d,(None,None))[1],raw_up=raw,up=count,ar=sum(contributions)/50 if len(contributions)==50 else None))
    output.mkdir(parents=True,exist_ok=False)
    summary = []
    for name in signals:
        for first,last in [('2026-10-20','2026-11-13'),('2026-11-16','2026-11-25')]:
            sample=[r for r in daily if r['ar'] is not None and r['variant']==name and first<=r['date']<=last]
            summary.append(dict(variant=name,start=first,end=last,days=len(sample),mae=statistics.mean(abs(r['market']-r['actual']) for r in sample),direction=statistics.mean((r['market']>=0)==(r['actual']>=0) for r in sample),ar=statistics.mean(r['ar'] for r in sample)))
    for name,table in [('daily',daily),('predictions',details),('summary',summary)]:
        core.write_csv(output/(name+'.csv'),table,list(table[0]))
    print(summary)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--night-file',required=True,type=Path)
    a=p.parse_args()
    replay(a.output,experiment.load_nights(a.night_file) if a.night_file else None)
