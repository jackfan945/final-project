"""Walk-forward count comparison with the same tree ranking for every method."""
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import numpy as np
from scipy.special import expit
from run import ROOT, core, design, logistic_scores, merge_inputs, tree_scores

def main(update):
    _, ordered, phase1 = core.template(ROOT / 'sample_submission.csv')
    ids = set(ordered)
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        merge_inputs(update, folder)
        rows, _, _ = core.build(folder, ids, ['2026-12-10'])
    training = sorted((r for r in rows if r[3] is not None), key=lambda r:r[1])
    dates = np.array([r[1] for r in training])
    returns = np.array([r[3] for r in training])
    weights = np.where(dates >= '2026-10-01', 2., np.where(dates >= '2025-01-01', 1.5, 1.))
    x = design(training)
    groups = defaultdict(list)
    for row in rows:
        if row[0] in ids and (row[1] in phase1 or '2026-10-01' <= row[1] <= '2026-12-10'):
            groups[row[1]].append(row)
    daily = []
    errors = []
    means = {d: np.mean([r[3] for r in g]) for d,g in groups.items() if len(g)==50 and all(r[3] is not None for r in g)}
    history = defaultdict(list)
    for r in training:
        if r[0] in ids: history[r[1]].append(r[3])
    pool = {d: np.mean(v) for d,v in history.items() if len(v)==50}
    mask = np.array([r[0] in ids and r[1] in pool for r in training])
    relative = returns - np.array([pool.get(d,0.) for d in dates])
    for day, group in sorted(groups.items()):
        future = day == '2026-12-10'
        if len(group) != 50 or (not future and any(r[3] is None for r in group)):
            continue
        end = dates.searchsorted(day)
        args = (x[:end], returns[:end], weights[:end], design(group))
        tree = tree_scores(*args)
        eligible = mask[:end]
        subset = (x[:end][eligible], returns[:end][eligible], weights[:end][eligible], args[3])
        matched = tree_scores(*subset)
        residual = tree_scores(subset[0],relative[:end][eligible],subset[2],subset[3])
        bias = np.mean(errors) if errors else 0.
        strategies = [('fixed',tree,25),('raw',tree,sum(tree>0)),('corrected',tree,sum(tree>bias)),('matched',matched,25),('relative',residual,25)]
        for method, forecasts, raw in strategies:
            rank = sorted(range(50),key=lambda i:(-forecasts[i],group[i][0]))
            k = int(np.clip(raw,10,40))
            up = {group[i][0] for i in rank[:k]}
            if future:
                core.write_csv(Path('rank_bias_1210_'+method+'.csv'),[{'id':s,day:int(s in up)} for s in ordered],['id',day])
                continue
            y = np.array([r[3] for r in group])
            daily.append(dict(date=day,method=method,count=k,actual=int(sum(y>0)),score=np.mean([v if r[0] in up else -v for v,r in zip(y,group)])))
        if not future: errors.append(float(np.mean(tree))-means[day])
    core.write_csv(Path('rank_bias_daily.csv'),daily,list(daily[0]))
if __name__ == '__main__':
    main(Path(sys.argv[1]))
