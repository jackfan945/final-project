"""Walk-forward, return-weighted logistic regression versus original v3."""
import argparse
import csv
import importlib.util
import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from inputs import merge_inputs

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[2]
recency_path = ROOT / 'experiments/recency_windows_20261119/run.py'
recency_spec = importlib.util.spec_from_file_location('recency_fit', recency_path)
recency = importlib.util.module_from_spec(recency_spec)
recency_spec.loader.exec_module(recency)
core, fit = recency.core, recency.fit

alignment_path = ROOT / 'experiments/us_alignment_full_20261119/run.py'
spec = importlib.util.spec_from_file_location('full_alignment', alignment_path)
alignment = importlib.util.module_from_spec(spec)
spec.loader.exec_module(alignment)


def design(rows):
    """Use the v3 feature panel, separating stock deviations from daily means."""
    by_date = defaultdict(list)
    for i, row in enumerate(rows):
        by_date[row[1]].append(i)
    values = np.asarray([row[2] for row in rows], dtype=float)
    averages = np.empty_like(values)
    for indices in by_date.values():
        block = values[indices]
        counts = np.isfinite(block).sum(axis=0)
        averages[indices] = np.divide(np.nansum(block, axis=0), counts,
                                      out=np.full(block.shape[1], np.nan), where=counts > 0)
    return np.column_stack((values - averages, averages))



def logistic_scores(training, returns, recency, forecast, magnitude_weighted=True):
    with np.errstate(invalid='ignore'):
        medians = np.array([np.median(col[np.isfinite(col)]) if np.isfinite(col).any()
                            else 0.0 for col in training.T])
    x = np.where(np.isnan(training), medians, training)
    average = x.mean(axis=0)
    std = x.std(axis=0)
    std[std == 0] = 1.0
    x = np.clip((x - average) / std, -5, 5)
    target = np.clip(returns, -.15, .15)
    weights = recency * np.abs(target) if magnitude_weighted else recency
    model = LogisticRegression(C=10.0, max_iter=200, tol=1e-8)
    model.fit(x, target > 0, sample_weight=weights / weights.sum())
    if model.n_iter_.max() >= model.max_iter:
        raise RuntimeError('Logistic fit did not converge')
    forecast = np.where(np.isnan(forecast), medians, forecast)
    return model.decision_function(np.clip((forecast - average) / std, -5, 5))


def tree_scores(training, returns, recency, forecast, depth):
    model = HistGradientBoostingRegressor(
        max_depth=depth, max_leaf_nodes=4, max_iter=35, learning_rate=.1,
        max_bins=63, min_samples_leaf=500, l2_regularization=10.0,
        early_stopping=False, random_state=17,
    )
    model.fit(training, np.clip(returns, -.15, .15), sample_weight=recency)
    return model.predict(forecast), [tree[0].get_max_depth() for tree in model._predictors]


def score_day(day, codes, returns, raw_scores, model, count_scores=None):
    ranked = sorted(range(50), key=lambda i: (-raw_scores[i], codes[i]))
    count_scores = raw_scores if count_scores is None else count_scores
    bounded = max(10, min(40, int(np.sum(count_scores >= 0))))
    for variant, count in [('top25', 25), ('bounded', bounded)]:
        up = set(ranked[:count])
        score = np.mean([(1 if i in up else -1) * returns[i] for i in range(50)])
        yield dict(date=day, model=model, rule=variant, score=float(score), up=count)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--update', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--phase1-only', action='store_true')
    parser.add_argument('--ranking-study', action='store_true')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a new output directory')
    header, ordered_ids, phase1 = core.template(ROOT / 'sample_submission.csv')
    ids = set(ordered_ids)
    reference = {}
    archive = ROOT / 'experiments/weighted_logistic_20261126/ranking_results/daily.csv'
    with archive.open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            key = (row['date'], row['model'], row['rule'])
            if key in reference:
                raise ValueError(f'Duplicate baseline result: {key}')
            reference[key] = float(row['score'])
    details, daily = [], []
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        print("Preparing and verifying input data...", flush=True)
        merge_inputs(args.update, folder, core)
        answers = {s: {r['date']: core.valid_return(r) for r in core.old.read_csv(folder / f'{s}.csv')} for s in ids}
        complete = sorted(d for d in set().union(*(r.keys() for r in answers.values()))
                          if d not in core.CLOSED and all(r.get(d) is not None for r in answers.values()))
        targets = sorted(set(phase1) | {d for d in complete if '2026-10-01' <= d <= '2026-12-08'} | {'2026-12-09'})
        if args.phase1_only:
            targets = sorted(phase1)
        print(f"Building features for {len(targets)} prediction dates...", flush=True)
        rows, _, _ = core.build(folder, ids, targets)
        global_rows = [core.clean_row(r, True) for r in core.old.read_csv(folder / 'global_data.csv')]
        by_day = defaultdict(list)
        for row in rows:
            by_day[row[1]].append(row)
        training = sorted((r for r in rows if r[3] is not None), key=lambda r: r[1])
        design_matrix = design(training)
        training_dates = np.asarray([r[1] for r in training])
        train_returns = np.asarray([r[3] for r in training])
        recency = np.where(training_dates >= '2026-10-01', 2., np.where(training_dates >= '2025-01-01', 1.5, 1.))
        total = len(targets)
        started = perf_counter()
        print(f"Starting daily backtest for {total} dates...", flush=True)
        for index, day in enumerate(targets, 1):
            cutoff = max(d for d in complete if d < day)
            end = int(np.searchsorted(training_dates, cutoff, side='right'))
            globals_for_day = alignment.baseline_global(global_rows, day, cutoff)
            forecast = [(s, d, x[:20] + globals_for_day, None) for s, d, x, _ in by_day[day] if s in ids]
            codes = [r[0] for r in forecast]
            assert len(codes) == 50 and set(codes) == ids
            assert training_dates[end-1] <= cutoff < day
            features = design(forecast)
            count = int(np.clip(sum(logistic_scores(design_matrix[:end],train_returns[:end],recency[:end],features)>=0),10,40))
            ranks = {}
            for depth in (2,3):
                scores, depths = tree_scores(design_matrix[:end],train_returns[:end],recency[:end],features,depth)
                order = sorted(range(50),key=lambda i:(-scores[i],codes[i]))
                ranks[depth] = [codes[i] for i in order]
                for rank,i in enumerate(order,1):
                    details.append(dict(date=day,depth=depth,code=codes[i],score=scores[i],rank=rank,up=int(rank<=count)))
            for rule,k in [('bounded',count),('top25',25)]:
                picks=[set(ranks[d][:k]) for d in (2,3)]
                ar=[np.mean([(1 if s in pick else -1)*answers[s][day] for s in codes]) for pick in picks] if day in complete else [None,None]
                model_name = 'shallow_tree' if rule == 'top25' else 'tree_rank_logistic_count'
                ref = reference[day, model_name, rule] if day <= '2026-11-26' else None
                daily.append(dict(date=day,cutoff=cutoff,rule=rule,k=k,trees=len(depths),depth3=depths.count(3),added=' '.join(sorted(picks[1]-picks[0])),removed=' '.join(sorted(picks[0]-picks[1])),a=ar[0],b=ar[1],delta=None if ar[0] is None else ar[1]-ar[0],reference_delta=None if ref is None else ar[0]-ref))
            elapsed = perf_counter() - started
            remaining = elapsed / index * (total - index)
            print(
                f"[{index}/{total} | {index / total:.0%}] Completed {day} "
                f"| elapsed {elapsed / 60:.1f} min | ETA {remaining / 60:.1f} min",
                flush=True,
            )
    print(f"Writing results to {args.output}...", flush=True)
    args.output.mkdir(parents=True,exist_ok=False)
    for name,records in [('daily',daily),('predictions',details)]:
        core.write_csv(args.output/(name+'.csv'),records,list(records[0]))
    summary=[]
    for label,start,end in [('phase1',min(phase1),max(phase1)),('early','2026-10-01','2026-11-15'),('competition','2026-11-16','2026-11-26'),('extension','2026-11-27','2026-12-08')]:
        for rule in ('bounded','top25'):
            group=[r for r in daily if start<=r['date']<=end and r['rule']==rule]
            diff=np.array([r['delta'] for r in group])
            j=np.argmax(abs(diff))
            summary.append(dict(period=label,rule=rule,days=len(group),a=np.mean([r['a'] for r in group]),b=np.mean([r['b'] for r in group]),delta=diff.mean(),wins=sum(diff>0),ties=sum(diff==0),losses=sum(diff<0),excluded=group[j]['date'],without_extreme=np.delete(diff,j).mean()))
    core.write_csv(args.output/'summary.csv',summary,list(summary[0]))
    if any(abs(r['reference_delta'] or 0)>1e-12 for r in daily):
        raise ValueError('Archived baseline mismatch: inspect daily.csv')
    print('Backtest complete. Historical baseline check passed.', flush=True)


if __name__ == '__main__':
    main()
