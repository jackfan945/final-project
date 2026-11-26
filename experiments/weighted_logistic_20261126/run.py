"""Walk-forward, return-weighted logistic regression versus original v3."""
import argparse
import csv
import importlib.util
import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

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


def merge_inputs(update, destination):
    archive = ROOT / 'data/snapshots/pool_latest_20261119/merged'
    paths = sorted(archive.glob('*.csv'))
    if len(paths) != 101:
        raise ValueError('Expected 100 archived stock files and one global file')
    for path in paths:
        prior = core.old.read_csv(path)
        directory = 'global' if path.stem == 'global_data' else 'market'
        newer = core.old.read_csv(update / directory / path.name)
        merged = {row['date']: row for row in prior}
        for row in newer:
            if row['date'] in merged and row != merged[row['date']]:
                raise ValueError(f'Overlapping data changed: {path.name} {row["date"]}')
            merged[row['date']] = row
        core.write_csv(destination / path.name, sorted(merged.values(), key=lambda r: r['date']), list(prior[0]))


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


def tree_scores(training, returns, recency, forecast):
    model = HistGradientBoostingRegressor(
        max_depth=2, max_leaf_nodes=4, max_iter=35, learning_rate=.1,
        max_bins=63, min_samples_leaf=500, l2_regularization=10.0,
        early_stopping=False, random_state=17,
    )
    model.fit(training, np.clip(returns, -.15, .15), sample_weight=recency)
    return model.predict(forecast)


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
    cached = defaultdict(dict)
    cache_file = ROOT / 'experiments/us_alignment_full_20261119/results/scored_predictions.csv'
    with cache_file.open(encoding='utf-8-sig') as stream:
        for row in csv.DictReader(stream):
            if row['variant'] == 'baseline':
                cached[row['date']][row['stock_id']] = float(row['expected_return'])
    comparison = ROOT / 'experiments/exposure_decisions_20261126/results/daily.csv'
    with comparison.open(encoding='utf-8-sig') as stream:
        prior_scores = {r['date']: float(r['score']) for r in csv.DictReader(stream) if r['rule'] == 'v3'}

    daily = []
    submission = {}
    tree_submission = {}
    tree_top25_submission = {}
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        merge_inputs(args.update, folder)
        answers = {s: {r['date']: core.valid_return(r) for r in core.old.read_csv(folder / f'{s}.csv')} for s in ids}
        complete = sorted(d for d in set().union(*(r.keys() for r in answers.values()))
                          if d not in core.CLOSED and all(r.get(d) is not None for r in answers.values()))
        targets = sorted(set(phase1) | {d for d in complete if '2026-10-01' <= d <= '2026-11-26'})
        if args.phase1_only:
            targets = sorted(phase1)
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
        for index, day in enumerate(targets, 1):
            cutoff = complete[complete.index(day) - 1]
            end = int(np.searchsorted(training_dates, cutoff, side='right'))
            globals_for_day = alignment.baseline_global(global_rows, day, cutoff)
            forecast = [(s, d, x[:20] + globals_for_day, None) for s, d, x, _ in by_day[day] if s in ids]
            codes = [r[0] for r in forecast]
            assert len(codes) == 50 and set(codes) == ids
            if day not in cached:
                v3_model, _ = fit(sorted(training[:end], key=lambda r: (r[0], r[1])), 'tiered', cutoff)
                cached[day] = {r['stock_id']: r['expected_return']
                               for r in core.decisions(forecast, v3_model, ids)}
            actual = np.asarray([answers[s][day] for s in codes])
            baseline = np.asarray([cached[day][s] for s in codes])
            logistic = logistic_scores(design_matrix[:end], train_returns[:end], recency[:end], design(forecast))
            daily.extend(score_day(day, codes, actual, baseline, 'v3'))
            assert abs(daily[-1]['score'] - prior_scores[day]) < 1e-12, day
            daily.extend(score_day(day, codes, actual, logistic, 'weighted_logistic'))
            if day in phase1:
                count = max(10, min(40, int(np.sum(logistic >= 0))))
                order = sorted(range(50), key=lambda i: (-baseline[i], codes[i]))
                up = {codes[i] for i in order[:count]}
                submission[day] = {code: int(code in up) for code in codes}
            plain = logistic_scores(design_matrix[:end], train_returns[:end], recency[:end],
                                    design(forecast), magnitude_weighted=False)
            daily.extend(score_day(day, codes, actual, plain, 'plain_logistic'))
            daily.append(list(score_day(day, codes, actual, baseline, 'v3_rank_logistic_count', logistic))[1])
            daily.append(list(score_day(day, codes, actual, logistic, 'logistic_rank_v3_count', baseline))[1])
            if args.ranking_study:
                daily.append(list(score_day(day, codes, actual, baseline, 'v3_rank_plain_count', plain))[1])
                tree = tree_scores(design_matrix[:end], train_returns[:end], recency[:end], design(forecast))
                if day in phase1:
                    count = max(10, min(40, int(np.sum(logistic >= 0))))
                    order = sorted(range(50), key=lambda i: (-tree[i], codes[i]))
                    up = {codes[i] for i in order[:count]}
                    tree_submission[day] = {code: int(code in up) for code in codes}
                    top25 = {codes[i] for i in order[:25]}
                    tree_top25_submission[day] = {code: int(code in top25) for code in codes}
                daily.append(next(score_day(day, codes, actual, tree, 'shallow_tree')))
                daily.append(list(score_day(day, codes, actual, tree, 'tree_rank_v3_count', baseline))[1])
                daily.append(list(score_day(day, codes, actual, tree, 'tree_rank_logistic_count', logistic))[1])
            daily.append(dict(date=day, model='all_down', rule='benchmark', score=float(-actual.mean()), up=0))
            if index % 10 == 0 or index == len(targets):
                print(f'{index}/{len(targets)} through {day}', flush=True)

    windows = {'phase1': ('2026-06-01', '2026-09-30'),
               'phase2_proxy': ('2026-10-01', '2026-11-26'),
               'precompetition': ('2026-10-01', '2026-11-15'),
               'competition': ('2026-11-16', '2026-11-26'),
               'latest_five': ('2026-11-20', '2026-11-26')}
    windows.update({m: (m + '-01', m + '-31') for m in sorted({d[:7] for d in targets})})
    summary = {}
    for name, (start, end) in windows.items():
        grouped = defaultdict(dict)
        for r in daily:
            if start <= r['date'] <= end:
                grouped[r['model'], r['rule']][r['date']] = r['score']
        report = {}
        for (model, rule), scores in grouped.items():
            stats = dict(days=len(scores), average=float(np.mean(list(scores.values()))),
                         cumulative=sum(scores.values()), worst=min(scores.values()))
            if model != 'v3' and rule != 'benchmark':
                diff = {d: s - grouped['v3', rule][d] for d, s in scores.items()}
                largest = max(diff, key=diff.get)
                stats.update(delta=sum(diff.values()), best_delta_date=largest,
                             best_delta=diff[largest], delta_without_best=sum(diff.values())-diff[largest],
                             better=sum(v > 1e-12 for v in diff.values()))
            report[f'{model}_{rule}'] = stats
        summary[name] = report
    args.output.mkdir(parents=True, exist_ok=False)
    assert set(submission) == set(phase1)
    with (args.output / 'phase1_v3_rank_logistic_count.csv').open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows([code, *(submission[day][code] for day in phase1)] for code in ordered_ids)
    if args.ranking_study:
        assert set(tree_submission) == set(phase1)
        with (args.output / 'phase1_tree_rank_weighted_count.csv').open('x', encoding='utf-8-sig', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows([code, *(tree_submission[day][code] for day in phase1)]
                             for code in ordered_ids)
        assert set(tree_top25_submission) == set(phase1)
        with (args.output / 'phase1_tree_top25.csv').open('x', encoding='utf-8-sig', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows([code, *(tree_top25_submission[day][code] for day in phase1)]
                             for code in ordered_ids)
    core.write_csv(args.output / 'daily.csv', daily, list(daily[0]))
    core.write_json(args.output / 'summary.json', summary)
    print(json.dumps(summary['phase1' if args.phase1_only else 'competition'], indent=2))


if __name__ == '__main__':
    main()
