"""Replay a prespecified 50/50 blend of bounded counts on the v3 ranking."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from run import ROOT, core, fit, merge_inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--update', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a new output directory')
    _, ids, phase1 = core.template(ROOT / 'sample_submission.csv')
    ids = set(ids)
    prior = defaultdict(dict)
    base = Path(__file__).parent
    with (base / 'followup_results/daily.csv').open(encoding='utf-8-sig') as stream:
        for row in csv.DictReader(stream):
            if row['rule'] in ('bounded', 'benchmark'):
                prior[row['date']][row['model']] = row
    cached = defaultdict(list)
    with (ROOT / 'experiments/us_alignment_full_20261119/results/scored_predictions.csv').open(
        encoding='utf-8-sig'
    ) as stream:
        for row in csv.DictReader(stream):
            if row['variant'] == 'baseline':
                cached[row['date']].append((row['stock_id'], float(row['expected_return']),
                                            float(row['actual_return'])))
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        merge_inputs(args.update, folder)
        actual = {s: {r['date']: core.valid_return(r) for r in core.old.read_csv(folder / f'{s}.csv')}
                  for s in ids}
        for day in sorted(prior.keys() - cached.keys()):
            cutoff = max(d for d in actual[min(ids)] if d < day and d not in core.CLOSED
                         and all(series.get(d) is not None for series in actual.values()))
            rows, _, _ = core.build(folder, ids, [day], cutoff)
            model, _ = fit([r for r in rows if r[1] <= cutoff and r[3] is not None], 'tiered', cutoff)
            pred = core.decisions([(s, d, x, None) for s, d, x, _ in rows if d == day], model, ids)
            cached[day] = [(r['stock_id'], r['expected_return'], actual[r['stock_id']][day]) for r in pred]

    daily = []
    for day, variants in sorted(prior.items()):
        ranked = sorted(cached[day], key=lambda row: (-row[1], row[0]))
        assert len(ranked) == 50 and {r[0] for r in ranked} == ids
        v3 = int(variants['v3']['up'])
        hybrid = int(variants['v3_rank_logistic_count']['up'])
        blend = (v3 + hybrid + 1) // 2  # Round half up.
        scores = {name: mean(y if i < count else -y for i, (_, _, y) in enumerate(ranked))
                  for name, count in [('v3', v3), ('v3_rank_logistic_count', hybrid),
                                      ('average_count', blend), ('all_down', 0)]}
        for name in ('v3', 'v3_rank_logistic_count', 'all_down'):
            assert abs(scores[name] - float(variants[name]['score'])) < 1e-12, (day, name)
        daily.append(dict(date=day, v3_up=v3, hybrid_up=hybrid, average_up=blend, **scores))

    windows = {'phase1': [r for r in daily if r['date'] in phase1],
               'precompetition': [r for r in daily if '2026-10-01' <= r['date'] < '2026-11-16'],
               'competition': [r for r in daily if '2026-11-16' <= r['date'] <= '2026-11-26'],
               'latest_five': [r for r in daily if '2026-11-20' <= r['date'] <= '2026-11-26']}
    summary = {}
    for name, rows in windows.items():
        paired = {}
        for reference in ('v3', 'v3_rank_logistic_count'):
            deltas = [(r['date'], r['average_count'] - r[reference]) for r in rows]
            best = max(deltas, key=lambda r: r[1])
            total = sum(d for _, d in deltas)
            paired[reference] = dict(delta=total, best_delta_day=best[0], best_delta=best[1],
                                     delta_without_best=total-best[1],
                                     better=sum(d > 1e-12 for _, d in deltas),
                                     worse=sum(d < -1e-12 for _, d in deltas))
        summary[name] = dict(days=len(rows), methods={
            method: dict(total=sum(r[method] for r in rows), average=mean(r[method] for r in rows),
                         worst=min(r[method] for r in rows))
            for method in ('v3', 'v3_rank_logistic_count', 'average_count', 'all_down')
        }, average_count_comparison=paired)
    args.output.mkdir(parents=True)
    core.write_csv(args.output / 'daily.csv', daily, list(daily[0]))
    core.write_json(args.output / 'summary.json', summary)
    for name, result in summary.items():
        print(name, result)


if __name__ == '__main__':
    main()
