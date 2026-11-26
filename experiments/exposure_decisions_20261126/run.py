"""Compare fixed v3 stock rankings under several daily exposure rules."""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, quantiles
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'experiments/recency_windows_20261119'))
from run import core, fit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--update', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    _, ids, _ = core.template(ROOT / 'sample_submission.csv')
    ids = set(ids)
    archive = ROOT / 'data/snapshots/pool_latest_20261119/merged'
    cached = ROOT / 'experiments/us_alignment_full_20261119/results/scored_predictions.csv'
    days = defaultdict(list)
    with cached.open(encoding='utf-8-sig') as stream:
        for row in csv.DictReader(stream):
            if row['variant'] == 'baseline':
                days[row['date']].append((row['stock_id'], float(row['expected_return']), int(row['prediction']), float(row['actual_return'])))
    with TemporaryDirectory() as tmp:
        pool = Path(tmp)
        for path in sorted(archive.glob('*.csv')):
            earlier = core.old.read_csv(path)
            directory = 'global' if path.stem == 'global_data' else 'market'
            update = core.old.read_csv(args.update / directory / path.name)
            merged = {row['date']: row for row in earlier}
            for row in update:
                if row['date'] in merged and row != merged[row['date']]:
                    raise ValueError(f'Historical revision in {path.name} on {row["date"]}')
                merged[row['date']] = row
            core.write_csv(pool / path.name, sorted(merged.values(), key=lambda row: row['date']), list(earlier[0]))
        answers = {s: {r['date']: core.valid_return(r) for r in core.old.read_csv(pool / f'{s}.csv')} for s in ids}
        complete = sorted(d for d in set().union(*(r.keys() for r in answers.values())) if d not in core.CLOSED and all(r.get(d) is not None for r in answers.values()))
        for day in complete:
            if day <= max(days):
                continue
            cutoff = max(d for d in complete if d < day)
            rows, _, _ = core.build(pool, ids, [day], cutoff)
            model, _ = fit([r for r in rows if r[1] <= cutoff and r[3] is not None], 'tiered', cutoff)
            predictions = core.decisions([(s, d, x, None) for s, d, x, _ in rows if d == day], model, ids)
            days[day] = [(r['stock_id'], r['expected_return'], r['prediction'], answers[r['stock_id']][day]) for r in predictions]
            print('Replayed', day, flush=True)
    calibration = [rows for day, rows in days.items() if day <= '2026-09-30']
    x = [mean(r[1] for r in rows) for rows in calibration]
    y = [mean(r[3] for r in rows) for rows in calibration]
    slope, intercept = map(float, np.linalg.lstsq(np.column_stack([x, np.ones(len(x))]), y, rcond=None)[0])
    threshold = quantiles([abs(intercept + slope * v) for v in x], n=5)[-1]
    results = []
    for day, rows in sorted(days.items()):
        assert len(rows) == 50 and {r[0] for r in rows} == ids
        rows = sorted(rows, key=lambda r: (-r[1], r[0]))
        actual_market = mean(r[3] for r in rows)
        predicted_market = mean(r[1] for r in rows)
        calibrated_market = intercept + slope * predicted_market
        baseline_count = sum(r[2] for r in rows)
        assert [r[2] for r in rows] == [int(i < baseline_count) for i in range(50)]
        raw = sum(r[1] >= 0 for r in rows)
        calibrated = sum(r[1] - predicted_market + calibrated_market >= 0 for r in rows)
        counts = {
            'v3': baseline_count,
            'fixed25': 25,
            'no_cap': raw,
            'calibrated': max(10, min(40, calibrated)),
            'calibrated_strong_uncapped': calibrated if abs(calibrated_market) >= threshold else max(10, min(40, calibrated)),
            'all_down': 0,
            'all_up': 50,
        }
        assert baseline_count == max(10, min(40, raw))
        for name, up in counts.items():
            score = mean((1 if i < up else -1) * row[3] for i, row in enumerate(rows))
            exposure = (2 * up / 50 - 1) * actual_market
            results.append(dict(date=day, rule=name, up=up, score=score, exposure=exposure, selection=score-exposure, actual_market=actual_market))
    windows = {
        'calibration': ('2026-06-01', '2026-09-30'),
        'oct_to_precompetition': ('2026-10-01', '2026-11-15'),
        'competition_to_1126': ('2026-11-16', '2026-11-26'),
        'new_days': ('2026-11-20', '2026-11-26'),
    }
    summary = {}
    for name, (start, end) in windows.items():
        summary[name] = {}
        for rule in counts:
            subset = [r for r in results if start <= r['date'] <= end and r['rule'] == rule]
            summary[name][rule] = dict(days=len(subset), cumulative=sum(r['score'] for r in subset))
    args.output.mkdir(parents=True, exist_ok=False)
    core.write_csv(args.output / 'daily.csv', results, list(results[0]))
    output = dict(calibration_days=len(calibration), slope=slope, intercept=intercept, strong_threshold=threshold, windows=summary)
    core.write_json(args.output / 'summary.json', output)
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    main()
