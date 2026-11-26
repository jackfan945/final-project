"""Score Phase 1 with v3 and market calibration fitted before June 1."""
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'experiments/recency_windows_20261119'))
from run import core, fit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    _, ids, targets = core.template(ROOT / 'sample_submission.csv')
    ids = set(ids)
    folder = ROOT / 'data/snapshots/pool_latest_20261119/merged'
    cache = ROOT / 'experiments/recency_windows_20261119/results_strict/scored_predictions.csv'
    history = defaultdict(dict)
    with cache.open(encoding='utf-8-sig') as stream:
        for row in csv.DictReader(stream):
            if row['variant'] == 'tiered' and row['date'] < targets[0]:
                history[row['date']][row['stock_id']] = (
                    float(row['expected_return']), float(row['actual_return']))
    pairs = [(mean(x for x, _ in stocks.values()), mean(y for _, y in stocks.values()))
             for stocks in history.values() if stocks.keys() == ids]
    market_forecast, market_actual = np.asarray(pairs).T
    slope, intercept = map(float, np.linalg.lstsq(
        np.column_stack([market_forecast, np.ones(len(pairs))]), market_actual, rcond=None)[0])

    rows, _, _ = core.build(folder, ids, targets)
    training = [row for row in rows if row[1] < targets[0] and row[3] is not None]
    cutoff = max(row[1] for row in training)
    model, _ = fit(training, 'tiered', cutoff)
    actual = {(s, d): y for s, d, _, y in rows if s in ids and d in targets}
    target_rows = [(s, d, x, None) for s, d, x, _ in rows if s in ids and d in targets]
    by_date = defaultdict(list)
    for row in core.decisions(target_rows, model, ids):
        by_date[row['date']].append(row)
    daily = []
    for day in targets:
        ranked = by_date[day]
        assert len(ranked) == 50 and {row['stock_id'] for row in ranked} == ids
        market = mean(row['expected_return'] for row in ranked)
        calibrated_market = intercept + slope * market
        count = max(10, min(40, sum(row['expected_return'] - market + calibrated_market >= 0
                                    for row in ranked)))
        returns = [actual[row['stock_id'], day] for row in ranked]
        daily.append(dict(date=day, baseline_up=sum(row['prediction'] for row in ranked),
                          calibrated_up=count, baseline=mean((2 * row['prediction'] - 1) * y
                                                            for row, y in zip(ranked, returns)),
                          calibrated=mean((1 if i < count else -1) * y for i, y in enumerate(returns)),
                          all_up=mean(returns), all_down=-mean(returns)))
    assert len(daily) == 84
    result = dict(fit_cutoff=cutoff, calibration_days=len(pairs), slope=slope, intercept=intercept,
                  phase1_score={k: mean(d[k] for d in daily)
                                for k in ['baseline', 'calibrated', 'all_up', 'all_down']})
    args.output.mkdir(parents=True, exist_ok=False)
    core.write_csv(args.output / 'daily.csv', daily, list(daily[0]))
    core.write_json(args.output / 'summary.json', result)
    print(result)


if __name__ == '__main__':
    main()
