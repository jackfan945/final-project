"""Forecast a daily submission with depth-2 boosted trees and market MLP counts."""
import argparse
import csv
import hashlib
import importlib.util
import json
import sys
from datetime import date, datetime, timezone
from pathlib import Path
from statistics import mean

import numpy as np
from models import mlp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'experiments/exposure_compare_20261115_v3'))
import daily_v3 as core


def market_features(history, global_rows, target):
    recent = history[-5:]
    cutoff = recent[-1][0]
    features = [recent[-1][1], mean(r[1] for r in recent),
                recent[-1][2], mean(r[2] for r in recent)]
    for column in core.old.GLOBAL:
        observed = [(r['date'], core.old.number(r, column)) for r in global_rows
                    if r['date'] <= cutoff and core.old.number(r, column) is not None]
        value = np.nan
        if len(observed) >= 2 and (date.fromisoformat(target)-date.fromisoformat(observed[-1][0])).days <= 10:
            previous, latest = observed[-2][1], observed[-1][1]
            value = (latest-previous)/100000 if column == 'TX_OI' else latest/previous-1
        features.append(value)
    return features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--merged-dir', type=Path, required=True)
    parser.add_argument('--as-of', required=True)
    parser.add_argument('--date', required=True)
    parser.add_argument('--template', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    if date.fromisoformat(args.as_of) >= date.fromisoformat(args.date):
        parser.error('--as-of must precede --date')
    if args.output_dir.exists():
        parser.error('Use a new output directory')
    header, ordered, dates = core.template(args.template)
    if dates != [args.date]:
        parser.error('Use the official daily template with exactly the requested date')
    ids = set(ordered)
    answers = {}
    for stock in ordered:
        answers[stock] = {r['date']: core.valid_return(r)
                          for r in core.old.read_csv(args.merged_dir / (stock+'.csv'))
                          if r['date'] <= args.as_of}
    complete = sorted(d for d in answers[ordered[0]] if d not in core.CLOSED
                      and all(answers[s].get(d) is not None for s in ordered))
    if not complete or complete[-1] != args.as_of:
        latest = complete[-1] if complete else 'none'
        parser.error(f'As-of date lacks valid returns for all 50 stocks. Latest complete date: {latest}')
    print('Building market MLP training data...', flush=True)
    global_rows = [core.clean_row(r, True) for r in core.old.read_csv(args.merged_dir/'global_data.csv')
                   if r['date'] <= args.as_of]
    history, features, labels = [], [], []
    for day in complete:
        actual = [answers[s][day] for s in ordered]
        breadth = sum(v > 0 for v in actual)/50
        if len(history) >= 5:
            features.append(market_features(history, global_rows, day))
            labels.append(breadth)
        history.append((day, breadth, mean(actual)))
    if not features:
        parser.error('Insufficient complete historical days to fit the market model')
    matrix = np.asarray(features)
    medians = np.nan_to_num(np.nanmedian(matrix, axis=0))
    matrix = np.where(np.isnan(matrix), medians, matrix)
    average, std = matrix.mean(0), matrix.std(0)
    std[std == 0] = 1
    forecast = np.asarray(market_features(history, global_rows, args.date))
    forecast = (np.where(np.isnan(forecast), medians, forecast)-average)/std
    probability = float(np.clip(mlp((matrix-average)/std, np.asarray(labels), forecast), 0, 1))
    count = int(np.floor(50*probability+.5))
    print(f'MLP predicted breadth {probability:.2%}, K={count}. Training stock tree...', flush=True)
    module_path = ROOT/'experiments/weighted_logistic_20261126/run.py'
    spec = importlib.util.spec_from_file_location('weighted_tree_forecast', module_path)
    tree = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tree)
    rows, sources, ages = core.build(args.merged_dir, ids, [args.date], args.as_of)
    training = sorted((r for r in rows if r[3] is not None and r[1] <= args.as_of), key=lambda r:r[1])
    target = [(s,d,x,None) for s,d,x,_ in rows if d == args.date and s in ids]
    assert len(target) == 50 and {r[0] for r in target} == ids
    assert max(r[1] for r in training) <= args.as_of < args.date
    weights = np.asarray([2 if r[1] >= '2026-10-01' else 1.5 if r[1] >= '2025-01-01' else 1
                          for r in training])
    scores = tree.tree_scores(tree.design(training), np.asarray([r[3] for r in training]),
                              weights, tree.design(target))
    ranked = sorted(zip([r[0] for r in target], scores), key=lambda r:(-r[1],r[0]))
    picked = {s for s,_ in ranked[:count]}
    assert len(picked) == count
    details = [dict(stock_id=s, date=args.date, rank=i, expected_return=float(score),
                    prediction=int(s in picked), source_date=ages[s,args.date])
               for i,(s,score) in enumerate(ranked,1)]
    args.output_dir.mkdir(parents=True, exist_ok=False)
    with (args.output_dir/'submission.csv').open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows((s,int(s in picked)) for s in ordered)
    core.write_csv(args.output_dir/'prediction_details.csv', details, list(details[0]))
    core.write_json(args.output_dir/'audit.json', dict(
        generated_at=datetime.now(timezone.utc).isoformat(), target=args.date, cutoff=args.as_of,
        model='depth2_hist_gradient_boosting_rank_market_mlp_count_free',
        predicted_breadth=probability, up_count=count, count_bounds=[0,50],
        stock_training_rows=len(training), market_training_days=len(labels),
        last_training_date=complete[-1], template=str(args.template),
        tree_params=dict(max_depth=2,max_leaf_nodes=4,max_iter=35,learning_rate=.1,max_bins=63,
                         min_samples_leaf=500,l2_regularization=10.,random_state=17,early_stopping=False),
        market_params=dict(hidden_units=8,l2=.01,solver='L-BFGS',max_iter=300,random_state=17),
        source_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}))
    print(f'Saved {args.output_dir / "submission.csv"}; up={count}, down={50-count}', flush=True)


if __name__ == '__main__':
    main()
