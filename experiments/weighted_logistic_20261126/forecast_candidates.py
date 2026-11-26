"""Save parallel candidate predictions from one market snapshot."""
import argparse
import csv
import hashlib
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from zoneinfo import ZoneInfo

import numpy as np

from run import ROOT, core, design, fit, logistic_scores, merge_inputs, tree_scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('update', 'output', 'template'):
        parser.add_argument('--' + name, type=Path, required=name != 'template')
    parser.add_argument('--date', required=True)
    parser.add_argument('--cutoff', required=True)
    args = parser.parse_args()
    if args.cutoff >= args.date or args.output.exists():
        parser.error('Use a prior cutoff and a new output directory')
    header, ordered, _ = core.template(args.template or ROOT / 'sample_submission.csv')
    if args.template and header[1:] != [args.date]:
        parser.error('The daily template must have the requested date')
    ids = set(ordered)
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        merge_inputs(args.update, folder)
        rows, sources, _ = core.build(folder, ids, [args.date], args.cutoff)
        train = sorted((r for r in rows if r[1] <= args.cutoff and r[3] is not None), key=lambda r:r[1])
        target = [r for r in rows if r[1] == args.date]
        assert len(target) == 50 and {s for s, *_ in target} == ids
        hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
        v3, _ = fit(sorted(train, key=lambda r:(r[0],r[1])), 'tiered', args.cutoff)
        ridge_by_id = {r['stock_id']: r['expected_return'] for r in core.decisions(target, v3, ids)}
    codes = [r[0] for r in target]
    ridge = np.array([ridge_by_id[s] for s in codes])
    x, forecast = design(train), design(target)
    y = np.array([r[3] for r in train])
    dates = np.array([r[1] for r in train])
    weights = np.where(dates >= '2026-10-01', 2., np.where(dates >= '2025-01-01', 1.5, 1.))
    weighted = logistic_scores(x, y, weights, forecast)
    plain = logistic_scores(x, y, weights, forecast, magnitude_weighted=False)
    tree = tree_scores(x, y, weights, forecast)
    methods = {'tree_rank_weighted_count': (tree, weighted), 'v3': (ridge, ridge), 'v3_rank_weighted_count': (ridge, weighted),
               'plain_logistic': (plain, plain), 'v3_rank_plain_count': (ridge, plain)}
    args.output.mkdir(parents=True)
    up_counts = {}
    for name, (scores, count_scores) in methods.items():
        count = max(10, min(40, int(np.sum(count_scores >= 0))))
        ranking = sorted(range(50), key=lambda i:(-scores[i],codes[i]))
        up = {codes[i] for i in ranking[:count]}
        up_counts[name] = count
        with (args.output / (name + '.csv')).open('x', encoding='utf-8-sig', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow([header[0], args.date])
            writer.writerows((s, int(s in up)) for s in ordered)
    now = datetime.now(ZoneInfo('Asia/Taipei'))
    core.write_json(args.output/'audit.json', dict(generated_at=now.isoformat(), target=args.date,
        cutoff=args.cutoff, template=str(args.template) if args.template else None,
        provisional=args.template is None, up_counts=up_counts, merged_source_sha256=hashes))
    print(now.isoformat(), up_counts)


if __name__ == '__main__':
    main()
