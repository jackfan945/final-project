"""Daily v3 Ridge refits paired with the existing MLP count study."""
import argparse
import csv
import hashlib
import importlib.util
import sys
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'experiments/exposure_compare_20261115_v3'))
spec = importlib.util.spec_from_file_location(
    'v3_recency_fit', ROOT / 'experiments/recency_windows_20261119/run.py')
recency = importlib.util.module_from_spec(spec)
spec.loader.exec_module(recency)
core = recency.core
DAYS = ['2026-11-27', '2026-11-30', '2026-12-01', '2026-12-02',
        '2026-12-03', '2026-12-04', '2026-12-07', '2026-12-08']


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def main(output):
    if output.exists():
        raise ValueError('Use a new output directory')
    _, ordered, _ = core.template(ROOT / 'sample_submission.csv')
    ids = set(ordered)
    study = ROOT / 'experiments/up_count_workflows/market_logistic01'
    counts = {(r['date'], r['model']): r for r in read(study / 'daily.csv')}
    ranked = {}
    for row in read(ROOT / 'experiments/tree_depth3_vs_depth2/results01/predictions.csv'):
        if row['depth'] == '2' and row['date'] in DAYS:
            ranked[row['date'], row['code']] = int(row['rank'])
    daily, cells, audits = [], [], []
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for source in sorted((ROOT / 'data/merged').glob('*.csv')):
            group = 'global' if source.name == 'global_data.csv' else 'market'
            recent = ROOT / 'data/latest' / group / source.name
            rows = [r for r in read(source) if r['date'] <= '2026-11-26']
            rows += [r for r in read(recent) if '2026-11-26' < r['date'] <= '2026-12-08']
            assert len({r['date'] for r in rows}) == len(rows)
            core.write_csv(folder / source.name, rows, list(rows[0]))
        answers = {s: {r['date']: core.valid_return(r) for r in read(folder / (s + '.csv'))}
                   for s in ordered}
        complete = sorted(d for d in answers[ordered[0]] if d not in core.CLOSED
                          and all(answers[s].get(d) is not None for s in ordered))
        for index, day in enumerate(DAYS, 1):
            cutoff = max(d for d in complete if d < day)
            rows, _, ages = core.build(folder, ids, [day], cutoff)
            training = sorted((r for r in rows if r[3] is not None and r[1] <= cutoff),
                              key=lambda r: (r[0], r[1]))
            assert max(r[1] for r in training) < day
            assert all(age <= cutoff for (s, d), age in ages.items() if d == day)
            target = [(s, d, x, None) for s, d, x, _ in rows if d == day and s in ids]
            assert len(target) == 50 and {r[0] for r in target} == ids
            model, n = recency.fit(training, 'tiered', cutoff)
            predictions = core.decisions(target, model, ids)
            actual = {s: answers[s][day] for s in ordered}
            assert all(v is not None for v in actual.values())
            v3 = mean((2*r['prediction']-1)*actual[r['stock_id']] for r in predictions)
            comparison = {}
            for method in ['mlp_free', 'cart_free', 'market_logistic_free', 'logistic', 'top25']:
                row = counts[day, method]
                assert row['cutoff'] == cutoff
                score = mean((1 if ranked[day, s] <= int(row['k']) else -1)*actual[s] for s in ordered)
                assert abs(score-float(row['ar'])) < 1e-12
                comparison[method] = score
            daily.append(dict(date=day, cutoff=cutoff, training_rows=n, v3=v3,
                              v3_up=sum(r['prediction'] for r in predictions),
                              **comparison, mlp_minus_v3=comparison['mlp_free']-v3,
                              all_down=-mean(actual.values())))
            for row in predictions:
                s = row['stock_id']
                cells.append(dict(**row, actual_return=actual[s],
                                  contribution=(2*row['prediction']-1)*actual[s]))
            audits.append(dict(date=day, cutoff=cutoff, last_label=max(r[1] for r in training),
                               max_stock_source=max(ages[s, day] for s in ids)))
            print(f'[{index}/8] {day}: v3={v3:+.6f}, MLP={comparison["mlp_free"]:+.6f}', flush=True)
    output.mkdir(parents=True, exist_ok=False)
    core.write_csv(output/'daily.csv', daily, list(daily[0]))
    core.write_csv(output/'predictions.csv', cells, list(cells[0]))
    summary = []
    for name in ['v3', 'mlp_free', 'cart_free', 'market_logistic_free', 'logistic', 'top25', 'all_down']:
        differences = [r[name]-r['v3'] for r in daily]
        excluded = max(range(8), key=lambda i: abs(differences[i]))
        summary.append(dict(model=name, days=8, average=mean(r[name] for r in daily),
                            cumulative=sum(r[name] for r in daily), delta=mean(differences),
                            wins=sum(d>1e-12 for d in differences),
                            ties=sum(abs(d)<=1e-12 for d in differences),
                            losses=sum(d< -1e-12 for d in differences),
                            excluded=daily[excluded]['date'],
                            delta_without_extreme=mean(d for i,d in enumerate(differences) if i!=excluded)))
    core.write_csv(output/'summary.csv', summary, list(summary[0]))
    core.write_json(output/'audit.json', dict(
        fit='recency_windows_20261119.fit, tiered, original bounded v3',
        data_policy='data/merged through 11/26 plus latest through 12/08, matching results01 count study',
        dates=audits,
        inputs={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                for base in ['data/merged','data/latest/market','data/latest/global']
                for p in (ROOT/base).glob('*.csv')}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args().output)
