"""Export daily top-K decisions in template stock order, including the pending date."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

def read(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))

def export(folder):
    ranks = defaultdict(dict)
    for row in read(ROOT/'experiments/tree_depth3_vs_depth2/results01/predictions.csv'):
        if row['depth']=='2':
            ranks[row['date']][row['code']] = int(row['rank'])
    ids = [r['id'] for r in read(ROOT/'sample_submission.csv')]
    for rule in ('free','bound'):
        days = [r for r in read(folder/'daily.csv') if r['model']=='market_logistic_'+rule]
        dates = [r['date'] for r in days]
        assert dates == sorted(set(dates))
        for row in days:
            day = row['date']
            assert set(ranks[day])==set(ids) and set(ranks[day].values())==set(range(1,51))
            assert sum(rank<=int(row['k']) for rank in ranks[day].values())==int(row['k'])
        for subset, filename in [(days,'predictions'),([r for r in days if not r['ar']],'pending')]:
            with (folder/f'market_{rule}_{filename}.csv').open('x',encoding='utf-8-sig',newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(['id',*[r['date'] for r in subset]])
                for code in ids:
                    writer.writerow([code,*[int(ranks[r['date']][code]<=int(r['k'])) for r in subset]])

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    export(parser.parse_args().folder)
