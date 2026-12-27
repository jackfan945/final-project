"""Compare archived forecast and replay inputs for one trading day."""
import argparse
import csv
import importlib.metadata
import importlib.util
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from inputs import ROOT, merge_inputs

sys.path.insert(0, str(ROOT / 'experiments/exposure_compare_20261115_v3'))
import daily_v3 as core


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--date', default='2026-11-27', choices=['2026-11-27', '2026-11-23'])
    parser.add_argument('--fit', action='store_true')
    args = parser.parse_args()
    day = args.date
    cutoff = {'2026-11-27': '2026-11-26', '2026-11-23': '2026-11-20'}[day]
    _, ids, _ = core.template(ROOT / 'sample_submission.csv')
    ids = set(ids)
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        merge_inputs(ROOT / 'data/latest', folder, core)
        archive, _, _ = core.build(folder, ids, [day], cutoff)
        replay, _, _ = core.build(folder, ids, [day])
        globals_ = [core.clean_row(r, True) for r in core.old.read_csv(folder / 'global_data.csv')]
        path = ROOT / 'experiments/us_alignment_full_20261119/run.py'
        spec = importlib.util.spec_from_file_location('baseline_alignment', path)
        alignment = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(alignment)
        global_features = alignment.baseline_global(globals_, day, cutoff)
        trains = [sorted((r for r in rows if r[1] <= cutoff and r[3] is not None), key=lambda r:r[1])
                  for rows in (archive,replay)]
        targets = [[(s,d,x,None) for s,d,x,_ in archive if d==day and s in ids],
                   [(s,d,x[:20]+global_features,None) for s,d,x,_ in replay if d==day and s in ids]]
        print(f'{day}, cutoff {cutoff}')
        for label, (a,b) in [('training',trains),('forecast',targets)]:
            differences = [(x,y) for x,y in zip(a,b) if x!=y]
            print(f'{label}: {len(a)} / {len(b)} rows, {len(differences)} positional differences')
            if len(a)!=len(b) or differences:
                print('First difference:', next(iter(differences),None))
                return
        if not args.fit:
            return
        import numpy as np
        replay_path = Path(__file__).with_name('run.py')
        replay_spec = importlib.util.spec_from_file_location('tree_depth_replay', replay_path)
        replay_module = importlib.util.module_from_spec(replay_spec)
        replay_spec.loader.exec_module(replay_module)
        import platform
        print('Versions:',platform.python_version(),np.__version__,importlib.metadata.version('scikit-learn'))
        train=trains[1]
        target=targets[1]
        weights=np.array([2. if d>='2026-10-01' else 1.5 if d>='2025-01-01' else 1. for _,d,_,_ in train])
        scores, _ = replay_module.tree_scores(
            replay_module.design(train), np.array([r[3] for r in train]),
            weights, replay_module.design(target), 2,
        )
        order=sorted(zip(scores,[r[0] for r in target]),key=lambda r:(-r[0],r[1]))
        if day=='2026-11-27':
            old_path=ROOT/'experiments/weighted_logistic_20261126/parallel_2026-11-27_with_tree/tree_rank_weighted_count.csv'
            with old_path.open(encoding='utf-8-sig',newline='') as f:
                previous={r['id'] for r in csv.DictReader(f) if r[day]=='1'}
            print('Top 10 overlap:',len(previous & {s for _,s in order[:10]}))
        else:
            picks={s for _,s in order[:25]}
            actual={s:r for s,d,_,r in replay if d==day and s in ids}
            score=sum((1 if s in picks else -1)*v for s,v in actual.items())/50
            archived_path = ROOT / 'experiments/weighted_logistic_20261126/ranking_results/daily.csv'
            with archived_path.open(encoding='utf-8-sig', newline='') as f:
                archived_score = next(float(r['score']) for r in csv.DictReader(f)
                                      if r['date'] == day and r['model'] == 'shallow_tree' and r['rule'] == 'top25')
            print('Fixed top 25 AR:', score, 'archived:', archived_score, 'delta:', score - archived_score)

if __name__=='__main__':
    main()
