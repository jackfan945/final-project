"""Rebuild the archived data and append the experiment update."""
import csv
import hashlib
import json
from io import TextIOWrapper
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]

def merge_inputs(update, destination, core):
    audit_path = ROOT / 'experiments/weighted_logistic_20261126/parallel_2026-11-27_with_tree/audit.json'
    hashes = json.loads(audit_path.read_text(encoding='utf-8-sig'))['merged_source_sha256']
    with ZipFile(ROOT / 'data/snapshots/downloaded-asof1126.zip') as snapshot:
        for name, expected_hash in hashes.items():
            directory = 'global' if name == 'global_data.csv' else 'market'
            prior = core.old.read_csv(ROOT / 'data/history' / directory / name)
            merged = {row['date']: row for row in prior}
            with snapshot.open(f'data/{directory}/{name}') as raw:
                with TextIOWrapper(raw, encoding='utf-8-sig', newline='') as stream:
                    for row in csv.DictReader(stream):
                        merged[row['date']] = row
            path = destination / name
            core.write_csv(path, [merged[d] for d in sorted(merged)], list(prior[0]))
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected_hash:
                raise ValueError(f'Historical snapshot mismatch: {name}')
            newer = core.old.read_csv(update / directory / name)
            with path.open('a', encoding='utf-8', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(prior[0]))
                writer.writerows(row for row in newer if '2026-11-26' < row['date'] <= '2026-12-09')

