"""Forward-only comparison of Phase 1 model sample-weight schedules.

No Phase 1 labels are used to select a weighting scheme. Each fold fits only
on dates before its validation period. Uses the same top-30% ranking rule.
"""

import csv
from collections import defaultdict
from pathlib import Path

from phase1_latest_model import build_examples, predict, read_template, train


FOLDS = (
    ("2025_H1", "2024-12-31", "2025-01-01", "2025-06-30"),
    ("2025_H2", "2025-06-30", "2025-07-01", "2025-12-31"),
    ("2026_pre_phase1", "2025-12-31", "2026-01-01", "2026-05-31"),
    ("2026_post_phase1_stress", "2026-05-31", "2026-10-01", "2026-11-11"),
)
SCHEMES = ("tiered", "half_life_365", "half_life_180")


def score_fold(model, valid_rows, ids):
    by_date = defaultdict(list)
    for stock, date, features, y_return in valid_rows:
        if stock in ids and y_return is not None:
            by_date[date].append((stock, predict(features, model), y_return))
    contributions = []
    for day in by_date.values():
        top_count = round(0.30 * len(day))
        winners = {stock for stock, _, _ in sorted(day, key=lambda r: (-r[1], r[0]))[:top_count]}
        contributions.extend((1 if stock in winners else -1) * y_return
                             for stock, _, y_return in day)
    return len(by_date), len(contributions), sum(contributions) / len(contributions)


def main():
    _, ids, dates = read_template(Path("sample_submission.csv"))
    examples, _ = build_examples(Path("data/merged"), set(ids), dates)
    results = []
    for fold, train_end, val_start, val_end in FOLDS:
        training = [row for row in examples if row[1] <= train_end and row[3] is not None]
        validation = [row for row in examples if val_start <= row[1] <= val_end]
        for scheme in SCHEMES:
            model = train(training, weighting=scheme, reference_date=train_end)
            days, cells, score = score_fold(model, validation, set(ids))
            result = {"fold": fold, "train_end": train_end, "validation_start": val_start,
                      "validation_end": val_end, "weighting": scheme,
                      "train_rows": len(training), "days": days, "cells": cells,
                      "score": score}
            results.append(result)
            print(f"{fold:24s} {scheme:15s} {cells:5d} {score:+.9f}", flush=True)
    path = Path("data/experiments/recency_20261111.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
