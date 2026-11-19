"""Forward-only comparison of daily up-prediction counts for ridge_return_v1."""

import csv
from collections import defaultdict
from pathlib import Path

from evaluate_recency import FOLDS
from phase1_latest_model import build_examples, predict, read_template, train


UP_COUNTS = (0, 5, 10, 15, 20, 25, 30, 40, 50)


def main():
    _, ids, dates = read_template(Path("sample_submission.csv"))
    examples, _ = build_examples(Path("data/merged"), set(ids), dates)
    results = []
    for fold, train_end, val_start, val_end in FOLDS:
        training = [row for row in examples if row[1] <= train_end and row[3] is not None]
        model = train(training, weighting="tiered", reference_date=train_end)
        by_date = defaultdict(list)
        for stock, date, features, y_return in examples:
            if stock in ids and val_start <= date <= val_end and y_return is not None:
                by_date[date].append((stock, predict(features, model), y_return))
        ranked = {date: sorted(day, key=lambda row: (-row[1], row[0]))
                  for date, day in by_date.items()}
        for up_count in UP_COUNTS:
            contributions = []
            for day in ranked.values():
                limit = round(up_count / 50 * len(day))
                contributions.extend((1 if i < limit else -1) * row[2]
                                     for i, row in enumerate(day))
            result = {"fold": fold, "up_count_of_50": up_count,
                      "days": len(by_date), "cells": len(contributions),
                      "score": sum(contributions) / len(contributions)}
            results.append(result)
            print(f"{fold:24s} top {up_count:2d} {result['score']:+.9f}", flush=True)
    path = Path("data/experiments/daily_exposure_20261111.csv")
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
