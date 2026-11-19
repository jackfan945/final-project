"""Make a course submission by ranking existing model probabilities each day.

This reads only rows marked ``predict`` when creating the submission. The
optional backtest reads labeled rows separately and never changes predictions.
No third-party packages are required.
"""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path


def read_template(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.reader(handle))
    header, data = rows[0], rows[1:]
    if len(header) < 2 or len(set(header)) != len(header):
        raise ValueError("Template needs distinct ID and date columns")
    if len(data) != 50 or any(len(row) != len(header) for row in data):
        raise ValueError("Expected 50 complete stock rows")
    ids = [row[0] for row in data]
    if len(set(ids)) != 50 or any(not stock_id for stock_id in ids):
        raise ValueError("Template stock IDs must be nonempty and distinct")
    return header, ids


def rank_days(records, stock_ids, dates, fraction):
    """Return {(stock_id, date): 0/1}; ties use stock ID for reproducibility."""
    chosen = {}
    stock_set = set(stock_ids)
    for date in dates:
        day = {stock: probability for stock, probability in records[date].items()
               if stock in stock_set}
        if set(day) != stock_set:
            missing = sorted(stock_set - set(day))
            raise ValueError(f"{date}: missing probabilities for {missing[:5]}")
        number_up = round(fraction * len(stock_ids))
        winners = set(sorted(day, key=lambda stock: (-day[stock], stock))[:number_up])
        chosen.update({(stock, date): int(stock in winners) for stock in stock_ids})
    return chosen


def load_predictions(path, model, split):
    records = defaultdict(dict)
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            if row["model"] != model or row["split"] != split:
                continue
            date = row["target_date"][:10]
            stock = row["stock_id"]
            probability = float(row["prob_up"])
            if not math.isfinite(probability) or not 0 <= probability <= 1:
                raise ValueError(f"Invalid probability for {stock} on {date}")
            if stock in records[date]:
                raise ValueError(f"Duplicate prediction for {stock} on {date}")
            records[date][stock] = probability
    return records


def backtest(path, model, stock_ids, fraction):
    stock_set = set(stock_ids)
    labeled = defaultdict(dict)
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            if row["model"] != model or row["split"] not in ("validation", "test"):
                continue
            date, stock = row["target_date"][:10], row["stock_id"]
            if stock in stock_set and date >= "2025-01-01":
                labeled[date][stock] = (float(row["prob_up"]), float(row["r"]))
    periods = {
        "2025 H1": ("2025-01-01", "2025-07-01"),
        "2025 H2": ("2025-07-01", "2026-01-01"),
        "2026 pre Phase 1": ("2026-01-01", "2026-06-01"),
        "Phase 1 (retrospective)": ("2026-06-01", "2026-10-01"),
    }
    for name, (start, end) in periods.items():
        returns = []
        for date, day in labeled.items():
            if not start <= date < end:
                continue
            available = stock_set & set(day)
            winners = set(sorted(available, key=lambda stock: (-day[stock][0], stock))
                          [:round(fraction * len(available))])
            returns.extend((1 if stock in winners else -1) * day[stock][1]
                           for stock in stock_ids if stock in available)
        if returns:
            print(f"{name}: {len(returns)} cells, mean score {sum(returns) / len(returns):.9f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path,
                        default=Path("data/models/phase1_run_01/predictions.csv"))
    parser.add_argument("--template", type=Path, default=Path("sample_submission.csv"))
    parser.add_argument("--output", type=Path,
                        default=Path("data/models/phase1_run_01/submissions/mlp_rank30.csv"))
    parser.add_argument("--model", default="mlp")
    parser.add_argument("--fraction", type=float, default=0.30)
    parser.add_argument("--backtest", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.fraction <= 1:
        parser.error("--fraction must be between 0 and 1")
    header, ids = read_template(args.template)
    records = load_predictions(args.predictions, args.model, "predict")
    chosen = rank_days(records, ids, header[1:], args.fraction)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows([stock] + [chosen[stock, date] for date in header[1:]] for stock in ids)
    print(f"Wrote {args.output}: {len(ids)} stocks x {len(header) - 1} dates")
    if args.backtest:
        backtest(args.predictions, args.model, ids, args.fraction)


if __name__ == "__main__":
    main()
