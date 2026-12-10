"""Train a small ridge return model from current merged CSVs for Phase 1.

Only observations before the target date enter its features. Phase 1 target
dates are omitted from fitting. Post-Phase-1 observations are included in the
fit, so this is a retrospective static competition model, not a forward test.
Uses the Python standard library only.
"""

import argparse
import csv
import hashlib
import json
import math
from bisect import bisect_left
from collections import defaultdict
from datetime import date as calendar_date
from pathlib import Path


PRICE = ("etl:adj_open", "etl:adj_high", "etl:adj_low", "etl:adj_close")
VOLUME = "price:成交股數"
HOLDING = "foreign_investors_shareholding:全體外資及陸資持股比率"
FLOW = "institutional_investors_trading_summary:"
FLOWS = tuple(FLOW + name for name in (
    "外陸資買賣超股數(不含外資自營商)", "投信買賣超股數",
    "自營商買賣超股數(自行買賣)", "自營商買賣超股數(避險)"))
GLOBAL = ("^VIX", "^IXIC", "^GSPC", "^TWII", "^KS11", "TX_OI")
FEATURES = (
    "prev_intraday", "prev_range", "prev_gap", "prev_close_return_1",
    "prev_close_return_5", "prev_close_return_20", "prev_rsi",
    "prev_sma_distance", "prev_macd_relative", "prev_atr_relative",
    "prev_band_position", "prev_log_volume", "prev_relative_volume_20",
    "prev_foreign_holding", "prev_holding_change", "prev_foreign_flow_ratio",
    "prev_trust_flow_ratio", "prev_dealer_flow_ratio", "prev_hedge_flow_ratio",
    "prev_market_mean_intraday", "vix_observed_return",
    "nasdaq_observed_return", "sp500_observed_return",
    "twii_observed_return", "kospi_observed_return", "tx_oi_change_scaled",
)


def number(row, key, positive=False):
    try:
        value = float(row[key])
    except (ValueError, KeyError, TypeError):
        return None
    if not math.isfinite(value) or (positive and value <= 0):
        return None
    return value


def ratio(a, b):
    return None if a is None or b is None or b == 0 else a / b


def difference(a, b):
    return None if a is None or b is None else a - b


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len({r["date"] for r in rows}) != len(rows):
        raise ValueError(f"Duplicate dates in {path}")
    return sorted(rows, key=lambda row: row["date"])


def read_template(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.reader(handle))
    if len(rows) != 51 or len(rows[0]) != 85:
        raise ValueError("Expected the Phase 1 50-stock, 84-date template")
    if any(len(row) != 85 for row in rows):
        raise ValueError("Incomplete template row")
    ids = [row[0] for row in rows[1:]]
    dates = rows[0][1:]
    if len(set(ids)) != 50 or len(set(dates)) != 84:
        raise ValueError("Duplicate template stock ID or date")
    return rows[0], ids, dates


def prior_global(global_rows, target_date):
    """Use only global rows with a source date strictly before target date."""
    dates = [r["date"] for r in global_rows]
    index = bisect_left(dates, target_date) - 1
    result = []
    for col in GLOBAL:
        if index < 0:
            result.append(None)
            continue
        current = number(global_rows[index], col)
        previous = number(global_rows[index - 1], col) if index > 0 else None
        value = difference(current, previous) if col == "TX_OI" else ratio(current, previous)
        if col != "TX_OI" and value is not None:
            value -= 1
        result.append(None if value is None else value / 100_000 if col == "TX_OI" else value)
    return result


def stock_features(rows, index, market_mean, global_features):
    """Features for row index use stock rows ending at index - 1."""
    if index < 1:
        return None
    previous = rows[index - 1]
    o, h, l, c = (number(previous, key, positive=True) for key in PRICE)
    if None in (o, h, l, c) or not l <= min(o, c) <= max(o, c) <= h:
        return None
    close_1 = number(rows[index - 2], PRICE[3], positive=True) if index >= 2 else None
    close_5 = number(rows[index - 6], PRICE[3], positive=True) if index >= 6 else None
    close_20 = number(rows[index - 21], PRICE[3], positive=True) if index >= 21 else None
    rsi = number(previous, "RSI")
    sma = number(previous, "SMA", positive=True)
    macd = number(previous, "MACD")
    atr = number(previous, "ATR")
    lower = number(previous, "BBANDS_lower")
    upper = number(previous, "BBANDS_upper")
    volume = number(previous, VOLUME)
    last_20_volume = [number(r, VOLUME) for r in rows[max(0, index - 20):index]]
    volume_mean = (sum(last_20_volume) / 20 if len(last_20_volume) == 20
                   and all(v is not None and v >= 0 for v in last_20_volume) else None)
    holding = number(previous, HOLDING)
    previous_holding = number(rows[index - 2], HOLDING) if index >= 2 else None
    flow_ratios = [ratio(number(previous, key), volume) for key in FLOWS]
    prior_o = number(previous, PRICE[0], positive=True)
    values = [
        c / o - 1, (h - l) / c,
        None if close_1 is None else prior_o / close_1 - 1,
        None if close_1 is None else c / close_1 - 1,
        None if close_5 is None else c / close_5 - 1,
        None if close_20 is None else c / close_20 - 1,
        None if rsi is None else rsi / 100,
        None if sma is None else c / sma - 1,
        ratio(macd, c), ratio(atr, c),
        None if lower is None or upper is None else ratio(c - lower, upper - lower),
        None if volume is None or volume < 0 else math.log1p(volume),
        ratio(volume, volume_mean),
        None if holding is None else holding / 100,
        None if holding is None or previous_holding is None else (holding - previous_holding) / 100,
        *flow_ratios,
        market_mean.get(previous["date"]), *global_features,
    ]
    assert len(values) == len(FEATURES)
    return [v if v is not None and math.isfinite(v) else None for v in values]


def build_examples(folder, template_ids, target_dates):
    global_rows = read_csv(folder / "global_data.csv")
    stock_files = sorted(p for p in folder.glob("*.csv") if p.stem.isdigit())
    if set(template_ids) - {p.stem for p in stock_files}:
        raise ValueError("Missing Phase 1 stocks in merged input")
    stock_rows = {p.stem: read_csv(p) for p in stock_files}
    market_values = defaultdict(list)
    for rows in stock_rows.values():
        for row in rows:
            o, c = number(row, PRICE[0], positive=True), number(row, PRICE[3], positive=True)
            if o is not None and c is not None:
                market_values[row["date"]].append(c / o - 1)
    market_mean = {date: sum(values) / len(values) for date, values in market_values.items()}
    all_dates = sorted({row["date"] for rows in stock_rows.values() for row in rows} | set(target_dates))
    globals_by_date = {date: prior_global(global_rows, date) for date in all_dates}
    examples = []
    for stock, rows in stock_rows.items():
        dates = [row["date"] for row in rows]
        for index, row in enumerate(rows):
            date = row["date"]
            features = stock_features(rows, index, market_mean, globals_by_date[date])
            if features is None:
                continue
            o, c = number(row, PRICE[0], positive=True), number(row, PRICE[3], positive=True)
            y_return = None if o is None or c is None else c / o - 1
            examples.append((stock, date, features, y_return))
        if stock in template_ids:
            for date in target_dates:
                if date in dates:
                    continue
                index = bisect_left(dates, date)
                features = stock_features(rows, index, market_mean, globals_by_date[date])
                if features is not None:
                    examples.append((stock, date, features, None))
    return examples, stock_files + [folder / "global_data.csv"]


def solve(matrix, vector):
    """Gaussian elimination with partial pivoting for a small ridge system."""
    n = len(vector)
    a = [row[:] + [vector[i]] for i, row in enumerate(matrix)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda i: abs(a[i][col]))
        if abs(a[pivot][col]) < 1e-12:
            raise ValueError("Singular model matrix")
        a[col], a[pivot] = a[pivot], a[col]
        divisor = a[col][col]
        for j in range(col, n + 1):
            a[col][j] /= divisor
        for i in range(col + 1, n):
            factor = a[i][col]
            for j in range(col, n + 1):
                a[i][j] -= factor * a[col][j]
    result = [0.0] * n
    for i in range(n - 1, -1, -1):
        result[i] = a[i][n] - sum(a[i][j] * result[j] for j in range(i + 1, n))
    return result


def train(train_rows, ridge=0.01, weighting="tiered", reference_date=None):
    if weighting not in ("tiered", "half_life_365", "half_life_180"):
        raise ValueError(f"Unknown weighting scheme: {weighting}")
    if reference_date is None:
        reference_date = max(row[1] for row in train_rows)
    reference = calendar_date.fromisoformat(reference_date)
    d = len(FEATURES)
    stats = []
    for j in range(d):
        observed = [row[2][j] for row in train_rows if row[2][j] is not None]
        observed.sort()
        median = observed[len(observed) // 2] if observed else 0.0
        stats.append(median)
    filled = [[stats[j] if x[j] is None else x[j] for j in range(d)] for _, _, x, _ in train_rows]
    means = [sum(x[j] for x in filled) / len(filled) for j in range(d)]
    stds = [math.sqrt(sum((x[j] - means[j]) ** 2 for x in filled) / len(filled)) or 1.0
            for j in range(d)]
    n = d + 1
    gram = [[0.0] * n for _ in range(n)]
    rhs = [0.0] * n
    total_weight = 0.0
    for (stock, date, _, y), raw in zip(train_rows, filled):
        if weighting == "tiered":
            # Original model: modest step-up for 2025 and for post-Phase-1 rows.
            weight = 2.0 if date >= "2026-10-01" else 1.5 if date >= "2025-01-01" else 1.0
        else:
            half_life = 365 if weighting == "half_life_365" else 180
            age_days = max(0, (reference - calendar_date.fromisoformat(date)).days)
            weight = max(0.05, 0.5 ** (age_days / half_life))
        total_weight += weight
        x = [1.0] + [max(-5.0, min(5.0, (raw[j] - means[j]) / stds[j])) for j in range(d)]
        target = max(-0.15, min(0.15, y))
        for j in range(n):
            rhs[j] += weight * x[j] * target
            for k in range(j, n):
                gram[j][k] += weight * x[j] * x[k]
    for j in range(n):
        rhs[j] /= total_weight
        for k in range(j, n):
            gram[j][k] /= total_weight
            gram[k][j] = gram[j][k]
        if j:
            gram[j][j] += ridge
    coefficients = solve(gram, rhs)
    return {"median": stats, "mean": means, "std": stds,
            "coefficients": coefficients, "ridge": ridge,
            "train_rows": len(train_rows), "total_weight": total_weight,
            "weighting": weighting, "reference_date": reference_date}


def predict(features, model):
    z = model["coefficients"][0]
    for j, v in enumerate(features):
        value = model["median"][j] if v is None else v
        scaled = max(-5.0, min(5.0, (value - model["mean"][j]) / model["std"][j]))
        z += model["coefficients"][j + 1] * scaled
    return z


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--merged-dir", type=Path, default=Path("data/merged"))
    parser.add_argument("--template", type=Path, default=Path("sample_submission.csv"))
    parser.add_argument("--output", type=Path,
                        default=Path("data/submissions/phase1_latest_20261111.csv"))
    parser.add_argument("--as-of", default="2026-11-11")
    parser.add_argument("--weighting", choices=("tiered", "half_life_365", "half_life_180"),
                        default="tiered", help="Training sample weight schedule")
    args = parser.parse_args()
    header, ids, dates = read_template(args.template)
    phase_start, phase_end = min(dates), max(dates)
    examples, source_files = build_examples(args.merged_dir, set(ids), dates)
    train_rows = [row for row in examples if row[3] is not None and row[1] <= args.as_of
                  and not phase_start <= row[1] <= phase_end]
    if not train_rows:
        raise ValueError("No training rows")
    model = train(train_rows, weighting=args.weighting, reference_date=args.as_of)
    selected = {}
    observed_returns = {}
    for stock, date, features, y_return in examples:
        if stock in ids and date in dates:
            key = (stock, date)
            if key in selected:
                raise ValueError(f"Duplicate prediction cell {key}")
            selected[key] = predict(features, model)
            observed_returns[key] = y_return
    missing = {(stock, date) for stock in ids for date in dates} - set(selected)
    if missing:
        raise ValueError(f"Missing Phase 1 features: {sorted(missing)[:5]}")
    outputs = {}
    for date in dates:
        top = set(sorted(ids, key=lambda stock: (-selected[stock, date], stock))[:15])
        outputs.update({(stock, date): int(stock in top) for stock in ids})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows([stock] + [outputs[stock, date] for date in dates] for stock in ids)
    audit = {
        "model_version": "ridge_return_v1",
        "model_description": "weighted ridge regression on next intraday return, L2=0.01",
        "features": list(FEATURES), "training_as_of": args.as_of,
        "training_date_range": [min(r[1] for r in train_rows), max(r[1] for r in train_rows)],
        "training_rows_before_phase1": sum(r[1] < phase_start for r in train_rows),
        "training_rows_after_phase1": sum(r[1] > phase_end for r in train_rows),
        "excluded_phase1_dates": [phase_start, phase_end],
        "post_phase1_training_allowed": True,
        "strategy": "top 15 of 50 by predicted return each date",
        "fitted_model": model,
        "sources": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in source_files},
        "output": str(args.output),
    }
    known = [((2 * outputs[key] - 1) * value) for key, value in observed_returns.items()
             if value is not None]
    audit["phase1_retrospective_score"] = sum(known) / len(known) if known else None
    audit["phase1_labeled_cells"] = len(known)
    audit_path = args.output.with_suffix(".audit.json")
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {args.output}: {len(ids)} stocks x {len(dates)} dates")
    print(f"Trained on {len(train_rows)} non-Phase-1 rows; latest training date {max(r[1] for r in train_rows)}")
    if known:
        print(f"Retrospective Phase 1 score: {audit['phase1_retrospective_score']:.9f} ({len(known)} cells)")
    print(f"Audit: {audit_path}")


if __name__ == "__main__":
    main()
