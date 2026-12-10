"""Paired daily refits of frozen v3 versus v3 + TX night market features.

No test score selects features, ridge, exposure limits or training periods.
Requires actual night history; refuses incomplete coverage instead of inventing
a candidate score. Standard library only. All outputs must be new directories.
"""
import argparse
import csv
import hashlib
import json
import math
import random
import sys
from datetime import date, timedelta
from pathlib import Path

sys.dont_write_bytecode = True
import v3_frozen as core
from night_data import FEATURES, feature_values, validate

HERE = Path(__file__).absolute().parent
CONFIG = json.loads((HERE/"config_bounded.json").read_text(encoding="utf-8"))
BASE_FEATURES = list(core.old.FEATURES)


def load_nights(path):
    result = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            validate(row)
            d = row["trading_date"]
            if d in result: raise ValueError(f"Duplicate night date: {d}")
            feature_values(row, d)
            result[d] = row
    if not result: raise ValueError("Empty night history")
    return result


def sufficient(rows):
    """v3 market preprocessing/accumulation, generalized ONLY in dimension."""
    if not rows or len({len(r[2]) for r in rows}) != 1:
        raise ValueError("Empty/inconsistent market training data")
    d = len(rows[0][2])
    med, mean, std = [], [], []
    for j in range(d):
        v = sorted(r[2][j] for r in rows if r[2][j] is not None)
        m = v[len(v)//2] if v else 0.0
        med.append(m)
        avg = sum(m if r[2][j] is None else r[2][j] for r in rows)/len(rows)
        mean.append(avg)
        std.append(math.sqrt(sum(((m if r[2][j] is None else r[2][j])-avg)**2 for r in rows)/len(rows)) or 1.0)
    gram = [[0.0]*(d+1) for _ in range(d+1)]
    rhs, total = [0.0]*(d+1), 0.0
    for _, dt, values, target in rows:
        w = 2.0 if dt >= "2026-10-01" else 1.5 if dt >= "2025-01-01" else 1.0
        total += w
        x = [1.0]+[max(-5.0, min(5.0, ((med[j] if v is None else v)-mean[j])/std[j]))
                   for j, v in enumerate(values)]
        y = max(-0.15, min(0.15, target))
        for j in range(d+1):
            rhs[j] += w*x[j]*y
            for k in range(j, d+1): gram[j][k] += w*x[j]*x[k]
    for j in range(d+1):
        rhs[j] /= total
        for k in range(j, d+1):
            gram[j][k] /= total
            gram[k][j] = gram[j][k]
    return {"median": med, "mean": mean, "std": std, "gram": gram, "rhs": rhs, "rows": len(rows)}


def night_x(nights, dt):
    return feature_values(nights[dt], dt) if dt in nights else [None]*len(FEATURES)


def coverage(market, nights, minimum):
    available = [r[1] for r in market if r[1] in nights]
    fraction = len(available)/len(market)
    if len(available) < 252 or fraction < minimum:
        raise ValueError(f"Insufficient historical night coverage: {len(available)}/{len(market)} "
                         f"({fraction:.1%}); need >=252 days and >={minimum:.0%}. "
                         "Import 2020 onward history; no candidate score is produced.")
    return {"market_days": len(market), "night_days": len(available), "fraction": fraction,
            "missing_dates": [r[1] for r in market if r[1] not in nights]}


def fit_pair(training, cutoff, nights=None, minimum=0.95):
    if not training or any(r[1] > cutoff or r[3] is None for r in training):
        raise ValueError("Future/missing labels passed to training")
    centered, market = core.split_rows(training)
    meta = {"stock_training_rows": len(training), "market_training_days": len(market),
            "training_last_date": max(r[1] for r in training), "input_cutoff": cutoff}
    if nights is not None:
        meta["night_training_coverage"] = coverage(market, nights, minimum)
    relative = core.finish(core.sufficient(centered), CONFIG["ridge"])
    base_market = core.finish(core.sufficient(market), CONFIG["market_ridge"])
    models = {"v3": {"config": CONFIG.copy(), "relative": relative, "market": base_market,
                     "version": "v3_frozen", "market_feature_names": BASE_FEATURES}}
    if nights is not None:
        augmented = [(s, d, x+night_x(nights, d), y) for s, d, x, y in market]
        # Same dates/labels/weights; ONLY add three columns to market X.
        assert [(s, d, y) for s, d, _, y in augmented] == [(s, d, y) for s, d, _, y in market]
        models["v5_night"] = {"config": CONFIG.copy(), "relative": relative,
            "market": core.finish(sufficient(augmented), CONFIG["market_ridge"]),
            "version": "v5_night_UNVALIDATED", "market_feature_names": BASE_FEATURES+FEATURES,
            "night_features": FEATURES, "night_availability_assumption": "TAIFEX public by 07:00 Asia/Taipei"}
        assert models["v3"]["relative"] == models["v5_night"]["relative"]
    return models, meta


def decisions(rows, model, ids, nights=None):
    if model["version"] == "v3_frozen":
        return core.decisions(rows, model, ids)
    if any(r[3] is not None for r in rows): raise ValueError("Inference must receive unlabeled rows")
    means = core.day_means(rows)
    output = []
    for dt, (mx, _) in sorted(means.items()):
        if nights is None or dt not in nights:
            raise ValueError(f"{dt}: missing target night; no target date is silently dropped")
        market = core.old.predict(mx+night_x(nights, dt), model["market"])
        pred = []
        for s, d, x, _ in rows:
            if d != dt or s not in ids: continue
            dx = [None if a is None or b is None else a-b for a, b in zip(x, mx)]
            z = core.old.predict(dx, model["relative"])+CONFIG["market_scale"]*market
            pred.append((s, z))
        pred.sort(key=lambda r: (-r[1], r[0]))
        count = max(round(0.2*len(pred)), min(round(0.8*len(pred)), sum(z >= 0 for _, z in pred)))
        output.extend({"stock_id": s, "date": dt, "expected_return": z,
                       "prediction": int(i < count), "r": None} for i, (s, z) in enumerate(pred))
    return output


def save_prediction(folder, model, pred, ids, dt, id_header="id"):
    if len(pred) != 50 or {r["stock_id"] for r in pred} != set(ids):
        raise ValueError("Incomplete official 50-stock inference panel")
    folder.mkdir(parents=True, exist_ok=False)
    core.write_json(folder/"model.json", model)
    core.write_csv(folder/"prediction_details.csv", pred, list(pred[0]))
    lookup = {r["stock_id"]: r["prediction"] for r in pred}
    with (folder/"submission.csv").open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f); w.writerow([id_header, dt]); w.writerows((s, lookup[s]) for s in ids)


def bootstrap(deltas):
    rng = random.Random(17); values = []; n = len(deltas)
    for _ in range(2000):
        sample = []
        while len(sample) < n:
            i = rng.randrange(n); sample.extend(deltas[(i+j) % n] for j in range(5))
        values.append(sum(sample[:n])/n)
    values.sort()
    return [values[50], values[1949]]


def compare(args):
    header, ids, _ = core.template(args.universe_template); ids_set = set(ids)
    nights = None if args.command == "baseline" else load_nights(args.night_file)
    answers = {s: {r["date"]: core.valid_return(r) for r in core.old.read_csv(args.merged_dir/(s+".csv"))} for s in ids}
    available = sorted(d for d in answers[ids[0]] if d not in core.CLOSED
                       and all(answers[s].get(d) is not None for s in ids))
    dates = [d for d in available if args.start <= d <= args.end]
    if not dates: raise ValueError("No complete valid test dates")
    if nights is not None:
        missing = [d for d in dates if d not in nights]
        if missing: raise ValueError(f"Missing test night sessions {missing}; no selective date deletion")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    daily, details, all_audits = [], [], []
    source_hashes = None
    for target in dates:
        # Fresh build physically truncates both stock/global sources before target.
        cutoff = max(d for d in available if d < target)
        rows, files, ages = core.build(args.merged_dir, ids_set, [target], cutoff=cutoff)
        if source_hashes is None: source_hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
        training = [r for r in rows if r[3] is not None and r[1] <= cutoff]
        target_rows = [(s, d, x, None) for s, d, x, _ in rows if d == target]
        assert all(r[0] in ids_set for r in target_rows)
        assert all(ages[s, target] <= cutoff < target for s in ids)
        models, meta = fit_pair(training, cutoff, nights, args.minimum_coverage)
        assert meta["training_last_date"] < target
        day_folder = args.output_dir/"daily_models"/target
        predictions = {}
        for variant, model in models.items():
            predictions[variant] = decisions(target_rows, model, ids_set, nights)
            save_prediction(day_folder/variant, model, predictions[variant], ids, target, header[0])
        # Outcomes are used ONLY AFTER all candidate submissions have been saved.
        for variant, pred in predictions.items():
            contributions = []
            for r in pred:
                actual = answers[r["stock_id"]][target]
                c = (2*r["prediction"]-1)*actual; contributions.append(c)
                details.append({**r, "variant": variant, "actual_return": actual, "contribution": c})
            daily.append({"date": target, "variant": variant, "input_cutoff": cutoff,
                          "training_last_date": meta["training_last_date"], "cells": 50,
                          "up_count": sum(r["prediction"] for r in pred), "ar_score": sum(contributions)/50})
        audit = {**meta, "target_date": target, "stock_source_dates": {s: ages[s, target] for s in ids},
                 "target_labels_passed_to_inference": False, "relative_models_identical": True,
                 "target_night": nights[target] if nights is not None else None}
        core.write_json(day_folder/"audit.json", audit); all_audits.append(audit)
        print(target+" "+" ".join(f"{r['variant']}={r['ar_score']:+.9f}" for r in daily[-len(models):]), flush=True)
    summary = []
    for variant in models:
        group = [r for r in daily if r["variant"] == variant]; scores = [r["ar_score"] for r in group]
        summary.append({"variant": variant, "days": len(scores), "mean_ar": sum(scores)/len(scores),
                        "worst_ar": min(scores), "positive_days": sum(s > 0 for s in scores)})
    core.write_csv(args.output_dir/"daily_scores.csv", daily, list(daily[0]))
    core.write_csv(args.output_dir/"scored_predictions.csv", details, list(details[0]))
    core.write_csv(args.output_dir/"summary.csv", summary, list(summary[0]))
    audit = {"status": "BASELINE_ONLY_NO_NIGHT_COMPARISON" if nights is None else "PAIRED_REPLAY_COMPLETED",
             "data_source_sha256": source_hashes, "configuration": CONFIG, "target_dates": dates,
             "start": args.start, "end": args.end, "summary": summary,
             "changed_variable": "Add three night features ONLY to market X; all other settings fixed",
             "validation_limit": "Historical current snapshot replay; publication time assumed, not vintage. Previously inspected period is not an untouched holdout.",
             "inference_pool": "Preserve v3: 100-stock market X during training, 50-stock target X at inference",
             "night_file_sha256": hashlib.sha256(args.night_file.read_bytes()).hexdigest() if nights is not None else None}
    if nights is not None:
        scores = {(r["date"], r["variant"]): r["ar_score"] for r in daily}
        deltas = [scores[d, "v5_night"]-scores[d, "v3"] for d in dates]
        audit.update(mean_paired_delta=sum(deltas)/len(deltas),
                     improved_days=sum(d > 0 for d in deltas), worsened_days=sum(d < 0 for d in deltas),
                     five_day_block_bootstrap_95pct_delta=bootstrap(deltas))
    core.write_json(args.output_dir/"audit.json", audit)
    print(json.dumps(summary, indent=2), flush=True)


def forecast(args):
    header, ids, dates = core.template(args.template)
    if len(dates) != 1 or dates[0] <= args.as_of:
        raise ValueError("Daily template needs one date after --as-of")
    target = dates[0]; nights = load_nights(args.night_file)
    if target not in nights: raise ValueError("Missing target night session; fetch after night close")
    rows, files, ages = core.build(args.merged_dir, set(ids), dates, cutoff=args.as_of)
    models, meta = fit_pair([r for r in rows if r[3] is not None and r[1] <= args.as_of],
                            args.as_of, nights, args.minimum_coverage)
    unlabeled = [(s, d, x, None) for s, d, x, _ in rows if d == target]
    for variant, model in models.items():
        save_prediction(args.output_dir/variant, model, decisions(unlabeled, model, set(ids), nights), ids, target, header[0])
    core.write_json(args.output_dir/"audit.json", {**meta, "target_date": target, "target_night": nights[target],
                    "status": "experimental; not automatically promoted over v3",
                    "stock_source_dates": {s: ages[s, target] for s in ids},
                    "source_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                    "night_file_sha256": hashlib.sha256(args.night_file.read_bytes()).hexdigest()})


def main():
    p = argparse.ArgumentParser(description=__doc__); sub = p.add_subparsers(dest="command", required=True)
    for command in ("baseline", "compare", "forecast"):
        q = sub.add_parser(command); q.add_argument("--merged-dir", type=Path, default=Path("data/merged"))
        q.add_argument("--output-dir", type=Path, required=True)
        q.add_argument("--minimum-coverage", type=float, default=0.95)
        if command != "baseline": q.add_argument("--night-file", type=Path, required=True)
        if command == "forecast":
            q.add_argument("--as-of", required=True); q.add_argument("--template", type=Path, required=True)
        else:
            q.add_argument("--universe-template", type=Path, default=Path("sample_submission.csv"))
            q.add_argument("--start", default="2026-10-20"); q.add_argument("--end", default="2026-11-13")
    args = p.parse_args()
    if args.output_dir.exists(): p.error("Choose a NEW output directory; existing files are preserved")
    if not 0 < args.minimum_coverage <= 1: p.error("Coverage must be in (0,1]")
    forecast(args) if args.command == "forecast" else compare(args)


if __name__ == "__main__": main()
