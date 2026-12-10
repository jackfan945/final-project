"""Daily forecast tuning with frozen legacy baseline; standard library only.

All commands require a new output directory. Run `tune` before `forecast`.
The 11/12 outcome is not used in training or candidate selection.
"""
import argparse
import csv
import hashlib
import json
import math
import random
import sys
from bisect import bisect_left
from collections import defaultdict
from datetime import date
from pathlib import Path

sys.dont_write_bytecode = True
import legacy_snapshot as old

CLOSED = {"2026-10-23"}  # Inherited user-confirmed exception; not a full calendar.
FOLDS = (
    ("dev_2025H1", "2024-12-31", "2025-01-01", "2025-06-30"),
    ("dev_2025H2", "2025-06-30", "2025-07-01", "2025-12-31"),
    ("dev_2026JanMay", "2025-12-31", "2026-01-01", "2026-05-31"),
    ("confirmation_2026OctNov", "2026-09-30", "2026-10-01", "2026-11-11"),
)
CANDIDATES = (
    {"id": "legacy_ridge15", "kind": "legacy", "ridge": .01, "up_count": 15},
    {"id": "clean_ridge15", "kind": "pooled", "ridge": .01, "up_count": 15},
    {"id": "clean_ridge15_l2_0p1", "kind": "pooled", "ridge": .1, "up_count": 15},
    {"id": "clean_ridge20_l2_0p1", "kind": "pooled", "ridge": .1, "up_count": 20},
    {"id": "split_shrink25", "kind": "split", "ridge": .1, "market_ridge": 1., "market_scale": .25},
    {"id": "split_shrink50", "kind": "split", "ridge": .1, "market_ridge": 1., "market_scale": .5},
    {"id": "split_shrink100", "kind": "split", "ridge": .1, "market_ridge": 1., "market_scale": 1.},
)


def write_json(path, value):
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)


def write_csv(path, rows, fields):
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def template(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    if not rows or len(rows) != 51 or len(rows[0]) not in (2, 85):
        raise ValueError("Template must have 50 stock rows and one or 84 dates")
    if any(len(r) != len(rows[0]) for r in rows):
        raise ValueError("Incomplete template")
    ids, dates = [r[0] for r in rows[1:]], rows[0][1:]
    if len(set(ids)) != 50 or not all(ids) or len(set(rows[0])) != len(rows[0]):
        raise ValueError("Duplicate or empty template keys")
    for d in dates:
        if date.fromisoformat(d).isoformat() != d:
            raise ValueError("Dates must be YYYY-MM-DD")
    return rows[0], ids, dates


def valid_return(row):
    o, h, l, c = [old.number(row, key, positive=True) for key in old.PRICE]
    if None in (o, h, l, c):
        return None
    eps = 1e-9 * max(o, h, l, c)
    if l > min(o, c) + eps or max(o, c) > h + eps:
        return None
    y = old.number(row, "y")
    if y not in (0, 1) or int(c > o) != y:
        return None
    return c / o - 1


def usable_prices(row):
    o,h,l,c=[old.number(row,key,positive=True) for key in old.PRICE]
    if None in (o,h,l,c):return False
    eps=1e-9*max(o,h,l,c)
    return l<=min(o,c)+eps and max(o,c)<=h+eps


def clean_row(row, global_row=False):
    row = dict(row)
    for key in (old.GLOBAL if global_row else (*old.PRICE, old.VOLUME, old.HOLDING,
                *old.FLOWS, "RSI", "SMA", "MACD", "ATR", "BBANDS_lower", "BBANDS_upper")):
        v = old.number(row, key)
        invalid = v is None or v == -1
        if key in (*old.PRICE, "SMA", "BBANDS_lower", "BBANDS_upper", *old.GLOBAL[:-1]):
            invalid |= v is not None and v <= 0
        if key in (old.VOLUME, "ATR"):
            invalid |= v is not None and v < 0
        if key in (old.HOLDING, "RSI"):
            invalid |= v is not None and not 0 <= v <= 100
        row[key] = "" if invalid else str(v)
    return row


def build(folder, ids, requested, cutoff=None):
    files = sorted(p for p in folder.glob("*.csv") if p.stem.isdigit())
    if set(ids) - {p.stem for p in files}:
        raise ValueError("Template contains stocks absent from input")
    raw_stocks = {p.stem: old.read_csv(p) for p in files}
    if cutoff:
        # Require every requested stock to have a valid completed as-of row.
        missing = [s for s in ids if not any(r["date"] == cutoff and valid_return(r) is not None
                   for r in raw_stocks[s])]
        if missing:
            raise ValueError(f"As-of date lacks valid targets for {missing[:5]}; refresh data")
        raw_stocks = {s: [r for r in rows if r["date"] <= cutoff] for s, rows in raw_stocks.items()}
    stocks = {s: [clean_row(r) for r in rows if r["date"] not in CLOSED and usable_prices(r)]
              for s, rows in raw_stocks.items()}
    globals_raw = old.read_csv(folder / "global_data.csv")
    if cutoff:
        globals_raw = [r for r in globals_raw if r["date"] <= cutoff]
    global_rows = [clean_row(r, True) for r in globals_raw]
    # Each source has its own valid-observation history; -1 never forms a return.
    histories = {}
    for col in old.GLOBAL:
        observed = [(r["date"], old.number(r, col)) for r in global_rows if old.number(r, col) is not None]
        histories[col] = ([d for d, _ in observed], observed)
    all_dates = sorted({r["date"] for rows in stocks.values() for r in rows} | set(requested))
    global_x = {}
    for target in all_dates:
        values = []
        for col in old.GLOBAL:
            source_dates, obs = histories[col]
            i = bisect_left(source_dates, target) - 1
            value = None
            if i > 0 and (date.fromisoformat(target) - date.fromisoformat(obs[i][0])).days <= 10:
                value = ((obs[i][1] - obs[i-1][1]) / 100_000 if col == "TX_OI"
                         else obs[i][1] / obs[i-1][1] - 1)
            values.append(value)
        global_x[target] = values
    market = defaultdict(list)
    for rows in stocks.values():
        for r in rows:
            v = valid_return(r)
            if v is not None:
                market[r["date"]].append(v)
    means = {d: sum(v) / len(v) for d, v in market.items()}
    examples, ages = [], {}
    for s, rows in stocks.items():
        source_dates = [r["date"] for r in rows]
        targets = sorted(set(source_dates) | (set(requested) if s in ids else set()))
        lookup = {r["date"]: r for r in rows}
        for d in targets:
            if d in CLOSED:
                continue
            index = bisect_left(source_dates, d)
            if not index:
                continue
            source = source_dates[index-1]
            if (date.fromisoformat(d) - date.fromisoformat(source)).days > 10:
                continue
            x = old.stock_features(rows, index, means, global_x[d])
            if x is None:
                continue
            r = valid_return(lookup[d]) if d in lookup else None
            examples.append((s, d, x, r))
            if d in requested and s in ids:
                ages[s, d] = source
    return examples, files + [folder / "global_data.csv"], ages


def sufficient(rows):
    """Accumulate once, then solve a few L2 values on identical preprocessing."""
    d = len(old.FEATURES)
    med, mean, std = [], [], []
    for j in range(d):
        v = sorted(r[2][j] for r in rows if r[2][j] is not None)
        m = v[len(v)//2] if v else 0.
        med.append(m)
        avg = sum(m if r[2][j] is None else r[2][j] for r in rows) / len(rows)
        mean.append(avg)
        std.append(math.sqrt(sum(((m if r[2][j] is None else r[2][j]) - avg)**2 for r in rows) / len(rows)) or 1.)
    gram = [[0.] * (d+1) for _ in range(d+1)]
    rhs, total = [0.] * (d+1), 0.
    for _, dt, values, target in rows:
        w = 2. if dt >= "2026-10-01" else 1.5 if dt >= "2025-01-01" else 1.
        total += w
        x = [1.] + [max(-5., min(5., ((med[j] if v is None else v) - mean[j]) / std[j])) for j,v in enumerate(values)]
        y = max(-.15, min(.15, target))
        for j in range(d+1):
            rhs[j] += w * x[j] * y
            for k in range(j,d+1):
                gram[j][k] += w * x[j] * x[k]
    for j in range(d+1):
        rhs[j] /= total
        for k in range(j,d+1):
            gram[j][k] /= total
            gram[k][j] = gram[j][k]
    return {"median": med, "mean": mean, "std": std, "gram": gram, "rhs": rhs, "rows": len(rows)}


def finish(state, ridge):
    matrix = [r[:] for r in state["gram"]]
    for j in range(1,len(matrix)):
        matrix[j][j] += ridge
    return {k: state[k] for k in ("median", "mean", "std")} | {
        "coefficients": old.solve(matrix, state["rhs"]), "ridge": ridge, "train_rows": state["rows"]}


def day_means(rows):
    d = len(old.FEATURES)
    by_day = defaultdict(list)
    for r in rows:
        by_day[r[1]].append(r)
    result = {}
    for dt, group in by_day.items():
        x = []
        for j in range(d):
            v = [r[2][j] for r in group if r[2][j] is not None]
            x.append(sum(v)/len(v) if v else None)
        targets = [r[3] for r in group if r[3] is not None]
        result[dt] = (x, sum(targets)/len(targets) if targets else None)
    return result


def split_rows(rows):
    means = day_means(rows)
    centered = []
    for s,dt,x,y in rows:
        mx,my = means[dt]
        centered.append((s,dt,[None if a is None or b is None else a-b for a,b in zip(x,mx)], y-my))
    market = [("market",dt,x,y) for dt,(x,y) in sorted(means.items()) if y is not None]
    return centered, market


def fit_all(clean_training, legacy_training):
    centered, market = split_rows(clean_training)
    pooled_state = sufficient(clean_training)
    relative_state = sufficient(centered)
    market_state = sufficient(market)
    legacy = old.train(legacy_training)
    fitted = {}
    for config in CANDIDATES:
        if config["kind"] == "legacy":
            model = {"pooled": legacy}
        elif config["kind"] == "pooled":
            model = {"pooled": finish(pooled_state, config["ridge"])}
        else:
            model = {"relative": finish(relative_state, config["ridge"]),
                     "market": finish(market_state, config["market_ridge"])}
        fitted[config["id"]] = {"config": config, **model}
    return fitted


def decisions(rows, model, ids):
    by_day = defaultdict(list)
    for r in rows:
        by_day[r[1]].append(r)
    pool_means = day_means(rows)
    output = []
    config = model["config"]
    for dt, group in sorted(by_day.items()):
        mx,_ = pool_means[dt]
        predictions = []
        for s,_,x,y in group:
            if s not in ids:
                continue
            if config["kind"] == "split":
                dx = [None if a is None or b is None else a-b for a,b in zip(x,mx)]
                z = old.predict(dx,model["relative"]) + config["market_scale"] * old.predict(mx,model["market"])
            else:
                z = old.predict(x,model["pooled"])
            predictions.append((s,z,y))
        predictions.sort(key=lambda r:(-r[1],r[0]))
        if config["kind"] == "split":
            # Sign of expected return, with a cap on extreme daily exposure.
            raw_count = sum(z>=0 for _,z,_ in predictions)
            count = raw_count if config.get("decision_rule", "bounded") == "unbounded" else max(round(.2*len(predictions)), min(round(.8*len(predictions)), raw_count))
        else:
            count = round(config["up_count"] / 50 * len(predictions))
        for i,(s,z,y) in enumerate(predictions):
            output.append({"stock_id":s,"date":dt,"expected_return":z,"prediction":int(i<count),"r":y})
    return output


def tune(args):
    _,ids,dates = template(args.template)
    args.output_dir.mkdir(parents=True,exist_ok=False)
    clean,files,_ = build(args.merged_dir,set(ids),dates)
    legacy, _ = old.build_examples(args.merged_dir,set(ids),dates)
    metrics,daily,all_predictions = [],[],[]
    selected = None
    for fold,train_end,start,end in FOLDS:
        if fold.startswith("confirmation"):
            # Freeze selection before evaluating the later confirmation period.
            totals = {}
            for c in CANDIDATES:
                scores = [r for r in metrics if r["candidate"]==c["id"]]
                totals[c["id"]] = sum(r["score"]*r["cells"] for r in scores)/sum(r["cells"] for r in scores)
            selected = max(CANDIDATES,key=lambda c:totals[c["id"]])
            write_json(args.output_dir/"selection_before_confirmation.json",{"selected":selected,"development_scores":totals})
        training = [r for r in clean if r[1]<=train_end and r[3] is not None]
        prior = [r for r in legacy if r[1]<=train_end and r[3] is not None]
        print(f"Fitting {fold}, {len(training)} clean rows",flush=True)
        models = fit_all(training,prior)
        write_json(args.output_dir/f"{fold}_models.json",models)
        clean_labels={(r[0],r[1]):r[3] for r in clean if r[0] in ids and start<=r[1]<=end and r[3] is not None}
        legacy_keys={(r[0],r[1]) for r in legacy if r[0] in ids and start<=r[1]<=end and r[3] is not None}
        common=set(clean_labels)&legacy_keys
        counts=[]
        for c in CANDIDATES:
            source = legacy if c["kind"]=="legacy" else clean
            # The prediction universe must not depend on same-day target validity.
            # Include every row with prior features; mask unavailable labels only
            # after ranking and prediction, identically for all candidates.
            valid = [r for r in source if start<=r[1]<=end]
            valid = [(s,dt,x,clean_labels.get((s,dt)) if s in ids else y) for s,dt,x,y in valid]
            pred = [r for r in decisions(valid,models[c["id"]],set(ids))
                    if (r["stock_id"],r["date"]) in common]
            counts.append(len(pred))
            by_day = defaultdict(list)
            for r in pred:
                r.update(fold=fold,candidate=c["id"])
                by_day[r["date"]].append((2*r["prediction"]-1)*r["r"])
            score = sum(sum(v) for v in by_day.values())/len(pred)
            metrics.append({"fold":fold,"candidate":c["id"],"train_end":train_end,"train_rows":len(training),
                            "days":len(by_day),"cells":len(pred),"score":score,
                            "up_fraction":sum(r["prediction"] for r in pred)/len(pred)})
            daily.extend({"fold":fold,"candidate":c["id"],"date":dt,"score":sum(v)/len(v)} for dt,v in by_day.items())
            all_predictions.extend(pred)
            print(f"  {c['id']:26s} {score:+.9f}",flush=True)
        if len(set(counts))!=1:
            raise ValueError("Candidates have different evaluation coverage")
    write_csv(args.output_dir/"metrics.csv",metrics,list(metrics[0]))
    write_csv(args.output_dir/"daily_scores.csv",daily,list(daily[0]))
    write_csv(args.output_dir/"validation_predictions.csv",all_predictions,list(all_predictions[0]))
    selected_id = selected["id"]
    confirmation = {r["candidate"]:r for r in metrics if r["fold"].startswith("confirmation")}
    base = confirmation["legacy_ridge15"]["score"]
    delta = confirmation[selected_id]["score"]-base
    by_candidate = defaultdict(dict)
    for r in daily:
        if r["fold"].startswith("confirmation"):
            by_candidate[r["candidate"]][r["date"]] = r["score"]
    diffs = [by_candidate[selected_id][d]-v for d,v in sorted(by_candidate["legacy_ridge15"].items())]
    rng=random.Random(17)
    boot=[]
    for _ in range(2000):
        sampled=[]
        while len(sampled)<len(diffs):
            i=rng.randrange(len(diffs))
            sampled.extend(diffs[(i+j)%len(diffs)] for j in range(5))
        boot.append(sum(sampled[:len(diffs)])/len(diffs))
    boot.sort()
    promotion = selected_id!="legacy_ridge15" and delta>0 and boot[50]>0
    write_json(args.output_dir/"selected_config.json",selected)
    write_json(args.output_dir/"audit.json",{
        "candidate_selection":"highest cell-weighted score over three development folds; frozen before confirmation",
        "selected":selected,"confirmation_delta_vs_legacy":delta,
        "confirmation_block_bootstrap_95pct_delta":[boot[50],boot[1949]],
        "promotion_supported_by_this_test":promotion,
        "reported_20261112_score":.024345,"reported_20261112_rank":3,
        "reported_result_provenance":"User-reported; exact submission and fitted model not present locally",
        "reported_result_used_for_selection":False,
        "confirmation_limit":"October-November data were inspected in previous experiments; not pristine holdout",
        "sources":{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        "features":list(old.FEATURES),"candidates":CANDIDATES,
    })
    print(f"Selected: {selected_id}; confirmation delta {delta:+.9f}; promotion={promotion}")


def forecast(args):
    header,ids,dates=template(args.template)
    if len(dates)!=1 or dates[0]<=args.as_of:
        raise ValueError("Daily template must contain one date strictly after --as-of")
    if (date.fromisoformat(dates[0])-date.fromisoformat(args.as_of)).days>10:
        raise ValueError("Forecast date is too far from as-of; refresh inputs")
    config=json.loads(args.config.read_text(encoding="utf-8"))
    clean,files,ages=build(args.merged_dir,set(ids),dates,args.as_of)
    training=[r for r in clean if r[3] is not None and r[1]<=args.as_of]
    if config["kind"]=="legacy":
        for path in files:
            if path.stem.isdigit() and any(args.as_of<r["date"]<dates[0] for r in old.read_csv(path)):
                raise ValueError("Legacy forecast sees observations between as-of and forecast; use a newer as-of")
        prior,_=old.build_examples(args.merged_dir,set(ids),dates)
        model={"config":config,"pooled":old.train([r for r in prior if r[3] is not None and r[1]<=args.as_of])}
        forecast_rows=[r for r in prior if r[1] in dates]
    elif config["kind"]=="pooled":
        model={"config":config,"pooled":finish(sufficient(training),config["ridge"])}
        forecast_rows=[r for r in clean if r[1] in dates]
    else:
        centered,market=split_rows(training)
        model={"config":config,"relative":finish(sufficient(centered),config["ridge"]),
               "market":finish(sufficient(market),config["market_ridge"])}
        forecast_rows=[r for r in clean if r[1] in dates]
    pred=decisions(forecast_rows,model,set(ids))
    lookup={r["stock_id"]:r for r in pred}
    if len(pred)!=50 or set(lookup)!=set(ids):
        raise ValueError("Missing or duplicate prediction cells")
    args.output_dir.mkdir(parents=True,exist_ok=False)
    write_json(args.output_dir/"model.json",model)
    write_csv(args.output_dir/"prediction_details.csv",pred,list(pred[0]))
    with (args.output_dir/"submission.csv").open("x",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f);w.writerow(header)
        w.writerows([s,lookup[s]["prediction"]] for s in ids)
    global_rows=[clean_row(r,True) for r in old.read_csv(args.merged_dir/"global_data.csv")
                 if r["date"]<=args.as_of and r["date"]<dates[0]]
    global_sources={col:max((r["date"] for r in global_rows if old.number(r,col) is not None),default=None)
                    for col in old.GLOBAL}
    write_json(args.output_dir/"audit.json",{
        "as_of":args.as_of,"forecast_date":dates[0],"train_rows":len(training),
        "last_training_date":max(r[1] for r in training),"config":config,
        "up_count":sum(r["prediction"] for r in pred),
        "stock_source_dates":{s:ages[s,dates[0]] for s in ids},
        "global_source_dates":global_sources,
        "sources":{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        "note":"Candidate forecast. Same input vintage may contain revised prices. No submission uploaded.",
    })
    print(f"Wrote {args.output_dir/'submission.csv'}; up={sum(r['prediction'] for r in pred)}")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    for command in ("tune","forecast"):
        p=sub.add_parser(command)
        p.add_argument("--merged-dir",type=Path,default=Path("data/merged"))
        p.add_argument("--template",type=Path,required=True)
        p.add_argument("--output-dir",type=Path,required=True)
        if command=="forecast":
            p.add_argument("--as-of",required=True)
            p.add_argument("--config",type=Path,required=True)
    args=parser.parse_args()
    if args.output_dir.exists():
        parser.error("Choose a NEW output directory; existing files are never overwritten")
    tune(args) if args.command=="tune" else forecast(args)


if __name__=="__main__":
    main()
