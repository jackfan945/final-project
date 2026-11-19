"""Run the four SDAI classifiers from cleaned input CSVs."""
import argparse
import copy
import csv
import importlib.metadata as metadata
import json
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import OneHotEncoder
from threadpoolctl import threadpool_limits

KEYS = ["stock_id", "target_date"]
HERE = Path(__file__).resolve().parent


def read_template(path):
    if path is None:
        return None
    with path.open(encoding="utf-8-sig", newline="") as handle:
        headers = next(csv.reader(handle), [])
    if len(headers) < 2 or len(set(headers)) != len(headers):
        raise ValueError("The template must have a header with distinct columns.")
    template = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    template.columns = headers
    dates = list(template.columns[1:])
    ids = template.iloc[:, 0]
    if len(ids) != 50 or ids.duplicated().any() or ids.str.strip().eq("").any():
        raise ValueError("The course template must contain 50 distinct stock IDs.")
    if len(dates) not in (1, 84) or any(
        pd.Timestamp(d).strftime("%Y-%m-%d") != d for d in dates
    ):
        raise ValueError("Expected one or 84 distinct YYYY-MM-DD template columns.")
    return template


def read_split(folder, split, scale):
    suffix = "scaled" if scale else "tree"
    types = dict.fromkeys(KEYS, str)
    x = pd.read_csv(folder / f"{split}_X_{suffix}.csv", dtype=types)
    y = pd.read_csv(folder / f"{split}_targets.csv", dtype=types)
    if x.duplicated(KEYS).any() or not x[KEYS].equals(y[KEYS]):
        raise ValueError(f"Duplicate keys or feature/target mismatch in {split}.")
    y["target_date"] = pd.to_datetime(y["target_date"]).dt.strftime("%Y-%m-%d")
    features = x.drop(columns=KEYS)
    if not np.isfinite(features.to_numpy(dtype=float)).all():
        raise ValueError(f"Nonfinite features in {split}.")
    return features, y


def design_matrices(splits, native_category):
    stock_ids = splits["train"][1]["stock_id"]
    if native_category:
        categories = sorted(stock_ids.unique())
        inputs = {}
        for key, (x, y) in splits.items():
            inputs[key] = x.assign(
                stock_category=pd.Categorical(y["stock_id"], categories=categories)
            )
        return inputs, categories
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    encoder.fit(stock_ids.to_frame())
    inputs = {}
    for key, (x, y) in splits.items():
        ids = encoder.transform(y[["stock_id"]]) if len(y) else np.empty((0, len(encoder.categories_[0])))
        inputs[key] = np.column_stack((x.to_numpy(), ids))
    return inputs, encoder


def fit_model(name, x, y, validation, config, seed, jobs):
    model_params = dict(config[name])
    if name == "logistic":
        model = LogisticRegression(random_state=seed, **model_params).fit(x, y)
        return model, int(model.n_iter_[0]), []
    if name == "random_forest":
        model = RandomForestClassifier(random_state=seed, n_jobs=jobs, **model_params)
        return model.fit(x, y), model.n_estimators, []
    if name == "lightgbm":
        patience = model_params.pop("patience")
        model = lgb.LGBMClassifier(
            random_state=seed, n_jobs=jobs, verbosity=-1, deterministic=True,
            force_col_wise=True, **model_params
        )
        history = {}
        model.fit(
            x, y, eval_set=[validation], eval_metric="binary_logloss",
            categorical_feature=["stock_category"],
            callbacks=[lgb.early_stopping(patience, verbose=False), lgb.record_evaluation(history)],
        )
        losses = next(iter(history.values()))["binary_logloss"]
        return model, model.best_iteration_, losses

    epochs = model_params.pop("epochs")
    patience = model_params.pop("patience")
    model = MLPClassifier(random_state=seed, early_stopping=False, **model_params)
    x_val, y_val = validation
    best_loss, best_epoch, best_model = np.inf, 0, None
    losses = []
    for epoch in range(1, epochs + 1):
        model.partial_fit(x, y, classes=np.array([0, 1]))
        loss = log_loss(y_val, model.predict_proba(x_val), labels=[0, 1])
        losses.append(loss)
        if loss < best_loss:
            best_loss, best_epoch, best_model = loss, epoch, copy.deepcopy(model)
        if epoch - best_epoch >= patience:
            break
    return best_model, best_epoch, losses


def save_csv(frame, path):
    frame.to_csv(path, index=False, encoding="utf-8-sig")


def predictions(labels, probability, name, split):
    rows = labels.copy()
    rows["model"] = name
    rows["split"] = split
    rows["prob_up"] = probability
    rows["prediction"] = (probability >= 0.5).astype(int)
    if split == "predict":
        rows = rows.drop(columns=["y", "r", "target_valid"])
    else:
        rows["score"] = (2 * rows["prediction"] - 1) * rows["r"]
    return rows


def evaluate(rows):
    metrics = {
        "model": rows["model"].iat[0],
        "split": rows["split"].iat[0],
        "rows": len(rows),
        "dates": rows["target_date"].nunique(),
        "stocks": rows["stock_id"].nunique(),
        "score": rows["score"].mean(),
        "accuracy": accuracy_score(rows["y"], rows["prediction"]),
        "predicted_up_fraction": rows["prediction"].mean(),
    }
    if metrics["model"] not in ("all_down", "all_up"):
        metrics["log_loss"] = log_loss(rows["y"], rows["prob_up"], labels=[0, 1])
        if rows["y"].nunique() == 2:
            metrics["roc_auc"] = roc_auc_score(rows["y"], rows["prob_up"])
    return metrics


def write_submission(rows, template, path):
    id_column = template.columns[0]
    expected = pd.MultiIndex.from_product(
        [template[id_column], template.columns[1:]], names=KEYS
    )
    values = rows.set_index(KEYS)["prediction"].reindex(expected)
    if values.isna().any():
        missing = values[values.isna()].index.tolist()[:5]
        raise ValueError(f"Missing predictions for template cells, e.g. {missing}")
    predictions_wide = pd.DataFrame(
        values.to_numpy().reshape(len(template), -1).astype(int),
        columns=template.columns[1:],
    )
    output = pd.concat([template[[id_column]], predictions_wide], axis=1)
    save_csv(output, path)


def run(args, output):
    template = read_template(args.template)
    dates = sorted(set(args.predict_date) | (set(template.columns[1:]) if template is not None else set()))
    if any(pd.Timestamp(d) <= pd.Timestamp(args.validation_end) for d in dates):
        raise ValueError("Forecast dates must follow the validation period.")
    prep = output / "prepared"
    cmd = [
        sys.executable, str(HERE / "prepare_data.py"),
        "--clean-dir", str(args.clean_dir), "--output-dir", str(prep),
        "--config", str(args.alignment_config),
        "--train-end", args.train_end, "--validation-end", args.validation_end,
        "--test-end", args.test_end, "--keep-test-on-predict-date",
    ]
    if args.calendar:
        cmd.extend(["--calendar", str(args.calendar)])
    for day in dates:
        cmd.extend(["--predict-date", day])
    subprocess.run(cmd, check=True)

    pool = None
    if args.eval_stocks:
        pool = pd.read_csv(args.eval_stocks, dtype=str)["stock_id"].tolist()
        if not pool or len(pool) != len(set(pool)) or any(pd.isna(pool)):
            raise ValueError("Evaluation stock list must have distinct nonempty stock IDs.")
    elif template is not None:
        pool = template.iloc[:, 0].tolist()
    available = set(pd.read_csv(prep / "aligned_raw.csv", dtype={"stock_id": str}, usecols=["stock_id"])["stock_id"])
    if pool and (missing := set(pool) - available):
        raise ValueError(f"Requested stock IDs absent from cleaned input: {sorted(missing)}")

    models_dir = output / "models"
    models_dir.mkdir()
    if template is not None:
        (output / "submissions").mkdir()
    config = json.loads(args.model_config.read_text(encoding="utf-8"))
    all_rows, eval_rows, model_info = [], [], []
    for name in ("logistic", "random_forest", "lightgbm", "mlp"):
        print(f"Fitting {name}", flush=True)
        splits = {}
        for split in ("train", "validation", "test", "predict"):
            x, y = read_split(prep, split, scale=name in ("logistic", "mlp"))
            if pool and split in ("validation", "test"):
                keep = y["stock_id"].isin(pool)
                x, y = x.loc[keep], y.loc[keep]
            if split != "predict" and y.empty:
                raise ValueError(f"Empty {split} split. Check data coverage, stock IDs and split dates.")
            if split != "predict" and (
                not y["y"].isin([0, 1]).all() or not np.isfinite(y["r"]).all()
            ):
                raise ValueError(f"Invalid labels or returns in {split}.")
            splits[split] = (x, y)
        if splits["train"][1]["y"].nunique() != 2:
            raise ValueError("Training data must contain both target classes.")
        inputs, encoder = design_matrices(splits, native_category=name == "lightgbm")
        start = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model, iteration, losses = fit_model(
                name, inputs["train"], splits["train"][1]["y"].astype(int),
                (inputs["validation"], splits["validation"][1]["y"].astype(int)),
                config, args.seed, args.jobs,
            )
        elapsed = time.perf_counter() - start
        model_path = models_dir / f"{name}.joblib"
        joblib.dump({
            "model": model, "encoder": encoder, "feature_columns": list(splits["train"][0]),
            "scale": name in ("logistic", "mlp"), "threshold": 0.5,
        }, model_path, compress=3)
        timing = {}
        for split in ("validation", "test", "predict"):
            labels = splits[split][1]
            if labels.empty:
                continue
            start = time.perf_counter()
            probability = model.predict_proba(inputs[split])[:, 1]
            timing[split] = time.perf_counter() - start
            rows = predictions(labels, probability, name, split)
            all_rows.append(rows)
            if split != "predict":
                eval_rows.append(rows)
            elif template is not None:
                write_submission(rows, template, output / "submissions" / f"{name}.csv")
        model_info.append({
            "model": name, "fit_seconds": elapsed, "predict_seconds": timing,
            "model_bytes": model_path.stat().st_size, "selected_iteration": iteration,
            "validation_log_loss_by_iteration": losses,
            "fit_warnings": sorted({str(w.message) for w in caught}),
        })
    for split in ("validation", "test"):
        labels = next(r for r in eval_rows if r["split"].iat[0] == split)
        labels = labels[KEYS + ["y", "r", "target_valid"]]
        for label, name in [(0, "all_down"), (1, "all_up")]:
            rows = predictions(labels, np.full(len(labels), label, dtype=float), name, split)
            eval_rows.append(rows)
            all_rows.append(rows)
    scores = pd.DataFrame([evaluate(rows) for rows in eval_rows])
    candidates = scores.query("split == 'validation' and model not in ['all_up', 'all_down']")
    champion = candidates.sort_values(["score", "model"], ascending=[False, True]).iloc[0]["model"]
    save_csv(scores, output / "metrics.csv")
    save_csv(pd.concat(all_rows, ignore_index=True), output / "predictions.csv")
    daily = pd.concat(eval_rows).groupby(["split", "model", "target_date"], as_index=False).agg(
        score=("score", "mean"), rows=("score", "size")
    )
    save_csv(daily, output / "daily_scores.csv")
    report = {
        "champion": champion, "champion_selection": "Highest validation score, then alphabetical model ID",
        "evaluation_pool": pool, "seed": args.seed, "jobs": args.jobs,
        "boundaries": [args.train_end, args.validation_end, args.test_end],
        "config": config, "models": model_info,
        "versions": {p: metadata.version(p) for p in ("numpy", "pandas", "scikit-learn", "lightgbm", "joblib")},
        "python": sys.version,
    }
    (output / "model_audit.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Validation-selected model: {champion}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-end", default="2024-12-31")
    parser.add_argument("--validation-end", default="2025-06-30")
    parser.add_argument("--test-end", default="2026-09-30")
    parser.add_argument("--alignment-config", type=Path, default=HERE / "alignment_config.json")
    parser.add_argument("--model-config", type=Path, default=HERE / "model_config.json")
    parser.add_argument("--calendar", type=Path)
    parser.add_argument("--eval-stocks", type=Path)
    parser.add_argument("--template", type=Path)
    parser.add_argument("--predict-date", action="append", default=[])
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive.")
    if args.output_dir.exists():
        parser.error("--output-dir must be a new directory.")
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".sdai-", dir=args.output_dir.parent) as staging:
        path = Path(staging) / "results"
        path.mkdir()
        with threadpool_limits(limits=args.jobs):
            run(args, path)
        if args.output_dir.exists():
            raise FileExistsError(args.output_dir)
        path.rename(args.output_dir)
    print(f"Results: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
