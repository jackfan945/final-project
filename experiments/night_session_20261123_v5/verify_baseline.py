"""Independently recompute baseline scores and verify original file hashes."""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists(): parser.error("Use a new output directory")
    here = Path(__file__).absolute().parent; root = here.parents[1]
    original = json.loads((here/"original_files_manifest.json").read_text())
    altered = [name for name, sha in original.items()
               if not (root/name).exists() or hashlib.sha256((root/name).read_bytes()).hexdigest() != sha]
    if altered: raise AssertionError(f"Original files changed: {altered}")
    daily = read(args.baseline_dir/"daily_scores.csv")
    cached = {}; checked = []; max_score_error = 0.0
    for day in daily:
        target = day["date"]; folder = args.baseline_dir/"daily_models"/target
        audit = json.loads((folder/"audit.json").read_text())
        assert audit["training_last_date"] <= audit["input_cutoff"] < target
        assert all(source <= audit["input_cutoff"] for source in audit["stock_source_dates"].values())
        assert audit["target_labels_passed_to_inference"] is False
        pred = read(folder/"v3/prediction_details.csv")
        assert len(pred) == 50 and len({r["stock_id"] for r in pred}) == 50
        assert all(r["r"] == "" for r in pred)
        total = 0.0
        for row in pred:
            stock = row["stock_id"]
            if stock not in cached:
                cached[stock] = {r["date"]: r for r in read(root/"data/merged"/(stock+".csv"))}
            actual = cached[stock][target]
            y = float(actual["etl:adj_close"])/float(actual["etl:adj_open"])-1
            total += (2*int(row["prediction"])-1)*y
        score = total/50
        max_score_error = max(max_score_error, abs(score-float(day["ar_score"])))
        assert abs(score-float(day["ar_score"])) < 1e-12
        checked.append({"date": target, "score": score, "up_count": sum(int(r["prediction"]) for r in pred)})
    reference = {r["date"]: float(r["score"]) for r in read(root/"experiments/phase2_20261020_20261113_v3_strict_run02/daily_scores.csv")}
    max_reference_error = max(abs(r["score"]-reference[r["date"]]) for r in checked if r["date"] in reference)
    assert max_reference_error < 1e-12
    periods = []
    for start, end in [("2026-10-20", "2026-11-13"), ("2026-11-16", "2026-11-23"), ("2026-10-20", "2026-11-23")]:
        group = [r for r in checked if start <= r["date"] <= end]
        periods.append({"start": start, "end": end, "days": len(group),
                        "mean_ar": sum(r["score"] for r in group)/len(group)})
    result = {"original_files_checked": len(original), "original_files_altered": altered,
              "prediction_cells_independently_rescored": 50*len(checked),
              "max_absolute_score_error": max_score_error,
              "max_absolute_difference_vs_prior_strict_v3": max_reference_error,
              "periods": periods, "night_candidate_validated": False,
              "incomplete_night_history_rejected_without_output": not (here/"insufficient_history_should_not_exist").exists()}
    args.output_dir.mkdir(parents=True, exist_ok=False)
    with (args.output_dir/"verification.json").open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    # Preserve the initial diagnostic CSVs. Add template-compatible CSVs separately.
    dest = args.output_dir/"template_compatible_submissions"; dest.mkdir()
    for day in checked:
        target = day["date"]
        src = args.baseline_dir/"daily_models"/target/"v3/submission.csv"
        with src.open(encoding="utf-8-sig", newline="") as f: rows = list(csv.reader(f))
        rows[0][0] = "id"
        with (dest/(target+".csv")).open("x", encoding="utf-8-sig", newline="") as f:
            csv.writer(f).writerows(rows)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__": main()
