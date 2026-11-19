# daily_v2: isolated tuning candidate

Read `REPORT.md` for the measured results, reasoning and limits, and
`CHANGELOG.md` for the change record. The candidate is not automatically
promoted over the successful live model. All commands fail rather than
overwrite an existing output directory.

## Generate a future daily candidate

Run from the project root in Windows PowerShell. This code uses only the
Python standard library. Refresh `data/merged/` and download the official
one-date daily template first. In this example, the last completed trading
day is November 12 and the target date is November 13; change the dates and
template path to match the actual inputs. The current shared files only reach
November 11, so the example will reject them until refreshed.

```powershell
$py = ".\.venv\Scripts\python.exe"
$experiment = "experiments/tuning_20261112_v2"
& $py "$experiment/daily_v2.py" forecast `
  --merged-dir data/merged `
  --as-of 2026-11-12 `
  --template data/submissions/official_2026-11-13.csv `
  --config "$experiment/results_v2/selected_config.json" `
  --output-dir data/models/daily_v2_20261113_01
if ($LASTEXITCODE -ne 0) { throw "Candidate forecast failed" }
```

Inspect `data/models/daily_v2_20261113_01/submission.csv` and its audit. Every
repeat must use a new output directory. The runner also saves `model.json`
and `prediction_details.csv`. It requires valid completed as-of rows for all
50 requested stocks and refuses a template date on/before the training cutoff.

## Reproduce the historical experiment

Use a new directory name; the existing `results_v2/` is preserved. Results can
change if you have downloaded a newer vintage of the input data.

```powershell
& $py "$experiment/daily_v2.py" tune `
  --merged-dir data/merged `
  --template sample_submission.csv `
  --output-dir "$experiment/reproduction_01"
if ($LASTEXITCODE -ne 0) { throw "Tuning failed" }
& $py "$experiment/summarize_baselines.py" --results-dir "$experiment/reproduction_01"
& $py "$experiment/test_daily_v2.py"
```

On Linux, replace `$py` with `python3`. The frozen `legacy_snapshot.py` is
imported only as the baseline; do not execute that snapshot as a daily runner.

## Files

- `daily_v2.py`: candidate feature preparation, small ridge fits, validation and daily forecasts.
- `test_daily_v2.py`: focused outcome-isolation and preservation checks.
- `results_v2/`: corrected metrics, candidate selection, per-fold models, per-cell validation predictions and audit.
- `candidate_20261112_replay/`: research replay, not a newly observed live result.
- `previous_file_hashes.json` and `verification.json`: preservation evidence.
- `results/`: preserved first-pass draft; excluded from conclusions.

The user-reported November 12 score 0.024345 and third-place average ranking
are recorded in the report. Their exact uploaded file/model is not available
locally, so the successful live strategy remains the primary reference.
