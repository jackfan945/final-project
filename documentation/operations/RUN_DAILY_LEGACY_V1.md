# Produce the November 12 daily prediction

Run these commands in **Windows PowerShell** from this project directory. The
Windows `.venv` contains the required model packages; the WSL `python3` does
not. The latest and merged market files currently end on 2026-11-11 for all
100 stocks. The cleaned/model outputs are older, so refresh them.

The project currently lacks the competition site's November 12 daily template.
`data/submissions/daily_template_2026-11-12.csv` is a **provisional** two-column
template built from the Phase 1 stock list. Download the official daily sample
and replace the `--template` path below with it when available. Before upload,
compare its header, stock IDs, and order with the output CSV.

```powershell
Set-Location "C:\Users\User\Desktop\NTU\115-1\HTML\final-project"
$py = ".\.venv\Scripts\python.exe"

& $py merge_data.py
if ($LASTEXITCODE -ne 0) { throw "merge_data.py failed" }
& $py clean_data.py --stock-dir data/merged --global-file data/merged/global_data.csv --output-dir data/cleaned/run_20261111 --as-of 2026-11-11
if ($LASTEXITCODE -ne 0) { throw "clean_data.py failed" }

& $py SDAI_Four_Model_Pipeline/run_models.py --clean-dir data/cleaned/run_20261111 --output-dir data/models/daily_20261112 --train-end 2026-06-30 --validation-end 2026-09-30 --test-end 2026-11-11 --template data/submissions/daily_template_2026-11-12.csv --jobs 2
if ($LASTEXITCODE -ne 0) { throw "run_models.py failed" }

& $py rank_submission.py --predictions data/models/daily_20261112/predictions.csv --template data/submissions/daily_template_2026-11-12.csv --output data/submissions/prediction_2026-11-12.csv
if ($LASTEXITCODE -ne 0) { throw "rank_submission.py failed" }
```

The file to inspect is `data/submissions/prediction_2026-11-12.csv`. The
`rank_submission.py` step applies the previously tested MLP top-30% daily rule;
for 50 stocks this predicts 15 up and 35 down. `run_models.py` also writes its
four 0.5-cutoff files to `data/models/daily_20261112/submissions/` and its
historical metrics to `data/models/daily_20261112/metrics.csv`.

Each output directory must be new. If you repeat the run, change the two run
directory names and the corresponding paths throughout. For a later date,
replace the as-of date, prediction date/template, and output names. Keep
`--as-of` at the last **completed** trading day, not the prediction day.

Do not use the provisional template for final upload without checking it
against the official daily sample. The course PDF says Phase 2 counts only the
latest valid submission before that session's 09:00 Taipei deadline.
