# SDAI four-model runner

The entry point is `run_models.py`. It reads `stocks_clean.csv` and `global_clean.csv` from a completed cleaning run and runs preparation, model fitting, and evaluation. The package includes the preparation script and its alignment settings. The earlier `README.md` explains the feature formulas and alignment assumptions.

## Run on Windows

Extract the ZIP. Keep all files in the extracted folder together. From that folder, use a Windows Python installation with pip. If your existing Python is the MSYS2 interpreter without pip, the commands below use the Windows Python launcher and an isolated environment. They assume Python 3.12 is installed.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Install once. For each run, point the command at your cleaned folder and choose a new output directory.

```powershell
.\.venv\Scripts\python.exe run_models.py --clean-dir "C:\path\to\data\cleaned\run_01" --output-dir "C:\path\to\data\models\run_01"
```

If you already have a working Python environment with the required packages, use `python run_models.py` with the same arguments. For an ordinary local comparison, the two paths above are the only required arguments.

## What each run does

| Model | Inputs and training |
|---|---|
| Logistic Regression | Standardized features and stock one-hot encoding, L2 logistic regression |
| Random Forest | Features on their original scale and stock one-hot encoding, 300 trees by default |
| LightGBM | Features on their original scale and native stock category, validation log-loss early stopping |
| Small MLP | Standardized features and stock one-hot encoding, ReLU layers of 64 and 32 units, explicit chronological validation after each epoch |

All four use training-only median imputation, missing flags, and a 0.5 probability threshold. The stock mapping is learned on training data. The seed defaults to 17. The model configuration contains one initial setting per model. Use `--model-config` for a separate experiment configuration.

The default training cutoff is 2024-12-31, validation is 2025-01-01 to 2025-06-30, and the test period is 2025-07-01 to 2026-09-30. These dates are a first comparison setting. To evaluate the research plan's local holdout separately, add `--test-end 2026-05-31`. To run a historical fold, set its three chronological boundaries. For example, F4 uses `--train-end 2024-06-30 --validation-end 2024-12-31 --test-end 2025-06-30`. Each invocation fits preprocessing again on its own training split. The runner selects a candidate by validation score and reports test metrics separately.

The package preserves the existing preparation assumptions. Individual-stock and same-day regional fields use the conservative timing configuration, while US fields default to availability at 08:00 Taipei time on the day after their CSV date. Vendor date mapping still needs verification. Supply `--alignment-config` when you have confirmed a different rule and `--calendar` for an official session file with a `date` column.

## Evaluation and forecast inputs

By default, all input stocks enter training and evaluation. For a comparable evaluation on the course universe, provide `--eval-stocks official_stocks.csv` with a `stock_id` column, or pass an official CSV via `--template` to use its stock IDs for evaluation. Training and cross-sectional features still use the full cleaned universe. Validation and test scores use rows with valid labels. Use the row counts to check coverage before interpreting them as course-universe results.

Use `--predict-date YYYY-MM-DD` to add a target date for scoring by the models. Repeat it for multiple dates. With `--template`, the dates come from the template and each model gets a submission CSV in `submissions/`. The template must contain 50 unique stock IDs and one or 84 date columns. It supplies the exact ID header, stock order and date order. A missing requested stock or prediction cell stops the run. Historical template dates can also remain in the labeled test set for comparison.

```powershell
.\.venv\Scripts\python.exe run_models.py --clean-dir "C:\path\to\cleaned" --output-dir "C:\path\to\phase1_run" --template "C:\path\to\official_phase1_template.csv"
```

## Read the results

| Output | Contents |
|---|---|
| `metrics.csv` | Score, accuracy, log loss and AUC where defined, with row/date/stock counts. Includes all-up and all-down baselines |
| `predictions.csv` | Per-stock, per-date probability, binary output and realized contribution where labels are available |
| `daily_scores.csv` | Score by model and date, with the number of eligible rows |
| `model_audit.json` | Validation-selected candidate, model configuration, seed, package versions, iteration histories, fit/prediction times and model sizes |
| `models/` | Four fitted estimators and their stock encoders |
| `prepared/` | Preparation outputs, alignment audit and fitted preprocessing parameters |
| `submissions/` | Four formatted CSVs when a course template is provided |

Score is the mean of `(2 * prediction - 1) * adjusted_intraday_return` over the included stock-date rows. For example, a score of 0.001 corresponds to 0.10 percentage points. The official panel requires its own date and stock coverage. Package verification used the available 1101 sample on Linux. Use your full cleaned dataset and course template for the first complete evaluation.
