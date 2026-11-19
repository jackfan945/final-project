# Final project experiment log

## 2026-11-11: Daily MLP rank submission

### Starting point

The existing four-model run is in `data/models/phase1_run_01/`. Its Phase 1
logistic submission uses a fixed 0.5 probability cutoff. Replaying its saved
predictions against the 4,200 labeled Phase 1 stock-date cells gives
**0.0003938**, matching the reported approximately **0.000394**. This is a
local replay; the competition website was unavailable during this run.

The project PDF defines the score as the mean of
`(2 * prediction - 1) * (adjusted_close / adjusted_open - 1)` across submitted
cells. It requires 0/1 values and the exact template IDs and dates. Phase 1 is
explicitly a static backtesting exercise. The model's probability scale can
shift across market periods, so a fixed 0.5 cutoff can result in too many or
too few up predictions. For example, the saved logistic model predicted up on
about 96% of the 2026 January–May cells at that cutoff, but only about 41% of
Phase 1 cells.

### Amendment and rationale

Added `rank_submission.py`. For each date it sorts the existing MLP's
probabilities for the 50 required stocks and predicts up for the top 15
(30%); all remaining stocks are down. This retains the model's relative
stock ranking while controlling daily exposure. Ties use stock ID order. The
script creates the CSV **only from `split=predict` rows**, and it checks for
missing/duplicate probabilities and preserves the template order. Optional
`--backtest` reads labeled rows only after the CSV is written. The script uses
only Python's standard library, so it runs in the current WSL environment
without the Windows virtual environment.

An initial backtest run stopped on 2025-07-30 because one stock had no valid
label. I amended backtesting to score only labeled stocks on such dates and to
rank over that day's labeled set. The Phase 1 submission still requires and
has all 50 stocks every date.

The 30% fraction is a coarse, stable choice from historical periods before
Phase 1; it is not tuned to individual Phase 1 dates. The MLP rank rule scored
positively in all three earlier periods:

| Labeled period | Cells | MLP top 30% score |
|---|---:|---:|
| 2025 January–June | 5,800 | 0.001012477 |
| 2025 July–December | 6,340 | 0.000681014 |
| 2026 January–May | 4,750 | 0.001122477 |

### Outcome

Generated `data/models/phase1_run_01/submissions/mlp_rank30.csv` with the
exact 50 stock IDs and 84 dates from `sample_submission.csv`. Every cell is
binary; every date has 15 up predictions. Independently replaying the output
against the saved Phase 1 labels gives **0.000900981**, an improvement of
**0.0005072** over the existing logistic Phase 1 submission, or about **2.29x**
its score. This is a retrospective local score, **not** a confirmed website
score or proof of improvement for future Phase 2 sessions. I did not upload it.

### Reproduce

Run from the project root:

```bash
python3 rank_submission.py --backtest
```

For a later session, first produce current `split=predict` probability rows
with the existing model pipeline, then pass that predictions CSV and the
session's official template to `rank_submission.py` using `--predictions` and
`--template`. Set `--output` to a new path. A model trained only through 2024
may age; rolling retraining and a genuinely forward Phase 2 evaluation are
the next useful experiments.

### Potential improvement and limits

The rank rule is less sensitive to shifts in the absolute probability scale.
It may help Phase 2 if relative ranking persists. Its fixed 30% up count can
be poor on broad market rallies or selloffs. Historical prices and labels for
Phase 1 are already present locally, so the Phase 1 figure should not be
treated as an untouched holdout. The saved run also has no updated model fit
after 2024; this amendment changes postprocessing and submission generation,
not training data or feature engineering. No TA baseline score or current rank
could be verified because the competition site did not load.

## 2026-11-11: Prepare the next daily prediction run

All 100 files in `data/latest/market/` and `data/merged/` end on 2026-11-11
with nonmissing labels on that date. `data/cleaned/run_01/` is older. I created
`data/submissions/daily_template_2026-11-12.csv` from the Phase 1 list of 50
stock IDs and documented the exact PowerShell commands in `RUN_DAILY.md`.
The planned run refreshes cleaning through November 11, trains through June
2026, validates on July–September, tests on October–November 11, then scores
November 12 with the existing MLP rank rule. The expected result is a binary
50-row, one-date CSV at `data/submissions/prediction_2026-11-12.csv`.

**Outcome so far:** the provisional template has 50 unique IDs in the Phase 1
order, but no new model fit or prediction has been run in this WSL tool
environment. Its Linux Python lacks pandas, scikit-learn, and LightGBM; the
project `.venv` is a Windows environment that cannot execute here. The
competition site's daily template is absent, so its exact format cannot yet
be checked. Running the documented commands in Windows PowerShell and using
the official template will produce the prediction. There is no new score to
report before the November 12 outcome is known.

## 2026-11-11: 11/12 submission 註記

新增 `data/submissions/submission_note_2026-11-12.md`，包含可貼到網站的簡短說明、MLP 設定、時間切分、每日前 30% 排名策略、資料截止日及輸出格式。撰寫依據為現有模型設定、日期對齊設定與 `RUN_DAILY.md`，方便提交後追查版本及撰寫期末報告。已檢查目前仍只有暫用範本；11/12 預測檔及新模型輸出尚未產生，因此註記明確標示「尚未確認提交」，沒有捏造實際分數、選取 epoch 或上傳狀態。預期改善是讓這次預測可重現、可稽核；績效結果須待執行及網站評分後補記。

## 2026-11-11: Latest-data Phase 1 model and submission

Added `phase1_latest_model.py` and `PHASE1_LATEST.md`; generated
`data/submissions/phase1_latest_20261111.csv` and its `.audit.json`. The model
is weighted ridge regression on next intraday return using 26 lagged stock and
global features. It reads the refreshed `data/merged/` files through
2026-11-11, fits imputation/standardization on training rows, and ranks
predicted returns daily (top 15 of 50 = up). It deliberately excludes every
Phase 1 target date from fitting. The current WSL Python lacks the previous
pipeline's packages, so this reproducible standard-library model permits an
actual new fit and submission file in this environment.

The fit used 157,847 rows: 155,247 before Phase 1 and 2,600 after it, ending
on November 11. The later observations meet the request to use the latest
data but make this a retrospective static model rather than a forward-only
Phase 1 backtest. Source hashes and fitted coefficients are in the audit.

Independent validation confirmed the exact template header and stock order,
4,200 binary cells, and 15 up predictions per date. Replaying against the
cleaned Phase 1 returns gives **0.000990166**, compared with **0.000900981**
for the prior MLP rank submission and about **0.000394** for the initial
logistic file. The expected advantage was adaptation to the newest market
regime without directly copying Phase 1 labels; the observed gain over the
MLP is small and uncertain. This is a local retrospective result; no website
submission or official score was checked. A forward-only Phase 2 test remains
necessary before using this model for live sessions.

## 2026-11-11: Recency weighting study

The user asked whether newer observations should receive more weight. I added
optional 365-day and 180-day exponential half-life weights to
`phase1_latest_model.py` and a forward-only evaluator in `evaluate_recency.py`.
The active default remains the previous three-level weighting. Results and
rationale are in `RECENCY_EXPERIMENT.md`; raw fold scores are in
`data/experiments/recency_20261111.csv`.

The original three-level weights yielded 0.000804327 across the first three
forward folds. A 365-day half-life yielded 0.000805122, effectively tied, and
a 180-day half-life yielded 0.000781394. In a fourth October–November stress
fold, both stronger recency schedules were worse. Thus the proposed change
has no convincing improvement; I did not switch the submitted strategy.
The current Phase 1 CSV was regenerated under the unchanged default and its
SHA-256 stayed `c7c11ef3de94b2c5c8f77ea4ac2d98dddf04945ce3e7bdba68f163f785b688a3`.
No new official competition score is available. A decision-rule experiment
and walk-forward Phase 2 evaluation are the next priorities.

I then added `evaluate_daily_exposure.py` to test fixed daily up counts on the
same forward folds. Among 0, 5, 10, 15, 20, 25, 30, 40 and 50 up predictions,
the best count changed sharply by period. Across the first three folds, top
10 scored 0.000888377 versus 0.000804327 for the current top 15. Across all
four, top 20 scored 0.000762544 versus 0.000643193 for top 15. In the early
2026 down regime all-down scored 0.001549845, while in the October–November
up regime all-up scored 0.001815517. This points toward a premarket regime
model for daily exposure, not a single new fixed count. I did not replace the
submission based on these inconsistent fold winners. Full results are in
`RECENCY_EXPERIMENT.md` and `data/experiments/daily_exposure_20261111.csv`.
