# 2026-11-12 tuning report: daily_v2 candidate

## Result and recommendation

The new `split_shrink100` candidate improved the cell-weighted development
score from **0.000764465** for the frozen ridge top-15 baseline to
**0.001064389**. In the later October–November confirmation period it scored
**0.000391955**, versus **-0.001625167** for that baseline. However, a five-day
block bootstrap gives a 95% interval for the improvement of approximately
**[-0.000379860, 0.004962615]**. The interval includes zero; the 26-day sample
does not justify automatic promotion. Preserve the successful live strategy
and collect paired future predictions for this candidate before replacing it.

The user reported a **0.024345** score for November 12 and **third place** on
the average out-of-sample leaderboard. That is recorded as a user-provided
result. The actual uploaded CSV and fitted November 12 model are absent from
the shared folder. Therefore this experiment does **not** establish an
improvement over the exact model that earned third place. The frozen baseline
here is the locally reproducible `ridge_return_v1`, not a verified copy of
the successful MLP/daily submission. No November 12 outcome was used in the
training or candidate selection.

## Changes, rationale, and measured outcome

All work is in this new directory; no previous script, configuration,
submission, or documentation was overwritten.

| Change | Reason | Measured outcome |
|---|---|---|
| Freeze the old ridge script as `legacy_snapshot.py` | Keep a reproducible comparison without changing the old runner | Original-file hashes verified unchanged |
| Sanitize missing/sentinel values, enforce valid OHLC/label consistency, exclude stale sources | A raw `-1` must not become a market level or a huge return; unusable targets must not enter fitting | Data correction alone: development 0.000768963, close to baseline; retained for input reliability |
| Test pooled ridge L2=0.1 against L2=0.01 | Reduce sensitivity to noisy coefficients | Stronger pooled regularization underperformed in development; not selected |
| Test fixed 20 up predictions | Compare a modest exposure change against fixed 15 | Development 0.000679559; not selected |
| Fit separate stock-relative and daily-market return components | Fixed top-15 discards the market-wide part of the forecast | Best development candidate was the split model, table below |
| Use sign of combined expected return, with 10–40 up predictions out of 50 | Allow exposure to respond to the market forecast while limiting extreme allocations | Selected model used about 41% up predictions in confirmation; the full-data 11/12 replay uses 33/50 |
| Daily forecast command with explicit as-of and official template | Prevent training on future dates and stale accidental defaults | Full forecast, source-date audit and binary format validation passed |
| Require a new output directory and exclusive file creation | Preserve previous outputs on every rerun | Existing-directory rejection test passed; 27 previous-file hashes unchanged |

No new recency-weight search was added. The prior 365/180-day study did not
show a robust gain. Keeping the existing training weights limits the number
of simultaneous tuning choices: 1.0 before 2025, 1.5 from 2025, 2.0 from
October 2026. Imputation and scaling are fitted using training rows only.

## Selected model logic

The same 26 lagged features are used, including stock return/momentum,
volume, technical indicators, flows and previously dated global data.

For each historical day, the model separates the stock pool's mean return
from each stock's deviation around that mean. A ridge model with L2=0.1 learns
relative stock returns; a separate model with stronger L2=1.0 learns the
daily pool mean. Predictions combine both components. The selected market
multiplier is 1.0; 0.25 and 0.5 were also tested. Stocks with positive combined
predicted returns are labeled up, with the daily count constrained to 10–40
of the 50 requested stocks. This is a bounded expected-return decision rule;
the outputs are not calibrated up probabilities.

The global source date must be strictly earlier than the prediction date;
the legacy conservative timing assumption remains. Stock sources more than
10 calendar days old are rejected. Forecast training is truncated at the
explicit as-of date. The inherited user-confirmed 2026-10-23 closure exception
is retained; it is not a comprehensive exchange calendar. No new source-date
alignment assertion is made about the vendor data or later price revisions.

## Validation and outcomes

Seven candidates were declared before fitting. Selection used only the first
three forward development periods. The selected configuration was saved in
`results_v2/selection_before_confirmation.json` before evaluating the later
confirmation period. Every candidate was scored on the same valid target
cells. Ranks and market-feature means are computed before masking missing or
invalid evaluation labels.

| Validation period | Fit through | Cells | Frozen ridge top 15 | Selected candidate |
|---|---|---:|---:|---:|
| 2025 January–June | 2024-12-31 | 5,750 | 0.000930269 | 0.001270961 |
| 2025 July–December | 2025-06-30 | 6,339 | 0.000434886 | 0.000273583 |
| 2026 January–May | 2025-12-31 | 4,700 | 0.001006131 | 0.001878245 |
| Development aggregate | Three fits above | 16,789 | 0.000764465 | 0.001064389 |
| 2026 October–November 11 | 2026-09-30 | 1,300 | -0.001625167 | 0.000391955 |

The candidate did worse in 2025 July–December, so it is not consistently
better. The confirmation period had already appeared in earlier experiments
and is not a pristine holdout. A static all-up rule scored **0.001815517** in
that confirmation period, exceeding both models. This is evidence that the
new market-direction component still needs forward evaluation; a gain over
the old ridge model alone is insufficient.

These metrics use the corrected common valid-label panel, so they need not
match the older experiments' row counts or scores. Details are in
`results_v2/metrics.csv`, `daily_scores.csv`, `validation_predictions.csv`, and
`market_baselines.csv`. Fitted models for each fold are saved as JSON.

The first experiment pass is preserved under `results/` with `DRAFT_ONLY.md`.
It filtered the daily feature pool using same-day label availability. That
logic was corrected and the full experiment rerun into `results_v2/`.
Only `results_v2/` is used for conclusions. On this dataset the corrected
scores happened to be identical, but the correction matters for missing-label
days and future reuse.

## Forecast artifact and practical use

`candidate_20261112_replay/submission.csv` is a separate research replay for
November 12 using only data through November 11, with **33 up / 17 down**.
It was created after the reported November 12 result was known. Its score is
unknown locally because the local files do not contain November 12 outcomes.
It is not a new out-of-sample observation and has not been uploaded.
The daily template used here was the existing provisional template; verify
the official template before any live submission.

The replay model fit uses **165,842** valid training rows through 2026-11-11.
Its JSON audit stores source hashes, source dates, training cutoff, selected
parameters and up count. `prediction_details.csv` records each expected
return and binary decision. Read `README.md` here for the next day's command;
refresh merged data and use that day's official one-date template first.

## Reasoning summary

A strong single day is a reason to preserve the existing strategy while
testing changes cautiously. The earlier experiments suggested that fixed
daily exposure was a larger issue than recency weights, so this run tested
a small set of regularization and exposure changes. The relative-stock plus
market model is the most promising historical candidate, but the mixed fold
results, short confirmation period, weak uncertainty bound, and lack of the
actual successful submission prevent a claim of improved live performance.
The next useful evidence is a series of predictions recorded before each
deadline for both strategies, followed by paired daily score comparisons.

## Verification

Four focused tests passed: future outcomes do not alter forecast features;
evaluation return values or missing labels do not alter decisions; sentinel
global levels are treated as missing while signed OI remains signed; existing
output directories are rejected. A full real-input forecast passed, its
template IDs/order and 50 binary cells were checked independently, and all
27 files in `previous_file_hashes.json` retained their hashes. Evidence is in
`verification.json`. No previous experiment log was edited; this report and
`CHANGELOG.md` record this run separately.
