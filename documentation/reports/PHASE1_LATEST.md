# Phase 1 latest-data submission (2026-11-11 snapshot)

## Output

- Submission: `data/submissions/phase1_latest_20261111.csv`
- Fitted model, feature list, source SHA-256 hashes and training counts: `data/submissions/phase1_latest_20261111.audit.json`
- Reproduction command: `python3 phase1_latest_model.py`

The file preserves the official Phase 1 sample's 50 stock IDs, order, and 84
date columns. Every prediction is 0 or 1; each date has 15 up predictions.

## Model and data policy

`phase1_latest_model.py` fits **ridge_return_v1**, a weighted L2-regularized
linear regression of next-session intraday return on 26 features. Features use
only earlier stock rows and global-data source dates strictly before the
target date. Examples include prior intraday return, momentum, volatility
range, RSI, volume, institutional flows, and observed global-index changes.
Feature imputation and standardization are fitted on training rows only. The
predicted returns are ranked each date; the top 15 stocks are labeled up.

The source is `data/merged/`, which contains the updated files through
2026-11-11. Training includes valid stock returns through that date **except
all 2026-06-01 through 2026-09-30 labels**. Newer October–November examples
are included and receive double weight. This satisfies the request to train
on the latest data without directly training on the Phase 1 answers. It is a
retrospective static submission: October–November observations happen after
Phase 1, so the result is **not** a valid forward-only Phase 1 backtest.
It should not be presented as evidence of Phase 2 live performance.

## Outcome and comparison

The run fitted 157,847 non-Phase-1 rows; the latest training date was
2026-11-11. Independently scoring all 4,200 Phase 1 cells against the cleaned
reference returns gives **0.000990166**. The earlier MLP top-30% file scored
0.000900981 locally; the original logistic submission scored about 0.000394.
The improvement over the MLP file is small and may not persist on new dates.
No website upload or leaderboard score has been verified.

The script's audit records the exact input hashes and fitted coefficients.
To reproduce from newly downloaded files, refresh `data/merged/` first with
`merge_data.py` in an environment with pandas; then rerun the command above.
