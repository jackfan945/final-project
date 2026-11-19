# Change record — 2026-11-12

This run creates new files under `experiments/tuning_20261112_v2/`. Existing
project files are preserved. See `REPORT.md` for full measured outcomes.

1. **Baseline preservation.** Added `previous_file_hashes.json` for 27 existing
   source/configuration/documentation/submission/result files and copied
   `phase1_latest_model.py` to `legacy_snapshot.py`. Purpose: reproducibility
   and prevention of accidental edits to the existing strategy. Outcome:
   every recorded original hash was unchanged after the run.
2. **New daily candidate code.** Added `daily_v2.py` with sentinel cleaning,
   valid-label checks, conservative prior-date features, stale-source checks,
   train-only preprocessing and explicit as-of truncation. Purpose: avoid
   unreliable inputs and accidental target leakage. Outcome: real-input
   forecast and focused tests passed; cleaning alone gave a small development
   improvement, not evidence of a large performance gain.
3. **Fine-tuning candidates.** Added stronger pooled L2, fixed top 20, and
   separate market/stock-relative ridge fits with three market multipliers.
   Purpose: address unstable daily exposure without fitting to one strong
   day. Outcome: `split_shrink100` selected using earlier development periods;
   pooled regularization/top-20 alternatives did not win.
4. **Forward evaluation.** Added seven-candidate comparison on three
   development periods and a later 26-day confirmation period. Purpose:
   choose settings before inspecting the later comparison. Outcome:
   development 0.001064389 vs 0.000764465 baseline; confirmation 0.000391955 vs
   -0.001625167 baseline. The bootstrap interval includes no gain, so automatic
   promotion was rejected by the experiment's own gate.
5. **Validation correction.** The first pass filtered the feature/ranking pool
   by same-day target availability. Corrected it to rank before masking
   unavailable scoring labels; reran all folds. The original first-pass files
   remain in `results/` as a clearly marked draft; final evidence is in
   `results_v2/`. Scores happened not to change on the current data.
6. **Market baselines.** Added `summarize_baselines.py` and
   `results_v2/market_baselines.csv`. Purpose: distinguish improved comparison
   with the old model from broad market-direction effects. Outcome: all-up
   still outperformed the candidate in the confirmation period; this limits
   the claim of improved market prediction.
7. **Separate forecast artifact.** Generated
   `candidate_20261112_replay/submission.csv`, model, details and audit from
   165,842 valid rows through November 11. Outcome: 50 binary cells in template
   order, 33 up/17 down. It is a research replay produced after the user
   reported the live result; no new official score or upload is claimed.
8. **Tests and operational preservation.** Added four focused tests and
   exclusive output creation. Outcome: tests and independent format/source-
   date verification passed; existing directories are refused, not reused.
9. **Documentation and provenance.** Added this changelog, `REPORT.md` and
   `README.md`. Recorded 0.024345/third place as user-reported, with exact
   successful submission/model absent locally. No November 12 outcome or
   leaderboard feedback was used to fit parameters. Future paired live
   observations are required before replacing that successful strategy.
