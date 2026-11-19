# v3：10–40 檔限制與無限制比較

舊的 v2 程式和模型均保留。本次結果放在 `results_run03/`，報告放在專案的
`documentation/EXPOSURE_COMPARISON_20261115.md`。

產生下一次預測：先合併最新資料並準備目標日官方範本，再從專案根目錄 PowerShell 執行。
以下範例使用 11/13 已完成資料預測 11/16；新輸出目錄不得已存在。

```powershell
.\.venv\Scripts\python.exe experiments/exposure_compare_20261115_v3/daily_v3.py forecast `
  --merged-dir data/merged `
  --as-of 2026-11-13 `
  --template data/submissions/sample_submission.csv `
  --config experiments/exposure_compare_20261115_v3/results_run03/recommended_config.json `
  --output-dir data/models/daily_v3_20261116_01
```

輸出為新目錄內的 `submission.csv`、`model.json`、`prediction_details.csv` 與
`audit.json`。預測日期取自範本；不是取自輸出資料夾名稱。

`recommended_config.json` 只依本地 Phase 2 代理期間的平均分數選擇，不能視為
正式競賽已驗證的優勝版本。要指定策略，將設定檔改為同結果目錄內的
`config_bounded.json`（有限制）或 `config_unbounded.json`（無限制）。兩種策略都會
以相同架構重新擬合；差異僅是輸出方向時是否限制 up 數量。

已產生的模型與提交檔：

- Phase 1：`results_run03/phase1/bounded_model.json`、`unbounded_model.json`，以及各自的 `*_submission.csv`。
- 下一個預測日：`results_run03/next_prediction/` 內有兩個模型及 `bounded_submission.csv`、`unbounded_submission.csv`。
- Phase 2 逐日前向回測：`results_run03/phase2_walkforward/YYYY-MM-DD/` 內保留各日兩種設定與模型。
- 完整逐格預測、每日分數及摘要：`results_run03/predictions.csv`、`daily_scores.csv`、`summary.csv`。

重跑整份比較（需要數分鐘）：

```powershell
.\.venv\Scripts\python.exe experiments/exposure_compare_20261115_v3/compare.py `
  --as-of 2026-11-13 `
  --output-dir experiments/exposure_compare_20261115_v3/reproduction_01
```

每次須使用新目錄。第一次及第二次未完成的試跑仍保存在 `results/`、`results_run02/`，
不作為結論依據。
