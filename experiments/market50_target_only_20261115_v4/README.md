# v4：市場訓練目標改為指定 50 檔（控制實驗）

僅改市場模型的訓練答案，不更動個股模型、市場特徵、日期切分、補值、標準化、近期權重、ridge 或 up 上下限。
正式結果為 `results_final/`；`results/` 是已中止的標籤定義草稿，不用來下結論。
完整報告：專案的 `documentation/MARKET50_TARGET_ONLY_V4_20261115.md`。

## 已生成的模型

- `results_final/latest/v3_all/model.json`：新擬合的 v3 對照模型。
- `results_final/latest/v4_market50/model.json`：新擬合的 50 檔目標候選模型。
- 同目錄的 `submission.csv` 為截至 11/13 資料產生的 11/16 預測。
- `results_final/daily_models/YYYY-MM-DD/` 保留逐日兩版模型、預測與市場訓練答案。
- `daily_scores.csv`、`summary.csv`、`audit.json`、`verification.json` 為比較與驗證紀錄。

新版本只是實驗候選，是否較好須以報告結果判斷；不會替換既有 v3 提交。

## 之後產生候選 prediction

先 merge 最新資料、準備當日官方範本，再從專案根目錄 PowerShell 執行：

```powershell
.\.venv\Scripts\python.exe experiments/market50_target_only_20261115_v4/market50.py forecast `
  --merged-dir data/merged `
  --as-of 2026-11-13 `
  --template data/submissions/sample_submission.csv `
  --variant v4_market50 `
  --output-dir data/models/daily_v4_market50_20261116_01
```

範例要求範本日期為 11/16、資料截至最後完成日 11/13。請依實際情況更新日期與路徑。
這會以相同架構重新訓練，產生 `submission.csv`、`model.json`、`audit.json`、
`prediction_details.csv`、`market_training_targets.csv` 及配對的基準模型。
使用 `--variant v3_all` 可產生原 v3 對照版本。
所有輸出目錄都必須是新的，既有目錄會被拒絕。

## 重跑比較與驗證

```powershell
.\.venv\Scripts\python.exe experiments/market50_target_only_20261115_v4/test_controls.py
.\.venv\Scripts\python.exe experiments/market50_target_only_20261115_v4/market50.py compare `
  --output-dir experiments/market50_target_only_20261115_v4/reproduction_01
```

`compare` 預設比較 10/20～11/13，逐日重新擬合，只取目標日前的資料。
若輸入資料更新，舊嚴格 v3 參考分數可能不再一致；程式會在比較結尾報錯，避免把不同資料版本混為同一個實驗。
原始 v3 程式、模型與報告的雜湊保存在 `preserved_files.json`，凍結原碼為
`v3_frozen.py` 與 `legacy_snapshot.py`。五個測試針對單一變因與未來資料防護。
