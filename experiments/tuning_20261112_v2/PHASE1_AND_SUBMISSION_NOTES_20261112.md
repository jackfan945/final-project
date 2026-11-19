# 11/13 註記與 Phase 1 產生方式

## 11/13 每日提交

已從 `data/models/daily_v2_20261113_01/audit.json` 核對：模型為
`split_shrink100`，訓練至 2026-11-12，共 165,942 筆；11/13 輸出 36 檔為 1、14 檔為 0。
可貼到網站的文字已存入同資料夾的新檔 `submission_note_2026-11-13.md`。
沒有從本機確認是否已上傳或得分。

## 新增的 Phase 1 runner

新增 `phase1_v2.py`，使用 v2 模型架構與已選設定重新擬合。不能直接拿每日模型
的權重來算 Phase 1，因為每日模型已用過 Phase 1 的標籤。

預設 `--policy forward`：只使用 Phase 1 開始前的訓練標籤，最晚截止為
2026-05-31；資料快照可更新，但較晚的標籤不進入這個 fit。特徵仍按各目標日
向前取歷史資料。候選設定曾透過較晚歷史期間挑選，且當前資料版本可能有事後
修訂，所以這仍是回放，不能當作完全未碰過的歷史 holdout。

已產生 `data/models/phase1_v2_forward_20261112_01/submission.csv`，50×84 格格式驗證通過。
使用 154,743 筆訓練列，本地 Phase 1 分數 **0.000188595**（4,200 格）。未上傳；
這不是績效升級。先前約 0.000990 的版本有使用 Phase 1 之後的訓練資料，兩者
不具有相同的歷史資訊限制。

從專案根目錄 PowerShell 重跑（使用新目錄 `_02`）：

```powershell
.\.venv\Scripts\python.exe experiments/tuning_20261112_v2/phase1_v2.py `
  --merged-dir data/merged `
  --template sample_submission.csv `
  --as-of 2026-11-12 `
  --output-dir data/models/phase1_v2_forward_20261112_02
```

若要和先前「最新資料的靜態回溯」做法保持一致，可加上 `--policy retrospective`
並改用新的輸出目錄。這會納入 10–11 月等 Phase 1 之後的標籤，但仍排除所有
Phase 1 當日標籤；不能解讀成當時能取得的向前預測表現。本次未執行這項選項，
未宣稱其得分。

## 本次修改紀錄

1. 新增 11/13 submission 註記；依實際 audit 撰寫，避免沿用舊的固定 15 檔說明。
2. 新增 `phase1_v2.py`；目的為隔離 Phase 1 目標與訓練，輸出新目錄，並記錄模型、
   預測明細、資料雜湊、有效截止日與本地分數。
3. 實際執行前向資料限制版本，驗證範本順序、4,200 個二元值、訓練日期限制與每日
   10–40 檔上漲數量；結果分數較低，沒有因此再用 Phase 1 答案調參。
4. 原先每日與 Phase 1 的模型、CSV、audit、報告均未覆寫。本文件為新增紀錄。
