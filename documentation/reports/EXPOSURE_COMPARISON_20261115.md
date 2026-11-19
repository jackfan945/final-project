# 有限制與無限制比較（2026-11-15）

## 結論與適用範圍

- Phase 1 本地回放較佳：**bounded**。
- 10/1～11/13 本地 Phase 2 代理期間的逐日前向平均分數較佳：**bounded**。
- 這不是已核對網站的正式 Phase 2 競賽成績。正式競賽從 11/16 開始；截至資料日 11/13，沒有正式競賽日答案。
- 明確已在對話提過的 11/12～13 日期，本次模型的本地重建平均：有限制 0.007843796、無限制 0.006084970。它們是重新擬合的歷史模擬，不能代替網站原始上傳紀錄。
- 使用者先前回報的 11/12 分數 0.024345 不參與此次模型擬合、決策設定或分數計算；該次上傳的完整模型與檔案並未提供。

## 固定模型，只改輸出規則

兩個版本使用完全相同的 26 個特徵、訓練資料、補值、標準化和 ridge 權重。個股相對報酬 L2=0.1、市場平均報酬 L2=1.0、市場係數 1.0，沿用 split_shrink100。每個 fit 只做一次，然後產生兩個規則版本的模型 JSON。

- `bounded`：原始預測報酬 ≥ 0 的數量，限制在 50 檔中的 10～40 檔；選預測報酬最高者填 1。
- `unbounded`：直接以每檔預測報酬 ≥ 0 填 1，可為 0～50 檔。

已驗證 31 對模型的實際回歸參數完全相同，以及 5650 格成對的原始預測報酬相同。差別只有二元輸出規則。

## 資料與回測方式

使用 data/merged 的 100 檔資料，截至 2026-11-13；評分股票為範本的 50 檔。
Phase 1：只以 2026-06-01 以前的標籤擬合一次，預測指定 84 天；沒有用 Phase 1 標籤訓練。
Phase 2 代理期間：2026-10-01 起，每個可評分日重新擬合，只使用該日以前的標籤，再預測該日 50 檔。這比先前固定 9/30 模型的測試更接近每日實際操作，不能直接與舊報告不同流程的數字比較。

分數是 mean((2 × prediction − 1) × (adjusted_close / adjusted_open − 1))。每日 50 檔完整評分，累計分數為每日分數相加。所有日期都已檢查 train_end < target_date。模型設定及部分歷史日期在先前研究中已被檢視，所以這不是全新未接觸的 holdout；不保證未來優勢。

## 比較結果

| 期間 | 規則 | 天數 | 平均分數 | 每日分數合計 | 最差單日 |
|---|---|---:|---:|---:|---:|
| phase1 | bounded | 84 | 0.000188595 | 0.015842007 | -0.017188564 |
| phase1 | unbounded | 84 | -0.000297623 | -0.025000304 | -0.028593694 |
| phase2_proxy | bounded | 29 | 0.000862917 | 0.025024579 | -0.027605114 |
| phase2_proxy | unbounded | 29 | 0.000121261 | 0.003516562 | -0.030232838 |

Phase 2 代理期間中，兩規則有 12 天得分不同；其餘日期的原始 up 數量位於限制內，兩者輸出相同。
無限制減有限制的每日平均分差，使用 2,000 次、5 日區塊 bootstrap 的 95% 區間為 [-0.001627975, 0.000191610]。這是短期歷史樣本的不確定性估計，不是未來報酬保證。

## 程式與資料處理改動

所有新程式位於 experiments/exposure_compare_20261115_v3/，舊 v2 程式、模型、提交 CSV 與報告均保留。

1. 新增 daily_v3.py：複製並凍結 v2 程式，在設定檔增加 decision_rule，支援 bounded／unbounded。
2. 共用修正：最新下載資料含 9/25、9/28 等整列 -1 的占位來源，舊流程因此漏掉 9/29。兩版本都先排除沒有有效 OHLC 的來源列，向後取較早有效資料；仍限制來源不得晚於目標日、不得過舊，不補造標籤或推定休市日。此共用修正使新 runner 能產生完整 Phase 1 檔案，但策略優劣只比較同一新流程的兩規則。
3. 新增 compare.py：逐日重新訓練、保存兩版本模型、產生逐格預測、每日分數、分期摘要、資料雜湊與下一日提交檔。
4. 新增 test_rules.py：測試原始 up 數量為 0、6、10、23、40、45、50 的邊界，以及占位來源列不應抹去下一個有效預測日。
5. 初次試跑因記錄欄位重複而停止，第二次因占位日造成缺格而停止；結果分別保存在 results/、results_run02/，均不納入結論。修正後完整重跑存入 results_run03/，未覆寫前兩次輸出。
6. 已核對 18 個既有檔案的 SHA-256 未變，並檢查模型參數、日期限制與提交格式；證據在 results_run03/verification.json。

## 新模型與提交檔位置

- Phase 1：results_run03/phase1/bounded_model.json、unbounded_model.json，以及兩個 *_submission.csv。
- Phase 2 每日回測模型：results_run03/phase2_walkforward/YYYY-MM-DD/。
- 11/16 預測：results_run03/next_prediction/，使用截至 11/13 的訓練資料；有限制 up=22、無限制 up=22。這兩個檔案尚未上傳，也尚無 11/16 真實分數。
- 完整比較：results_run03/summary.csv、daily_scores.csv、predictions.csv、audit.json。

以上相對路徑均位於 experiments/exposure_compare_20261115_v3/ 下。

## 每日如何產生新 prediction

在專案根目錄 PowerShell 執行。先完成 merge，範本表頭需為預測日期，as-of 為最後已完成交易日；每次使用新的 output-dir。

```powershell
.\.venv\Scripts\python.exe experiments/exposure_compare_20261115_v3/daily_v3.py forecast `
  --merged-dir data/merged `
  --as-of 2026-11-13 `
  --template data/submissions/sample_submission.csv `
  --config experiments/exposure_compare_20261115_v3/results_run03/recommended_config.json `
  --output-dir data/models/daily_v3_20261116_01
```

本地代理期間較佳規則為 bounded，已存入 recommended_config.json。也可明確指定 config_bounded.json 或 config_unbounded.json。新目錄的 submission.csv 即為提交檔；model.json 與 audit.json 記錄本次實際訓練。程式會重新擬合，而非沿用上次的權重。下一個交易日請更新 as-of、範本及輸出目錄。

以 Phase 2 為主要依據的選擇僅限上述本地代理結果；正式競賽開始後，應保留兩版本在截止前產生的檔案並持續配對比較，不能在知道當日答案後更換策略來宣稱向前績效。
