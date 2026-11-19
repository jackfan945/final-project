# 股票池一致性配對實驗

只改未知目標日建立特徵的股票池。baseline50 完全沿用 v3 的官方 50 檔目標特徵列；consistent100 對全部 100 檔建立盤前特徵，再只對官方 50 檔輸出預測。兩版共用同一日重新擬合的模型，26 特徵、L2、近期權重與 10–40 限制不變。

`compare.py` 的 `target_rows(..., full_pool=True)` 是新版本入口。對 100 檔做截止日與完整性檢查；缺少資料會明確失敗，不默默縮減股票池。歷史訓練仍沿用 v3 有效列篩選，少數日期有效股票可能不足 100；本實驗修正的是未知目標日系統性只建立 50 檔的差異。

資料：2026-11-19 下載官方 https://final.html2026.csie.org/downloads/fin_pred_data.zip，範圍到 2026-08-31。原 ZIP 存於 git 忽略的 data/snapshots/pool_consistency_20261119/。解壓後將 data/market/*.csv 與 data/global/global_data.csv 放入同一個 merged 目錄。此資料版本不同於組員 11 月快照，不用來聲稱重現其 10–11 月結果。

從專案根目錄執行：

```sh
python3 experiments/pool_consistency_20261119/test_pool.py
python3 experiments/pool_consistency_20261119/compare.py --merged-dir /path/to/merged --start 2026-08-03 --end 2026-08-31 --output-dir experiments/pool_consistency_20261119/new_results
```

輸出目錄必須不存在。每日期只用此前已完成資料擬合；兩版訓練列逐一比較相同。每版預測先保存，再讀答案評分。保存每日模型、逐筆預測、每日分數與輸入 SHA-256。測試驗證：兩版訓練一致、未知日期分別為 50/100 檔、刪除目標日原始資料不改變特徵或訓練結果。

這是歷史診斷，8 月已出現在過去研究範圍，不是新的未接觸測試集。原 v3 與正式提交流程未更動，尚未提交任何新預測。原模型來源為 experiments/exposure_compare_20261115_v3/daily_v3.py 與 legacy_snapshot.py。

## 最新資料重跑

結果在 results_latest/；報告 REPORT_LATEST.md。資料合併副本位於 data/snapshots/pool_latest_20261119/merged/（Git 忽略），實驗日期 2026-10-20 至 2026-11-19。兩份來源無重疊日期，未改寫使用者下載資料。分窗口結果為 results_latest/window_comparison.json。

```sh
python3 experiments/pool_consistency_20261119/compare.py --merged-dir data/snapshots/pool_latest_20261119/merged --start 2026-10-20 --end 2026-11-19 --output-dir experiments/pool_consistency_20261119/new_latest_results
python3 experiments/pool_consistency_20261119/summarize.py --results experiments/pool_consistency_20261119/new_latest_results --report experiments/pool_consistency_20261119/new_latest_report.md
```
