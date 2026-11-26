# 2026/11/26–27 模型比較與提交檔

本輪把預測拆成兩個決策：個股排序決定「選哪些股票」，猜漲檔數決定「選幾檔」。所有回測共用原 v3 的盤前特徵與資料截止方式，逐日只用先前完成的交易日訓練。122 個可評分日包含 Phase 1 的 84 天、10/1～11/15 的 29 天，以及 11/16～11/26 的 9 個正式競賽日。歷史回放分數和網站實際成績分開記錄。

- **原 v3**用 Ridge 分別估計市場與個股相對報酬，按合成預測排序，以預測非負的檔數決定猜漲數，限制 10～40 檔。
- **Logistic**以日內漲跌為標籤，使用個股偏離日平均的特徵與每日平均特徵。加權版將近期權重再乘上日內報酬絕對值。不按漲跌幅加權的版本仍保留近期權重。猜漲檔數同樣限制 10～40。
- **淺層樹**以深度 2 的直方圖梯度提升樹回歸日內報酬，共 35 輪。回歸目標沿用 ±15% 裁切，計分採實際報酬。使用 scikit-learn，因本機 LightGBM 缺少 libomp。

## 回測結果

| 版本 | Phase 1 平均 | 10/1～11/15 累積 | 正式競賽日累積 |
|---|---:|---:|---:|
| 原 v3 | +0.000016 | +0.02819 | +0.01433 |
| v3 排序＋加權 Logistic 檔數 | +0.000947 | +0.06756 | +0.04412 |
| v3 排序＋非漲跌幅加權 Logistic 檔數 | +0.000470 | +0.03377 | +0.06047 |
| 非漲跌幅加權 Logistic 排序及檔數 | +0.000154 | +0.03603 | +0.07514 |
| 樹排序＋加權 Logistic 檔數 | +0.000886 | +0.07873 | +0.07576 |
| v3 排序＋兩版猜漲檔數取平均 | +0.000494 | +0.05171 | +0.01059 |
| 全猜跌基準 | −0.000204 | −0.01335 | +0.10567 |

固定每天猜前 25 檔漲時，樹排序在 Phase 1 平均得 **+0.001529**，原 v3 排序為 **+0.001267**。正式競賽日的同檔數比較，樹排序累積 **+0.02152**，原 v3 為 **−0.01050**。10/1～11/15 則是 v3 排序較好（+0.08214 對 +0.07079）。[排序與檔數分期結果](../../experiments/weighted_logistic_20261126/ranking_results/summary.json)

11/23 是分差最大的例子之一。原 v3 猜 10 檔漲，當日得 −0.03040。維持 v3 排序，改用加權 Logistic 的 40 檔，得 −0.00499。維持 40 檔再換成樹排序，得 +0.02978。樹排序相對同檔數的 v3 排序，九天多拿 +0.03163，扣除 11/23 後反而少拿約 0.00313。取兩版檔數平均的 25 檔在同日得 −0.03643。[逐日結果](../../experiments/weighted_logistic_20261126/ranking_results/daily.csv) · [平均檔數對照](../../experiments/weighted_logistic_20261126/average_count_results/summary.json)

市場線性校準也做了兩個檢查。用 6～9 月結果校準再評 6～9 月會得到 +0.002317，這是樣本內分數。只用 6/1 前資料校準並固定模型評估 Phase 1 時，校準版為 −0.000198，原版為 +0.000190。分期擬合的斜率方向相反，應用到新期間仍需驗證。[市場校準回放](../../experiments/exposure_decisions_20261126/results/summary.json) · [Phase 1 向前對照](../../experiments/exposure_decisions_20261126/phase1_results/summary.json)

## 提交檔

- [Phase 1 淺層樹排序＋固定 25 檔](../../experiments/weighted_logistic_20261126/phase1_top25_submission_results/phase1_tree_top25.csv)。50 檔 × 84 天，表頭和股票順序與範本一致，每天恰好 25 個 1。直接以檔案重算的本地平均分數為 +0.001529064。
- [Phase 2 11/27 淺層樹排序＋加權 Logistic 檔數](../../experiments/weighted_logistic_20261126/parallel_2026-11-27_with_tree/tree_rank_weighted_count.csv)。截至 11/26 的資料，共 50 檔，10 檔猜漲。檔案沿用既有範本股票順序，當日官方範本仍須核對。
- [11/27 並行預測及資料稽核](../../experiments/weighted_logistic_20261126/parallel_2026-11-27_with_tree)。保存五版盤前預測及輸入雜湊。原 v3 與樹混合版有 18 檔方向不同。

正式 Phase 2 排名累加已計分競賽日的每日分數。上述九天結果短且已用於比較候選，仍需保存新日期的盤前預測來驗證。產業特徵尚缺可核對日期及可用性的歷史資料，因此目前沒有 SOX 產業交互特徵的回測分數。

## 重跑

需要 NumPy、scikit-learn、專案原有的合併快照及含 `market/` 和 `global/` 的 11/26 更新目錄。原始資料快照留在本地。輸出請指定新目錄。

```sh
python3 experiments/weighted_logistic_20261126/run.py --ranking-study --update /path/to/data1126 --output /path/to/new-results
python3 experiments/weighted_logistic_20261126/forecast_candidates.py --update /path/to/data1126 --date 2026-11-27 --cutoff 2026-11-26 --template /path/to/official-daily-template.csv --output /path/to/new-forecasts
```
