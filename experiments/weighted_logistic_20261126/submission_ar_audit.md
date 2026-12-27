# 林祐亨提交紀錄與 AR 核對

依 12/26 提供的三張 Submission Status 截圖，按上傳者辨認並去除畫面重疊。範圍限截圖可見列。日期為預測日。Phase 1 兩版分別於 11/26、11/27 上傳。

以當時保存的同名 CSV 核算，逐日取 50 檔 (2 × prediction − 1) × (調整收盤價 / 調整開盤價 − 1) 的平均，Phase 1 再取 84 天平均。比較精度為系統顯示的六位小數。

| 階段／日期 | 平台版本 | 預測檔 | 平台 AR | 本地 AR | 六位一致 |
|---|---|---|---:|---:|---|
| P1 | 歷史 | [phase1_v3_rank_logistic_count.csv](phase1_submission_results/phase1_v3_rank_logistic_count.csv) | 0.000947 | 0.000947347330 | 是 |
| P1 | 目前有效 | [phase1_tree_top25.csv](phase1_top25_submission_results/phase1_tree_top25.csv) | 0.001529 | 0.001529064433 | 是 |
| 2026-11-27 | 目前有效 | [tree_rank_weighted_count.csv](../../submissions/phase2/henry/parallel_2026-11-27_with_tree/tree_rank_weighted_count.csv) | 0.003628 | 0.003628059313 | 是 |
| 2026-11-30 | 目前有效 | [tree_rank_weighted_count.csv](../../submissions/phase2/henry/parallel_2026-11-30_with_tree/tree_rank_weighted_count.csv) | -0.001942 | -0.001942130957 | 是 |
| 2026-12-01 | 目前有效 | [tree_rank_weighted_count.csv](../../submissions/phase2/henry/parallel_2026-12-01_with_tree/tree_rank_weighted_count.csv) | 0.000385 | 0.000384881203 | 是 |
| 2026-12-02 | 目前有效 | [tree_rank_weighted_count.csv](../../submissions/phase2/henry/parallel_2026-12-02_with_tree/tree_rank_weighted_count.csv) | 0.013941 | 0.013941425089 | 是 |
| 2026-12-03 | 目前有效 | [tree_rank_weighted_count.csv](../../submissions/phase2/henry/parallel_2026-12-03_with_tree/tree_rank_weighted_count.csv) | -0.016270 | -0.016269965372 | 是 |
| 2026-12-07 | 目前有效 | [tree_rank_weighted_count.csv](../../submissions/phase2/henry/parallel_2026-12-07_with_tree/tree_rank_weighted_count.csv) | -0.010267 | -0.010267416005 | 是 |
| 2026-12-08 | 目前有效 | [tree_rank_weighted_count.csv](../../submissions/phase2/henry/parallel_2026-12-08_with_tree/tree_rank_weighted_count.csv) | -0.015330 | -0.015330194896 | 是 |
| 2026-12-09 | 目前有效 | [tree_rank_weighted_count.csv](../../submissions/phase2/henry/parallel_2026-12-09_with_tree/tree_rank_weighted_count.csv) | -0.001894 | -0.001894486159 | 是 |
| 2026-12-10 | 目前有效 | [tree_rank_weighted_count.csv](../../submissions/phase2/henry/parallel_2026-12-10_with_tree/tree_rank_weighted_count.csv) | 0.005288 | 0.005288396973 | 是 |
| 2026-12-14 | 歷史 | [submission_2026-12-14_mlp_free_depth2.csv](submission_2026-12-14_mlp_free_depth2.csv) | -0.001799 | -0.001799346442 | 是 |

12/4 為系統強制繳交，12/11 為組員上傳。12/14 林祐亨版本已被取代，隊伍有效版本為組員的 submission.csv，平台 AR 為 −0.008867。

行情來自歷史合併資料與 data 1211。12/14 使用組員封存的[逐股實際報酬](https://github.com/jackfan945/final-project/blob/6a37f552dd1337984cdfcfc0d495e9f3bb75e80d/experiments/tree_mlp_night_20261218/results01/days/2026-12-14.json)，按股票代碼排序配對。
