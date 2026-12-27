# 台指期盤前特徵配對實驗（2026-11-25 部分結果）

| 期間 | 有答案天數 | A 市場 MAE（百分點） | A 方向命中 | A 平均 AR | B、C |
|---|---:|---:|---:|---:|---|
| 10/20–11/13 | 17 | 1.5390 | 10/17 | 0.003250892 | 缺歷史夜盤 |
| 11/16–11/25 | 7（至 11/24） | 2.5172 | 5/7 | 0.004281873 | 缺歷史夜盤 |

A 使用既有逐日訓練的個股相對模型，每天重估市場模型，核對每筆預期報酬與保存的 v3 輸出在 1e-12 內相符。市場實際值取當日具有效特徵與標籤的全池日內報酬均值。AR 使用指定 50 檔，先限制 up 數量為 10–40，再計算日平均貢獻。第一段重現既有 v3 成績。股票資料為目前快照。

11/24 原始 up 0、提交 10；11/25 原始 up 45、提交 40。11/25 的 100 檔開盤價均無有效值，故 AR 與市場誤差留白。[官方夜盤表](https://www.taifex.com.tw/cht/3/futDailyMarketExcel?marketCode=1)顯示 11/24 15:00 至次晨 05:00 的 TX 202612 開、高、低、最後成交為 40772、40900、37730、38482，成交量 95642。以開盤為基準約跌 5.62%。

新增 experiments/tx_paired_20261125/replay.py。B 在市場 ridge 加入同一近月夜盤最後成交／開盤減一；C 再加振幅與收盤區間位置；保留相同歷史訓練日期、權重、個股模型與決策。訓練夜盤只按各訓練日對齊，每個測試日的夜盤用於當日推論。採盤前可取得假設。期交所批次連線在本機無法解析網域，外部歷史 API 查詢也未取得序列；當前沒有 B 或 C 績效。缺測試日需核對官方是否真無夜盤，未核實的缺值會停止比較。

下載官方期貨每日交易行情的 2020–2025 年 ZIP 和 2026 年至 11/25 的月 CSV 到 data/external/taifex/raw_20261123，再從專案根目錄執行：

~~~cmd
.\.venv\Scripts\python.exe experiments/night_session_20261123_v5/night_data.py import --input-dir data/external/taifex/raw_20261123 --output-dir data/external/taifex/import_1125_01
.\.venv\Scripts\python.exe experiments/tx_paired_20261125/replay.py --night-file data/external/taifex/import_1125_01/night_sessions.csv --output experiments/tx_paired_20261125/paired01
~~~

結果存於輸出目錄 summary.csv、daily.csv 與 predictions.csv。第一次基準輸出位於 experiments/tx_paired_20261125/baseline01。
