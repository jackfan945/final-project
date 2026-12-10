# 台指期夜盤特徵實驗 v5（尚未完成真實配對驗證）

目前正式建議仍是 v3。此目錄另存程式與結果，不修改既有模型、資料或 submission。
`public_examples.csv` 只有從期交所網頁確認的兩天資料；不能用它代替完整歷史資料訓練或宣稱績效。

## 方法與資料

只在 v3 的市場模型加入 TX 最近有效月契約的三個夜盤特徵：`close/open-1`、`high/low-1`、收盤在高低區間的位置（縮放為 -1～1）。
夜盤同一筆資料內取報酬，不跨合約拼接；其他所有參數、個股模型及 up 10～40 規則均不變。
這是整個夜盤的 OHLC 摘要，不是分鐘走勢。個股相對排名不會因這三個全市場共用特徵直接改變，主要改變當天 up 的數量。

來源：[期交所下載頁](https://www.taifex.com.tw/cht/3/dlFutDailyMarketView)。
下載 2020～2025 年的年度期貨行情 ZIP，以及 2026 年截至目標日的 TX 每月行情 CSV；日、夜盤一起下載也可以，匯入會只取 TX 盤後資料。
月區間下載不可超過一個月。檔案須有交易日期、契約、到期月份、OHLC、成交量、交易時段欄位；若 CSV 格式不同，程式停止而不猜測欄位。
同一天同契約若兩個下載版本有不同數值，請保留原檔，另建一致的輸入快照，不能直接混用。

夜盤交易日是成交量歸屬日，例如 11/12 下午至 11/13 清晨的夜盤，歸在 11/13；週五至週六的夜盤可能歸到週一。
不用直接再 shift 一天，也不把星期五夜盤錯當成星期五早上已知。
本實驗假設歸屬日 07:00 已可由期交所公開取得，08:30 產出預測；這不是已取得的歷史發布時間戳。
正式使用前須實際確認資料發布和比賽截止時間。若前一晚必須交件，就不能用尚未完成的完整夜盤資料。

## CMD 指令：匯入後做配對回測

在專案根目錄逐行執行，每行都是完整指令。這些程式只需 Python 標準函式庫，不需安裝新套件。

```cmd
cd /d "C:\Users\User\Desktop\NTU\115-1\HTML\final-project"
if not exist "data\external\taifex\raw_20261123" mkdir "data\external\taifex\raw_20261123"
```

先將上述公開 CSV/ZIP 存進 `data\external\taifex\raw_20261123`，不用解壓、改名或移入 `data/merged`。
此資料夾下新增的 `.gitignore` 排除大型外部資料，程式及本目錄的小型證據檔仍可分享給隊友。

```cmd
.\.venv\Scripts\python.exe experiments/night_session_20261123_v5/night_data.py import --input-dir data/external/taifex/raw_20261123 --output-dir data/external/taifex/night_20261123_import01
.\.venv\Scripts\python.exe experiments/night_session_20261123_v5/night_v5.py compare --merged-dir data/merged --night-file data/external/taifex/night_20261123_import01/night_sessions.csv --start 2026-10-20 --end 2026-11-13 --output-dir experiments/night_session_20261123_v5/paired_1020_1113_run01
```

如需一併研究後續已發生日期，另外執行，不與原窗口混成同一個結論：

```cmd
.\.venv\Scripts\python.exe experiments/night_session_20261123_v5/night_v5.py compare --merged-dir data/merged --night-file data/external/taifex/night_20261123_import01/night_sessions.csv --start 2026-11-16 --end 2026-11-23 --output-dir experiments/night_session_20261123_v5/paired_1116_1123_run01
```

`summary.csv` 是兩版平均 AR；`daily_scores.csv` 是日分數；`audit.json` 記錄配對差與區塊 bootstrap 區間。
`daily_models/YYYY-MM-DD/{v3,v5_night}` 保留每次重新訓練的模型、明細、預測 CSV。
所有輸出目錄都必須不存在；重跑請換 `run02`，不可複寫先前的實驗。

每個測試日先截斷股票/全球資料到前一個有有效答案的交易日，再重新訓練。
夜盤訓練特徵使用各訓練日當天早上已可得的那一盤；目標日的夜盤可用於推論，但目標日股票答案不可進入訓練。
補值及標準化只在當次訓練資料估計。
每次至少須有 252 個歷史夜盤日期，覆蓋至少 95% 市場訓練日，且每個測試日皆須有夜盤資料；不足就停止。
少數訓練日缺值以訓練期中位數補值，不刪除困難的測試日、不補造夜盤行情。

## 可選：直接從官方逐日查詢下載

```cmd
.\.venv\Scripts\python.exe experiments/night_session_20261123_v5/night_data.py fetch --calendar data/merged/2330.csv --start 2020-01-01 --end 2026-11-23 --output-dir data/external/taifex/night_20261123_fetch02
```

此方法逐日請求並保留原始 HTML，每次間隔一秒，大量歷史資料以年度 ZIP 匯入較快。
本工作環境已實際嘗試下載，因 DNS 無法解析而失敗，證據在 `data/external/taifex/night_20261123_fetch01/fetch_failure.json`。
因此此網路流程尚未在真實連線環境完整驗證；若被擋、回傳錯誤日期、沒有夜盤，會停止，請改用官方 CSV/ZIP 匯入。
不以今日行情、日盤數據或人工合成數字代替。

## 之後每日如何產出實驗版預測

以下只是以 11/24 為例，**必須等該夜盤結束且公開後才能執行**，並先有完整歷史匯入結果。
`--target-date` 可以要求尚未出現在股票檔的新日期；`--history-file` 合併既有歷史到新輸出，保留原檔。

```cmd
.\.venv\Scripts\python.exe experiments/night_session_20261123_v5/night_data.py fetch --calendar data/merged/2330.csv --start 2026-11-24 --end 2026-11-24 --target-date 2026-11-24 --history-file data/external/taifex/night_20261123_import01/night_sessions.csv --output-dir data/external/taifex/night_20261124_01
.\.venv\Scripts\python.exe experiments/night_session_20261123_v5/night_v5.py forecast --merged-dir data/merged --as-of 2026-11-23 --template templates/phase2/2026-11-24.csv --night-file data/external/taifex/night_20261124_01/night_sessions.csv --output-dir submissions/phase2/2026-11-24/night_v5_01
```

輸出分成 `v3/submission.csv` 和 `v5_night/submission.csv`，供比較，尚不能認定新版優於 v3。
`--as-of` 是股票標籤截止日；夜盤資料則以目標日 08:30 前可得為準，兩者不能混成同一個截止日期。

## 驗證程式

```cmd
.\.venv\Scripts\python.exe -B -m unittest discover -s experiments/night_session_20261123_v5 -p test_night.py -v
```

測試資料明確標為 SYNTHETIC，只用於程式正確性測試；不是夜盤交易資料或績效證據。
新方法的真實比較仍待完整歷史下載。詳細結果與限制見 `documentation/reports/TAIFEX_NIGHT_SESSION_V5_20261123.md`。
