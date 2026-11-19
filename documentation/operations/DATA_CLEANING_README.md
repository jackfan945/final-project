# SDAI：第 1–3 步資料清理工具

Python 3.10+；依賴 pandas、numpy。這是研究用清理與稽核程式，不是模型訓練程式。

## 執行

1. 解壓縮本套件。
2. 建立 `raw_stocks` 資料夾，把每檔股票 CSV 放入。每檔只留一個版本，例如 1101.csv、2330.csv。也接受下載後的 1101(1).csv 名稱，但不接受同一資料夾內同時有 1101.csv 與 1101(1).csv。
3. 全球資料放在另一個位置或同一資料夾均可，透過參數指定。
4. 安裝依賴並執行（Windows 可將 python 換成 py）：

```bash
python -m pip install -r requirements.txt
python clean_data.py --stock-dir raw_stocks --global-file "global_data(1).csv" --output-dir cleaned_run_01 --as-of 2026-08-31
```

`--as-of` 是允許用作歷史答案的最後「已完成交易日」，不是一律填電腦今天日期。例如 10/29 早上執行，最多填 10/28。它只限制 target_valid，不會刪除未來/待預測列，也不能重建當時的資料版本。

輸出資料夾必須不存在或為空，避免覆蓋先前研究結果。原始檔不會改寫。UTF-8/UTF-8 BOM 輸入；輸出 CSV 有 BOM，方便 Excel 顯示中文。不要將「股數」改成「張」。股票代碼輸出為文字；以 pandas 重讀時請指定 dtype={'stock_id': str}。

## 程式做什麼

- 檢查必要欄位、日期格式與數值型別，記錄來源檔名和原始 CSV 行號。
- 原始檔 SHA-256、起訖日期、筆數、額外欄位、缺值統計記錄在 audit.json。
- 按日期排序；完全相同的重複列留一筆並記錄；同日期但內容衝突的列全部隔離，不猜哪筆正確。
- 不合法日期列隔離；無法轉成數字、無限值、不合理範圍轉為 NaN 並留稽核紀錄。
- 明確非負欄位的 -1 轉缺值；整列全 -1 視為占位列。
- 法人淨買賣、MACD、TX_OI 的其他負值正常保留。孤立的 -1 預設列入 ambiguous_signed_minus_one 並將該格暫設 NaN，這是「待核對」政策，不是認定它一定是缺值。原始值留在 issues.csv。取得資料提供者定義後，可使用 --signed-minus-one keep 或 missing。
- 檢查 OHLC 是否完整、為正且符合高低範圍；只在有效 OHLC 時計算 r、y_check。y_check 使用嚴格 C>O，平盤為 0；OHLC 關係容許 1e-9 相對誤差，標籤比較不套用此容差。
- 原始有效 y 不被重算值覆蓋；不一致另列 label_mismatch，排除有效目標集合。
- 檢查 RSI、持股比率、布林通道上下順序；異常報在 issues.csv。布林通道順序異常不會自動刪除整列，其特徵仍需人工查明。
- 依使用者確認，2026-10-23 是颱風休市：個股列保留，但 target_valid=False。全球市場資料不因台灣休市被刪除。此例外不代表本程式已有完整交易日曆。
- 不做自動去極端值：大額成交或報酬不代表錯誤。沒有自行套用漲跌幅限制判斷還原價。

## 輸出

| 檔案 | 用途 |
|---|---|
| stocks_clean.csv | 全部保留的個股列；含識別、狀態、核對與報酬欄位 |
| stocks_valid_targets.csv | target_valid=True 的歷史答案列，**不是可直接訓練的特徵表** |
| stocks_excluded_targets.csv | 休市、未來、占位、OHLC 或標籤問題列；保留供追查/後續預測 |
| global_clean.csv | 全球資料獨立清理，不與股票取交集 |
| issues.csv | 欄位級異常、原始值、來源行號與處理紀錄 |
| quarantine.csv | 不合法日期、同日衝突資料；未自動挑一筆 |
| date_coverage.csv | 個股與全球資料日期聯集，顯示各日列數和全球列是否存在 |
| audit.json | 輸入雜湊、參數、版本、統計與休市例外 |

target_valid 只代表答案可用：OHLC 合理、y 為 0/1 且與價格一致、非指定休市、未超過 as-of。它不保證所有特徵已完整、無洩漏或已知發布時間。不得把當日 OHLC、r、y_check、target_valid、label_mismatch 或事後 row_status 當成盤前特徵。

本工具不建立交易日、不做 shift、不補值、不標準化、不自動合併不同快照，也沒有官方 50 檔清單。歷史休市可能根本沒有列，日期稽核不能單獨辨識休市或個股停牌。全市場交易日曆與停牌名單留待第 4 步。

## 自訂休市例外

```csv
date,reason,source
2026-10-23,颱風休市,使用者確認
```

以 `--closed-dates closed_dates.csv` 加入其他經確認日期。預設保留 10/23 的使用者確認。這不是官方日曆驗證。

## 已執行的範例

本次新版 1101(1).csv：2020-01-02–2026-08-31，共 1,617 列，1,617 筆有效答案，標籤不一致 0 筆。
新版 global_data(1).csv：2020-01-03–2026-08-31，共 1,506 列。
個股有而全球沒有的日期 112 個；全球有而個股沒有的日期 1 個。不可直接認定這些全是休市，也不可 inner join 後悄悄刪掉。
兩個新版樣本原始欄位沒有空值或 -1，故另用合成測試覆蓋缺值情境。sample_output 是這次真實執行的結果，不是模擬成效。

## 驗證

```bash
python -m unittest -v test_clean_data.py
```

涵蓋日期衝突與精確重複、休市與未來占位、錯誤 OHLC/無限值、平盤標籤、負值歧義。測試環境：Python 3、pandas 2.2.3、numpy 2.3.5。其他版本未逐一測試。

程式依據 pandas 官方數值轉換文件：https://pandas.pydata.org/docs/reference/api/pandas.to_numeric.html

下一步請閱讀 alignment_rules.md，先驗證各來源日期語義再合併特徵。
