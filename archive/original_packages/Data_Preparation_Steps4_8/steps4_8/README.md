# 第 4–8 步：日期對齊、特徵、切分與預處理

版本：2026-10-30。接續既有 merge_data.py → clean_data.py。只需要 pandas、numpy；Python 3.10+。使用系統時區資料，Windows 若缺少時區資料，請安裝相同 Python 環境的 tzdata（MSYS2 可查對應 python-tzdata 套件）。

## 一、放在哪裡與如何執行

將本資料夾中的 prepare_data.py、alignment_config.json 放在：

`C:\Users\User\Desktop\NTU\115-1\HTML\final-project`

測試檔可一起放在同一位置。原 clean_data.py 不需修改。先完成合併和清理，然後在專案根目錄的 PowerShell 執行：

```powershell
python prepare_data.py --clean-dir "data/cleaned/run_01" --output-dir "data/prepared/run_01"
```

把 clean-dir 改成你實際完成清理的資料夾。若使用舊 run_pipeline.py，清理輸出可能在 outputs/run_時間戳記，而不是 data/cleaned。輸出資料夾必須不存在或為空。

預設 train 為 <=2024-12-31，validation 為 2025，test 為 2026-01-01–2026-09-30。這是可執行的初始開發切分，不表示這段 test 從未被研究者看過，也不是直接等同官方 6–9 月 84 日。

可指定切分：

```powershell
python prepare_data.py --clean-dir "data/cleaned/run_01" --output-dir "data/prepared/run_02" --train-end 2024-12-31 --validation-end 2026-05-31 --test-end 2026-09-30
```

此例 validation 為 2025-01-01–2026-05-31，test 為 2026-06-01–09-30。依實驗計畫選一組並固定，不要因 test 表現不好而反覆移動切分。

## 二、關於「已確認」和「尚未確認」的時間規則

先前查得的是市場交易/官方發布時間，並未確認課程 CSV 的日期是否已做 shift。程式不能由欄名推導這件事。因此預設使用保守假設並寫進 audit.json，不宣稱已還原歷史實際取得時間：

| 來源 | 預設假設可用時間（台灣時間） | 盤前效果 |
|---|---|---|
| 個股全部特徵 | CSV 來源日期當日 23:59 | 至少落後一個台股交易日；晚間法人/持股也納入 |
| ^TWII、^KS11、TX_OI | CSV 日期當日 23:59 | 不用同列日期當日盤後結果預測當天 |
| ^VIX、^IXIC、^GSPC | CSV 日期下一日 08:00 | 當 CSV 為美國原始日期時，使用隔夜資料；若已映射台灣日期，則額外保守落後一天 |

23:59、08:00 是研究流程的可用時間假設，不是官方保證的供應商發布時間。這套保守規則適用於「原始市場日或已落後映射的台灣日期」兩種常見情境，不能保證任意未知加工/日期錯誤都無洩漏。未知歷史還原價修訂也無法靠 shift 消除。

alignment_config.json 中，美股三欄各自可選：

| mode | 計算 |
|---|---|
| conservative_next_morning | 預設：標示日期下一日台灣 08:00 |
| source_market_date | 確認為美國本地交易日後：該日紐約 17:30，轉 UTC；自動處理夏冬令。17:30 是留延遲緩衝，非官方 close 時刻 |
| taiwan_aligned_date | 確認已映射為台灣預測日期、且 08:00 可取得後：標示日期台灣 08:00 |
| same_day_evening | 標示日期台灣 23:59；台韓/OI 預設 |

美股 source_market_date 需要 America/New_York 時區資料。不需先安裝 sklearn。未確認課程日期加工前，保留預設即可先做保守研究；要採用更及時美股訊號，需先完成原始日線比對。

所有來源逐筆向後查找 available_at <= cutoff_at，保留 source_date 與 available_at。不得拿當日 y/r 或清理狀態當作 X。

## 三、第 4、5 步：交易日與長表

- 讀取 stocks_clean.csv 與 global_clean.csv，不使用 stocks_valid_targets.csv 當唯一來源，避免把尚無答案的預測日刪掉。
- 檢查主鍵唯一；保留全部輸入股票並建立 stock_id × target_date 長表。
- 預設交易日從任一股票 OHLC 合理的日期聯集推得，去除使用者確認的 2026-10-23；這不是官方交易日曆。
- 每檔先重排到共同交易日，再算窗口。某股票在市場開市日缺一列，不會悄悄把前兩天當昨天。
- 不推定週一至週五全開市，不從全球日期交集刪除台股目標。
- 可提供正式 Taiwan sessions CSV：`--calendar "tw_sessions.csv"`，檔案含 date 欄且只列開市日。官方日曆仍可能有臨時颱風更新，請同步維護。
- 可提供評估/預測股票清單：`--stock-list "official_stocks.csv"`，欄名 stock_id。輸出 X 仍按日期與代碼排序，官方提交格式與順序需在後續提交程式處理。
- 跨股票特徵一律使用清理輸入的全部股票池計算；即使 stock-list 只評估 50 檔，排名仍以全輸入池為母體。若要比較不同股票池，請使用對應清理輸入分別執行。
- 最多延用 10 個日曆天的來源資料，超過後相關數值特徵設缺值；來源日與 age 仍保留。此門檻可由 max_age_days 修改。

## 四、第 6 步：特徵公式

下列 s 為目標日 cutoff 前已可用的台股來源日；窗口以市場 sessions 計數，含 s。所有計算均向後看，無 centered rolling。提供的技術指標保留原始算法，不推定 RSI/ATR/MACD 參數。

| 特徵名稱 | 公式／意義 |
|---|---|
| x_intraday | C_s/O_s - 1 |
| x_range | (H_s-L_s)/C_s |
| x_body | (C_s-O_s)/(H_s-L_s)；保留正負 |
| x_close_location | (C_s-L_s)/(H_s-L_s) |
| x_gap | O_s/C_(s-1)-1 |
| x_return_1/5/20/60 | C_s/C_(s-k)-1 |
| x_volatility_5/20/60 | 窗口內 close-to-close 報酬標準差，ddof=0 |
| x_log_volume/amount/trades | log(1+股數/金額/筆數) |
| x_relative_volume/amount/trades_20 | 本期數值／含本期的 20 期平均 |
| x_average_trade_shares/amount | 股數／筆數；金額／筆數 |
| x_foreign_holding | 外資持股比率原值（百分比數值） |
| x_foreign_holding_change | 與前市場 session 比率差，百分點 |
| x_foreign/trust/dealer/hedge_flow_ratio | 該法人淨買股數／成交股數 |
| 同名 flow_ratio_5/20 | 窗口累積淨買股數／窗口累積成交股數 |
| x_rsi | 原始 RSI |
| x_sma_distance | C_s/SMA_s - 1 |
| x_macd_relative | MACD_s/C_s |
| x_atr_relative | ATR_s/C_s |
| x_band_position | (C_s-lower_s)/(upper_s-lower_s) |
| x_band_width | (upper_s-lower_s)/mid_s |
| x_return_5_rank / x_relative_volume_20_rank | 同來源日股票池有效值的百分位排名，並列取平均名次 |
| x_pool_mean_intraday | 同來源日池內有效日內報酬平均 |
| x_pool_up_fraction | 同來源日池內有效日內報酬>0 比例，平盤計入分母 |
| x_stock_age_days | cutoff 與來源 available_at 的日曆天差 |
| x_vix/nasdaq/sp500/twii/kospi/tx_oi_level | 截止前最新可用原值 |
| 全球 observed_return | 當筆／前筆可觀測有效值 - 1；不保證是單日報酬 |
| 全球 observed_gap_days | 兩筆可觀測有效來源日期相距日曆天數 |
| x_tx_oi_change | 最新與前筆可觀測 OI 差，保留正負，不用百分比 |
| 全球 age_days | cutoff 與已選可用時間的日曆天差 |

分母為 0 → 缺值；無限值 → 缺值；窗口要求完整期數，早期不足就缺值，不倒填。全球原表日期缺漏，因此 observed_return 必須搭配 observed_gap_days；不靠 forward fill 製造零報酬。

## 五、第 7 步：切分與訓練期預處理

同一 target_date 的股票同屬一個 split。只有 target_valid 且 y/r 可用的列納入 train/validation/test 模型資料；其餘列在 aligned_raw 與排除紀錄仍保留。未補造標籤。

只從 train 列：

1. 移除 train 全缺值特徵，記錄名稱。
2. 計算每欄中位數，填補數值缺值。
3. 用填補後 train 計算 mean、std（ddof=0），常數 std 設 1。
4. 對每個保留特徵加上 __missing 指示欄。

所有 split 使用同一份 train 參數，寫在 preprocessor.json。tree 版本保留填補後原尺度；scaled 版本套 (x-mean)/std，缺值指示仍為 0/1。股票代碼與日期是 keys，沒有混進數值 X；後續模型若需股票 one-hot，應在訓練 pipeline 加入。

每一折時間驗證需指定新的 train/validation/test 邊界，輸出獨立資料夾並重新 fit。這份程式不自動選最佳切分、不調模型參數，也不實作每週模型重訓。

## 六、第 8 步：輸出與驗證

| 檔案 | 用途 |
|---|---|
| aligned_raw.csv | 主表：特徵、來源日期、可用時間、答案與 split；供稽核，不能整表餵模型 |
| train/validation/test/predict_X_tree.csv | keys + train 中位數補值的原尺度 X + 缺值指示 |
| 對應 _X_scaled.csv | keys + train mean/std 標準化 X + 缺值指示 |
| 對應 _targets.csv | keys + y/r/target_valid，與各自 X 列順序一致 |
| preprocessor.json | 特徵順序、train 全缺值移除欄、中位數/均值/標準差、設定 |
| coverage.csv | 每目標日列數與有效答案數；股票清單未知時不能據此宣稱官方 50 檔完整 |
| feature_missingness.csv | 全期間描述性缺值率；沒有用來選特徵/改門檻 |
| excluded_or_unassigned.csv | 無有效答案或不在設定切分中的列；predict 可能也出現在此檔，仍正常產生 X |
| audit.json | 樣本數、假設、參數、來源檔雜湊、版本與股票池 |

程式自動檢查 key 唯一、每個來源可用時間不超 cutoff、最終模型 X 全為有限值。各 X/targets 以 keys 對應；不要把 key 欄當數值特徵，也不要跨 split 洗牌重切。

附 8 組測試：當日結果隔離、未來值修改不影響過去、全資料與截斷資料計算一致、改答案不改 X、train 補值參數凍結、個股缺日不跳過、休市目標攔截/全球全缺，以及夏冬令轉換。

```powershell
python -m unittest -v test_prepare_data.py
```

這些測試驗證程式依設定遵守時間順序；不能驗證未知供應商日期語義或事後調整價格版本。

## 七、每日預測資料（使用已凍結參數）

更新合併及清理資料後，提供實際開市的目標日，並沿用原 train fit 的 preprocessor.json：

```powershell
python prepare_data.py --clean-dir "data/cleaned/run_02" --output-dir "data/prepared/predict_20261030" --predict-date 2026-10-30 --preprocessor "data/prepared/run_01/preprocessor.json"
```

predict-date 也可重複指定。明列為 predict 的日期不納入 fit，即使收盤後標籤已存在。未提供 preprocessor 會重新依 train-end 訓練前處理；實際部署建議固定參數。程式不猜未來哪天開市；目標日是否為正式 session 由呼叫者/官方日曆確認，已知 10/23 會拒絕。

輸出 predict_X_* 可交給後續模型推論，尚不包含模型或官方 0/1 提交 CSV。predictions 本身不會刪掉未知標籤股票。資料過舊時變缺值並使用 train 補值，有 age 與 missing 指標；不能把完成輸出當成資料新鮮度已通過。

## 八、已跑的真實範例與限制

使用先前 sample_output（僅 1101，2020–2026/08/31）與預設切分：train 1,216，validation 242，test 159，predict 0；保留 69 個數值特徵，另加 69 個缺值指示。此結果不代表全股票/實際預測成效。

沒有提供官方完整日曆、50 檔名單、逐版本發布/下載時間，故預設採上述可重現假設；美股更及時模式、公司行動還原、TX_OI 精確範圍仍需資料來源確認。使用者確認的 10/23 休市保留，不自行推翻。

官方規則來源（先前研究，2026-10-30 再核對部分頁面）：

- [TWSE 個股法人檔，18:00/20:00](https://eshop.twse.com.tw/zh/product/detail/c4c87ac184e44896a05fcab5a9d544ec)
- [TWSE 持股資料，17:00/21:30](https://eshop.twse.com.tw/zh/product/detail/fc2ca33908244644b066e0f12cb8efe5)
- [NYSE 16:00 ET 收盤](https://www.nyse.com/trade/trading-information)
- [KRX 時段](https://global.krx.co.kr/contents/GLB/06/0602/0602020204/GLB0602020204T1.jsp)
- [Cboe 2021 VIX 終點公告](https://cdn.cboe.com/resources/release_notes/2021/CSMI_VIX_End_Time_Change.pdf)
- [期交所各期貨法人日表](https://www.taifex.com.tw/cht/3/futContractsDate)
- [期交所 2021 發布規則](https://www.taifex.com.tw/file/taifex/event/cht/newrule2021q4/file/台期交字第1100201981函-交易面法規.pdf)
