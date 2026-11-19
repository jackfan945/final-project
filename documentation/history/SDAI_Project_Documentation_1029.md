# SDAI Financial Prediction：資料處理進度與操作文件

版本：v1.0  
更新日期：2026-10-29（Asia/Taipei）  
適用專案：`C:\Users\User\Desktop\NTU\115-1\HTML\final-project`

## 1. 目前做到哪裡

目前工作集中在原始資料接合與第 1–3 步清理。Python 清理程式已建立並在提供的歷史範例執行；歷史/近期接合及一鍵執行程式已在對話中提供。尚未完成特徵日期對齊、模型訓練與回測。

| 項目 | 狀態與證據 |
|---|---|
| 欄位意義與資料初步檢查 | 已完成兩組個股/全球範例的檢查 |
| 第 1–3 步 `clean_data.py` | 已提供；亦已檢查使用者後續上傳版本的路徑參數與輸出設定 |
| 歷史範例清理 | 已在助理環境執行，結果見第 8 節 |
| 清理異常情境測試 | 4 組通過，見第 8 節 |
| `merge_data.py` | 已提供程式碼與符合使用者資料夾的路徑調整；未取得最新本機程式供逐行核對 |
| `run_pipeline.py` | 已提供選用程式碼；是否已建立並完成本機執行尚未確認 |
| Windows Python 環境 | 已確認命令指向 MSYS2 UCRT64 Python；已提供套件安裝方式，未收到成功版本輸出 |
| 全股票本機合併與清理 | 尚未收到完整成功日誌，不視為已驗證 |
| 第 4 步日期對齊 | 已整理規則，實作與來源日期比對待完成 |
| 特徵建立、時間切分、訓練與評估 | 尚未執行 |

「已提供程式」與「使用者電腦已成功跑完」是不同的進度。本文件不把範例測試當成全股票資料已通過的證據。

## 2. 研究任務與資料定義

目標是預測指定股票在目標交易日的收盤價是否高於開盤價。資料中的同日標籤為：

```python
r = adj_close / adj_open - 1
y_check = int(adj_close > adj_open)
```

平盤時 y=0。官方得分依先前正式規則摘要使用 `(2 * prediction - 1) * r`，所以後續不能只看分類準確率。正式規則仍以課程原文件為準。

每檔股票有兩段輸入：

| 類別 | 內容 | 原始檔範例 |
|---|---|---|
| history | 2026 年 9 月以前 | `1101.csv` |
| lastest | 2026 年 9 月起的近期資料 | `1101.csv` |
| 全球 history | 全球市場歷史資料 | `global_data.csv` |
| 全球 lastest | 全球市場近期資料 | `global_data.csv` |

目前沿用使用者實際資料夾拼字 `lastest`，不要只在程式裡改成 `latest` 而沒有同步移動資料夾。

原始資料欄位：個股包含還原 OHLC、成交筆數/金額/股數、外資持股比率、四類法人買賣超、RSI/SMA/MACD/ATR/布林通道及 y。全球包含 `^VIX`、`^IXIC`、`^GSPC`、`^TWII`、`^KS11`、`TX_OI`。

`TX_OI` 目前有數值線索支持「外資臺股期貨未平倉多空淨口數」解釋，但身份別、合約月份範圍與日期是否預先位移仍待提供者確認。不要將它寫成已完全驗證的欄位定義。

## 3. 本機資料夾配置

專案根目錄：

```text
C:\Users\User\Desktop\NTU\115-1\HTML\final-project
```

相對於根目錄，各檔案位置如下。表中的 `其他股票.csv` 是位置說明，實際請使用股票代碼檔名，例如 `2330.csv`。

| 相對路徑 | 用途 |
|---|---|
| `merge_data.py` | 批次接合全部歷史與近期 CSV |
| `clean_data.py` | 清理合併檔並輸出品質檢查 |
| `run_pipeline.py` | 選用：依序呼叫 merge 與 clean |
| `data/history/market/1101.csv` | 個股歷史輸入 |
| `data/history/market/其他股票.csv` | 其餘個股歷史輸入 |
| `data/history/global/global_data.csv` | 全球歷史輸入 |
| `data/lastest/market/1101.csv` | 個股近期輸入 |
| `data/lastest/market/其他股票.csv` | 其餘個股近期輸入 |
| `data/lastest/global/global_data.csv` | 全球近期輸入 |
| `data/merged/1101.csv` | 合併個股輸出，由程式產生 |
| `data/merged/global_data.csv` | 合併全球輸出，由程式產生 |
| `data/cleaned/run_01/` | 手動清理指令的結果位置 |
| `outputs/run_時間戳記/` | 先前選用 pipeline 程式的結果位置 |

合併後市場檔與全球檔集中放在 `merged` 根目錄，沒有再分 market/global。`clean_data.py` 只把數字檔名視為股票，所以全球檔不會被當成一檔股票重複清理。

## 4. 環境設定與已遇到的錯誤

PowerShell 的 `python` 實際指向：

```text
C:\msys64\ucrt64\bin\python.exe
```

曾遇到：

1. `ModuleNotFoundError: No module named 'pandas'`：這個 Python 缺少 pandas。
2. `python -m pip install ...` 回報 `No module named pip`：同一環境也未提供 pip。

目前採用 MSYS2 套件管理方式。在 Windows 開始選單開啟 **MSYS2 UCRT64**，執行：

```bash
pacman -S mingw-w64-ucrt-x86_64-python-pandas mingw-w64-ucrt-x86_64-python-numpy
```

安裝後回到 PowerShell 確認：

```powershell
python -c "import sys, pandas, numpy; print(sys.executable); print(pandas.__version__); print(numpy.__version__)"
```

確認匯入成功並記錄實際版本。先前範例測試版本是 pandas 2.2.3 / numpy 2.3.5；MSYS2 安裝版本可能不同，尚未在使用者本機逐一驗證。原套件的 requirements.txt 是給 pip 環境使用的需求列表，不表示目前 MSYS2 環境必須再執行一次 pip。

參考官方套件頁：[MSYS2 UCRT64 pandas](https://packages.msys2.org/packages/mingw-w64-ucrt-x86_64-python-pandas)。

## 5. 歷史與近期資料如何合併

### 5.1 路徑設定

`merge_data.py` 放在專案根目錄，開頭使用：

```python
BASE_DIR = Path(__file__).resolve().parent
HISTORY_DIR = BASE_DIR / "data" / "history"
LATEST_DIR = BASE_DIR / "data" / "lastest"
OUTPUT_DIR = BASE_DIR / "data" / "merged"
```

`BASE_DIR` 是程式本身所在資料夾。`Path` 的 `/` 用來組合路徑。因輸入有子資料夾，須使用已在對話提供的 `collect_files(root)`：讀取 `root/market/*.csv` 並加入 `root/global/global_data.csv`。

`main()` 的檔案蒐集應為：

```python
history_files = collect_files(HISTORY_DIR)
latest_files = collect_files(LATEST_DIR)
```

若仍是 `HISTORY_DIR.glob("*.csv")`，將找不到 market/global 子資料夾中的資料。

### 5.2 現行接合政策

接合使用 pandas concat 將不同日期上下串接；不是將不同特徵左右合併的日期對齊。

| 情況 | 已提供合併程式的處理 |
|---|---|
| 兩段日期不重疊 | 接合並排序 |
| 重疊日期數值相同 | 留一筆；NaN 對 NaN 視為相同 |
| 舊列全部是 -1/缺值，新列已有內容 | 採新列並印出訊息；新列仍須經清理驗證 |
| 新列全部是 -1/缺值，舊列已有內容 | 保留舊列 |
| 同日兩份內容不同且不屬上述情況 | 停止並列出股票/日期，供人工確認 |
| 單一輸入檔同日有不同內容 | 停止 |
| history 與 lastest 檔名未完整配對 | 停止 |
| merged 有本次未包含的舊 CSV | 停止，避免下一步誤讀殘留檔 |

只需執行一次，程式會 loop over 全部股票及全球資料。原始 history/lastest 不會被修改；merged 中同名檔案每次重寫。

全流程目前不是多檔交易式寫入：雖然內容檢查完成後才開始輸出，磁碟錯誤等仍可能造成部分寫入。失敗時應排除原因後重新完成整次合併，再跑清理。

### 5.3 每日下載的前提

若下載的是「9 月至今完整近期檔」，每天用新下載檔替換 lastest 即可。若下載只包含「新增一天」，必須改成保留每日增量或累積接合流程；直接覆蓋會遺失先前近期資料。目前採完整近期檔假設，仍需確認下載機制。

## 6. 第 1–3 步清理政策

### 6.1 檔案與型別稽核

檢查必要欄位、日期與數值，按股票/日期排序，記錄輸入 SHA-256、來源檔名與 CSV 行號。數字型股票代碼以字串保留。額外欄位記錄於 audit；尚未對其內容做一般清理。

完全相同重複列移除；同日衝突與無效日期列隔離到 quarantine。合併程式通常會更早攔截同日衝突，清理程式仍保留防線。

來源行號目前指 merged CSV 的行號，不能直接追溯成原 history/lastest 的行號；merged 的雜湊也不是原始兩段檔案的雜湊。完整原始版本追蹤可作後續強化。

### 6.2 缺值與負值

| 欄位 | 政策 |
|---|---|
| OHLC、均線、布林價格、指數水準 | -1 轉缺值；非正值列異常並轉缺值 |
| 成交筆數/金額/股數、ATR | -1 轉缺值；其他負值轉缺值，0 保留 |
| 外資持股比率、RSI | -1 轉缺值；範圍須為 0–100 |
| y | -1 轉缺值；其他有效標籤限 0/1 |
| 法人淨買賣、MACD、TX_OI | 其他負值保留；孤立 -1 預設待核對並暫設 NaN |
| 全部必要數值欄皆為 -1 | 標記整列占位，轉為缺值 |

`--signed-minus-one review` 是預設政策；可選 keep/missing，但需先有資料提供者定義。預設 review 的 NaN 是「暫不採用該格」而非已證明它原本缺值。原值可在 issues 中查回。

不做補值、縮尾、標準化或自動刪除大額交易，不把所有負值都當錯誤。

### 6.3 價格與標籤核對

有效 OHLC 需皆為正且完整，滿足 low ≤ open/close ≤ high。價格關係容許微小浮點誤差。僅在有效 OHLC 時計算 r 與 y_check；標籤比較使用嚴格 close > open。

有效原始 y 不覆寫；若與 y_check 不同，記錄 label_mismatch 並排除有效答案。

`target_valid=True` 的必要條件：

- OHLC 合理且完整。
- y 為 0/1 且與同日方向一致。
- 不在已知台灣休市例外。
- 日期未超過 as-of。

這個旗標僅表示答案可用，不代表特徵已完整或時間對齊正確。布林通道順序異常另記 issues，目前不自動使整個 target 失效。

### 6.4 休市與尚未發生的答案

2026-10-23 按使用者確認列為颱風休市，尚未獨立查核。個股列保留、target_valid=False；不因台灣休市刪除全球資料。程式沒有完整交易日曆或個股停牌表，也不會自動補出不存在的日期。

`--as-of` 是允許納入歷史答案的最後已完成交易日。之後的列保留，標記 after_as_of，不列入有效答案。它不會重建當時資料快照，也不限制讀入檔案的版本時間。

## 7. 操作方式與結果位置

### 7.1 手動執行兩步

先在 PowerShell 進入專案：

```powershell
Set-Location "C:\Users\User\Desktop\NTU\115-1\HTML\final-project"
python merge_data.py
```

只有在合併成功後才執行：

```powershell
python clean_data.py --stock-dir "data/merged" --global-file "data/merged/global_data.csv" --output-dir "data/cleaned/run_01" --as-of 2026-10-28
```

此處日期是範例。請改成這次資料已完成且允許當成歷史答案的最後日期。每次輸出使用新資料夾，例如 run_02，因 clean_data.py 拒絕寫入非空輸出資料夾。

clean_data.py 本身不必硬編碼 Windows 絕對路徑；這些輸入由命令列參數提供。相對路徑以目前 PowerShell 工作目錄為基準，因此執行前須確認位置。

### 7.2 選用一鍵 pipeline

先前提供的 run_pipeline.py 使用 sys.executable 與 subprocess，依序呼叫 merge、clean；check=True 讓合併失敗時停止，不繼續清理。執行：

```powershell
python run_pipeline.py
```

該版本需在程式中調整 AS_OF，輸出使用根目錄下 `outputs/run_時間戳記/`。它與上述手動命令的 `data/cleaned/run_01/` 是不同設定，查結果時要看實際採用的入口。

一鍵 pipeline 代表啟動一次後批次執行，不代表已設定每日排程或自動下載。目前也沒有定時執行任務。

### 7.3 清理輸出字典

| 檔名 | 內容 |
|---|---|
| stocks_clean.csv | 所有保留股票列組成長表，以 stock_id、date 識別 |
| stocks_valid_targets.csv | 目前符合有效答案條件的歷史列 |
| stocks_excluded_targets.csv | 無有效答案、休市、未來或其他條件不符列 |
| global_clean.csv | 獨立的全球清理表，尚未做跨市場時間對齊 |
| issues.csv | 異常代碼、欄位、原值、來源檔與行號 |
| quarantine.csv | 不合法日期與同日衝突列 |
| date_coverage.csv | 個股日期與全球日期聯集及覆蓋計數 |
| audit.json | 輸入統計、雜湊、參數、版本與整體檢查結果 |

stocks_clean 內的 r、y_check、target_valid、label_mismatch、row_status 等是答案/稽核資料，不能直接丟進當日盤前特徵。stocks_valid_targets 也還不是 model-ready X。

## 8. 已驗證的範例結果

下列來自先前實際產出的 sample_output/audit.json；只涵蓋歷史樣本，不包含全股票或兩段接合後的完整本機資料。

| 指標 | 結果 |
|---|---:|
| 歷史個股列數 | 1,617 |
| 個股期間 | 2020-01-02–2026-08-31 |
| 有效答案列數 | 1,617 |
| label_mismatch | 0 |
| 全球列數 | 1,506 |
| 全球期間 | 2020-01-03–2026-08-31 |
| 個股日期有、全球日期沒有 | 112 個日期 |
| 全球日期有、個股日期沒有 | 1 個日期 |
| issues 筆數 | 0 |

這兩份歷史範例沒有空值或 -1。因此另以合成資料測試：精確重複與衝突日期、無效日期、休市與未來占位、OHLC 異常、無限值、平盤標籤，以及 signed -1 歧義與台灣休市時全球列保留。4 組測試通過。

日期差異不能直接解讀為「全部是休市」，也不能直接 inner join 後丟掉。缺漏原因與是否曾取共同交易日仍待確認。

## 9. 日期對齊：已有規則、尚待驗證

預測 t 日盤中方向，研究建議於 08:30 台灣時間凍結輸入，09:00 前提交。08:30 是操作選擇。資訊應滿足 published_at ≤ cutoff_at；實際運作還需 downloaded_at ≤ cutoff_at。資料修訂與還原價格版本也需記錄。

| 特徵 | 對齊原則 | 仍待確認 |
|---|---|---|
| 個股 OHLC/成交/技術指標 | 使用截止前最後已完成且已發布的台股日資料 | 指標算法、盤後交易範圍、還原版本 |
| 個股法人買賣超 | 次一台股交易日盤前取已發布版本 | 課程檔是否使用含鉅額版本及更新延遲 |
| 外資持股比率 | 使用已發布的前期版本 | 課程來源與持股資料版本 |
| ^TWII | 最近已完成的台股日資料 | CSV 是否已位移 |
| ^KS11 | 最近已完成的韓國交易日 | 韓國日曆、日期是否已映射 |
| ^IXIC/^GSPC | 盤前最近完成的美國交易時段 | CSV 是否已對齊台灣日期；假日與夏令時間 |
| ^VIX | 截止前已發布與取得的日資料 | 供應商 close 定義與發布延遲 |
| TX_OI | 若為外資日盤 OI，取截止前已發布日盤統計 | 精確欄義、合約範圍、是否已 shift |
| y、當日 r | 當日結果，只供答案與評分 | 不可作當日輸入 |

先前查得 TWSE 個股三大法人買賣超資料商品產製約 18:00/20:00，外資持股約 17:00/21:30；這是特定官方商品規格，不保證課程 CSV 同步。期交所 2021 函文列日盤未平倉約 15:00 後，夜盤交易統計約翌日 06:00 後；不能把夜盤交易口數當成新的最終日盤 OI。

不要對 global_data 整張表統一 shift(1)。應逐市場比對 CSV 日期與實際來源日，再用可用時間合併。台灣休市時，其他國家可能仍交易。美股報酬先在自身有效交易序列計算，再映射到台股目標日，避免補值製造假的零報酬。

下一步驗證：各市場選 5–10 個日期，涵蓋週一、各國假日與夏冬令交界，比對原始收盤數值；向助教確認 shift、forward fill、共同日期合併與還原方式。確認後才實作第 4 步。

## 10. 接下來的工作順序

1. 確認本機 pandas/numpy 匯入成功並記錄版本。
2. 確認 merge_data.py 已套用 market/global 子資料夾讀取與 lastest 拼字，完成全股票合併。
3. 執行清理，檢視 audit.json、issues.csv、date_coverage.csv、隔離列及排除原因。
4. 確認每個股票代碼都有資料；引入官方指定股票清單，避免把檔名配對成功當成股票池完整。
5. 取得全球日期語義與 TX_OI 定義，建立交易日曆、source_date、available_at 與發布時間假設。
6. 建立已對齊的歷史特徵；按日期切分訓練/驗證/測試。
7. 僅用訓練期估計補值與標準化，完成基準模型與正式模型比較。

每天先備份下載快照再替換近期檔，執行合併、清理並保存當次輸出。長期原始快照自動備份與下載目前尚未實作。

## 11. 參考資料與交付紀錄

程式狀態依據：使用者上傳的 clean_data.py、先前提供的 merge_data.py/collect_files/run_pipeline 對話程式，以及 SDAI_Data_Cleaning.zip 中的 sample_output/audit.json、README、alignment_rules.md。merge/pipeline 最新本機檔尚未上傳核對。

以下為先前在 2026-10-29 查得的來源；本文件整理既有研究紀錄，沒有新增逐筆歷史行情驗證。

- [TWSE 交易時段與服務](https://www.twse.com.tw/zh/about/company/service.html)
- [TWSE 個股三大法人買賣超檔](https://eshop.twse.com.tw/zh/product/detail/c4c87ac184e44896a05fcab5a9d544ec)
- [TWSE 外資持股統計資料商品](https://eshop.twse.com.tw/zh/product/detail/fc2ca33908244644b066e0f12cb8efe5)
- [KRX 交易時段](https://global.krx.co.kr/contents/GLB/06/0602/0602020204/GLB0602020204T1.jsp)
- [NYSE 交易資訊](https://www.nyse.com/trade/trading-information)
- [Cboe 2021 VIX 傳送終點變更公告](https://cdn.cboe.com/resources/release_notes/2021/CSMI_VIX_End_Time_Change.pdf)
- [期交所 2021 年交易資訊發布規則函文](https://www.taifex.com.tw/file/taifex/event/cht/newrule2021q4/file/台期交字第1100201981函-交易面法規.pdf)
- [期交所夜盤三大法人日期歸屬](https://www.taifex.com.tw/cht/3/futContractsDateAh)
- [期交所日盤各期貨契約三大法人](https://www.taifex.com.tw/cht/3/futContractsDate)

本文件是目前狀態與操作說明；新增資料來源、修正清理政策或完成日期對齊後，應更新版本、日期、參數與驗證紀錄。
