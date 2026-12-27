# MLP 異常回放

在本目錄以 Linux / WSL、Python 3.12、NumPy 2.5.5、Matplotlib 3.11.2 重跑。依賴同專案的舊研究與資料快照。請指定全新目錄，保留 results01 與 results02。

```bash
export OPENBLAS_NUM_THREADS=1
python3 run.py --output results03 --jobs 3
python3 analyze.py results03
python3 event_check.py results03
python3 validate.py results03
python3 ../research_plots_20261225.py results03
```

訓練可用 --resume 接續同一路徑的完整日檔，程式會檢查來源雜湊與版本。分析會在指定新目錄產生結果表。正式結果採 results02。第一輪在剛好五倍穩健尺度時，浮點比較可能把同一級擾動歸到門檻兩側。第二輪只在判斷門檻加上 1e−12 個尺度的容許差，第一輪程式存於 results01/run_archived.py。

- daily.csv 的 raw 為策略決策前的未截斷輸出，M5–M8 共用 M0 的原始值。K 為各自完成決策後的家數。seed_range 是取整後的最大最小家數差。
- stress_tests.csv 每列是一個特徵的一種擾動，M0–M8 都與各自無擾動的 K 比較。來源異常施加在盤前最近可用資料上。指數零值及缺值走既有回溯流程，TX_OI 零值保留並標記。台股四個摘要直接改動特徵，比例限制在 0–1。壓力測試的人工缺漏視為已知故障，即使回溯成功也會啟動備援。
- event.csv 的 input 只改當天測試輸入，history 只改訓練資料，both 改兩者。event_defenses.csv 針對實際事件的零值版本重算各組，固定排序。persistence.csv 只污染一列特徵，後續使用正常盤前輸入，以分離訓練污染效應。
- paired.csv 是各方法對原始 MLP 的 AR 同日分差。訓練與驗證不讀取現役 submission 的 K。138 個日期由歷史回放的 days 檔確認。未驗證真實公布時間。
