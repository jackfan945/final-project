# 日期數值比對重現

先下載官方參考表，再執行check.py（Python標準庫）：

```sh
curl -fL https://fred.stlouisfed.org/data/NASDAQCOM -o /private/tmp/NASDAQCOM.html
curl -fL https://fred.stlouisfed.org/data/VIXCLS -o /private/tmp/VIXCLS.html
python3 experiments/global_date_mapping_20261119/check.py
```

程式讀取合併市場資料與參考網頁中的#date|value格式，將reference.html寫到本目錄供本地稽核。完整參考網頁未隨Git提交，避免收錄不必要的第三方網頁內容。若FRED頁面格式或版本改變，重跑結果可能不同，先檢查解析數量，不要默認日期配對成功。

REPORT.md為查核結論，matches.csv與summary.json為當次結果。mismatch_diagnostics.json為後續診斷，非單日唯一來源日期保證。
