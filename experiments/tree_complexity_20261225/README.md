# 樹複雜度回放

在本目錄用 Linux / WSL、Python 3.12、g++、NumPy 2.5.5、Matplotlib 3.11.2 執行，圖表使用 Windows 微軟正黑體。需要同專案的 count_policy、tree_mlp_night、pairwise_ranking、top_k_analysis 研究及資料快照。

```bash
export OPENBLAS_NUM_THREADS=1
python3 run.py --output results02 --jobs 8
python3 analyze.py results02
python3 validate.py results02
python3 ../research_plots_20261225.py results02
```

請使用新輸出目錄。相同環境中斷後可在 run.py 的原指令加 --resume，先比對檔案雜湊後從未完成日期繼續。3 個代表日預檢與各日訓練都將 T0 與上一輪原始分數比較，絕對差須 ≤ 1e−11 且排序相同。分析時才引入實現報酬。舊 Top K 的讀取器會驗算 12/21–22 的輸入，但這兩天不參與估計。

## 引擎與結構紀錄

histogram.cpp 延伸自 pairwise_ranking_20261225/ ranking.cpp。單棵樹使用當輪固定梯度及曲率，先逐層求每個潛在節點的最佳合法分裂，再按可達葉中增益最高者保留分裂，直至葉上限或無合法正增益分裂。未保留路徑退回祖先。每輪的葉值更新只使用保留後的節點。這樣 T1 可以比 T0 多一層，仍至多四葉。T0/T6/T7 取同一軌跡的第 35/70/140 輪，T8/T9 取第 35/70 輪。

days/*.npz 的 scores 維度是 2 × 12 × 50，依 MSE、Pair，T0 至 T11，指定股票代碼升序。m0t0 至 m1t11 包含每輪 64 個整數。節點索引 j 從 1 開始，左右子節點分別為 2j、2j+1。前 32 欄的正值為分裂欄序號加一，後 32 欄記各葉樣本數。負值是停止原因。

- −1 達深度上限，優先於其他原因記錄。
- −2 有正增益分裂但已達葉上限。
- −3 節點筆數少於兩倍最低葉樣本數。
- −4 無合法正增益切分，包含落在同一箱或無法同時滿足兩側最低筆數。

structure.csv 含每日各組的實際深度、葉數、觸頂率、相對特徵與市場均值特徵的分裂次數及停止原因。分裂特徵順序依 daily_v3.old.FEATURES，前半為股票相對當日平均，後半為當日平均。原始資料、套件版本與分箱方式沿用成對排序研究。Top 5 同分以代碼升序決定，另以均分與 1,000 次隨機排序驗證。

## 輸出及檢定

summary.csv 內 mean 為日均淨報酬，total 為複利淨報酬，AR 則是固定每日原版 K 的日均競賽分數。相同金額多空各半，僅扣假設的比例成本。事後 Beta 和 Alpha 的市場代理為指定 50 檔等權日內報酬。paired.csv 以相同交易日的淨報酬相減。五日區塊抽樣 5,000 次，以重抽樣分差減去原始分差形成虛無分布，檢查絕對值雙尾 p 值。Holm 校正只適用全期 22 項對同家族 T0 的比較。selection.csv 按預先指定條件篩選，與顯著性分開呈現。散點圖為探索性分析，不能用橫截面相關推論因果。
