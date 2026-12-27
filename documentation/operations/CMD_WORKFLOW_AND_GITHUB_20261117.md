# CMD 每日操作與 GitHub 指令參考

適用 Windows「命令提示字元 CMD」，不是 PowerShell。以下每一行都是完整指令：**一次執行一行，確認成功後再執行下一步**；不使用 `^` 多行接續。

更新日期為 2026-12-14。目前建議使用 **深度 2 的梯度提升樹排序＋MLP 預測上漲家數 K（0～50 檔）**。以下以完整資料截至 12/11、預測 12/14 為例。

## 1. 進入專案

```cmd
cd /d "C:\Users\User\Desktop\NTU\115-1\HTML\final-project"
```

後續所有指令都從此目錄執行。使用 CMD 時不要輸入 PowerShell 的 `Set-Location`、`$py` 或 `& $py`。

## 2. 每次下載資料與範本

- 原始 ZIP 永久另存於 `data\snapshots\`，例如 `downloaded_20261117_0800_asof_20261116.zip`。下載日和最後已完成交易日分開記錄，不覆寫舊快照。
- 解壓後更新工作用的 `data\latest\market\股票代碼.csv` 及 `data\latest\global\global_data.csv`，不要意外多套一層 `data\latest\data\market\`。
- `data\history\` 為既有歷史輸入。若下載檔範圍或格式改變，先檢查，避免把不相同版本的歷史價格直接強制拼接。
- 官方每日範本存為 `templates\phase2\YYYY-MM-DD.csv`，例如 `2026-12-14.csv`。日期取自 CSV 表頭，不是檔名或輸出目錄名稱。
- 根目錄 `sample_submission.csv` 是 Phase 1 的 84 日期範本，不要拿來做單日 Phase 2 預測。

檢查每日範本表頭：

```cmd
.\.venv\Scripts\python.exe -c "import csv; f=open('templates/phase2/2026-12-14.csv',encoding='utf-8-sig'); print(next(csv.reader(f))); f.close()"
```

應顯示 `['id', '2026-12-14']`（ID 欄名仍以官方範本為準）。

## 3. 合併資料

```cmd
.\.venv\Scripts\python.exe merge_data.py
```

讀取 `data/history/`、`data/latest/`，更新 `data/merged/`。原始 ZIP 快照不受影響。若遇到歷史數值衝突，先確認修訂與資料版本，不要為了繼續跑而任意覆蓋衝突。

## 4. 清理與稽核

以下範例使用截至 **2026-12-11** 的完整有效資料；清理及預測均使用 tree_mlp_01 批次名稱，執行前須確認兩個輸出目錄尚不存在。

```cmd
.\.venv\Scripts\python.exe clean_data.py --stock-dir data/merged --global-file data/merged/global_data.csv --output-dir data/cleaned/2026-12-22_tree_mlp_01 --as-of 2026-12-22
```

查看上一個指令的結束碼（緊接執行）：

```cmd
echo %ERRORLEVEL%
```

0 通常表示程式成功結束；仍應查看 audit 與異常記錄。若清理指令報錯，不要繼續預測。

預測程式讀取 `data/merged/`，執行內建的有效價格與資料日期檢查。`clean_data.py` 的輸出供資料品質稽核使用；預測指令的 `--merged-dir` 仍指向 `data/merged/`。

## 5. 產生樹排序＋MLP 每日預測

以下以「資料截至 12/11、預測 12/14」為例：

```cmd
.venv\Scripts\python.exe experiments\up_count_workflows\forecast.py --merged-dir data/merged --as-of 2026-12-22 --date 2026-12-23 --template templates/phase2/2026-12-23.csv --output-dir submissions/phase2/2026-12-23/tree_mlp_01
```

提交檔：`submissions\phase2\2026-12-14\tree_mlp_01\submission.csv`。
同目錄另有 `audit.json` 與 `prediction_details.csv`。

每次執行需檢查並更新：

1. `--as-of`：最後已完成交易日，不能填尚未完成的目標日。
2. `--date` 與 `--template`：目標交易日與官方範本的 CSV 表頭日期須一致，且晚於 as-of。
3. `--output-dir`：新目錄；同一天重跑可將 `tree_mlp_01` 改為 `tree_mlp_02`，不覆寫前次結果。
4. 清理步驟的 `--as-of` 與新輸出目錄也一併更新。

檢查剛產生的 audit 與提交檔：

```cmd
type submissions\phase2\2026-12-14\tree_mlp_01\audit.json
```

```cmd
.\.venv\Scripts\python.exe -c "import csv; f=open('submissions/phase2/2026-12-14/tree_mlp_01/submission.csv',encoding='utf-8-sig'); r=list(csv.reader(f)); print('header:',r[0]); print('stocks:',len(r)-1); print('up:',sum(int(x[1]) for x in r[1:])); f.close()"
```

預期為正確目標日期、50 檔，且所有值為 0 或 1；MLP 預測上漲比例乘以 50 並四捨五入，得到 0～50 檔的 K；樹模型選出預測日內報酬最高的前 K 檔填 1。網站上傳後另保存該次分數，不能用之後重訓的預測取代原提交紀錄。

## 6. 常見 CMD／預測錯誤

| 情況 | 原因與處理 |
|---|---|
| `Set-Location` 無法辨識 | CMD 用 `cd /d` |
| 出現 `More?` | CMD 在等待接續行；本文件改用完整單行指令 |
| 缺少 `--stock-dir` 等參數 | 程式在參數接上前就執行；重貼完整的一整行 |
| `--merged-dir` 不是命令 | 參數被當作獨立命令；必須和 Python 程式在同一行 |
| `Daily template must contain one date strictly after --as-of` | 範本需單一目標日，且晚於資料截止日 |
| 輸出目錄已存在 | 改新目錄名稱，不刪除前次成果 |
| as-of 缺乏有效資料 | 確認下載、解壓、merge 成功，且截止日確實已完成並有有效價格 |

## 7. GitHub：首次設定

先在 GitHub 網站建立 **Private 空倉庫**，不要預先加入 README、license 或 `.gitignore`。
以下 URL 是先前使用的 `jackfan945/final-project`；若實際 owner/repo 不同，必須替換。

確認 Git 及排除規則：

```cmd
git --version
```

```cmd
type .gitignore
```

專案已新增 `.gitignore`，排除 `.venv`、原始資料、下載快照、大型中間檔及舊 joblib；保留原碼、報告、範本、JSON 模型及提交 CSV。不要再用整份新檔直接覆寫它。

**只有尚未初始化 Git 時**執行：

```cmd
git init -b main
```

**若尚未設定提交者身分**，設定專案自己的姓名與 email（改成你的資訊）：

```cmd
git config user.name "Your Name"
```

```cmd
git config user.email "your_email@example.com"
```

這兩項是 commit 作者，不是 GitHub 登入帳號。

本專案保存 SHA-256，建議在初次加入檔案前，為此 repo 關閉自動換行轉換：

```cmd
git config core.autocrlf false
```

這個指令本身不重寫工作檔。若檔案已提交、已有 `.gitattributes` 或先前已被轉換，改設定不能自動復原原始位元組；先保留提交 CSV 與資料快照，勿為了消除警告批次轉換。

```cmd
git add .
```

```cmd
git status --short
```

檢查暫存清單後再 commit：

```cmd
git commit -m "Add project code, reports, and prediction records"
```

檢查遠端：

```cmd
git remote -v
```

**沒有 origin 才用 add**：

```cmd
git remote add origin https://github.com/jackfan945/final-project.git
```

**已有 origin 但 URL 錯誤才用 set-url**：

```cmd
git remote set-url origin https://github.com/jackfan945/final-project.git
```

```cmd
git push -u origin main
```

若出現 `Repository not found`：用瀏覽器登入有權限的帳號確認該倉庫存在，從倉庫的 Code → HTTPS 複製 URL；網址正確仍失敗時，檢查 Git 快取的登入帳號與倉庫權限。私有倉庫也可能因無權限而顯示 not found。

## 8. 隊友與後續協作

倉庫擁有者先在 Settings → Collaborators 邀請隊友；隊友接受後，在想存專案的上層目錄執行：

```cmd
git clone -c core.autocrlf=false https://github.com/jackfan945/final-project.git
```

```cmd
cd final-project
```

```cmd
py -3 -m venv .venv
```

```cmd
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

原始資料 ZIP 透過隊伍共用雲端取得，再建立相同的 data/history、data/latest 結構。GitHub 不包含 .gitignore 排除的資料。需要執行早期四模型套件時，才另外安裝該套件自己的 requirements。

開始新工作（先處理完既有未提交修改）：

```cmd
git switch main
```

```cmd
git pull --ff-only origin main
```

```cmd
git switch -c feature/your-change
```

修改完成後：

```cmd
git add .
```

```cmd
git status --short
```

```cmd
git commit -m "Describe the change"
```

```cmd
git push -u origin feature/your-change
```

到 GitHub 開 Pull Request，讓隊友檢查後合併。每項工作換新的分支名稱。

## 9. 參考與範圍

- 本文件使用單行 CMD 指令；建立文件並沒有代你初始化 Git、推送 GitHub、更新資料或重新訓練模型。
- `data/snapshots` 等被忽略的空目錄不會隨 clone 出現，需要自行建立。
- 舊報告與實驗仍可能記錄搬移前的範本／文件路徑，屬歷史紀錄；新操作以本文件位置為準。
- [GitHub：既有專案上傳](https://docs.github.com/en/migrations/importing-source-code/using-the-command-line-to-import-source-code/adding-locally-hosted-code-to-github?platform=windows)
- [GitHub：忽略檔案](https://docs.github.com/en/get-started/git-basics/ignoring-files)
- [GitHub：Repository not found](https://docs.github.com/en/repositories/creating-and-managing-repositories/troubleshooting-cloning-errors)
- [GitHub：大型檔案限制](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github)
