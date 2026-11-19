from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent

HISTORY_DIR = BASE_DIR / "data" / "history"
LATEST_DIR = BASE_DIR / "data" / "latest"
OUTPUT_DIR = BASE_DIR / "data" / "merged"


def read_csv(path):
    """讀取並檢查日期；數值清理由 clean_data.py 負責。"""
    df = pd.read_csv(path, encoding="utf-8-sig")

    if "date" not in df.columns:
        raise ValueError(f"{path} 缺少 date 欄位")

    df["date"] = pd.to_datetime(
        df["date"], format="%Y-%m-%d", errors="raise"
    )

    # 完全相同的重複列可直接去除。
    df = df.drop_duplicates()

    # 同一檔案內，同日內容不同，先停止讓使用者檢查。
    duplicate = df["date"].duplicated(keep=False)
    if duplicate.any():
        dates = df.loc[duplicate, "date"].dt.strftime("%Y-%m-%d")
        raise ValueError(
            f"{path} 有同日不同內容：{dates.unique().tolist()}"
        )

    return df


def merge_one(history_path, latest_path):
    history = read_csv(history_path)
    latest = read_csv(latest_path)

    if set(history.columns) != set(latest.columns):
        raise ValueError(f"{history_path.name}：兩份檔案的欄位不同")

    # 統一欄位順序，再以日期作索引。
    latest = latest[history.columns]
    history = history.set_index("date")
    latest = latest.set_index("date")

    for date in history.index.intersection(latest.index):
        old = history.loc[date]
        new = latest.loc[date]

        # NaN 與 NaN 視為相同。
        same = (old.eq(new) | (old.isna() & new.isna())).all()

        # 只有整列皆為 -1 或缺值，才視為完全占位列。
        old_placeholder = (old.eq(-1) | old.isna()).all()
        new_placeholder = (new.eq(-1) | new.isna()).all()

        if same:
            latest = latest.drop(index=date)

        elif old_placeholder and not new_placeholder:
            # 舊資料尚未公布，新資料已有內容。
            history = history.drop(index=date)
            print(f"{history_path.name} {date.date()}：更新舊占位列")

        elif new_placeholder and not old_placeholder:
            # 不讓新下載的空白占位覆蓋既有資料。
            latest = latest.drop(index=date)
            print(f"{history_path.name} {date.date()}：保留既有資料")

        else:
            # 部分缺值或有效值衝突，不擅自決定哪一份正確。
            raise ValueError(
                f"{history_path.name} {date.date()}："
                "兩份資料內容衝突，請檢查歷史檔與近期檔"
            )

    return (
        pd.concat([history, latest])
        .sort_index()
        .reset_index()
    )

def collect_files(root):
    # 自動讀取 market 中的所有股票檔案。
    files = {
        path.name: path
        for path in (root / "market").glob("*.csv")
    }

    # 加入 global 中的全球資料。
    global_path = root / "global" / "global_data.csv"

    if not global_path.is_file():
        raise FileNotFoundError(f"找不到全球資料：{global_path}")

    if global_path.name in files:
        raise ValueError("market 資料夾內不應放 global_data.csv")

    files[global_path.name] = global_path

    return files

def main():
    history_files = collect_files(HISTORY_DIR)
    latest_files = collect_files(LATEST_DIR)

    if not history_files or not latest_files:
        raise ValueError("history 或 latest 資料夾沒有 CSV")

    if history_files.keys() != latest_files.keys():
        raise ValueError(
            "兩個資料夾的檔案沒有完整配對。\n"
            f"缺少近期檔：{sorted(history_files.keys() - latest_files.keys())}\n"
            f"缺少歷史檔：{sorted(latest_files.keys() - history_files.keys())}"
        )

    # 先完成全部檢查，避免中途發現衝突時寫出部分新結果。
    results = {
        name: merge_one(history_files[name], latest_files[name])
        for name in sorted(history_files)
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 避免舊股票檔殘留後被下一步誤讀。
    stale = {
        p.name for p in OUTPUT_DIR.glob("*.csv")
    } - results.keys()

    if stale:
        raise ValueError(
            f"merged 裡有本次未包含的舊檔：{sorted(stale)}；"
            "請先移走或使用空資料夾"
        )

    for name, df in results.items():
        df.to_csv(
            OUTPUT_DIR / name,
            index=False,
            encoding="utf-8-sig",
            date_format="%Y-%m-%d",
        )
        print(f"{name}：合併完成，共 {len(df)} 列")

if __name__ == "__main__":
    main()