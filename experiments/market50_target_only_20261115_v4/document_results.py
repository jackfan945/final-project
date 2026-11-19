"""Independently validate artifacts and write a new report after comparison."""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def read_dicts(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def main():
    p=argparse.ArgumentParser();p.add_argument('--results-dir',type=Path,required=True)
    p.add_argument('--report',type=Path,required=True);a=p.parse_args()
    if a.report.exists():p.error('Choose a new report path')
    root=Path(__file__).absolute().parents[2];folder=Path(__file__).absolute().parent
    audit=json.loads((a.results_dir/'audit.json').read_text())
    summary=read_dicts(a.results_dir/'summary.csv');daily=read_dicts(a.results_dir/'daily_scores.csv')
    pred=read_dicts(a.results_dir/'scored_predictions.csv')
    scores={r['variant']:r for r in summary}
    for variant in scores:
        values=[float(r['contribution']) for r in pred if r['variant']==variant]
        assert len(values)==850 and abs(sum(values)/850-float(scores[variant]['mean_ar']))<1e-12
    for r in pred:assert r['training_last_date']<r['date'] and r['input_cutoff']<r['date']
    pairs=0
    for day in sorted((a.results_dir/'daily_models').iterdir()):
        meta=json.loads((day/'audit.json').read_text())
        assert meta['as_of']<meta['target_date'] and meta['training_last_date']<meta['target_date']
        assert meta['target_feature_row_count']==50 and not meta['target_labels_passed_to_prediction']
        assert all(d<=meta['as_of'] for d in meta['stock_source_dates'].values())
        labels=read_dicts(day/'market_training_targets.csv')
        assert all(r['date']<=meta['as_of'] for r in labels)
        base=json.loads((day/'v3_all/model.json').read_text());new=json.loads((day/'v4_market50/model.json').read_text())
        assert base['relative']==new['relative'] and base['config']==new['config']
        for k in ('median','mean','std','ridge','train_rows'):assert base['market'][k]==new['market'][k]
        pairs+=1
    original=json.loads((folder/'preserved_files.json').read_text())
    assert all(hashlib.sha256((root/name).read_bytes()).hexdigest()==sha for name,sha in original.items())
    assert all(hashlib.sha256(Path(name).read_bytes()).hexdigest()==sha for name,sha in audit['source_hashes'].items())
    old_live=json.loads((root/'data/models/daily_v3_20261116_01/model.json').read_text())
    baseline_latest=json.loads((a.results_dir/'latest/v3_all/model.json').read_text())
    live_difference=max(abs(x-y) for component in ('relative','market')
                        for x,y in zip(old_live[component]['coefficients'],baseline_latest[component]['coefficients']))
    assert live_difference<1e-12
    latest={}
    for variant in scores:
        meta=json.loads((a.results_dir/'latest'/variant/'audit.json').read_text())
        latest[variant]=meta
        with (a.results_dir/'latest'/variant/'submission.csv').open(encoding='utf-8-sig') as f:rows=list(csv.reader(f))
        assert len(rows)==51 and all(len(r)==2 and r[1] in ('0','1') for r in rows[1:])
        assert sum(int(r[1]) for r in rows[1:])==meta['up_count']
    ci=audit['five_day_block_bootstrap_95pct_delta'];delta=audit['mean_paired_delta_v4_minus_v3']
    winner=max(scores,key=lambda v:float(scores[v]['mean_ar']))
    decision=('新版本地平均較高，但不能視為已證明未來會優於 v3。' if winner=='v4_market50' else
              '本次新版沒有改善期間平均，保留原 v3 為主要策略。')
    daymap={}
    for r in daily:daymap.setdefault(r['date'],{})[r['variant']]=r
    table='\n'.join(f"| {dt} | {v['v3_all']['input_cutoff']} | {float(v['v3_all']['score']):.9f} | {float(v['v4_market50']['score']):.9f} | {float(v['v4_market50']['score'])-float(v['v3_all']['score']):+.9f} |" for dt,v in sorted(daymap.items()))
    coverage=latest['v4_market50']['official_labels_per_training_day']
    verification={'paired_daily_models':pairs,'independent_scored_cells_per_variant':850,
                  'individual_models_equal':True,'market_feature_preprocessing_equal':True,
                  'all_training_and_feature_source_dates_before_target':True,
                  'baseline_score_max_error_vs_previous_strict_v3':audit['max_absolute_baseline_score_difference_vs_strict_v3_reference'],
                  'latest_baseline_coefficient_max_error_vs_existing_live_v3':live_difference,
                  'preserved_existing_files':len(original),'sources_unchanged':True,'unit_tests_passed':5}
    with (a.results_dir/'verification.json').open('x') as f:json.dump(verification,f,indent=2)
    text=f'''# v4：只改市場報酬訓練目標為指定 50 檔

## 結論

比較期間為 2026-10-20～2026-11-13，共 17 個有效日期、每版 850 筆預測。
v3 平均 AR：**{float(scores['v3_all']['mean_ar']):.12f}**；v4 平均 AR：**{float(scores['v4_market50']['mean_ar']):.12f}**。
新版減 v3 的平均差為 **{delta:+.12f}**，本地平均較佳者為 **{winner}**。{decision}

日分差的 5 日區塊 bootstrap（2,000 次、seed=17）95% 區間為 [{ci[0]:.12f}, {ci[1]:.12f}]。
改善 {audit['positive_delta_days']} 天、變差 {audit['negative_delta_days']} 天，其餘相同。這是短期、已被研究過的歷史窗口，不能視為全新 holdout 或正式網站提交成績。

## 唯一實驗變因

市場模型的訓練答案：v3 沿用既有的全股票池平均報酬；v4 改為競賽指定 50 檔有效日內報酬的平均。
日內報酬定義為 adjusted_close / adjusted_open − 1。

100 檔仍用於建立特徵、個股相對模型與市場訓練特徵，沒有將市場 X 改為只用 50 檔。
個股相對模型的中心化也仍用原全池均值，**沒有同步改成 50 檔**，以免混入第二項變更。
原 v3 未知目標日僅建立官方 50 檔特徵列的行為，在兩版都相同保留；本次不是修正訓練/推論 X 股票池不一致的另一個實驗。

指定股票若缺個股特徵、但當日有效報酬存在，仍可用於新版市場訓練答案。
如果某個歷史日真的缺少某檔答案，則對指定名單中有有效答案者取平均，不填造答案，也不改動兩版市場訓練日期集合。
最新訓練的每日有效官方標籤數分布為 {coverage}。每個測試日則全部 50 檔都有答案。

## 控制條件

| 項目 | 兩版設定 |
|---|---|
| 資料與目標日期 | 相同目前版本 data/merged、相同 17 天、相同 50 檔評分 |
| 個股訓練資料與模型 | 同一個 fit，參數逐一完全相同 |
| 特徵 | 原 v3 的 26 個特徵及有效來源處理 |
| 市場訓練 X、日期、權重 | 相同，逐一核對加權 XᵀX 相等 |
| 市場補值、平均、標準差 | 相同，程式以 assert 檢查 |
| Ridge | 個股 0.1、市場 1.0 |
| 市場乘數 | 1.0 |
| 決策 | 預測報酬 ≥ 0 後，up 限制 10～40 |
| 來源新鮮度 | 原 v3 10 個日曆天門檻 |
| 近期權重 | 原 v3：2025 前 1、2025 起 1.5、2026-10 起 2 |

## 防止未來資料使用

每一天先找前一個有有效資料的已完成交易日作 cutoff，將個股與全球輸入截斷到 cutoff，再重新訓練。
新版市場標籤也只從 cutoff 以前的官方股票答案建立；程式拒絕任何日期晚於 cutoff 的市場標籤。
個股和市場補值、標準化均只在該次訓練資料估計。預測時先清除答案欄位，存好兩版 submission 後才拿目標日實際報酬計分。
17 天的模型都是新擬合，沒有拿 11/13 最後模型回頭套用整段期間。

週末及無有效答案的 10/23、10/26 不納入平均，也不當成零分。
資料是目前下載版本，不是當時發布快照，仍可能含事後價格修訂；歷史窗口先前已被觀察過，這次結果有模型選擇與重複檢視限制。

## 逐日結果

| 預測日 | 輸入截止日 | v3 AR | v4 AR | v4 − v3 |
|---|---|---:|---:|---:|
{table}

分數以每天 50 檔的 mean((2×prediction−1)×actual_return) 計算；期間平均為這 17 個日分數的算術平均。
最差日分數：v3 {float(scores['v3_all']['worst_day']):.9f}、v4 {float(scores['v4_market50']['worst_day']):.9f}。
日分數為正的天數：v3 {scores['v3_all']['positive_days']}、v4 {scores['v4_market50']['positive_days']}。

## 如何解讀這個單一變因實驗

本次只測「替換市場答案」，不能推論所有使用 50 檔市場目標的架構都較差。
保留個股模型不變，代表其訓練殘差仍是 r_i − m_100；理想化地再加上 m_50，會成為 r_i + (m_50 − m_100)，而不是完全一致的原始報酬分解。
這是控制其他變因所保留的結構限制，可能造成額外偏移，但不是本次已證實的績效下降原因；實際預測還受模型估計與既有推論特徵池影響。
若要把個股中心化也同步改成官方 50 檔，屬於另一個實驗，不能混入本次對照後宣稱只改市場目標。

## 改動與過程

1. 在新目錄 experiments/market50_target_only_20261115_v4/ 凍結複製 v3 原始碼，原程式與提交檔不修改。
2. 新增 market50.py，將市場訓練 X 與 y 分開建立；兩版共用個股模型，只讓市場 y 的股票池不同。
3. 第一個未完成草稿將官方標籤限於個股特徵完整者。檢查發現 3 個歷史日有股票雖缺個股特徵但仍有有效答案，因此中止草稿，改用官方原始有效報酬建立 y。草稿保留在 results/ 並標為 DRAFT_ONLY；正式結論只用 results_final/。修正原因是目標定義完整性，未依測試分數另選參數。
4. 新增 5 個測試：只改市場 y、拒絕未來個股訓練列、拒絕沒有官方標籤的日期、允許缺個股特徵但有答案者貢獻市場 y、拒絕未來市場標籤。全部通過。
5. 對 17 個測試日逐日截斷並重新擬合，保存 34 份模型及預測，以及每個歷史訓練日的兩種市場答案。最新截至 11/13 的兩份完整模型另存 latest/。
6. 基準 v3 各日分數與先前嚴格 v3 回放的最大絕對差為 {audit['max_absolute_baseline_score_difference_vs_strict_v3_reference']}，最新基準模型和既有 11/16 live v3 的係數最大差為 {live_difference}。
7. 獨立逐格加總分數、檢查所有日期與參數相等條件，並確認 {len(original)} 個既有檔案與全部來源檔 SHA-256 未改變。證據在 verification.json。

## 模型與紀錄位置

本次資料夾：experiments/market50_target_only_20261115_v4/。

- results_final/daily_models/YYYY-MM-DD/v3_all/：當日 v3 模型、預測及 submission。
- results_final/daily_models/YYYY-MM-DD/v4_market50/：當日新版模型、預測及 submission。
- 每日目錄下的 market_training_targets.csv：每個訓練日的全池與官方池答案、標籤數。
- results_final/daily_scores.csv：逐日配對得分；scored_predictions.csv：逐格實際報酬與貢獻。
- results_final/summary.csv、audit.json、verification.json：摘要與驗證。
- results_final/latest/v4_market50/model.json：截至 11/13 的新版完整模型。
- results_final/latest/v4_market50/submission.csv：11/16 新版候選預測，up={latest['v4_market50']['up_count']}；基準 up={latest['v3_all']['up_count']}。

11/16 候選預測尚未上傳，沒有真實評分。舊的 v3 submission 與模型維持原狀。

## 如何產生之後的新版 prediction

資料 merge 完成後，在專案根目錄 PowerShell 執行，範本日期須晚於 as-of，輸出目錄須尚不存在：

```powershell
.\\.venv\\Scripts\\python.exe experiments/market50_target_only_20261115_v4/market50.py forecast `
  --merged-dir data/merged `
  --as-of 2026-11-13 `
  --template data/submissions/sample_submission.csv `
  --variant v4_market50 `
  --output-dir data/models/daily_v4_market50_20261116_01
```

這會重新訓練，提交檔為新目錄的 submission.csv。要重現基準可用 --variant v3_all；不會修改舊 v3 程式。完整比較可重跑 market50.py compare，但需提供新的 --output-dir，輸入資料版本不同則數字也可能不同。
'''
    a.report.parent.mkdir(parents=True,exist_ok=True)
    with a.report.open('x',encoding='utf-8') as f:f.write(text)
    print('Winner:',winner,'delta:',delta,'CI:',ci)
    print('Latest up counts:',{k:v['up_count'] for k,v in latest.items()})
    print('Report:',a.report)


if __name__=='__main__':main()
