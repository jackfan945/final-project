"""Fresh daily v2 fits on cutoff-truncated data, scored after output creation."""
import csv
import hashlib
import json
import sys
import argparse
from datetime import date,timedelta
from pathlib import Path
from types import SimpleNamespace

sys.dont_write_bytecode=True
import v2_snapshot as v2


def read_csv(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.reader(f))


def main():
    root=Path(__file__).absolute().parents[2]
    folder=Path(__file__).absolute().parent
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=folder/'results')
    parser.add_argument('--report',type=Path,default=root/'documentation/PHASE2_V2_1020_1113_DAILY_REFIT.md')
    args=parser.parse_args()
    output=args.output_dir;report_path=args.report
    if output.exists() or report_path.exists():raise ValueError('Choose new output directory and report paths')
    original=root/'data/models/daily_v2_20261113_01/submission.csv'
    template=read_csv(original);ids=[r[0] for r in template[1:]]
    if len(ids)!=50 or len(set(ids))!=50:raise ValueError('Wrong stock universe')
    raw={s:v2.old.read_csv(root/'data/merged'/f'{s}.csv') for s in ids}
    answers={s:{r['date']:v2.valid_return(r) for r in rows} for s,rows in raw.items()}
    available=sorted({d for values in answers.values() for d in values
                      if d not in v2.CLOSED and all(answers[s].get(d) is not None for s in ids)})
    targets=[d for d in available if '2026-10-20'<=d<='2026-11-13']
    output.mkdir(parents=True)
    daily=[];details=[]
    for target in targets:
        cutoff=max(d for d in available if d<target)
        path=output/f'template_{target}.csv'
        with path.open('x',encoding='utf-8-sig',newline='') as f:
            w=csv.writer(f);w.writerow([template[0][0],target]);w.writerows([s,0] for s in ids)
        # Calls the frozen original daily command: build(cutoff), train,
        # predict, and save; no cached fits or v3 preprocessing are used.
        destination=output/target
        args=SimpleNamespace(template=path,as_of=cutoff,config=folder/'config.json',
                             merged_dir=root/'data/merged',output_dir=destination)
        v2.forecast(args)
        audit=json.loads((destination/'audit.json').read_text())
        assert audit['last_training_date']<target
        assert all(d<target for d in audit['stock_source_dates'].values())
        assert all(d is None or d<target for d in audit['global_source_dates'].values())
        # Now score the saved submission using separately held target answers.
        submission=read_csv(destination/'submission.csv')
        assert submission[0]==[template[0][0],target] and [r[0] for r in submission[1:]]==ids
        values=[]
        for stock,value in submission[1:]:
            assert value in ('0','1')
            actual=answers[stock][target]
            contribution=(2*int(value)-1)*actual
            values.append(contribution)
            details.append({'stock_id':stock,'date':target,'training_last_date':audit['last_training_date'],
                            'prediction':int(value),'actual_return':actual,'contribution':contribution})
        result={'date':target,'training_last_date':audit['last_training_date'],'input_cutoff':cutoff,'train_rows':audit['train_rows'],
                'up_count':audit['up_count'],'cells':50,'score':sum(values)/50}
        daily.append(result)
        print(f"SCORED {target} cutoff={cutoff} up={audit['up_count']} score={result['score']:+.12f}",flush=True)
    for name,rows in [('daily_scores.csv',daily),('scored_predictions.csv',details)]:
        v2.write_csv(output/name,rows,list(rows[0]))
    generated=read_csv(output/'2026-11-13/submission.csv')
    mismatches=[a[0] for a,b in zip(template[1:],generated[1:]) if a!=b]
    old_model=json.loads((original.parent/'model.json').read_text())
    new_model=json.loads((output/'2026-11-13/model.json').read_text())
    model_diff=max(abs(x-y) for part in ('relative','market')
                   for x,y in zip(old_model[part]['coefficients'],new_model[part]['coefficients']))
    mean=sum(r['score'] for r in daily)/len(daily)
    original_hashes=json.loads((folder/'original_hashes.json').read_text())
    assert all(hashlib.sha256((root/name).read_bytes()).hexdigest()==sha for name,sha in original_hashes.items())
    omitted=[];d=date(2026,10,20)
    while d<=date(2026,11,13):
        ds=d.isoformat()
        if ds not in targets and d.weekday()<5:
            omitted.append({'date':ds,'valid_answers':sum(answers[s].get(ds) is not None for s in ids),
                            'inherited_closure':ds in v2.CLOSED})
        d+=timedelta(days=1)
    summary={'version':'original daily_v2 split_shrink100 bounded 10-40',
             'training':'fresh refit for every day, with inputs truncated at previous completed date',
             'days':len(daily),'cells':len(details),'mean_score':mean,
             'total_score':sum(r['score'] for r in daily),'positive_days':sum(r['score']>0 for r in daily),
             'nov13_submission_matches_original':not mismatches,'nov13_mismatch_stock_ids':mismatches,
             'nov13_model_coefficient_max_difference':model_diff,'omitted_weekdays':omitted,
             'original_files_unchanged':True,
             'limits':'Current data vintage, not historical release snapshots. Fixed model settings were selected in prior research; this is a retrospective simulation, not original leaderboard submissions.'}
    v2.write_json(output/'summary.json',summary)
    table='\n'.join(f"| {r['date']} | {r['training_last_date']} | {r['up_count']} | {r['score']:.9f} |" for r in daily)
    report=f'''# 原始 v2：10/20～11/13 每日重新訓練模擬

版本：凍結複製 experiments/tuning_20261112_v2/daily_v2.py 與其 legacy_snapshot.py，設定直接取自原始 11/13 提交模型。未使用 v3 的占位列處理修正或其模型權重。資料為現有 data/merged。

每一天實際呼叫原始 v2 forecast：先依 training_last_date 截斷股票、全球資料，再重新估計補值、標準化與兩個 ridge 模型；預測未知目標日時僅建立指定 50 檔目標列。輸出 submission.csv 後才使用該日實際報酬評分。未沿用舊回測或每日模型。每日模型、來源雜湊、特徵來源日期與訓練範圍保留於 results/YYYY-MM-DD/。

結果：**{len(daily)} 個有效日期、{len(details)} 格，平均 {mean:.12f}，每日分數合計 {summary['total_score']:.12f}**。正分天數 {summary['positive_days']}。

| 預測日 | 最後訓練日 | up | 分數 |
|---|---|---:|---:|
{table}

11/13 新預測與實際提交 CSV 完全相同：{not mismatches}；回歸係數最大差異 {model_diff}。這項核對比僅看日期與設定名稱更能確認重現原始 v2。

排除平日：{omitted}。週末不評分；缺答案日不當作零分。若網站有額外有效場次，需補齊資料後納入。未核對 11/12 的原始提交檔。

這次所有訓練與特徵來源均早於目標日，但使用目前下載的歷史版本，無法重建當時發布版本或排除事後修訂；參數也曾在先前研究中選擇。因此是固定策略的回溯前向模擬，不代表當時真正上傳的全部成績。

所有原始模型、提交檔與程式保持不變。原始雜湊在 ../original_hashes.json；每日結果與逐格貢獻為 daily_scores.csv、scored_predictions.csv，摘要為 summary.json。這些檔案位於 experiments/phase2_v2_1020_1113_daily_refit/results/。
'''
    report_path.parent.mkdir(parents=True,exist_ok=True)
    with report_path.open('x',encoding='utf-8') as f:f.write(report)
    print(json.dumps(summary,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
