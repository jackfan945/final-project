"""Verify the exact requested Phase 2 window using persisted daily forward fits."""
import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from datetime import date,timedelta
from pathlib import Path

sys.dont_write_bytecode=True
import daily_v3 as core
from compare import fit


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cached-results',type=Path,default=Path(__file__).parent/'results_run03')
    p.add_argument('--merged-dir',type=Path,default=Path('data/merged'))
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--report',type=Path,required=True)
    a=p.parse_args()
    if a.output_dir.exists() or a.report.exists():p.error('Output directory and report must be new')
    audit=json.loads((a.cached_results/'audit.json').read_text())
    for name,sha in audit['sources'].items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=sha:
            raise ValueError(f'Source changed: {name}; rerun comparison before using this verification')
    _,ids,_=core.template(Path('sample_submission.csv'))
    with (a.cached_results/'daily_scores.csv').open(encoding='utf-8-sig') as f:
        daily=[r for r in csv.DictReader(f) if r['phase']=='phase2_proxy' and r['rule']=='bounded'
               and '2026-10-20'<=r['date']<='2026-11-13']
    actual=defaultdict(dict)
    for stock in ids:
        for row in core.old.read_csv(a.merged_dir/f'{stock}.csv'):
            if '2026-10-20'<=row['date']<='2026-11-13':actual[row['date']][stock]=core.valid_return(row)
    a.output_dir.mkdir(parents=True)
    results=[];all_details=[];refit_difference=None
    for index,r in enumerate(daily):
        target,cutoff=r['date'],r['train_end']
        assert cutoff<target
        model=json.loads((a.cached_results/'phase2_walkforward'/target/'bounded_model.json').read_text())
        assert model['training_last_date']==cutoff and model['config']['decision_rule']=='bounded'
        rows,_,ages=core.build(a.merged_dir,set(ids),[target],cutoff=cutoff)
        training=[x for x in rows if x[3] is not None and x[1]<target]
        assert max(x[1] for x in training)==cutoff
        assert len(training)==model['relative']['train_rows']
        if index==0:
            fresh=fit(training)
            refit_difference=max(abs(u-v) for part in ('relative','market')
                for u,v in zip(fresh[part]['coefficients'],model[part]['coefficients']))
            assert refit_difference<1e-12
        pred=core.decisions([x for x in rows if x[1]==target],model,set(ids))
        assert len(pred)==50 and {x['stock_id'] for x in pred}==set(ids)
        assert all(ages[s,target]<=cutoff for s in ids)
        # Predictions exist before accessing realized target-day answers.
        core.write_csv(a.output_dir/f'predictions_{target}.csv',pred,list(pred[0]))
        for x in pred:
            answer=actual[target][x['stock_id']]
            if answer is None:raise ValueError('Missing answer')
            x.update(actual_return=answer,contribution=(2*x['prediction']-1)*answer,train_end=cutoff)
        score=sum(x['contribution'] for x in pred)/50
        results.append({'date':target,'training_last_date':cutoff,'train_rows':len(training),
                        'cells':50,'up_count':sum(x['prediction'] for x in pred),'score':score,
                        'cached_historical_score':float(r['score']),
                        'delta_vs_cached':score-float(r['score']),
                        'target_feature_rows':sum(x[1]==target for x in rows)})
        all_details.extend(pred)
        print(target,cutoff,f'{score:+.9f}',flush=True)
    core.write_csv(a.output_dir/'daily_scores.csv',results,list(results[0]))
    core.write_csv(a.output_dir/'scored_predictions.csv',all_details,list(all_details[0]))
    missing=[]
    d=date(2026,10,20)
    while d<=date(2026,11,13):
        ds=d.isoformat()
        if ds not in {r['date'] for r in results}:
            valid=sum(v is not None for v in actual.get(ds,{}).values())
            missing.append({'date':ds,'weekday':d.weekday(),'valid_stock_answers':valid,
                            'reason':'inherited closure exception' if ds in core.CLOSED else 'weekend' if d.weekday()>=5 else 'no usable answers in current files'})
        d+=timedelta(days=1)
    total=sum(r['score'] for r in results);mean=total/len(results)
    summary={'model':'v3 split_shrink100 bounded 10-40','requested_range':['2026-10-20','2026-11-13'],
             'days':len(results),'cells':50*len(results),'mean_score':mean,'total_score':total,
             'positive_days':sum(r['score']>0 for r in results),'excluded_calendar_dates':missing,
             'source_hashes_verified':len(audit['sources']),'first_day_fresh_fit_coefficient_max_difference':refit_difference,
             'verification':'All daily fit rows and feature source dates are before targets. Each prediction recreates the current live runner target-row universe, including only the 50 requested stocks on the unseen target date.',
             'cached_score_mean':sum(r['cached_historical_score'] for r in results)/len(results),
             'days_different_from_cached':sum(abs(r['delta_vs_cached'])>1e-12 for r in results),
             'limits':'Current source vintage is not a historical release snapshot. Config and some historical periods were previously inspected. These are local simulated scores, not original uploaded website scores.'}
    core.write_json(a.output_dir/'summary.json',summary)
    table='\n'.join(f"| {r['date']} | {r['training_last_date']} | {r['up_count']} | {r['score']:.9f} |" for r in results)
    exclusions='\n'.join(f"- {r['date']}：{r['reason']}；有效答案 {r['valid_stock_answers']}/50。" for r in missing if r['weekday']<5)
    report=f'''# Phase 2：10/20～11/13 逐日前向模擬確認

模型：目前建議的 v3 split_shrink100 bounded，個股 L2=0.1、市場 L2=1.0、係數 1.0，up 限制 10～40 檔。

結果：**{len(results)} 個有效日期、{50*len(results)} 格，平均分數 {mean:.12f}，每日分數合計 {total:.12f}**。其中 {summary['positive_days']} 天分數為正。

每一天都有獨立擬合模型，只使用該日以前的訓練標籤。這次先核對 101 個來源檔與原回測的雜湊相同，才重用原先保存的各日模型；再以各日 training_last_date 截斷輸入，重新計算特徵與預測，最後才讀取當日答案計分。10/20 的模型另外從截斷資料重新擬合，回歸係數最大差異 {refit_difference}。這不是使用 11/13 模型回頭預測整段期間。

## 本次發現的重要回測差異

舊回測在歷史目標日已有 100 檔目標特徵列，而現行每日 runner 在尚未知答案的目標日只為官方指定 50 檔建立目標特徵列。decisions() 用這些列計算市場特徵均值，所以兩者可能產生不同預測，雖然各自都沒有使用目標日的答案數值。本次逐日截斷資料後，忠實重現現行每日 runner 的 50 檔目標列方式。因此本報告分數優先於直接擷取舊回測平均；不是策略調參造成的差異。

舊期間平均為 {summary['cached_score_mean']:.12f}，有 {summary['days_different_from_cached']} 天和本次嚴格重放不同。這也表示先前依舊模擬方式做出的策略比較，應在統一推論股票池後重驗。本次僅分析目前 runner 的實際操作方式，未覆寫或修改既有每日模型。

| 目標日 | 實際最後訓練日 | up 數量 | 當日平均分數 |
|---|---|---:|---:|
{table}

## 日期覆蓋

週末不列入平均；以下平日沒有納入：
{exclusions}

10/23 是繼承先前使用者確認的休市例外；10/26 在現有檔案沒有有效答案，不能單憑占位列斷定原因。未將缺答案日期算作零分。若網站另有這些日期的已評分場次，須補齊資料後再納入。

## 公式與限制

日分數 = 50 檔的 mean((2×prediction−1)×(adjusted_close/adjusted_open−1))；期間平均為所有有效日期日分數的算術平均。

本次嚴格限制訓練標籤日期與特徵來源日期，但資料是目前下載版本，無法重建當時發布版本或排除事後價格修訂；設定與部分歷史日期先前已被研究，所以仍不是完全未接觸的 holdout。本地模擬不等於當時實際上傳的 submission 分數。

## 新檔案與重現

輸出目錄：{a.output_dir}。daily_scores.csv 為每日分數；scored_predictions.csv 為每格預測、實際報酬與貢獻；summary.json 為驗證摘要。舊模型、舊分數與報告未覆寫。

驗證程式：experiments/exposure_compare_20261115_v3/verify_phase2_window.py。重跑時提供新的 --output-dir 和 --report；若來源檔已更新，程式會拒絕沿用舊結果，需先重跑 compare.py。
'''
    a.report.parent.mkdir(parents=True,exist_ok=True)
    with a.report.open('x',encoding='utf-8') as f:f.write(report)
    print(json.dumps(summary,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
