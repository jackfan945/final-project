"""Independently check saved contributions and summarize paired daily results."""
import csv,json,random,argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean
parser=argparse.ArgumentParser()
parser.add_argument('--results',type=Path,default=Path(__file__).parent/'results')
parser.add_argument('--report',type=Path,default=Path(__file__).parent/'REPORT.md')
a=parser.parse_args();p=a.results
with (p/'daily_scores.csv').open(encoding='utf-8-sig') as f:days=list(csv.DictReader(f))
with (p/'scored_predictions.csv').open(encoding='utf-8-sig') as f:cells=list(csv.DictReader(f))
groups=defaultdict(list)
for r in cells:
    score=(2*int(r['prediction'])-1)*float(r['actual_return'])
    assert abs(score-float(r['contribution']))<1e-14
    groups[r['date'],r['variant']].append(score)
for d in days:
    for variant in ['baseline50','consistent100']:
        values=groups[d['date'],variant];assert len(values)==50
        assert abs(mean(values)-float(d[variant]))<1e-14
rng=random.Random(17);diff=[float(d['delta']) for d in days];n=len(diff);samples=[]
for _ in range(5000):
    x=[]
    while len(x)<n:
        start=rng.randrange(n-5+1);x.extend(diff[start:start+5])
    samples.append(mean(x[:n]))
samples.sort();ci=[samples[125],samples[4874]]
summary=json.loads((p/'summary.json').read_text())
text=f'''# 股票池一致性第一輪結果

期間 {days[0]['date']} 至 {days[-1]['date']}，共 {n} 日；每版 {n*50} 格。

| 方法 | 平均 Score |
|---|---:|
'''
for k,v in summary['means'].items():text+=f'| {k} | {v:.9f} |\n'
text+=f'\n改善 {summary["improved_days"]} 日，變差 {summary["worse_days"]} 日。5 日移動區塊 bootstrap（5000 次，seed 17）平均分差的探索性 95% 區間為 [{ci[0]:.9f}, {ci[1]:.9f}]。短窗口且已被研究，這不是未來成效證明。\n'
text+='\n兩版每天共用同一個重新訓練的模型，僅改未知日期特徵均值與中心化的資訊池。所有逐格貢獻獨立重新計算，與每日摘要一致。沒有重新訓練不同權重來混入第二項變因。\n'
text+='\n資料範圍與來源以 summary.json 為準；來源日期限制不能排除下載資料的事後修訂。未變更或上傳正式提交。\n'
a.report.write_text(text)
print(text)
