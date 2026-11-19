import sys,csv,json
from pathlib import Path
from collections import Counter
from datetime import date
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'experiments/exposure_compare_20261115_v3'))
import daily_v3 as c
p=Path(__file__).parent;folder=ROOT/'data/snapshots/pool_latest_20261119/merged'
_,ids,_=c.template(ROOT/'sample_submission.csv');rows,_,_=c.build(folder,set(ids),[])
result=[]
for period,start,end in [('history','2020-01-01','2026-11-19'),('recent','2026-10-20','2026-11-19')]:
 rr=[r for r in rows if start<=r[1]<=end and r[0] in ids]
 for j,name in enumerate(c.old.FEATURES):
  vals=[r[2][j] for r in rr];n=sum(v is None for v in vals)
  result.append(dict(period=period,feature=name,rows=len(rr),missing=n,missing_fraction=n/len(rr)))
c.write_csv(p/'missing_features.csv',result,list(result[0]))
global_raw=c.old.read_csv(folder/'global_data.csv');global_clean=[c.clean_row(r,True) for r in global_raw]
days=list(csv.DictReader((ROOT/'experiments/pool_consistency_20261119/results_latest/daily_scores.csv').open(encoding='utf-8-sig')))
source=[]
for d in days:
 for col in c.old.GLOBAL:
  hist=[r for r in global_clean if r['date']<=d['cutoff'] and r['date']<d['date'] and c.old.number(r,col) is not None]
  full=[r for r in global_clean if r['date']<d['date'] and c.old.number(r,col) is not None]
  source.append(dict(target=d['date'],cutoff=d['cutoff'],column=col,source=hist[-1]['date'],previous_source=hist[-2]['date'],age_days=(date.fromisoformat(d['date'])-date.fromisoformat(hist[-1]['date'])).days,newer_csv_row_before_target=full[-1]['date']>hist[-1]['date']))
c.write_csv(p/'global_source_dates.csv',source,list(source[0]))
counts={col:sum(r['column']==col and r['newer_csv_row_before_target'] for r in source) for col in c.old.GLOBAL}
print('recent missing',[(r['feature'],r['missing']) for r in result if r['period']=='recent' and r['missing']])
print('history highest missing',sorted([r for r in result if r['period']=='history'],key=lambda x:-x['missing_fraction'])[:8])
print('global source ages',Counter(r['age_days'] for r in source));print('blocked newer rows',counts)
# Config is only used if actually loaded by the runner.
runner=(ROOT/'experiments/exposure_compare_20261115_v3/daily_v3.py').read_text()
print('alignment_config read by daily_v3?', 'alignment_config' in runner)
c.write_json(p/'summary.json',dict(blocked_newer_rows=counts,source_age_counts=dict(Counter(r['age_days'] for r in source)),recent_rows=sum(r['period']=='recent' for r in result)))
