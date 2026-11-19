import re,csv,json,bisect,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).parent
rows=list(csv.DictReader((ROOT/'data/snapshots/pool_latest_20261119/merged/global_data.csv').open(encoding='utf-8-sig')))
allrows=[];summary=[]
for col,series,tol in [('^IXIC','NASDAQCOM',.03),('^VIX','VIXCLS',.011)]:
 f=Path('/private/tmp')/(series+'.html');data={d:float(v) for d,v in re.findall(r'#(\d{4}-\d{2}-\d{2})\|\s*([\d.]+)',f.read_text()) if v!='.'}
 dates=sorted(data);rr=[]
 for r in rows:
  d=r['date'];v=float(r[col]);i=bisect.bisect_left(dates,d)-1
  if v<=0 or i<0 or d>dates[-1]:continue
  prev=dates[i];err=abs(v-data[prev]);same=abs(v-data[d]) if d in data else None
  x=dict(column=col,csv_date=d,csv_value=v,prior_market_date=prev,prior_close=data[prev],prior_error=err,prior_matches=err<=tol,same_date_error=same,same_date_matches=same is not None and same<=tol)
  rr.append(x);allrows.append(x)
 for start,end in [('2020-01-01','2026-11-19'),('2020-01-01','2025-12-31'),('2026-09-01','2026-11-19')]:
  a=[x for x in rr if start<=x['csv_date']<=end];summary.append(dict(column=col,start=start,end=end,rows=len(a),previous_day_matches=sum(x['prior_matches'] for x in a),same_date_matches=sum(x['same_date_matches'] for x in a)))
 # preserve source for reproducible reference parsing
 (OUT/(series+'_reference.html')).write_bytes(f.read_bytes())
with (OUT/'matches.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(allrows[0]));w.writeheader();w.writerows(allrows)
(OUT/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
print('mismatches',[(x['column'],x['csv_date'],x['prior_error']) for x in allrows if not x['prior_matches']][:15])
