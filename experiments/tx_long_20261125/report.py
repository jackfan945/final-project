import csv,sys
from pathlib import Path
from collections import defaultdict
from statistics import mean
root=Path.cwd();out=Path(sys.argv[1])
def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def write(p,rows):
    with p.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
rows=read(out/'daily.csv');by=defaultdict(dict)
for r in rows:by[r['date']][r['variant']]=r
cells=defaultdict(dict)
for r in read(out/'predictions.csv'):
    cells[r['date'],r['variant']][r['id']]=(int(r['prediction']),float(r['actual']))
for r in rows:
    g=cells[r['date'],r['variant']]
    assert len(g)==50 and sum(p for p,y in g.values())==int(r['up'])
    assert abs(mean((2*p-1)*y for p,y in g.values())-float(r['ar']))<1e-12
old=read(root/'experiments/tx_paired_20261125/paired_common01/daily.csv')
assert max(abs(float(r['ar'])-float(by[r['date']]['v3']['ar'])) for r in old if r['variant']=='v3' and r['ar'])<1e-12
paired=[]
for d,variants in by.items():
    assert len(variants)==4
    pair={'date':d}
    for name,base in [('B','A'),('C','A'),('B','v3'),('C','v3')]:
        pair[name+'-'+base]=float(variants[name]['ar'])-float(variants[base]['ar'])
    paired.append(pair)
write(out/'paired_ar.csv',paired)
summary=[];lines=[]
for label,start,end in [('全期間','2025','2026-11-24'),('2025','2025','2025-12-31'),('2026','2026','2026-11-24'),('前次17日','2026-10-20','2026-11-13'),('前次7日','2026-11-16','2026-11-24')]:
    for name in ['v3','A','B','C']:
        g=[r for r in rows if start<=r['date']<=end and r['variant']==name]
        mae=mean(abs(float(r['market'])-float(r['actual'])) for r in g);hit=mean((float(r['market'])>=0)==(float(r['actual'])>=0) for r in g);ar=mean(float(r['ar']) for r in g)
        summary.append(dict(period=label,variant=name,days=len(g),mae=mae,direction=hit,ar=ar))
        lines.append(f'|{label}|{name}|{len(g)}|{100*mae:.4f}|{hit:.1%}|{ar:.8f}|')
write(out/'summary.csv',summary)
nights=read(out/'night_sessions.csv')
p=out.parents[2]/'documentation/reports/TAIFEX_LONG_2025_20261124.md'
with p.open('x',encoding='utf-8') as f:
    f.write(f'# TX 夜盤長期逐日回測\n\n合併 2020–2025 六個年度 CSV（逐年比對 ZIP）與 2026 的 11 個區間檔。近月 TX 夜盤共 {len(nights)} 日，與前次 459 筆重疊資料逐欄相符。預測 2025/01/02 至 2026/11/24，每組有 {len(by)} 個有效日，評分日四組相同。每日只用截止日前（含）的股票答案重新估計 ridge。盤後資料依交易量歸屬日對齊，採用盤前已取得完整夜盤的假設。原版 v3 用全部訓練日，A/B/C 市場模型只用有夜盤的共同訓練日，三組各增加零、一、三個欄位。B 加入同合約夜盤報酬；C 另加振幅與收盤區間位置。四組共用當日個股相對模型與 10–40 曝險限制。\n\n|期間|模型|天數|市場 MAE（百分點）|方向命中|平均 AR|\n|---|---|---:|---:|---:|---:|\n'+'\n'.join(lines)+'\n\n機器可讀資料在 experiments/tx_long_20261125/results01，包括逐日 AR 差、逐股結果、排除日期及合併來源雜湊。使用現有股票資料快照與固定官方 50 檔回放，既有模型設定曾用部分重疊歷史資料評估，這段結果屬回溯比較。原版 v3 已逐日核對先前 24 個有分數的日期。\n')
with p.open('a',encoding='utf-8') as f:
    f.write('\n重現方式：在專案根目錄的 Linux / WSL shell 執行。run.py 要求新輸出目錄。\n\n```bash\ng++ -std=c++17 -O3 -march=native -fopenmp-simd -shared -fPIC experiments/tx_long_20261125/ridge.cpp -o /tmp/tx_long_stats.so\npython3 -B experiments/tx_long_20261125/run.py experiments/tx_long_20261125/results02 /tmp/tx_long_stats.so\n```\n')
print('\n'.join(lines))
