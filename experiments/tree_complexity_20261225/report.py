"""Print research tables relative to documentation/reports."""
from pathlib import Path
import csv,sys,statistics as st
O=Path(sys.argv[1]);link='../../experiments/tree_complexity_20261225/'+O.name+'/'
def read(f):
    with (O/(f+'.csv')).open(encoding='utf-8-sig') as h:return list(csv.DictReader(h))
def table(labels,rows):
    print('\n|'+labels+'|')
    print('|---|'+'---:|'*labels.count('|'))
    for row in rows:print('|'+'|'.join(map(str,row))+'|')
    print()
def fmt(r,keys,n=3,m=1):
    return [f'{float(r[k])*m:.{n}f}' for k in keys.split()]
def chart(title,f):print(f'\n![{title}]({link}figures/{f}.png)\n')
s=read('summary');a=[r for r in s if r['period']=='all'];e=read('selection');d=read('structure')
M={r['model']:r for r in a}
def passes(m,ref):
    return m==ref or any(r['model']==m and r['ref']==ref and r['passed']=='True' for r in e)
def base(m):return m.split('-')[0]+'-T0'
def cmp(r):return (float(r['sharpe']),float(r['mean']),-int(r['leaves']),-int(r['rounds']),int(r['min_leaf']))
qualified=sorted([r for r in a if r['model']!=base(r['model']) and passes(r['model'],base(r['model']))],key=cmp,reverse=True)
final=[r for r in qualified if passes(r['model'],'Pair-T0')]
print('''## 1　方法與入選條件

2026/06/01 至 12/18 的 138 個交易日。100 檔股票作訓練來源，預測指定 50 檔。沿用上一輪修正快照與同一套特徵，每天用當日前的資料重訓。年度權重為 1、1.5、2，切點為 2025/01 及 2026/10。學習率 0.1、63 箱、L2＝10、訓練標籤限 ±15%。回放使用原始日內報酬計分。MSE 學習日內報酬，Pair 對同一天實際報酬不同的股票學習相對排名。兩種損失各跑同一組 12 種設定。

五多五空各檔絕對權重 10%，按分數降序，同分依股票代碼升序，假設開盤成交、收盤平倉，來回成本 0.2798%。競賽 AR 另採原 MLP 種子 17 的每日 K，與五多五空分開判讀。

候選須比自己家族的 T0 同時提高日均淨收益、年化淨 Sharpe、Rank IC、日 Alpha、同分均分及隨機同分的日均收益，平均切點同分率不得升高。另要求三個不重疊時期至少兩段領先，排除絕對分差最大日仍領先。通過者再以相同條件比較 Pair-T0，按 Sharpe、淨收益及較低複雜度排序。''')
print('\n通過家族內篩選的組別為 '+('、'.join(r['model'] for r in qualified) or '無')+'。再與 Pair-T0 比較後，通過的組別為 '+('、'.join(r['model'] for r in final) or '無')+'。')
table('設定|最大深度|葉數上限|葉最少筆數|輪數|MSE 實際深度|Pair 實際深度|MSE 平均葉數|Pair 平均葉數',([r['model'].split('-')[1],r['depth'],r['leaves'],r['min_leaf'],r['rounds']]+[f"{st.mean(float(z[t]) for z in d if z['model']==a[j]['model']):.2f}" for t in ('depth','leaves') for j in (i,i+12)] for i,r in enumerate(a[:12])))
print('T0 → T1 僅放寬深度，T1 → T2 只放寬葉數，T2 → T3 同時增加深度及葉數。T4、T5 只減少最低樣本，T6、T7 只增加輪數，T8 至 T11 為組合。每棵樹的實際深度取最深葉到根的距離。各日期、每棵樹的葉樣本數及分裂特徵由 days 目錄保存。')
print('## 2　交易結果與市場曝險\n\n日均、累積與回撤以百分比表示，累積採複利。以指定 50 檔的等權日內報酬估計事後 Beta 和日 Alpha。年化用 252 日和零無風險利率。')
table('模型|日均毛 %|日均淨 %|累積淨 %|Sharpe|Sortino|回撤 %|Calmar|Beta|日 Alpha 基點|日均 AR',([r['model'],*fmt(r,'gross mean total',4,100),*fmt(r,'sharpe sortino'),*fmt(r,'max_dd',2,100),*fmt(r,'calmar beta'),*fmt(r,'alpha',2,1e4),*fmt(r,'AR',6)] for r in a))
chart('各設定淨報酬','mean');chart('累積報酬','equity')
print('## 3　同分與排序\n\n切點同分為第 5、6 名與第 45、46 名，分別列百分比。近同分為相鄰分差除以當天 50 檔分數標準差後低於指定門檻的比例，包含完全相同的分數。全日同分視為 100% 近同分。有效群數為各同分群占比平方和的倒數。Rank IC 採每日 Spearman 相關，同分用平均名次。')
table('模型|分數種類|有效群數|多切點 %|空切點 %|近同分 0.001 %|近同分 0.01 %|Rank IC|ICIR|配對正確率',([r['model'],*fmt(r,'distinct effective',2),*fmt(r,'top5 bot5 near001 near01',2,100),*fmt(r,'IC icir pair',4)] for r in a))
chart('切點同分率','boundary');chart('Rank IC','IC')
print('## 4　分期表現與同分敏感度\n\n單位為每日基點。最後 17 日為競賽期的子集。均分依切點剩餘名額分配整個同分群，持股可超過十檔。隨機法每日群內重排 1,000 次，列全期平均。')
table('模型|06/01–09/30|10/01–11/13|11/16–12/18|近 17 日|市場漲|市場跌|均分|隨機',([r['model']]+[fmt(z,'mean',2,1e4)[0] for z in s if z['model']==r['model'] and z['period']!='all']+fmt(r,'fraction random',2,1e4) for r in a))
print('## 5　22 組配對檢定\n\n日均淨分差單位為基點。勝平負為同日淨收益差正、零、負的天數。區間按 5 日連續區塊重抽 5,000 次取 95% 百分位，未作同時區間修正。雙尾 p 值以重抽分差減去樣本均值估計虛無分布，再對 22 個主比較做 Holm 校正。')
pairs=[q for q in read('paired') if q['holm']]
table('模型|對同家族基準|下界|上界|勝／平／負|去最大差日|去自身最賺五日|原 p|Holm p',([q['model'],*fmt(q,'delta lo hi',2,1e4),'／'.join(q[k] for k in ['wins','ties','losses']),*fmt(q,'without drop5',2,1e4),*fmt(q,'p holm',4)] for q in pairs))
print('## 6　複雜度與績效的關係\n\n以下各點代表一組全期設定。多項參數同時變動的圖只作探索。')
for i in range(1,7):chart('複雜度關係圖 '+str(i),'scatter'+str(i))
print('## 7　驗收與研究限制\n\n兩家族 T0 逐日核對既有分數、排序、AR 與五多五空收益。獨立按 CSV 驗算全部 165,600 筆持倉及 3,312 組日組合。這些日期已參與過多次選模，結果尚待新交易日盤前驗證。未納入逐股可放空性、實際借券費、委託簿及部分成交限制。')
print('\n[演算法、輸出定義與重跑方式]('+link+'../README.md)\n')
print(' · '.join(f'[{p.stem}]({link}{p.name})' for p in sorted(O.glob('*.csv'))))
