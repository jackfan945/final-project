"""Compile numerical tables only from the completed study."""
import csv,sys
from pathlib import Path
O=Path(sys.argv[1])
link='../../experiments/pairwise_ranking_20261225/'+O.name+'/'
def read(name):
    with (O/(name+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def get(name,key='all'):
    return [r for r in read(name) if r.get('period','all')==key]
def table(labels,rows):
    print('\n|'+labels+'|')
    print('|---|'+'---:|'*labels.count('|'))
    for row in rows:print('|'+'|'.join(row)+'|')
    print()
def fields(r,names,m=1,dec=3):
    return [f'{float(r[n])*m:.{dec}f}' for n in names.split()]
def show(name,labels,cols,m=1,dec=3):
    table('組別|'+labels,([r['model']]+fields(r,cols,m,dec) for r in get(name)))
def charts(*ns):
    labels=['','累積淨報酬','回撤','淨報酬分布','多空兩端','排名相關','分組報酬','持股檔數','交易成本','切點同分','市場曝險','配對分差','競賽 AR']
    for n in ns:print(f'\n![{labels[n]}]({link}figures/{n:02}.png)\n')
print('''## 1　五多五空的交易結果

2026/06/01–12/18 共 138 個共同交易日，按分數降序，同分按代碼升序。前五名各 +10%，後五名各 −10%，開盤進場、收盤平倉。下表以百分比呈現，區間為日均淨報酬的五日移動區塊重抽樣 95% 區間。去五日指各組刪掉本身獲利最高的五天後的日均淨報酬。''')
show('summary','日均毛|日均淨|下界|上界|去五日|複利累積淨|最大回撤|日勝率','gross mean lo hi drop5 total max_dd win_rate',100,4)
show('summary','年化 Sharpe|Sortino|Calmar|獲利因子|事後 Beta|日 Alpha（小數）','sharpe sortino calmar profit_factor beta alpha',1,5)
print('年化按 252 日、無風險利率零。損益兩平來回成本等於日均毛報酬。事後 Beta 與日 Alpha 以每日淨報酬對指定 50 檔等權日內報酬迴歸，僅控制這一個市場因子。')
charts(1,2,3)
print('## 2　收益來源與穩定性\n\n分期日均淨報酬（%）。近期 17 天包含在競賽 25 天中。高低波動按前 20 個交易日市場日內報酬標準差的樣本中位數分組，前 20 天不列入，僅供事後分析。')
for name,cols in [('summary','mean'),('competition_ar','mean')]:
    if name=='competition_ar':break
    table('期間|天數|A|B|C|D',([title,str(get(name,key)[0]['n'])]+[fields(r,cols,100,4)[0] for r in get(name,key)] for key,title in zip(['phase1','early','competition','recent','up','down','high','low'],['06/01–09/30','10/01–11/13','11/16–12/18','11/26–12/18','市場上漲','市場下跌','高波動','低波動'])))
show('summary','多方毛（%）|空方毛（已反號，%）','long short',100,4)
show('beta_analysis','多方事前 Beta|空方標的事前 Beta|組合事前 Beta','long_beta short_beta predicted_beta')
print('事前 Beta 只用當日前 60 個完整交易日。組合取兩側事前 Beta 差的一半。')
charts(4,10)
print('## 3　排序品質與同分敏感度\n\nRank IC 取每日 Spearman 相關，同分用平均名次。ICIR 為均值除以樣本標準差。配對排除實際同報酬，預測同分給半分。前後五命中率按實際排名邊界的同分比例計入。')
show('ranking_metrics','IC|ICIR|IC 缺值天數|配對正確率|按報酬差加權|前五命中|後五命中','ic icir undefined pair weighted precision_top precision_bottom',1,4)
show('tie_analysis','平均分數種類|多方同分率|空方同分率|多方邊界群大小|空方邊界群大小','distinct top bottom size_top size_bottom')
print('下表為日均淨報酬（%）。均分會持有超過十檔。隨機法在同分群內每日重排 1,000 次，維持五多五空。P05 與 P95 描述挑股順序的不確定性。')
show('tie_analysis','按代碼|均分|隨機平均|P05|P95','id fraction random p05 p95',100,4)
charts(5,6,9)
print('## 4　配對改善是否可靠\n\n每列用左組減右組，差值以每日基點表示。勝、平、負為每日淨報酬差正、零、負的天數。每次抽取連續五個交易日，有放回抽滿原期間，重複 5,000 次。區間未校正多重比較。')
table('配對|日均差|95% 下界|上界|勝／平／負|最大差日|去該日後|五日滾動勝率',([r['model']+'−'+r['other']]+fields(r,'delta block_low block_high',10000,2)+['／'.join(r[t] for t in ('wins','ties','losses')),r['excluded']]+fields(r,'without',10000,2)+fields(r,'rolling_win') for r in get('paired_comparison')))
charts(11)
print('入選須同時勝過 A 的日均淨報酬、Sharpe、日 Alpha，三個不重疊期間至少兩段領先，去最大差日後仍領先，且均分及隨機平均均改善。若有多組，按 Sharpe 再按日均淨報酬排序。')
s=get('summary')
def win(r):
    m=r['model']
    p=next(v for v in get('paired_comparison') if v['other']=='A' and v['model']==m)
    n=sum(float(get('summary',k)[ord(m)-65]['mean'])>float(get('summary',k)[0]['mean']) for k in ('phase1','early','competition'))
    flags=[float(r[k])>float(s[0][k]) for k in ('mean','sharpe','alpha')]+[n>=2]+[float(p[k])>0 for k in ('without','fraction','random')]
    return [m]+['通過' if b else '未過' for b in flags]+['是' if all(flags) else '否']
table('組別|日均淨|Sharpe|Alpha|分期|去最大差|均分|隨機|入選',[win(r) for r in s[1:]])
print('## 5　成本與持股檔數\n\n表內為固定五多五空日均淨報酬（%），額外空方成本僅計入半數資金。未驗證逐日可放空性、借券供給、最低費用、漲跌停、稅費明細、整張限制與實際成交價格。')
table('來回成本|空方額外|A|B|C|D',([f'{c*100:.4f}%',f'{e*100:.2f}%']+[fields(r,'mean',100,4)[0] for r in read('cost_analysis') if r['strategy']=='ls' and r['K']=='5' and float(r['cost'])==c and float(r['extra_short'])==e] for c,e in [(0,0),(.002,0),(.002798,0),(.003425,0),(.00485,0),(.002798,.0005),(.002798,.001),(.002798,.002)]))
charts(7,8)
print('## 6　競賽 AR（次要指標）\n\n沿用原始市場 MLP 種子 17 每天的 K，前 K 檔猜漲、其餘猜跌。AR 為方向乘日內報酬的等權平均，未扣成本。')
show('competition_ar','日均 AR|累積 AR','mean total',1,6)
charts(12)
print('## 7　重現與資料來源\n\n[訓練及驗證說明]('+link+'../README.md)\n')
print(' · '.join(f'[{p.stem}]({link}{p.name})' for p in sorted(O.glob('*.csv'))))
