"""Print the research report relative to documentation/reports."""
import csv,sys
from pathlib import Path
from statistics import mean
O=Path(sys.argv[1])
link='../../experiments/mlp_anomaly_sensitivity_20261225/'+O.name+'/'
def read(file):
    with (O/(file+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def table(labels,rows):
    print('\n|'+labels+'|')
    print('|---|'+'---:|'*labels.count('|'))
    for row in rows:print('|'+'|'.join(map(str,row))+'|')
    print()
def fmt(r,cols,n=6):
    return [f'{float(r[k]):.{n}f}' for k in cols.split()]
def plot(k):print(f'\n![{k}]({link}figures/{k}.png)\n')
print('''# 哪些資料異常會改變 MLP 預測的上漲家數？

2026/12/25 啟動，12/26 完成 ｜ 138 個交易日 ｜ 9 種處理方式 ｜ 9,660 個單欄擾動情境

**建議保留 M0，優先對 TX_OI 零值和特徵跳動發出警示，核對原始公告後再決定是否修正。** 無候選同時滿足預設的穩定性與 AR 標準。M4 最能限制擾動，M3 在自然歷史的平均 AR 最高。兩者都沒有足夠證據取代原模型。

## 1　12/16 一個數值為何影響兩天？

市場 MLP 用最近兩個有效 TX_OI 觀測的差除以十萬。12/15、16、17 的修正序列為 −93429、−99571、−101935。若中間值變成零，12/17 所見的變化從 −0.06142 變成 +0.93429，12/18 從 −0.02364 變成 −1.01935。兩天輸入方向相反。−99571 採使用者提供的修正快照，尚未獨立核實該欄定義及當時公布時間。

以下固定同一份原始 MSE 排序，僅調整 K。12/17 實際上漲 35 檔，12/18 為 11 檔。這是 Linux 回放。12/17 當時本機保存的 K 為 43，不能用這裡的 46 代表實際提交。''')
e=read('event')
table('處理方式|12/17 K|12/17 AR|12/18 K|12/18 AR',([label]+[v for r in e if r['scenario']==key and r['channel']=='both' for v in [r['K'],*fmt(r,'AR')]] for key,label in zip(['fixed','zero','missing','stale','median','remove'],['修正值','原值 0','缺值，回溯有效值','沿用前值','前 60 期變化中位數推估','訓練與推論移除此欄'])))
print('12/18 只讓錯誤進入訓練歷史，原始輸出約 0.429，K＝21。只改盤前輸入就降至 −0.259，兩者一起改為 −0.523，後兩者都在截斷後得到 K＝0。這兩日保留零值碰巧有較高 AR，無法據此認定資料正確。')
defenses=read('event_defenses')
table('方案|12/17 原值 K|修正 K|12/18 原值 K|修正 K',([m]+[v for q in defenses if q['model']==m for v in (q['K_zero'],q['K_fixed'])] for m in ['M'+str(i) for i in range(9)]))
print('''## 2　十個輸入的壓力測試

每日固定該日已訓練的模型，逐欄模擬零、缺漏、延用前值，以及歷史中心加減 5 或 10 個穩健尺度。比例限制在 0 至 1。全球原始欄位的缺漏回溯至前兩筆有效值，指數為零也走此流程。合成的極端擾動直接施加於特徵值，並非真實錯誤發生機率。每列平均涵蓋 966 個情境。''')
sens=[r for r in read('sensitivity') if r['model']=='M0']
data=sorted([r for r in sens if r['shock']=='all'],key=lambda r:-float(r['mean']))
table('特徵|平均絕對 ΔK|P95|最大|改變 ≥10 比例|設零平均變動',([r['feature'],*fmt(r,'mean p95 maximum ge10',3),*fmt(next(q for q in sens if q['feature']==r['feature'] and q['shock']=='zero'),'mean',2)] for r in data))
print('breadth1、breadth5 是最近一日及五日平均上漲比例，return1、return5 為相應日內平均報酬。整體擾動以五日報酬影響最大，僅看設零情境則是 TX_OI。這衡量輸入敏感度，不等於特徵帶來的預測增益。')
plot('sensitivity')
print('''## 3　九種策略的取捨

M0 使用一層八單元 ReLU、種子 17，以歷史中位數補缺，平均值及標準差縮放，輸出裁至 0–1，乘 50 四捨五入。訓練及預測均限前一完整交易日以前的資訊。保留原本的 10 日資料期限，沒有加入夜盤。M1–M4 重新訓練。M5–M8 僅在偵測到異常時改變決策。

以過去 252 筆有效觀測的中位數和 1.4826 × MAD 估算偏離程度，尺度為零改用標準差。兩者皆為零時，偏離歷史常數才標記。絕對偏離達 5 個尺度、缺值、過期或 TX_OI 零值觸發警示。M4 對每一列按當時歷史辨識極端特徵，最早 30 列僅補缺。M5–M8 遇已知人工缺漏時即使回溯成功仍啟動。''')
S=read('summary')
def period(k):return [q for q in S if q['period']==k]
a=period('all');b=period('competition')
labels=['原始','移除 TX_OI','1%–99% 截尾','全訓練期中位數與 MAD 縮放','異常改缺值並補中位數','限制 10–40','向 25 收縮一半','五種子中位數','固定 25']
table('方案|處理|歷史 MAE|RMSE|平均絕對 ΔK|P95|全期日均 AR|競賽日均 AR',([x['model'],label,*fmt(x,'MAE RMSE mean p95',2),*fmt(x,'AR'),*fmt(y,'AR')] for x,y,label in zip(a,b,labels)))
print('ΔK 一律相對各方案本身未擾動的 K。M4 平均敏感度降低約 65.5%，代價是日均 AR 減少約 0.000531。M3 全期日均 AR 多 0.000118，五日區塊重抽 5,000 次的 95% 區間為 [−0.000331, +0.000713]，且敏感度僅降低約 1%。')
plot('defenses')
print('預設門檻要求平均絕對 ΔK 至少降低 30%、自然歷史 MAE 惡化不超過 5%、日均 AR 減幅不超過 0.0001、競賽期日均 AR 上升。另檢查 P95 是否降低。沒有一組通過。')
for x,v in zip(a[1:],b[1:]):
    assert not (float(x['mean'])<=.7*float(a[0]['mean']) and float(x['MAE'])<=1.05*float(a[0]['MAE']) and float(x['AR'])>=float(a[0]['AR'])-.0001 and float(v['AR'])>float(b[0]['AR']))
print('### 分期日均 AR')
table('方案|6/1–9/30|10/1–11/13|11/16–12/18|11/26–12/18',([m['model']]+[fmt(period(k)[j],'AR')[0] for k in ['phase1','early','competition','recent']] for j,m in enumerate(a)))
plot('ar')
print('''## 4　資料檢查與跨日效應

修正快照有 1,584 筆全球紀錄，台灣加權指數與 TX_OI 同時缺漏五筆。資料日為 9/25、9/28、10/9、10/23、10/26。日期唯一且遞增。遇到缺值會回溯有效紀錄，不能直接把休市視為異常。138 個目標日有 15 天觸發警示。這些標記中可能包含真實的大幅波動。

五個種子為 17、42、87、123、2026。使用截斷、四捨五入後的 K 衡量分歧，有 21 天的家數範圍至少 10 檔，未取整前有 15 天。原版 K ≤ 5 或 ≥ 45 只有 11/9、11/24 兩天，均有特徵警示，樣本太少，無法當成自動回到 25 檔的證據。''')
group=read('groups')
table('方案|警示日平均 AR 差|其餘日平均 AR 差|種子分歧日 MAE',([m['model']]+[fmt(next(r for r in group if r['model']==m['model'] and r['group']==k),f)[0] for k,f in [('trigger','delta'),('ordinary','delta'),('disagree','MAE')]] for m in a))
print('每月第一個完整交易日注入零值或 +10 個尺度的單列特徵錯誤，當日只改輸入，後五天用正確的當日輸入重訓。每個特徵各有 14 次注入。此處用單列錯誤隔離歷史污染，原始 TX_OI 跨兩天的差分效應另見第 1 節。')
tr=read('persistence')
table('特徵|當日|+1|+2|+3|+4|+5',([f]+[f"{mean(int(r['abs_delta']) for r in tr if r['feature']==f and int(r['lag'])==i):.2f}" for i in range(6)] for f in sorted(set(q['feature'] for q in tr))))
plot('carryover')
print('## 5　重現與限制\n\n第二輪修正剛好五個尺度的浮點門檻。兩輪的 daily.csv 完全相同。資料來源日均在截止日以內，無完整盤前發布時間可供查核。138 日已用於探索，尚需新資料驗證。')
print('\n[重跑說明]('+link+'../README.md)\n')
print(' · '.join(f'[{p.stem}]({link}{p.name})' for p in sorted(O.glob('*.csv'))))
