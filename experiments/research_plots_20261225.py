"""Generate report figures using completed tables, with YYYY-MM-DD x labels."""
from pathlib import Path
import csv,sys
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager
import numpy as np
font=Path('/mnt/c/Windows/Fonts/msjh.ttc')
if font.exists():
    font_manager.fontManager.addfont(font)
    plt.rcParams['font.family']=['DejaVu Sans',font_manager.FontProperties(fname=font).get_name()]
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'font.size':11,'axes.unicode_minus':False})
P=Path(sys.argv[1])
F=P/'figures'
F.mkdir(exist_ok=True)
def read(n):
    with (P/(n+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def arr(rows,k):return np.array([float(r[k]) for r in rows])
colors=['#335E8D','#0A877D','#C26926','#A1547D']
def plot(title,sub):
    global fig,ax
    fig,ax=plt.subplots(figsize=(10.6,5.8))
    fig.subplots_adjust(left=.11,right=.95,bottom=.19,top=.77)
    fig.text(.08,.89,title,size=19,color='#193653')
    fig.text(.08,.82,sub,color='#566779')
    ax.grid(axis='y',alpha=.2)
    ax.set_axisbelow(True)
def save(name):
    if ax.get_legend_handles_labels()[0]:fig.legend(loc='lower center',ncol=5,frameon=False)
    fig.savefig(F/(name+'.png'),dpi=145);plt.close(fig)
def trend(rows,models,k,kind):
    for i,m in enumerate(models):
        r=[a for a in rows if a['model']==m]
        x=arr(r,k)
        if kind=='compound':x=100*((1+x).cumprod()-1)
        if kind=='sum':x=x.cumsum()
        ax.plot(x,label=m,color=colors[i],lw=1.65)
    ax.set_xticks(np.arange(0,138,17),[a['date'][5:] for a in r[::17]])
    ax.axhline(0,lw=.7,color='#657580')
s=[r for r in read('summary') if r['period']=='all']
rows=read('daily')
if 'MAE' in s[0]:
    a=[r for r in read('sensitivity') if r['model']=='M0' and r['shock']=='all']
    a.sort(key=lambda r:float(r['mean']))
    plot('哪個輸入最容易改變 K？','各特徵平均絕對家數變動 ｜ 每欄七種擾動 × 138 天 ｜ 未套用防護')
    ax.barh([r['feature'] for r in a],arr(a,'mean'),color=colors[0])
    fig.subplots_adjust(left=.17)
    save('sensitivity')
    plot('九種處理方式的穩定性與競賽表現','橫軸為人工擾動平均 |ΔK|（檔），縱軸為自然歷史日均 AR（基點），左上方較佳')
    for r in s:
        x=float(r['mean']);y=float(r['AR'])*10000
        ax.scatter(x,y,s=75,color=colors[int(r['model'][1])%4])
        ax.annotate(r['model'],(x,y),xytext=(7,4),textcoords='offset points')
    ax.margins(.14)
    save('defenses')
    plot('自然歷史的競賽累積 AR','固定 MSE 個股排序 ｜ 原始、穩健縮放、異常補值與異常固定 25 檔')
    trend(rows,['M0','M3','M4','M8'],'AR','sum');save('ar')
    plot('單一特徵錯誤進入後續訓練的影響','橫軸為注入後交易日，縱軸為平均 |ΔK|（檔） ｜ 每月首日注入一次')
    track=read('persistence')
    for i,f in enumerate(sorted(set(a['feature'] for a in track))):
        ax.plot([np.mean([float(a['abs_delta']) for a in track if a['feature']==f and int(a['lag'])==t]) for t in range(6)],label=f,color=colors[i],marker='o')
    save('carryover')
else:
    groups=[s[:12],s[12:]]
    diag=read('structure')
    for r in s:
        r['used']=np.mean([float(q['leaves']) for q in diag if q['model']==r['model']])
    for i,(x,y,title,sub) in enumerate([
        ('distinct','IC','分數種類與排序能力','日均分數種類 → 日均 Rank IC'),
        ('boundary','mean','切點同分與獲利','多空平均切點同分率 → 日均淨報酬（基點）'),
        ('boundary','sharpe','切點同分與風險調整後績效','多空平均切點同分率 → 年化淨 Sharpe'),
        ('depth','max_dd','深度與最大回撤','最大深度 → 最大回撤（%）'),
        ('used','mean','實際葉數與樣本外表現','每棵樹平均實際葉數 → 日均淨報酬（基點）'),
        ('rounds','beta','模型複雜度與市場曝險','Boosting 輪數 → 事後 Beta，點面積依實際葉數調整')]):
        plot(title,sub+' ｜ 大圓環為 T0')
        for j,g in enumerate(groups):
            u=arr(g,x);v=arr(g,y)*{'mean':1e4,'max_dd':100}.get(y,1)
            ax.scatter(u,v,c=colors[j],s=35+6*arr(g,'used'),alpha=.74,label=['MSE','Pairwise'][j])
            ax.scatter(u[:1],v[:1],edgecolors=colors[j],facecolors='none',s=230)
        save(f'scatter{i+1}')
    for field,title,scale in [('mean','日均淨報酬（基點）',1e4),('boundary','多空切點平均同分率（%）',100),('IC','日均 Rank IC',1)]:
        plot(title,'相同 T 編號使用相同的樹設定 ｜ 固定五多五空 ｜ 138 個交易日')
        for j,g in enumerate(groups):
            ax.bar(np.arange(12)+.37*(j-.5),scale*arr(g,field),.36,color=colors[j],label=['MSE','Pairwise'][j])
        ax.set_xticks(range(12),[f'T{i}' for i in range(12)])
        ax.axhline(0,lw=.7,color='#657580');save(field)
    plot('累積淨報酬（%）','各家族基準與全期 Sharpe 最高的非基準設定 ｜ 假設每次來回成本 0.2798%')
    trend(rows,[r['model'] for g in groups for r in [g[0],max(g[1:],key=lambda a:float(a['sharpe']))]],'net','compound')
    save('equity')
