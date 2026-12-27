import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt,font_manager
import numpy as np
import csv,sys
from pathlib import Path
P=Path(sys.argv[1])
F=P/'figures'
F.mkdir(exist_ok=True)
font=Path('/mnt/c/Windows/Fonts/msjh.ttc')
font_manager.fontManager.addfont(font)
plt.rcParams.update({'font.family':['DejaVu Sans',font_manager.FontProperties(fname=font).get_name()],'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'font.size':11,'axes.unicode_minus':False})
colors=['#456189','#0b856b','#cb642a','#895bab']
labels=['A  平方誤差','B  成對排序','C  報酬差加權','D  每日標準化']
def load(name):
    with (P/(name+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def series(name,field,**filters):
    rows=load(name)
    return np.array([[float(r[field]) for r in rows if r['model']==m and all(r[k]==v for k,v in filters.items())] for m in 'ABCD'])
def daily(k):return series('daily_portfolio',k)
def panel(i,title,sub='嚴格五多五空 ｜ 假設來回成本 0.2798% ｜ 2026/06/01 – 12/18'):
    global fig,ax,num
    num=i
    fig,ax=plt.subplots(figsize=(10,5.5))
    fig.subplots_adjust(left=.1,right=.95,bottom=.19,top=.77)
    fig.text(.08,.89,title,size=19,weight='bold',color='#193653')
    fig.text(.08,.82,sub,color='#566779')
    ax.grid(axis='y',alpha=.22)
    ax.set_axisbelow(True)
    ax.axhline(0,color='#8596a3',lw=.9)
def save(legend=True):
    if legend:fig.legend(loc='lower center',ncol=4,frameon=False)
    fig.savefig(F/f'{num:02}.png',dpi=150)
    plt.close(fig)
def lines(v,ticks=None):
    for y,l,c in zip(v,labels,colors):ax.plot(y,label=l,color=c,lw=1.8,marker='o' if ticks else None)
    if ticks:ax.set_xticks(range(len(ticks)),ticks)
    else:
        dates=[r['date'][5:] for r in load('daily_portfolio')[:138]]
        ax.set_xticks(range(0,138,17),dates[::17])
    save()
def bars(v,ticks):
    for i,(y,l,c) in enumerate(zip(v,labels,colors)):ax.bar(np.arange(len(ticks))+.19*(i-1.5),y,.18,label=l,color=c)
    ax.set_xticks(range(len(ticks)),ticks)
    save()
x=daily('net')
p=np.cumprod(1+x,axis=1)
panel(1,'01    累積淨報酬（%）')
lines(100*(p-1))
panel(2,'02    距離歷史淨值高點的回撤（%）')
lines(100*(p/np.maximum.accumulate(np.c_[np.ones(4),p],axis=1)[:,1:]-1))
for i,y,name in [(3,x*100,'每日淨報酬分布（%）'),(5,daily('ic'),'每日排名相關係數分布')]:
    panel(i,f'0{i}    '+name,'箱體涵蓋第 25 至 75 百分位，黑線為中位數，圓圈為離群值')
    b=ax.boxplot(y.T,patch_artist=True,medianprops={'color':'#172b40','linewidth':2})
    for box,color in zip(b['boxes'],colors):box.set_facecolor(color);box.set_alpha(.65)
    ax.set_xticks(range(1,5),labels);save(False)
panel(4,'04    多空兩端的平均每日毛報酬（%）','每側獨立投入 100% ｜ 空方報酬已反號')
bars(np.c_[daily('long').mean(1),daily('short').mean(1)]*100,['前五名做多','後五名做空'])
panel(6,'06    各排名組的實際日內報酬（%）','每組十檔，跨組同分者均分，每日等權')
lines(np.column_stack([series('ranking_metrics',f'q{i}',period='all') for i in range(1,6)])*100,['1–10','11–20','21–30','31–40','41–50'])
panel(7,'07    每側持股檔數與日均淨報酬（%）','多空各半，來回成本 0.2798%')
lines(series('cost_analysis','mean',strategy='ls',extra_short='0',cost='0.002798')*100,[1,3,5,10,15,25])
panel(8,'08    來回成本與日均淨報酬（%）','固定五多五空，橫軸為每次來回成本情境')
lines(series('cost_analysis','mean',strategy='ls',extra_short='0',K='5')*100,['0%','0.20%','0.2798%','0.3425%','0.485%'])
panel(9,'09    切點同分的交易日占比（%）','分別檢查多方及空方的第五檔與第六檔')
bars(np.column_stack([series('tie_analysis',k,period='all') for k in ('top','bottom')])*100,['多方','空方'])
panel(10,'10    市場曝險與調整後淨報酬','市場代理為 50 檔等權日內報酬，橫軸為事後 Beta，縱軸為每日 Alpha（基點）')
for i,r in enumerate(r for r in load('summary') if r['period']=='all'):
    ax.scatter(float(r['beta']),float(r['alpha'])*10000,s=95,color=colors[i],label=labels[i])
save()
panel(11,'11    配對日均淨報酬差（基點）','連續五日區塊重抽 5,000 次 ｜ 95% 區間 ｜ 右方模型為對照')
for i,r in enumerate(r for r in load('paired_comparison') if r['period']=='all'):
    a,b,d=[float(r[t])*1e4 for t in ('block_low','block_high','delta')]
    ax.errorbar(r['model']+' − '+r['other'],d,yerr=[[d-a],[b-d]],fmt='o',capsize=5,color='#007870')
save(False)
panel(12,'12    競賽累積 AR','各組使用同一份市場 MLP 的每日 K，依競賽定義加總，未扣交易成本')
lines(daily('ar').cumsum(1))
