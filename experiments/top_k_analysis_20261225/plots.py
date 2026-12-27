"""Twelve charts and calibration diagnostics for a completed run."""
import argparse
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt, font_manager
from matplotlib.ticker import PercentFormatter
from run import *

COL=['#2656a4','#008879','#bf5d2c','#8c4c85']
NAMES=['原始樹 A','夜盤樹 C']


def render(folder):
    for p in [Path('C:/Windows/Fonts/msjh.ttc'),Path('/mnt/c/Windows/Fonts/msjh.ttc')]:
        if p.exists():
            font_manager.fontManager.addfont(p)
            plt.rcParams['font.family']=['DejaVu Sans',font_manager.FontProperties(fname=p).get_name()]
            break
    dest=folder/'figures'
    dest.mkdir(exist_ok=True)
    def load(name):
        with (folder/(name+'.csv')).open(encoding='utf-8-sig') as f:
            return list(csv.DictReader(f))
    def select(rows,**filters):
        return [r for r in rows if all(str(v)==r[k] for k,v in filters.items())]
    def series(rows,field,**filters):
        return np.array([float(r[field]) for r in select(rows,**filters)])
    def ks(rows,t,field,mode='ls',method='fraction',period='all',**filters):
        a=select(rows,tree=t,mode=mode,method=method,**filters)
        if 'period' in a[0]:
            a=select(a,period=period)
        return np.array([float(select(a,k=k)[0][field]) for k in KS])
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
        'axes.edgecolor':'#d6dfe9','text.color':'#172c43','axes.labelcolor':'#364f69',
        'xtick.color':'#364f69','ytick.color':'#364f69','legend.frameon':False,'font.size':11})
    def panel(i,title,note,two=False):
        fig,aa=plt.subplots(1,2 if two else 1,figsize=(11,5.6),squeeze=False)
        fig.subplots_adjust(left=.092,right=.96,bottom=.15,top=.695 if two else .74,wspace=.22)
        fig.text(.045,.922,f'TOP K    /    {i:02}         2026.06.01 – 12.18     •     138 DAYS',color='#45637e')
        fig.text(.045,.83,title,size=20)
        fig.text(.045,.775,note,color='#435f79')
        for a in aa[0]:
            a.grid(axis='y',color='#e4ebf0')
            a.set_axisbelow(True)
            a.tick_params(length=0,pad=6)
        return aa[0] if two else aa[0,0]
    def save(i):
        plt.savefig(dest/f'{i:02}.png',dpi=150)
        plt.close()
    def percent(a,unit=1,d=2):
        a.yaxis.set_major_formatter(PercentFormatter(unit,d))
    def axis(a):
        a.set_xticks(range(6),KS)
        a.set_xlabel('K')
    summary=load('summary')
    costs=load('cost_analysis')
    rank=load('ranking_analysis')
    b=load('beta_analysis')
    daily=load('daily')
    ties=[dict(r,method='fraction') for r in load('tie_analysis')]
    monthly=load('monthly')
    x=np.arange(6)
    for i,key,title in [(1,'actual','預測排名與實際日內報酬'),(2,'up','預測排名與實際上漲機率')]:
        a=panel(i,title,'每日排名由高到低，同分名次均分該組結果。細線為各名次，粗線為每五名平均。')
        for j,t in enumerate('AC'):
            v=series(rank,key,period='all',tree=t)
            a.plot(range(1,51),v,color=COL[j],lw=1,alpha=.45)
            a.plot(range(3,51,5),v.reshape(10,5).mean(1),'o-',color=COL[j],label=NAMES[j])
        a.axhline(0 if i==1 else .5,color='#738aa3',ls='--')
        a.set_xlabel('預測排名')
        a.legend()
        percent(a,d=0 if i==2 else 2)
        save(i)
    for i,title,key,source in [(3,'縮小 K 能否提高多空毛報酬？','mean',summary),
                               (7,'多空組合的年化 Sharpe','sharpe',summary),
                               (8,'多空組合的最大回撤','max_dd',summary),
                               (9,'多空各半仍有市場曝險','mean_beta',b)]:
        a=panel(i,title,'多空各占 50%，未扣費。實線為同分均分，虛線為股票代碼排序。'+('  使用過去 60 個完整交易日估算。' if i==9 else ''))
        for j,t in enumerate('AC'):
            for method,style in [('fraction','o-'),('id','s--')]:
                a.plot(x,ks(source,t,key,method=method),style,color=COL[j],label=NAMES[j] if method=='fraction' else None)
        if i in (3,8):
            percent(a)
        axis(a)
        a.legend()
        save(i)
    pair=panel(4,'收益來自哪一側？','同分均分。多方持有前 K，空方取後 K 的負報酬，兩側各自按全額計算。',True)
    for j,t in enumerate('AC'):
        a=pair[j]
        a.bar(x-.18,ks(summary,t,'mean','long'),.36,color=COL[0],label='純多')
        a.bar(x+.18,ks(summary,t,'mean','short'),.36,color=COL[2],label='純空')
        a.set_title(NAMES[j]);a.set_ylim(0,.008)
        a.legend();axis(a);percent(a)
    save(4)
    a=panel(5,'扣費後的多空累積報酬','同分均分，每日來回總成本假設為 0.2798%，按日複利。')
    for i,(t,k) in enumerate([('A',1),('A',5),('C',5),('C',15)]):
        r=select(daily,tree=t,k=k,mode='ls',method='fraction')[:138]
        path=np.cumprod(1+series(r,'value')-.002798)-1
        a.plot(path,color=COL[i],label=f'{t}   K = {k}')
    a.axhline(0,color='gray',lw=.7)
    ticks=[0,21,43,64,84,113,137]
    a.set_xticks(ticks,[r[i]['date'][5:] for i in ticks])
    a.legend(ncol=2);percent(a,d=0);save(5)
    a=panel(6,'交易成本與多空日均淨報酬','同分均分，僅模擬按配置金額收取的成本。橫軸與縱軸皆為百分比。')
    for i,(t,k) in enumerate([('A',1),('A',5),('C',5),('C',15)]):
        a.plot(COSTS,series(costs,'mean',tree=t,k=k,mode='ls',method='fraction',period='all'),'o-',color=COL[i],label=f'{t}   K = {k}')
    a.xaxis.set_major_formatter(PercentFormatter(1,2))
    a.axhline(0,color='gray',lw=.7);a.legend();percent(a);save(6)
    a=panel(10,'隨機決定同分順序，報酬會變多少？','多空組合，1,000 次隨機排序的全期日均毛報酬。線段為第 5 至 95 百分位，叉號為代碼排序。')
    for j,t in enumerate('AC'):
        mid=ks(ties,t,'mc_mean')
        off=x+(j-.5)*.27
        a.errorbar(off,mid,yerr=[mid-ks(ties,t,'p05'),ks(ties,t,'p95')-mid],fmt='o',capsize=5,color=COL[j],label=NAMES[j])
        a.scatter(off,ks(summary,t,'mean',method='id'),marker='x',color=COL[j],s=65)
    a.legend();axis(a);percent(a);save(10)
    a=panel(11,'多空組合各月日均毛報酬','同分均分。數字單位為百分比，12 月僅至 12/18。')
    a.grid(False)
    z=np.array([series(monthly,'mean',tree=t,k=k,method='fraction',mode='ls') for t in 'AC' for k in KS])*100
    lim=abs(z).max()
    a.imshow(z,aspect='auto',cmap='RdBu',vmin=-lim,vmax=lim)
    a.set_xticks(range(7),[f'{m} 月' for m in range(6,13)])
    a.set_yticks(range(12),[f'{t}  /  {k}' for t in 'AC' for k in KS],size=9)
    for (i,j),v in np.ndenumerate(z):
        a.text(j,i,f'{v:+.2f}',ha='center',va='center',size=9,color='white' if abs(v)>.6*lim else '#183048')
    save(11)
    pair=panel(12,'固定猜漲 K 檔的競賽得分','同分依代碼排序。其餘 50 − K 檔全部猜跌，水平虛線為原始樹搭配 MLP 的動態 K。',True)
    for a,key,title in zip(pair,['mean','total'],['日均 AR','累積 AR']):
        for j,t in enumerate('AC'):
            a.plot(x,ks(summary,t,key,'ar','id'),'o-',color=COL[j],label=NAMES[j])
        a.axhline(series(load('baselines'),key,period='all',model='A1')[0],color='#855a82',ls='--',label='A1')
        a.set_title(title);axis(a);a.legend(ncol=3,fontsize=9,loc='lower center');a.set_ylim(bottom=0)
    save(12)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    render(p.parse_args().output)
