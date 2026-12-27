"""Render six research figures from the scored days only."""
import argparse
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt, font_manager
from matplotlib.ticker import PercentFormatter

COLORS=['#36568e','#02917f','#d27b21','#933d77']
NAMES=['A    Baseline','B    MLP + TX','C    Tree + TX','D    Both + TX']
INK='#192e48'
GRAY='#516882'
FILES=['cumulative','distribution','breadth','night_market','quintiles','regimes']


def read(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def main(out):
    dest=out/'figures'
    dest.mkdir(exist_ok=True)
    for path in [Path('C:/Windows/Fonts/msjh.ttc'),Path('/mnt/c/Windows/Fonts/msjh.ttc')]:
        if path.exists():
            font_manager.fontManager.addfont(path)
            plt.rcParams['font.family']=['DejaVu Sans',font_manager.FontProperties(fname=path).get_name()]
            break
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
                         'axes.edgecolor':'#c9d5df','axes.labelcolor':GRAY,'xtick.color':GRAY,
                         'ytick.color':GRAY,'text.color':INK,'font.size':11,'legend.frameon':False})
    rows=[r for r in read(out/'daily.csv') if r['ar']]
    a=rows[::4]
    ar=np.array([float(r['ar']) for r in rows]).reshape(-1,4)
    k=np.array([float(r['k']) for r in rows]).reshape(-1,4)
    y=np.array([float(r['actual_up']) for r in a])
    days=np.arange(len(y))
    ticks=[0]+[i for i in days[1:] if a[i-1]['date'][5:7]!=a[i]['date'][5:7]]+[days[-1]]
    ticks=[i for i in ticks if i!=ticks[-2] or ticks[-1]-i>6]

    def panel(n,title,subtitle):
        fig,ax=plt.subplots(figsize=(10.8,5.6))
        fig.subplots_adjust(left=.105,right=.96,bottom=.16,top=.74)
        fig.text(.045,.925,f'TX    /    0{n}      •      TREE + MLP      /      2026.06.01 – 12.17      /      137 DAYS',size=10,color=GRAY)
        fig.text(.045,.84,title,size=20)
        fig.text(.045,.78,subtitle,size=11,color=GRAY)
        ax.grid(axis='y',color='#e4ebf0')
        ax.set_axisbelow(True)
        ax.tick_params(length=0,pad=8)
        return fig,ax

    def save(i):
        with (dest/(FILES[i-1]+'.png')).open('xb') as f:
            plt.savefig(f,format='png',dpi=155)
        plt.close()

    def timeaxis(ax):
        ax.set_xticks(ticks,[a[i]['date'][5:].replace('-','/') for i in ticks])
        ax.set_xlim(0,len(y)-1)
        for d in ['2026-10-01','2026-11-16']:
            ax.axvline(next(i for i,r in enumerate(a) if r['date']==d),color='#8ca1b2',lw=1,ls='--')

    fig,ax=panel(1,'四組模型的累積 AR','每日 AR 直接加總，虛線標示 10/01 與 11/16。')
    for j in range(4):
        ax.plot(days,ar[:,j].cumsum(),color=COLORS[j],label=NAMES[j],lw=1.9)
    ax.legend(ncol=2,loc='upper left')
    ax.set_ylabel('Cumulative AR')
    timeaxis(ax)
    save(1)

    fig,ax=panel(2,'每日 AR 分布','每格寬 0.005，四組使用相同的區間。')
    edges=np.arange(np.floor(ar.min()/.005),np.ceil(ar.max()/.005)+1)*.005
    ax.hist(ar,bins=edges,color=COLORS,label=NAMES,rwidth=.92)
    ax.axvline(0,ls='--',color=GRAY,lw=1)
    ax.set_xlabel('Daily AR')
    ax.set_ylabel('Days')
    ax.legend(ncol=1)
    save(2)

    fig,ax=panel(3,'實際上漲家數與 MLP 預測','A、C 共用原始 MLP，B、D 共用加入夜盤的 MLP。')
    ax.fill_between(days,y,color='#dae2eb',label='Actual')
    for j,label in enumerate(['A / C','B / D']):
        ax.plot(days,k[:,j],color=COLORS[j],label=label,lw=1.7)
    timeaxis(ax)
    ax.legend(ncol=3,loc='upper left')
    ax.set_ylim(0,56)
    ax.set_ylabel('Stocks')
    save(3)

    night=np.array([float(r['night']) for r in a])
    market=np.array([float(r['market']) for r in a])
    fig,ax=panel(4,'台指期夜盤與台股日內平均報酬',f'每點代表一個交易日。直線為全期描述性迴歸，Pearson r = {np.corrcoef(night,market)[0,1]:+.3f}。')
    ax.scatter(night,market,color=COLORS[0],alpha=.72,s=26)
    xx=np.array([night.min(),night.max()])
    ax.plot(xx,np.polyval(np.polyfit(night,market,1),xx),color=COLORS[2])
    for axis in [ax.xaxis,ax.yaxis]:
        axis.set_major_formatter(PercentFormatter(1,0))
    ax.axhline(0,color=GRAY,lw=.7)
    ax.axvline(0,color=GRAY,lw=.7)
    ax.set_xlabel('TX night return')
    ax.set_ylabel('50-stock mean return')
    save(4)

    fig,ax=panel(5,'樹模型的五分組平均日內報酬','依每日預測由高至低分成五組，每組十檔。Q1 為預測最高的十檔。')
    items=[r for r in read(out/'ranking_analysis.csv') if r['period']=='all']
    for j,r in enumerate(items):
        ax.bar(np.arange(5)+.35*(j-.5),[float(r[f'Q{i+1}']) for i in range(5)],.34,
               color=COLORS[2*j],label=['A / B    Baseline','C / D    Tree + TX'][j])
    ax.set_xticks(range(5),[f'Q{i+1}' for i in range(5)])
    ax.yaxis.set_major_formatter(PercentFormatter(1,2))
    ax.axhline(0,color=GRAY,lw=.8)
    ax.legend()
    save(5)

    fig,ax=panel(6,'不同夜盤漲跌幅下的日均 AR','括號內為天數，極端行情樣本少，應搭配全期間結果解讀。')
    rows=read(out/'regimes.csv')
    for j in range(4):
        ax.bar(np.arange(5)+.2*(j-1.5),[float(r['mean_ar'] or 'nan') for r in rows[j::4]],.19,
               color=COLORS[j],label=NAMES[j])
    ax.set_xticks(range(5),[r['regime']+'\n('+r['n']+')' for r in rows[::4]])
    ax.axhline(0,color=GRAY,lw=.8)
    ax.legend(ncol=2)
    ax.set_ylabel('Mean AR')
    save(6)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    main(p.parse_args().output)
