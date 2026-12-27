"""Five views of the fixed 137-day comparison."""
from ensemble import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def rows(name):
    with (HERE/'results01'/(name+'.csv')).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def main():
    folder=HERE/'results01/figures'
    folder.mkdir(exist_ok=False)
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
                        'axes.edgecolor':'#b8c7d4','text.color':'#19324c','legend.frameon':False})
    names=['A1','D3','D2x1.50','C1','C3']
    colors=dict(zip(names,['#185e8b','#bd5761','#d78920','#008872','#7455a1']))
    def save(file,title,y):
        plt.title(title,loc='left',pad=16,fontsize=15)
        plt.ylabel(y)
        plt.grid(axis='y',alpha=.2)
        plt.tight_layout()
        plt.savefig(folder/(file+'.png'),dpi=150)
        plt.close()
    daily=rows('daily')
    roll=rows('rolling_5day')
    dates=[r['date'][5:] for r in daily if r['model']=='A1' and r['ar']]
    ticks=[0,21,43,64,84,113,136]
    plt.figure(figsize=(10,4.6))
    for name in names:
        x=[float(r['ar']) for r in daily if r['model']==name and r['ar']]
        plt.plot(np.cumsum(x),label=name,color=colors[name])
    plt.axvline(113,ls='--',color='#8390a3')
    plt.xticks(ticks,[dates[i] for i in ticks])
    plt.legend(ncol=3)
    save('cumulative','Cumulative AR   /   137 sessions, evaluation starts Nov 16','AR')
    plt.figure(figsize=(10,4.3))
    for name in names:
        x=sorted(float(r['ar']) for r in roll if r['period']=='competition' and r['model']==name)
        plt.step(x,np.arange(1,21)*5,where='post',color=colors[name],label=name)
    plt.xlabel('Five-day cumulative AR')
    plt.legend()
    save('distribution','Five-day distribution   /   20 overlapping competition windows','Cumulative frequency (%)')
    items=sorted([r for r in rows('summary') if r['period']=='competition' and r['model']!='A1'],key=lambda r:float(r['beat5']))
    plt.figure(figsize=(12,4.8))
    plt.bar([r['model'] for r in items],[100*float(r['beat5']) for r in items],color=[colors.get(r['model'],'#95b2c7') for r in items])
    plt.xticks(rotation=60,ha='right')
    plt.axhline(60,color='#c26b20',ls='--')
    save('beat','Share of five-day windows beating A1   /   20 windows, ties excluded from wins','Wins (%)')
    plt.figure(figsize=(10,4.3))
    for name in ['A1','A2','A3','B2','H1']:
        x=[int(r['k']) for r in daily if r['model']==name and r['ar']]
        plt.hist(x,np.arange(-.5,52,2),histtype='step',label=name,lw=1.9)
    plt.legend()
    plt.xlabel('Stocks predicted up (K)')
    save('counts','Predicted breadth   /   137 sessions','Days per two-count bin')
    days=[load(SOURCE/'days'/f'{r["date"]}.json') for r in daily if r['model']=='A1' and r['ar']]
    plt.figure(figsize=(10,4.3))
    for key,color in [('plain','#185e8b'),('night','#008872')]:
        x=np.array([[d['fits'][key][s] for s in SEEDS] for d in days])
        plt.plot(50*x.std(1),label=key,color=color)
    plt.xticks(ticks,[dates[i] for i in ticks])
    plt.legend()
    save('seeds','Disagreement across five seeds   /   before rounding','Standard deviation of 50p')


if __name__=='__main__':
    main()
