"""Independent rank/score checks, calibration buckets and spread table."""
from itertools import permutations
from run import *


def diagnostics(folder):
    def load(key):
        with (folder/(key+'.csv')).open(encoding='utf-8-sig') as f:
            return list(csv.DictReader(f))
    toy=np.array([[4,4,4,4,4,1],[4,3,2,1,0,-1],[1,1,1,1,1,1]],float)
    for k in [1,2,3]:
        for t in toy:
            orders=[list(o) for o in permutations(range(len(t))) if np.all(np.diff(t[list(o)])<=0)]
            a,b=allocations(t[None,:],k,'fraction')
            for vec,side in [(a,slice(0,k)),(b,slice(-k,None))]:
                want=np.mean([[i in row[side] for i in range(len(t))] for row in orders],axis=0)
                np.testing.assert_allclose(vec[0],want)
    dates,codes,y,beta,scores,bases,tx=inputs()
    old={(r['tree'],r['date']):r for r in read(SOURCE/'ranking_daily.csv')}
    stats={(r['tree'],r['k'],r['mode'],r['method'],r['date']):float(r['value']) for r in load('daily')}
    assert len(stats)==13344
    for tag,z in zip('AC',scores):
        for i,q in enumerate(z):
            order=sorted(range(50),key=lambda j:(-q[j],codes[j]))
            vals=y[i,order]
            for k in KS:
                long=vals[:k].mean()
                short=-vals[-k:].mean()
                ar=(sum(vals[:k])-sum(vals[k:]))/50
                for mode,v in zip(MODES,[long,short,(long+short)/2,ar]):
                    assert abs(v-stats[tag,str(k),mode,'id',dates[i]])<1e-12
                if i<137 and k in [5,10]:
                    prev=old['plain' if tag=='A' else 'night',dates[i]]
                    assert abs(long-float(prev['top'+str(k)]))<1e-12
                    assert abs(short+float(prev['bottom'+str(k)]))<1e-12
    for r in load('tie_analysis'):
        assert abs(float(r['expected'])-float(r['mc_mean']))<=5*float(r['mc_sd'])/np.sqrt(1000)+1e-12
    spreads=[]
    for r in load('summary'):
        if r['mode']=='ls':
            spreads.append(dict(tree=r['tree'],method=r['method'],period=r['period'],k=r['k'],
                           top_minus_bottom=2*float(r['mean']),long_short=float(r['mean'])))
    bins=[]
    # Fixed forecast bands for description only; no refit on evaluation labels.
    edges=[-np.inf,-.005,-.002,-.001,0,.001,.002,.005,np.inf]
    for tag,z in zip('AC',scores):
        for period,(a,b) in PERIODS.items():
            if b>len(z):
                continue
            for lo,hi in zip(edges,edges[1:]):
                mask=(z[a:b]>=lo)&(z[a:b]<hi)
                if mask.any():
                    bins.append(dict(tree=tag,period=period,lower_inclusive=lo,upper_exclusive=hi,
                        n=mask.sum(),predicted=z[a:b][mask].mean(),actual=y[a:b][mask].mean(),
                        up=(y[a:b][mask]>0).mean()))
    for key,records in [('spreads',spreads),('calibration',bins)]:
        if (folder/(key+'.csv')).exists():
            assert load(key)==[{k:str(v) for k,v in row.items()} for row in records]
        else:
            write(folder/(key+'.csv'),records)
    print('Passed tie enumeration, 13344 unique daily rows, 6672 ID scores, 137 days of top/bottom 5 & 10 and all Monte Carlo checks.')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    diagnostics(parser.parse_args().output)
