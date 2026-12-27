"""Fixed 2026-06-01 to 12-17 study. Run with --output NEW_DIRECTORY."""
import argparse
import csv
import math
import sys
from pathlib import Path
from collections import defaultdict
from statistics import mean, stdev, linear_regression
from solve import optimize

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/exposure_compare_20261115_v3'))
import daily_v3 as core
REPLAY = ROOT/'experiments/count_policy_20261211/replay01'
CAPS = dict(C=.10,D=.05,E=.01)


def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def save(path,rows):
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def predictions():
    data = defaultdict(dict)

    def record(r,code,score,pick):
        d = r['date']
        assert r['source_date'] < d and code not in data[d]
        assert math.isfinite(float(score)) and pick in ('0','1')
        data[d][code] = (float(score),int(pick))

    for r in read(REPLAY/'predictions.csv'):
        record(r,r['code'],r['tree'],r['mlp'])
    for day in [11,14,15,16,17]:
        d = f'2026-12-{day}'
        folder = ROOT/'submissions/phase2'/d/'tree_mlp_01'
        submitted = {r['id']:r[d] for r in read(folder/'submission.csv')}
        for r in read(folder/'prediction_details.csv'):
            assert r['date']==d and submitted[r['stock_id']]==r['prediction']
            record(r,r['stock_id'],r['expected_return'],r['prediction'])
    assert len(data)==137 and all(len(x)==50 and x.keys()==data[min(data)].keys() for x in data.values())
    return data


def returns(stocks):
    rows = [{r['date']:core.valid_return(r) for r in core.old.read_csv(ROOT/f'data/merged/{s}.csv')}
            for s in stocks]
    return {d:[r[d] for r in rows] for d in sorted(rows[0])
            if d not in core.CLOSED and all(r.get(d) is not None for r in rows)}


def summarize(rows):
    output = []
    for label,first,last in [('phase1','06-01','09-30'),('early','10-01','11-13'),
                             ('competition','11-16','12-17'),('all','06-01','12-17')]:
        block = [r for r in rows if first<=r['date'][5:]<=last]
        groups = {g:[r for r in block if r['model']==g] for g in 'ABCDE'}
        for g,items in groups.items():
            ar = [r['ar'] for r in items]
            total = peak = draw = 0.
            for a in ar:
                total += a
                peak = max(total,peak)
                draw = max(draw,peak-total)
            entry = dict(period=label,model=g,n=len(items),mean_ar=mean(ar),sum_ar=total,
                         sd=stdev(ar),max_drawdown=draw,mean_abs_beta=mean(abs(r['beta']) for r in items),
                         realized_beta=linear_regression([r['market'] for r in items],ar).slope,
                         changed_days=sum(r['added_vs_B']>0 for r in items),
                         mean_added=mean(r['added_vs_B'] for r in items))
            for base in 'AB':
                delta = [a-r['ar'] for a,r in zip(ar,groups[base],strict=True)]
                idx = max(range(len(delta)),key=lambda i:abs(delta[i]))
                w,l = sum(x>1e-12 for x in delta),sum(x< -1e-12 for x in delta)
                entry.update({f'delta_{base}':mean(delta),f'wtl_{base}':f'{w}/{len(ar)-w-l}/{l}',
                              f'removed_{base}':items[idx]['date'] if w+l else '',
                              f'trim_delta_{base}':mean(delta[:idx]+delta[idx+1:])})
            output.append(entry)
    return output


def main(out):
    if out.exists():
        raise FileExistsError(out)
    data = predictions()
    stocks = sorted(data[min(data)])
    actual = returns(stocks)
    ref = {r['date']:float(r['ar']) for r in read(REPLAY/'daily.csv') if r['model']=='mlp' and r['ar']}
    rows, details = [], []
    for d in sorted(data):
        hist = [day for day in actual if day<d][-60:]
        assert len(hist)==60 and hist[-1]<d
        market = [mean(actual[day]) for day in hist]
        beta = [linear_regression(market,col).slope for col in zip(*(actual[t] for t in hist))]
        assert abs(mean(beta)-1)<1e-10
        scores, flags = zip(*(data[d][s] for s in stocks))
        order = sorted(range(50),key=lambda i:-scores[i])
        picks = dict(A={i for i in order if flags[i]}, B=set(order[:25]))
        assert picks['A']==set(order[:len(picks['A'])])
        fallback = dict(A=False,B=False)
        for g,cap in CAPS.items():
            picks[g],fallback[g] = optimize(scores,beta,cap)
        realized = actual[d]

        def signed(values,pick):
            return math.fsum(v if i in pick else -v for i,v in enumerate(values))/50

        prior = math.inf
        for g,pick in picks.items():
            b,ar,pred = [signed(v,pick) for v in (beta,realized,scores)]
            if g=='A' and d in ref:
                assert abs(ar-ref[d])<1e-12,(d,ar,ref[d])
            if g!='A':
                assert len(pick)==25 and pred<=prior+1e-12
                prior = pred
            if g in CAPS:
                assert fallback[g] or abs(b)<=CAPS[g]+1e-12
            rows.append(dict(date=d,start=hist[0],cutoff=hist[-1],model=g,k=len(pick),
                             beta=b,market=mean(realized),ar=ar,expected_ar=pred,
                             added_vs_B=len(pick-picks['B']),fallback=fallback[g]))
        for i,s in enumerate(stocks):
            details.append(dict(date=d,code=s,tree=scores[i],beta=beta[i],actual=realized[i],
                                **{g:int(i in p) for g,p in picks.items()}))
        if d=='2026-12-17':
            sensitivity = [dict(numpy='archived',tx_oi=0,predicted='',k=len(picks['A']))]
            from recheck import check
            sensitivity.extend(check())
            for r in sensitivity:
                r['ar'] = signed(realized,set(order[:r['k']]))
    summary = summarize(rows)
    out.mkdir(parents=True,exist_ok=False)
    for name,records in [('daily',rows),('predictions',details),('summary',summary),('txoi_1217',sensitivity)]:
        save(out/(name+'.csv'),records)
    print(len(data),'dates,',len(ref),'replay scores checked,',sum(r['fallback'] for r in rows),'fallbacks')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    main(parser.parse_args().output)
