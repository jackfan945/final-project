"""Generate four forecasts in a fresh folder. No submission is uploaded."""
import argparse
from datetime import datetime
from run import (ROOT, Path, atomic, emit, nights, prepare, fit_day, core,
                 nd, base, np, platform, write)
import run


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--merged-dir',type=Path,required=True)
    p.add_argument('--taifex-dir',type=Path,default=ROOT/'data/latest/taifex')
    p.add_argument('--template',type=Path,required=True)
    p.add_argument('--as-of',required=True)
    p.add_argument('--date',required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--backend',choices=['sklearn','offline'],default='sklearn')
    a=p.parse_args()
    _,stocks,dates=core.template(a.template)
    codes=sorted(stocks)
    if dates!=[a.date] or a.as_of>=a.date or a.output_dir.exists():
        p.error('Check dates and use a fresh output directory')
    sessions,night,manifest,bad=nights(a.taifex_dir)
    if a.date not in night:
        p.error('No completed TX night for this attribution date. Never forward-fill.')
    run.STATE,_,excluded=prepare(a.merged_dir,codes,[a.date],a.as_of,night,a.backend)
    day=fit_day(a.date)
    if day['cutoff']!=a.as_of:
        p.error('The as-of date is incomplete')
    a.output_dir.mkdir(parents=True,exist_ok=False)
    stamp=datetime.now(nd.TAIPEI)
    atomic(a.output_dir/'inputs.json',dict(backend=a.backend,numpy=np.__version__,python=platform.python_version(),
           generated_at=stamp.isoformat(),night=sessions[a.date],source_hashes=manifest,
           market_hashes={p.name:base.digest(p) for p in sorted(a.merged_dir.glob('*.csv'))},
           template_sha256=base.digest(a.template),excluded_training_dates=excluded,codes=codes,
           forecast=day,availability='Check source publication before live use. No archival timestamp.'))
    emit(a.output_dir,day,codes,a.template)
    for group in run.VARIANTS:
        p,k,flags=run.decisions(day,group)
        scores=day['scores'][run.VARIANTS[group][0]]
        write(a.output_dir/group/'prediction_details.csv',[
            dict(stock_id=codes[i],date=a.date,rank=rank,expected_return=scores[i],prediction=int(flags[i]))
            for rank,i in enumerate(np.argsort(-np.asarray(scores),kind='stable'),1)])
        print(group,'K',k,'predicted breadth',round(p,5))


if __name__=='__main__':
    main()
