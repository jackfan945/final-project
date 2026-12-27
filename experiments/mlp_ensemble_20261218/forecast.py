"""Freeze all strategies for a future session, using prior saved inputs for weighting."""
import argparse,subprocess,sys
from ensemble import *

sys.path.insert(0,str(HERE.parent/'exposure_compare_20261115_v3'))
import daily_v3 as core


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--date',required=True)
    p.add_argument('--as-of',required=True)
    p.add_argument('--merged-dir',type=Path,required=True)
    p.add_argument('--template',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--history-dir',type=Path,default=ROOT/'submissions/phase2')
    p.add_argument('--backend',choices=['sklearn','offline'],default='sklearn')
    args=p.parse_args()
    out=args.output_dir.resolve()
    if out.exists() or args.as_of>=args.date or args.date<'2026-12-18':
        p.error('Check chronological order and use a new directory')
    codes=load(SOURCE/'audit.json')['codes']
    if sorted(core.template(args.template)[1])!=codes:
        p.error('Wrong universe')
    hist={f.stem:f for f in (SOURCE/'days').glob('*.json')}
    for path in sorted(args.history_dir.glob('*/ensemble_*/components/inputs.json')):
        data=load(path)
        d=data['forecast']['date']
        if '2026-12-18'<d<=args.as_of and data['codes']==codes:
            hist.setdefault(d,path)
    prior=[load(hist[d]) for d in sorted(hist) if d<='2026-12-17' and d<=args.as_of][-20:]
    answers=[{r['date']:core.valid_return(r) for r in core.old.read_csv(args.merged_dir/(s+'.csv'))
              if '2026-12-18'<=r['date']<=args.as_of} for s in codes]
    for d in sorted(set.union(*(set(a) for a in answers))-core.CLOSED):
        values=[a.get(d) for a in answers]
        if None in values:
            continue
        if d not in hist:
            p.error(f'Missing frozen components for {d}. Use the independent A1 forecast or supply --history-dir.')
        record=load(hist[d])
        day=record.get('forecast',record)
        day['actual']=values
        prior.append(day)
    if prior[-1]['date']!=args.as_of:
        p.error('Missing as-of labels')
    subprocess.run([sys.executable,str(SOURCE.parent/'forecast.py'),'--merged-dir',str(args.merged_dir.resolve()),
        '--as-of',args.as_of,'--date',args.date,'--template',str(args.template.resolve()),
        '--output-dir',str(out/'components'),'--backend',args.backend],check=True,cwd=ROOT)
    snapshot=load(out/'components/inputs.json')
    assert snapshot['codes']==codes
    events,logs=evaluate(prior[-20:]+[snapshot['forecast']],codes)
    emit(out,events[-1],codes,args.template)
    write(out/'weights.csv',logs[-4:])
    write(out/'counts.csv',[dict(model=k,p=v[0],k=v[1].sum()) for k,v in events[-1][1].items()])
    selected=load(HERE/'results01/selected_config.json')['selected']
    print('Selected',out/selected/'submission.csv')


if __name__=='__main__':
    main()
