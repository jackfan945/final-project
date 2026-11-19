#!/usr/bin/env python3
"""SDAI steps 1–3 only. No imputation, shifting, feature engineering or fitting.
Python 3.10+, pandas >=2.2, numpy >=1.26. See README.md for usage.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd

P = ['etl:adj_open', 'etl:adj_high', 'etl:adj_low', 'etl:adj_close']
V = ['price:成交筆數', 'price:成交金額', 'price:成交股數']
H = 'foreign_investors_shareholding:全體外資及陸資持股比率'
F = 'institutional_investors_trading_summary:'
FLOWS = [F+s for s in ['外陸資買賣超股數(不含外資自營商)', '投信買賣超股數', '自營商買賣超股數(自行買賣)', '自營商買賣超股數(避險)']]
TECH = ['RSI', 'SMA', 'MACD', 'ATR', 'BBANDS_upper', 'BBANDS_mid', 'BBANDS_lower']
STOCK = P+V+[H]+FLOWS+TECH+['y']
GLOBAL = ['^VIX','^IXIC','^GSPC','^TWII','^KS11','TX_OI']
SIGNED = set(FLOWS+['MACD','TX_OI'])


def clean_file(path, kind, as_of, closures, signed_minus_one='review'):
    """Return cleaned rows, issues, quarantine, inventory. Never mutate source."""
    raw = pd.read_csv(path, dtype=str, encoding='utf-8-sig', keep_default_na=False)
    raw.columns = raw.columns.str.strip()
    expected = STOCK if kind == 'stock' else GLOBAL
    missing = sorted(set(['date']+expected)-set(raw.columns))
    if missing:
        raise ValueError(f'{path.name}: missing columns: {missing}')
    if raw.columns.duplicated().any():
        raise ValueError(f'{path.name}: duplicate column names')
    d = raw.copy()
    d['source_file'] = path.name
    d['source_row'] = np.arange(len(d))+2
    issues = []
    def log(mask, code, field='', severity='warning'):
        for i in d.index[pd.Series(mask, index=d.index).fillna(False)]:
            issues.append({'source_file':path.name,'source_row':int(d.at[i,'source_row']),
                           'date_raw':raw.at[i,'date'],'field':field,'code':code,
                           'severity':severity,'raw_value':raw.at[i,field] if field in raw else ''})
    d['date'] = pd.to_datetime(raw['date'].str.strip(), format='%Y-%m-%d', errors='coerce')
    bad_date = d.date.isna()
    log(bad_date,'invalid_date','date','error')
    if not d.date.dropna().is_monotonic_increasing:
        log(pd.Series(True,index=d.index),'source_not_sorted','date','info')
    for c in expected:
        text = raw[c].str.strip()
        blank = text.str.lower().isin(['','nan','na','null','none','n/a'])
        d[c] = pd.to_numeric(text.mask(blank), errors='coerce')
        log(d[c].isna() & ~blank,'invalid_number',c,'error')
        inf = d[c].notna() & ~np.isfinite(d[c])
        log(inf,'nonfinite',c,'error'); d.loc[inf,c]=np.nan
    # All-(-1) rows are unambiguous placeholders; isolated signed -1 is ambiguous.
    placeholder = d[expected].eq(-1).all(axis=1)
    d['all_minus_one_placeholder'] = placeholder
    for c in expected:
        sentinel = d[c].eq(-1)
        if c in SIGNED:
            ambiguous = sentinel & ~placeholder
            log(ambiguous,'ambiguous_signed_minus_one',c)
            mask = sentinel if signed_minus_one == 'missing' else sentinel & placeholder
            if signed_minus_one == 'review':
                mask = sentinel  # quarantine the cell pending review, not a claim it is missing
        else:
            mask = sentinel
        log(mask,'minus_one_to_nan',c,'info')
        d.loc[mask,c] = np.nan
    positive = P+['SMA','BBANDS_upper','BBANDS_mid','BBANDS_lower'] if kind=='stock' else GLOBAL[:-1]
    nonnegative = V+['ATR'] if kind=='stock' else []
    for c in positive+nonnegative:
        bad = d[c].le(0) if c in positive else d[c].lt(0)
        log(bad,'invalid_range',c,'error'); d.loc[bad,c]=np.nan
    if kind == 'stock':
        for c in [H,'RSI']:
            bad=d[c].notna() & ~d[c].between(0,100)
            log(bad,'invalid_range',c,'error');d.loc[bad,c]=np.nan
        bad=d.y.notna() & ~d.y.isin([0,1])
        log(bad,'invalid_label','y','error');d.loc[bad,'y']=np.nan
    # Duplicate comparison includes original values, so malformed conflicts cannot disappear.
    exact=raw.duplicated(keep='first') & ~bad_date
    log(exact,'exact_duplicate_removed','date','info')
    candidate=d.loc[~bad_date & ~exact]
    conflicting=candidate.date.duplicated(keep=False)
    conflict=pd.Series(False,index=d.index);conflict.loc[candidate.index]=conflicting
    log(conflict,'conflicting_duplicate_date','date','error')
    quarantine=d.loc[bad_date|conflict].copy()
    d=d.loc[~(bad_date|conflict|exact)].copy().sort_values('date')
    d['is_known_tw_closed']=d.date.dt.strftime('%Y-%m-%d').isin(closures)
    d['after_as_of']=d.date.gt(as_of)
    if kind=='stock':
        match=re.fullmatch(r'(\d+)(?:\(\d+\))?',path.stem)
        if not match: raise ValueError(f'Cannot infer stock_id: {path.name}; use 1101.csv naming')
        d.insert(0,'stock_id',match.group(1))
        complete=d[P].notna().all(axis=1)
        o,h,l,c=(d[x] for x in P)
        tol=1e-9*np.maximum(1,d[P].abs().max(axis=1))
        consistent=(l<=o+tol)&(o<=h+tol)&(l<=c+tol)&(c<=h+tol)&(l<=h+tol)
        d['ohlc_valid']=complete & consistent
        # log works on the retained index as well
        log(complete & ~consistent,'ohlc_inconsistent','', 'error')
        d['r']=(c/o-1).where(d.ohlc_valid)
        d['y_check']=pd.Series(pd.NA,index=d.index,dtype='Int64')
        d.loc[d.ohlc_valid,'y_check']=(c[d.ohlc_valid]>o[d.ohlc_valid]).astype(int)
        d['label_mismatch']=(d.y.notna() & d.y_check.notna() & d.y.ne(d.y_check)).fillna(False)
        log(d.label_mismatch,'label_mismatch','y','error')
        bands=d[['BBANDS_lower','BBANDS_mid','BBANDS_upper']].notna().all(axis=1)
        log(bands & ((d.BBANDS_lower>d.BBANDS_mid)|(d.BBANDS_mid>d.BBANDS_upper)), 'band_order_invalid','','error')
        d['target_valid']=d.ohlc_valid & d.y.isin([0,1]) & ~d.label_mismatch & ~d.is_known_tw_closed & ~d.after_as_of
        d['row_status']=np.select([d.is_known_tw_closed,d.after_as_of,d.all_minus_one_placeholder,d.label_mismatch,d.target_valid],
                                 ['known_tw_closed','after_as_of','placeholder_unresolved','label_mismatch','valid_target'],default='invalid_or_missing_target')
    else:
        d['row_status']=np.where(d.after_as_of,'after_as_of','retained_for_alignment')
        # A Taiwan closure does not imply foreign markets are closed.
    inventory={'file':path.name,'kind':kind,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
               'input_rows':len(raw),'clean_rows':len(d),'quarantined_rows':len(quarantine),
               'exact_duplicates_removed':int(exact.sum()),'start':str(d.date.min()),'end':str(d.date.max()),
               'extra_columns':sorted(set(raw.columns)-set(['date']+expected)),
               'raw_minus_one':{c:int(pd.to_numeric(raw[c],errors='coerce').eq(-1).sum()) for c in expected},
               'clean_missing':{c:int(d[c].isna().sum()) for c in expected}}
    return d,issues,quarantine,inventory


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stock-dir',required=True,type=Path)
    ap.add_argument('--global-file',required=True,type=Path)
    ap.add_argument('--output-dir',required=True,type=Path,help='Must be new or empty')
    ap.add_argument('--as-of',required=True,help='Last completed target day, YYYY-MM-DD; not current morning')
    ap.add_argument('--closed-dates',type=Path,help='CSV: date,reason,source; default includes user-confirmed 2026-10-23')
    ap.add_argument('--signed-minus-one',choices=['review','keep','missing'],default='review')
    args=ap.parse_args()
    as_of=pd.to_datetime(args.as_of,format='%Y-%m-%d',errors='raise')
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        ap.error('output-dir is not empty; choose a new run directory')
    paths=sorted(p for p in args.stock_dir.glob('*.csv') if re.fullmatch(r'\d+(?:\(\d+\))?',p.stem))
    if not paths: ap.error('No stock CSV files found')
    ids=[re.match(r'\d+',p.stem).group() for p in paths]
    if len(ids)!=len(set(ids)): ap.error('Multiple files for same stock; merge/version-review them first')
    closures={'2026-10-23':'User confirmed typhoon closure; not independently verified'}
    if args.closed_dates:
        x=pd.read_csv(args.closed_dates,dtype=str)
        if not {'date','reason','source'}<=set(x): ap.error('closed-dates needs date,reason,source')
        pd.to_datetime(x.date,format='%Y-%m-%d',errors='raise')
        closures.update(dict(zip(x.date,x.reason+' ['+x.source+']')))
    frames=[];all_issues=[];quarantines=[];inventory=[]
    for path,kind in [(p,'stock') for p in paths]+[(args.global_file,'global')]:
        d,issues,q,inv=clean_file(path,kind,as_of,closures,args.signed_minus_one)
        frames.append(d);all_issues+=issues;quarantines.append(q);inventory.append(inv)
    out=args.output_dir;out.mkdir(parents=True,exist_ok=True)
    stocks=pd.concat(frames[:-1],ignore_index=True).sort_values(['stock_id','date'])
    global_df=frames[-1]
    def save(df,name):df.to_csv(out/name,index=False,encoding='utf-8-sig',date_format='%Y-%m-%d')
    save(stocks,'stocks_clean.csv');save(global_df,'global_clean.csv')
    save(stocks.loc[stocks.target_valid],'stocks_valid_targets.csv')
    save(stocks.loc[~stocks.target_valid],'stocks_excluded_targets.csv')
    save(pd.DataFrame(all_issues,columns=['source_file','source_row','date_raw','field','code','severity','raw_value']),'issues.csv')
    save(pd.concat(quarantines,ignore_index=True),'quarantine.csv')
    a=stocks.groupby('date').agg(stock_rows=('stock_id','size'),valid_targets=('target_valid','sum')).reset_index()
    b=global_df[['date']].assign(global_row_present=True)
    coverage=a.merge(b,on='date',how='outer').sort_values('date')
    coverage['global_row_present']=coverage.global_row_present.eq(True)
    coverage['stock_rows']=coverage.stock_rows.fillna(0).astype(int)
    coverage['valid_targets']=coverage.valid_targets.fillna(0).astype(int)
    save(coverage,'date_coverage.csv')
    report={'as_of':args.as_of,'pandas_version':pd.__version__,'numpy_version':np.__version__,
            'signed_minus_one_policy':args.signed_minus_one,'closures':closures,'files':inventory,
            'stock_rows':len(stocks),'valid_targets':int(stocks.target_valid.sum()),
            'label_mismatches':int(stocks.label_mismatch.sum()),'global_rows':len(global_df),
            'stock_dates_without_global':int(((coverage.stock_rows>0)&~coverage.global_row_present).sum()),
            'global_dates_without_stock':int(((coverage.stock_rows==0)&coverage.global_row_present).sum()),
            'issue_count':len(all_issues),
            'note':'Valid targets are NOT model-ready features. No shifts, imputation or calendar inference performed.'}
    (out/'audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k not in ['files','closures']},ensure_ascii=False,indent=2))

if __name__=='__main__':
    main()
