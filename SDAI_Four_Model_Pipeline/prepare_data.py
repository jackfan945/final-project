"""Steps 4–8. Run from project root; see README.md. Requires pandas/numpy only."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

TZ = 'Asia/Taipei'
P = ['etl:adj_open','etl:adj_high','etl:adj_low','etl:adj_close']
V = ['price:成交股數','price:成交金額','price:成交筆數']
H = 'foreign_investors_shareholding:全體外資及陸資持股比率'
F = 'institutional_investors_trading_summary:'
FLOW = [F+x for x in ['外陸資買賣超股數(不含外資自營商)','投信買賣超股數','自營商買賣超股數(自行買賣)','自營商買賣超股數(避險)']]
GLOBALS = ['^VIX','^IXIC','^GSPC','^TWII','^KS11','TX_OI']

def utc_local(dates, clock, zone=TZ, days=0):
    d = pd.DatetimeIndex(pd.to_datetime(dates)).normalize()+pd.Timedelta(days=days)
    hour,minute=map(int,clock.split(':'))
    return (d+pd.Timedelta(hours=hour,minutes=minute)).tz_localize(zone).tz_convert('UTC')

def safe_ratio(a,b):
    return a.div(b.where(b.ne(0))).replace([np.inf,-np.inf],np.nan)

def flag(series):
    return series.astype(str).str.lower().isin(['true','1','1.0'])

def stock_features(stocks, sessions):
    """Calendar reindex prevents silently skipping a missing stock session."""
    blocks=[]
    for sid, group in stocks.groupby('stock_id',sort=True):
        g=group.set_index('date').reindex(sessions)
        valid=flag(g.ohlc_valid)
        g.loc[~valid,P]=np.nan
        o,h,l,c=(g[k] for k in P)
        f=pd.DataFrame(index=g.index)
        f['x_intraday']=safe_ratio(c,o)-1
        f['x_range']=safe_ratio(h-l,c)
        f['x_body']=safe_ratio(c-o,h-l)
        f['x_close_location']=safe_ratio(c-l,h-l)
        f['x_gap']=safe_ratio(o,c.shift())-1
        r=safe_ratio(c,c.shift())-1
        for n in [1,5,20,60]:
            f[f'x_return_{n}']=safe_ratio(c,c.shift(n))-1
        for n in [5,20,60]:
            f[f'x_volatility_{n}']=r.rolling(n,min_periods=n).std(ddof=0)
        for name,col in zip(['volume','amount','trades'],V):
            v=g[col]
            f[f'x_log_{name}']=np.log1p(v.where(v.ge(0)))
            f[f'x_relative_{name}_20']=safe_ratio(v,v.rolling(20,min_periods=20).mean())
        f['x_average_trade_shares']=safe_ratio(g[V[0]],g[V[2]])
        f['x_average_trade_amount']=safe_ratio(g[V[1]],g[V[2]])
        f['x_foreign_holding']=g[H]
        f['x_foreign_holding_change']=g[H].diff()
        for name,col in zip(['foreign','trust','dealer','hedge'],FLOW):
            f[f'x_{name}_flow_ratio']=safe_ratio(g[col],g[V[0]])
            for n in [5,20]:
                f[f'x_{name}_flow_ratio_{n}']=safe_ratio(g[col].rolling(n,min_periods=n).sum(),g[V[0]].rolling(n,min_periods=n).sum())
        f['x_rsi']=g.RSI
        f['x_sma_distance']=safe_ratio(c,g.SMA)-1
        f['x_macd_relative']=safe_ratio(g.MACD,c)
        f['x_atr_relative']=safe_ratio(g.ATR,c)
        f['x_band_position']=safe_ratio(c-g.BBANDS_lower,g.BBANDS_upper-g.BBANDS_lower)
        f['x_band_width']=safe_ratio(g.BBANDS_upper-g.BBANDS_lower,g.BBANDS_mid)
        f['stock_id']=sid
        f['source_date']=f.index
        blocks.append(f.reset_index(drop=True))
    f=pd.concat(blocks,ignore_index=True)
    for col in ['x_return_5','x_relative_volume_20']:
        f[col+'_rank']=f.groupby('source_date')[col].rank(pct=True)
    # Actual pool size is supplied as metadata, not learned from future outcomes.
    f['x_pool_mean_intraday']=f.groupby('source_date').x_intraday.transform('mean')
    f['x_pool_up_fraction']=f.groupby('source_date').x_intraday.transform(lambda v:v.gt(0).where(v.notna()).mean())
    f['available_at']=utc_local(f.source_date,'23:59')
    return f

def global_available(dates, col, cfg):
    mode=cfg['global_modes'][col]
    if mode=='conservative_next_morning':
        return utc_local(dates,'08:00',days=1)
    if mode=='source_market_date':
        return utc_local(dates,'17:30',zone='America/New_York')
    if mode=='taiwan_aligned_date':
        return utc_local(dates,'08:00')
    if mode=='same_day_evening':
        return utc_local(dates,'23:59')
    raise ValueError(f'Unknown date mode {mode}')

def build(stocks, global_df, cfg, calendar=None, predictions=(), stock_ids=None):
    stocks=stocks.copy();global_df=global_df.copy()
    stocks['stock_id']=stocks.stock_id.astype(str)
    stocks['date']=pd.to_datetime(stocks.date)
    global_df['date']=pd.to_datetime(global_df.date)
    if stocks.duplicated(['stock_id','date']).any() or global_df.date.duplicated().any():
        raise ValueError('Duplicate keys in clean inputs')
    closed=pd.to_datetime(cfg['closed_dates'])
    if calendar is None:
        sessions=pd.DatetimeIndex(stocks.loc[flag(stocks.ohlc_valid),'date'].unique()).sort_values()
    else:
        sessions=pd.DatetimeIndex(pd.to_datetime(calendar)).sort_values().unique()
    sessions=sessions[~sessions.isin(closed)]
    if not len(sessions):raise ValueError('No historical sessions')
    # Targets include every observed-market session and every stock, even if its label is missing.
    dates=sessions.union(pd.DatetimeIndex(pd.to_datetime(list(predictions))))
    if dates.isin(closed).any():raise ValueError('Requested target is a known closed date')
    ids=sorted(stocks.stock_id.unique()) if stock_ids is None else list(map(str,stock_ids))
    if not set(ids)<=set(stocks.stock_id):raise ValueError('Requested stocks absent from input')
    targets=pd.MultiIndex.from_product([ids,dates],names=['stock_id','target_date']).to_frame(index=False)
    targets['cutoff_at']=utc_local(targets.target_date,cfg['cutoff'])
    labels=stocks[['stock_id','date','y','r','target_valid']].rename(columns={'date':'target_date'})
    labels['target_valid']=flag(labels.target_valid)
    targets=targets.merge(labels,on=['stock_id','target_date'],how='left',validate='one_to_one')
    targets['target_valid']=flag(targets.target_valid)
    f=stock_features(stocks,sessions)
    parts=[]
    for sid,t in targets.groupby('stock_id'):
        right=f[f.stock_id.eq(sid)].drop(columns='stock_id').sort_values('available_at')
        a=pd.merge_asof(t.sort_values('cutoff_at'),right,left_on='cutoff_at',right_on='available_at',direction='backward')
        parts.append(a)
    out=pd.concat(parts,ignore_index=True)
    out['x_stock_age_days']=(out.cutoff_at-out.available_at).dt.total_seconds()/86400
    stockcols=[c for c in out if c.startswith('x_') and c!='x_stock_age_days']
    out.loc[out.x_stock_age_days.gt(cfg['max_age_days']),stockcols]=np.nan
    audit=[]
    for col in GLOBALS:
        name={'^VIX':'vix','^IXIC':'nasdaq','^GSPC':'sp500','^TWII':'twii','^KS11':'kospi','TX_OI':'tx_oi'}[col]
        g=global_df[['date',col]].dropna().sort_values('date').copy()
        # The clean table is sparse: this is between observed dates, NOT necessarily a daily return.
        g[f'x_{name}_level']=g[col]
        gap=g.date.diff().dt.days
        g[f'x_{name}_observed_gap_days']=gap
        if col=='TX_OI':g[f'x_{name}_change']=g[col].diff()
        else:g[f'x_{name}_observed_return']=safe_ratio(g[col],g[col].shift())-1
        g[f'{name}_source_date']=g.date
        g[f'{name}_available_at']=global_available(g.date,col,cfg)
        g=g.drop(columns=['date',col]).sort_values(f'{name}_available_at')
        if g.empty:
            for c in g.columns:
                if c.endswith('_at'):out[c]=pd.Series(pd.NaT,index=out.index,dtype='datetime64[ns, UTC]')
                elif c.endswith('_date'):out[c]=pd.NaT
                else:out[c]=np.nan
        else:
            out=pd.merge_asof(out.sort_values('cutoff_at'),g,left_on='cutoff_at',right_on=f'{name}_available_at',direction='backward')
        age=(out.cutoff_at-pd.to_datetime(out[f'{name}_available_at'],utc=True)).dt.total_seconds()/86400
        out[f'x_{name}_age_days']=age
        cols=[c for c in g if c.startswith('x_')]
        out.loc[age.gt(cfg['max_age_days']),cols]=np.nan
        audit.append({'source':col,'mode':cfg['global_modes'][col],'missing_level':int(out[f'x_{name}_level'].isna().sum())})
    features=[c for c in out if c.startswith('x_')]
    out[features]=out[features].replace([np.inf,-np.inf],np.nan)
    out=out.sort_values(['target_date','stock_id']).reset_index(drop=True)
    if out.duplicated(['stock_id','target_date']).any():raise AssertionError('Duplicate target keys')
    for c in [c for c in out if c.endswith('available_at')]:
        source_time=pd.to_datetime(out[c],utc=True)
        if (source_time.notna() & source_time.gt(out.cutoff_at)).any():raise AssertionError(f'Future source: {c}')
    return out,features,audit

def fit_preprocessor(train,features):
    usable=[c for c in features if train[c].notna().any()]
    if not usable:raise ValueError('All training features missing')
    med=train[usable].median();filled=train[usable].fillna(med)
    mean=filled.mean();std=filled.std(ddof=0).replace(0,1)
    return {'features':usable,'dropped_all_missing':[c for c in features if c not in usable],
            'median':med.to_dict(),'mean':mean.to_dict(),'std':std.to_dict()}

def transform(df,state,scale):
    cols=state['features'];x=df[cols].copy()
    missing=x.isna().astype('int8');missing.columns=[c+'__missing' for c in cols]
    x=x.fillna(state['median'])
    if scale:x=(x-pd.Series(state['mean']))/pd.Series(state['std'])
    x=pd.concat([x,missing],axis=1)
    if not np.isfinite(x.to_numpy(dtype=float)).all():raise AssertionError('Nonfinite model features')
    return x

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--clean-dir',required=True,type=Path)
    ap.add_argument('--output-dir',required=True,type=Path)
    ap.add_argument('--config',type=Path,default=Path(__file__).with_name('alignment_config.json'))
    ap.add_argument('--train-end',default='2024-12-31')
    ap.add_argument('--validation-end',default='2025-12-31')
    ap.add_argument('--test-end',default='2026-09-30')
    ap.add_argument('--predict-date',action='append',default=[])
    ap.add_argument('--keep-test-on-predict-date',action='store_true',
                    help='Keep labeled test dates in test when also exporting prediction features')
    ap.add_argument('--calendar',type=Path,help='Optional official Taiwan sessions CSV, column date')
    ap.add_argument('--stock-list',type=Path,help='Optional stock_id CSV in official submission order')
    ap.add_argument('--preprocessor',type=Path,help='Transform-only mode using saved training parameters')
    args=ap.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):ap.error('Choose new/empty output directory')
    cfg=json.loads(args.config.read_text(encoding='utf-8'))
    if not(pd.Timestamp(args.train_end)<pd.Timestamp(args.validation_end)<pd.Timestamp(args.test_end)):
        ap.error('Require train-end < validation-end < test-end')
    sfile=args.clean_dir/'stocks_clean.csv';gfile=args.clean_dir/'global_clean.csv'
    s=pd.read_csv(sfile,dtype={'stock_id':str});g=pd.read_csv(gfile)
    calendar=pd.read_csv(args.calendar).date if args.calendar else None
    ids=pd.read_csv(args.stock_list,dtype=str).stock_id.tolist() if args.stock_list else None
    if ids is not None and len(ids)!=len(set(ids)):ap.error('Duplicate stock IDs')
    frame,features,audit=build(s,g,cfg,calendar,args.predict_date,ids)
    d=frame.target_date
    frame['split']=np.select([d.le(args.train_end),d.le(args.validation_end),d.le(args.test_end)],['train','validation','test'],default='unassigned')
    explicit=d.isin(pd.to_datetime(args.predict_date))
    keep_test = frame.split.eq('test') & args.keep_test_on_predict_date
    frame.loc[explicit & ~keep_test,'split']='predict'
    labels_ok=frame.target_valid & frame.y.isin([0,1]) & frame.r.notna()
    train=frame[frame.split.eq('train') & labels_ok]
    if args.preprocessor:
        state=json.loads(args.preprocessor.read_text(encoding='utf-8'))
        if state['alignment_config']!=cfg:raise ValueError('Alignment configuration differs from fitted preprocessor')
    else:
        if train.empty:ap.error('No training targets; adjust date bounds')
        state=fit_preprocessor(train,features)
        state.update(alignment_config=cfg,train_end=args.train_end,train_rows=len(train))
    out=args.output_dir;out.mkdir(parents=True,exist_ok=True)
    def save(df,name):df.to_csv(out/name,index=False,encoding='utf-8-sig',date_format='%Y-%m-%dT%H:%M:%S%z')
    save(frame,'aligned_raw.csv')
    counts={}
    for split in ['train','validation','test','predict']:
        mask=explicit if split=='predict' else frame.split.eq(split)
        if split!='predict':mask &= labels_ok
        a=frame.loc[mask].reset_index(drop=True)
        keys=a[['stock_id','target_date']]
        save(pd.concat([keys,transform(a,state,False)],axis=1),f'{split}_X_tree.csv')
        save(pd.concat([keys,transform(a,state,True)],axis=1),f'{split}_X_scaled.csv')
        save(a[['stock_id','target_date','y','r','target_valid']],f'{split}_targets.csv')
        counts[split]=len(a)
    save(frame.loc[~labels_ok | frame.split.eq('unassigned'),['stock_id','target_date','y','r','target_valid','split']],'excluded_or_unassigned.csv')
    save(frame.groupby('target_date').agg(rows=('stock_id','size'),valid_targets=('target_valid','sum')).reset_index(),'coverage.csv')
    save(pd.DataFrame({'feature':features,'missing_fraction':frame[features].isna().mean().values}),'feature_missingness.csv')
    (out/'preprocessor.json').write_text(json.dumps(state,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    report={'rows':len(frame),'counts':counts,'global_alignment':audit,'config':cfg,
            'calendar_source':'provided' if args.calendar else 'observed OHLC-valid market dates; not official calendar',
            'stock_pool':ids if ids else sorted(s.stock_id.unique()),'feature_count':len(state['features']),
            'split_boundaries':[args.train_end,args.validation_end,args.test_end],
            'inputs_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [sfile,gfile]},
            'pandas':pd.__version__,'numpy':np.__version__,
            'limitation':'Availability timestamps are assumptions; vendor date mapping and historical revisions unverified.'}
    (out/'audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'counts':counts,'feature_count':len(state['features']),'output':str(out)},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
