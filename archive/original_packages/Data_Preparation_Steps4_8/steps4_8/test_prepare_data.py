import json
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
from prepare_data import build, fit_preprocessor, transform, utc_local, GLOBALS, P, V, H, FLOW

CFG=json.loads(Path(__file__).with_name('alignment_config.json').read_text())

def fixture():
    dates=pd.bdate_range('2023-01-02',periods=100)
    blocks=[]
    for sid in ['1101','2330']:
        x=np.arange(len(dates))/10+10
        s=pd.DataFrame({'date':dates,'stock_id':sid,'y':1,'r':.01,'target_valid':True,'ohlc_valid':True})
        for col,val in zip(P,[x,x+1,x-1,x+.5]):s[col]=val
        for col in V:s[col]=100.
        for col in FLOW:s[col]=-2.
        s[H]=20.;s['RSI']=50.;s['SMA']=x;s['MACD']=-.2;s['ATR']=.5
        s['BBANDS_lower']=x-1;s['BBANDS_mid']=x;s['BBANDS_upper']=x+1
        blocks.append(s)
    g=pd.DataFrame({'date':dates})
    for c in GLOBALS:g[c]=np.arange(len(dates))+100.
    g['TX_OI']=-g.TX_OI
    return pd.concat(blocks,ignore_index=True),g,dates

class PreparationTests(unittest.TestCase):
    def test_no_same_day_stock_or_global_future(self):
        s,g,dates=fixture();a,features,_=build(s,g,CFG)
        row=a[(a.stock_id=='1101') & (a.target_date==dates[10])].iloc[0]
        self.assertEqual(row.source_date,dates[9])
        self.assertEqual(row.nasdaq_source_date,dates[9])
        for col in [c for c in a if c.endswith('available_at')]:
            self.assertFalse((a[col]>a.cutoff_at).any())
    def test_future_mutation_invariance(self):
        s,g,dates=fixture();a,features,_=build(s,g,CFG)
        cutoff=dates[60]
        s.loc[s.date>cutoff,P+V+FLOW]=99999
        g.loc[g.date>cutoff,GLOBALS]=999999
        b,_,_=build(s,g,CFG)
        mask=a.target_date<=cutoff
        assert_frame_equal(a.loc[mask,features],b.loc[mask,features])
    def test_full_vs_truncated_input(self):
        s,g,dates=fixture();a,features,_=build(s,g,CFG)
        cutoff=dates[60]
        b,_,_=build(s[s.date<=cutoff],g[g.date<=cutoff],CFG)
        assert_frame_equal(a.loc[a.target_date<=cutoff,features].reset_index(drop=True),b[features])
    def test_target_y_not_a_feature(self):
        s,g,_=fixture();a,features,_=build(s,g,CFG)
        s.y=0;s.r=-.5
        b,_,_=build(s,g,CFG)
        assert_frame_equal(a[features],b[features])
        self.assertTrue(all(c.startswith('x_') for c in features))
    def test_training_preprocessor_freezes(self):
        train=pd.DataFrame({'x_a':[1.,3.,np.nan],'x_empty':[np.nan]*3})
        state=fit_preprocessor(train,list(train))
        self.assertEqual(state['median']['x_a'],2.)
        self.assertEqual(state['dropped_all_missing'],['x_empty'])
        test=pd.DataFrame({'x_a':[np.nan,100000.],'x_empty':[123,456]})
        result=transform(test,state,False)
        self.assertEqual(result.x_a.iloc[0],2.)
        self.assertEqual(result.x_a__missing.iloc[0],1)
        self.assertEqual(state['median']['x_a'],2.)
    def test_missing_stock_session_is_not_skipped(self):
        s,g,dates=fixture()
        s=s[~(s.stock_id.eq('1101') & s.date.eq(dates[10]))]
        a,_,_=build(s,g,CFG)
        row=a[(a.stock_id=='1101') & (a.target_date==dates[11])].iloc[0]
        self.assertEqual(row.source_date,dates[10])
        self.assertTrue(pd.isna(row.x_return_1))
    def test_closed_target_and_missing_global(self):
        s,g,_=fixture()
        with self.assertRaises(ValueError):build(s,g,CFG,predictions=['2026-10-23'])
        g[GLOBALS]=np.nan
        a,_,_=build(s,g,CFG)
        self.assertTrue(a.x_vix_level.isna().all())
    def test_us_dst(self):
        summer=utc_local(['2026-07-01'],'17:30','America/New_York')[0]
        winter=utc_local(['2026-01-02'],'17:30','America/New_York')[0]
        self.assertEqual(summer.hour,21);self.assertEqual(winter.hour,22)

if __name__=='__main__':unittest.main()
