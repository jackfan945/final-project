"""Run: python -m unittest -v test_clean_data.py"""
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from clean_data import clean_file, STOCK, GLOBAL, P, H

class CleanerTests(unittest.TestCase):
    def run_rows(self, rows, kind='stock', policy='review'):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/('1101.csv' if kind=='stock' else 'global.csv')
            pd.DataFrame(rows).to_csv(p,index=False)
            return clean_file(p,kind,pd.Timestamp('2026-10-28'),{'2026-10-23':'user'},policy)
    def row(self,date='2026-10-22'):
        r={c:1 for c in STOCK};r.update({'date':date,P[0]:10,P[1]:12,P[2]:9,P[3]:11,H:20})
        return r
    def test_duplicate_conflict_and_invalid_date(self):
        a=self.row();b=self.row('2026-10-21');c=b.copy();c['y']=0
        d,issues,q,inv=self.run_rows([a,a,b,c,self.row('bad')])
        self.assertEqual(len(d),1);self.assertEqual(len(q),3)
        self.assertEqual(inv['exact_duplicates_removed'],1)
    def test_closure_placeholder_future_and_mismatch(self):
        a=self.row('2026-10-23');b={c:-1 for c in STOCK};b['date']='2026-10-29'
        c=self.row();c['y']=0
        d,_,_,_=self.run_rows([a,b,c]);self.assertEqual(d.target_valid.sum(),0)
        self.assertEqual(d.label_mismatch.sum(),1)
        self.assertTrue(d.loc[d.date.eq('2026-10-29'),STOCK].isna().all().all())
    def test_bad_price_nonfinite_and_tie(self):
        a=self.row();a[P[1]]=8
        b=self.row('2026-10-21');b[P[0]]=np.inf
        c=self.row('2026-10-20');c[P[3]]=10;c['y']=0
        d,_,_,_=self.run_rows([a,b,c]);self.assertEqual(d.target_valid.sum(),1)
        self.assertEqual(d.loc[d.target_valid,'r'].iloc[0],0)
    def test_signed_minus_one_and_global_closure(self):
        r={c:10 for c in GLOBAL};r.update(date='2026-10-23',TX_OI=-1)
        d,issues,_,_=self.run_rows([r],'global')
        self.assertTrue(d.TX_OI.isna().all());self.assertEqual(len(d),1)
        d,_,_,_=self.run_rows([r],'global','keep');self.assertEqual(d.TX_OI.iloc[0],-1)
        self.assertTrue(any(i['code']=='ambiguous_signed_minus_one' for i in issues))

if __name__=='__main__': unittest.main()
