import sys
import unittest
import tempfile
import csv
from pathlib import Path
sys.dont_write_bytecode=True
import daily_v3 as core


class RuleTests(unittest.TestCase):
    def test_placeholder_source_does_not_erase_next_forecast(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            with (folder/'2330.csv').open('w',newline='') as f:
                w=csv.writer(f);w.writerow(['date',*core.old.PRICE,'y'])
                w.writerow(['2026-09-24',100,110,90,101,1])
                for dt in ('2026-09-25','2026-09-28'):w.writerow([dt,-1,-1,-1,-1,-1])
                w.writerow(['2026-09-29',100,110,90,102,1])
            with (folder/'global_data.csv').open('w',newline='') as f:
                w=csv.writer(f);w.writerow(['date',*core.old.GLOBAL]);w.writerow(['2026-09-24',20,100,100,100,100,-1000])
            rows,_,ages=core.build(folder,{'2330'},['2026-09-29'],cutoff='2026-09-29')
            self.assertEqual(ages['2330','2026-09-29'],'2026-09-24')
            self.assertTrue(any(r[1]=='2026-09-29' for r in rows))

    def test_rule_changes_only_decisions_outside_bounds(self):
        n=len(core.old.FEATURES)
        for k in (0,6,10,23,40,45,50):
            with self.subTest(raw_up=k):
                values=[1. if i<k else -1. for i in range(50)]
                mean=sum(values)/50
                rows=[(str(i),'2026-11-16',[v]+[0.]*(n-1),None) for i,v in enumerate(values)]
                common={'median':[0.]*n,'mean':[0.]*n,'std':[1.]*n}
                relative={**common,'coefficients':[0.,1.]+[0.]*(n-1)}
                market={**common,'coefficients':[mean]+[0.]*n}
                output={}
                for rule in ('bounded','unbounded'):
                    model={'config':{'kind':'split','market_scale':1.,'decision_rule':rule},'relative':relative,'market':market}
                    output[rule]=core.decisions(rows,model,{str(i) for i in range(50)})
                self.assertEqual(sum(r['prediction'] for r in output['bounded']),max(10,min(40,k)))
                self.assertEqual(sum(r['prediction'] for r in output['unbounded']),k)
                self.assertEqual([r['expected_return'] for r in output['bounded']],[r['expected_return'] for r in output['unbounded']])


if __name__=='__main__':unittest.main()
