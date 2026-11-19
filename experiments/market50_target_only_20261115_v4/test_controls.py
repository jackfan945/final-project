import sys
import unittest
sys.dont_write_bytecode=True
import market50 as m


class Controls(unittest.TestCase):
    def training(self):
        data=[]
        for dt in ('2026-01-02','2026-01-05'):
            for i,y in enumerate((.01,.03,-.02,-.02)):
                data.append((str(i),dt,[float(i)]*len(m.core.old.FEATURES),y))
        return data

    def test_only_market_y_changes(self):
        data=self.training();official={'0','1'}
        old,new,coverage=m.target_rows(data,official)
        self.assertEqual([r[:3] for r in old],[r[:3] for r in new])
        self.assertTrue(all(abs(r[3])<1e-12 for r in old))
        self.assertTrue(all(abs(r[3]-.02)<1e-12 for r in new))
        pair,meta,_=m.fit_pair(data,official,'2026-01-05')
        self.assertEqual(pair['v3_all']['relative'],pair['v4_market50']['relative'])
        for field in ('median','mean','std','ridge','train_rows'):
            self.assertEqual(pair['v3_all']['market'][field],pair['v4_market50']['market'][field])
        self.assertNotEqual(pair['v3_all']['market']['coefficients'],pair['v4_market50']['market']['coefficients'])

    def test_future_training_rejected(self):
        with self.assertRaises(ValueError):m.fit_pair(self.training(),{'0','1'},'2026-01-02')

    def test_no_official_labels_rejected(self):
        with self.assertRaises(ValueError):m.target_rows(self.training(),{'absent'})

    def test_market_target_does_not_require_individual_features(self):
        data=[r for r in self.training() if r[0]!='1']
        history={dt:{'0':.01,'1':.03} for dt in ('2026-01-02','2026-01-05')}
        old,new,coverage=m.target_rows(data,{'0','1'},history)
        self.assertTrue(all(abs(r[3]-.02)<1e-12 for r in new))
        self.assertTrue(all(r['official_labels']==2 and r['eligible_official_stock_rows']==1 for r in coverage))

    def test_future_market_labels_rejected(self):
        with self.assertRaises(ValueError):
            m.fit_pair(self.training(),{'0','1'},'2026-01-05',{'2026-01-06':{'0':.01}})


if __name__=='__main__':unittest.main()
