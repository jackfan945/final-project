import unittest
from ensemble import *


def rows(p):
    with p.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


class Tests(unittest.TestCase):
    def test_cap(self):
        w=weights([('x',[10,9,0,0,0])]*20)
        self.assertAlmostEqual(w.sum(),1)
        self.assertLessEqual(max(w),.4)

    def test_outputs(self):
        src=HERE/'results01'
        days=[load(f) for f in sorted((SOURCE/'days').glob('*.json'))]
        codes=load(SOURCE/'audit.json')['codes']
        events,logs=evaluate(days,codes)
        self.assertEqual(len(events),138)
        self.assertTrue(all(not r['end'] or r['end']<r['date'] for r in logs))
        old=rows(SOURCE/'daily.csv')
        daily=rows(src/'daily.csv')
        self.assertEqual(len(daily),138*34)
        self.assertEqual(len(rows(src/'rolling_5day.csv')),153*34)
        for j,(d,signals) in enumerate(events):
            for r in daily[j*34:j*34+34]:
                g=r['model']
                flags=signals[g][1]
                self.assertEqual(flags.sum(),int(r['k']))
                if j<137:
                    self.assertAlmostEqual(float(r['ar']),sum((2*int(b)-1)*v for b,v in zip(flags,days[j]['actual']))/50,places=12)
                else:
                    self.assertEqual(r['ar'],'')
                    saved=rows(src/'pending'/d/g/'submission.csv')
                    self.assertEqual({r['id']:int(r[d]) for r in saved},dict(zip(codes,flags)))
                if g in ['A1','B1','C1','D1']:
                    ref=old[j*4+'ABCD'.index(g[0])]
                    self.assertEqual((ref['date'],ref['k'],ref['ar']),(d,r['k'],r['ar']))

    def test_no_lookahead(self):
        days=[load(f) for f in sorted((SOURCE/'days').glob('*.json'))][:22]
        codes=load(SOURCE/'audit.json')['codes']
        a,_=evaluate(days,codes)
        days[20]['actual']=[.5]*50
        days[21]['actual']=None
        b,_=evaluate(days,codes)
        for g in a[20][1]:
            self.assertEqual(a[20][1][g][0],b[20][1][g][0])


if __name__=='__main__':
    unittest.main()
