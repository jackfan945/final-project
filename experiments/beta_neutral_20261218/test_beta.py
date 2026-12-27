import itertools
import random
import unittest
from run import ROOT, CAPS, read
from solve import optimize


class Validation(unittest.TestCase):
    def test_enumeration(self):
        rng = random.Random(17)
        for case in range(100):
            s = [rng.choice([0.,0.,rng.random()]) for _ in range(10)]
            b = [rng.uniform(-1,3) for _ in s]

            def beta(p):
                return abs(sum(b[i] for i in p)-sum(b)/2)/5

            def value(p):
                return sum(s[i] for i in p)

            combos = list(itertools.combinations(range(10),5))
            for cap in [0,*CAPS.values()]:
                selected, fallback = optimize(s,b,cap)
                allowed = [p for p in combos if beta(p)<=cap]
                self.assertEqual(fallback,not allowed)
                if not allowed:
                    closest = min(map(beta,combos))
                    allowed = [p for p in combos if beta(p)<=closest+1e-12]
                self.assertAlmostEqual(value(selected),max(map(value,allowed)),places=11)
                self.assertLessEqual(beta(selected),max(map(beta,allowed))+1e-12)

    def test_saved(self):
        folder = ROOT/'experiments/beta_neutral_20261218/results01'
        stocks = read(folder/'predictions.csv')
        days = read(folder/'daily.csv')
        self.assertEqual((len(stocks),len(days)),(6850,685))
        for day in days:
            g = day['model']
            basket = [r for r in stocks if r['date']==day['date']]
            self.assertEqual(len({r['code'] for r in basket}),50)
            self.assertLess(day['cutoff'],day['date'])
            self.assertEqual(sum(int(r[g]) for r in basket),int(day['k']))
            if g!='A':
                self.assertEqual(day['k'],'25')
            for source,target in [('actual','ar'),('beta','beta')]:
                v = sum((2*int(r[g])-1)*float(r[source]) for r in basket)/50
                self.assertAlmostEqual(v,float(day[target]),places=12)
            if g in CAPS:
                self.assertLessEqual(abs(float(day['beta'])),CAPS[g])


if __name__=='__main__':
    unittest.main()
