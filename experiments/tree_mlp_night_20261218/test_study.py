"""Independent checks on the data joins, predictions, and paired design."""
import unittest
from analyze import read, json, np, HERE, ROOT, PENDING, VARIANTS, ranks, regime
from run import nd,base,mlp,core


class Study(unittest.TestCase):
    def test_mlp(self):
        rng=np.random.default_rng(37)
        x,y,t=rng.normal(size=(182,10)),rng.random(182),rng.normal(size=10)
        self.assertEqual(mlp(x,y,t),base.production.mlp(x,y,t))

    def test_boundaries(self):
        self.assertEqual(regime(.005),'[+0.5%, +2%)')
        self.assertEqual(regime(-.02),'<= -2%')
        np.testing.assert_equal(ranks([1,2,2,4]),[1,2.5,2.5,4])

    def test_session(self):
        nights=read(HERE/'results01/night_sessions.csv')
        self.assertEqual(len(set(r['trading_date'] for r in nights)),len(nights))
        tx=next(r for r in nights if r['trading_date']==PENDING)
        self.assertAlmostEqual(nd.feature_values(tx,PENDING)[0],40075/38535-1)
        with self.assertRaises(ValueError):
            nd.feature_values(tx,'2026-12-17')
        with self.assertRaises(ValueError):
            nd.feature_values(dict(tx,available_at=PENDING+'T08:31:00+08:00'),PENDING)

    def test_scores(self):
        out=HERE/'results01'
        stocks=read(out/'predictions.csv')
        self.assertEqual(len(stocks),6900)
        daily=read(out/'daily.csv')
        self.assertEqual(len(daily),552)
        info=json.loads((out/'audit.json').read_text())
        self.assertEqual(len(info['targets']),138)
        for j,d in enumerate(info['targets']):
            rows=stocks[50*j:50*(j+1)]
            self.assertEqual([r['code'] for r in rows],info['codes'])
            self.assertTrue(all(r['date']==d for r in rows))
            for r in daily[4*j:4*(j+1)]:
                self.assertLess(r['cutoff'],d)
                g=r['model']
                field='tree' if g in 'AB' else 'tree_night'
                order=sorted(rows,key=lambda x:(-float(x[field]),x['code']))
                k=int(r['k'])
                self.assertEqual([int(x[g]) for x in order],[1]*k+[0]*(50-k))
                if d==PENDING:
                    self.assertEqual(r['ar'],'')
                    continue
                ar=sum((2*int(x[g])-1)*float(x['actual']) for x in rows)/50
                self.assertAlmostEqual(ar,float(r['ar']),places=12)


if __name__=='__main__':
    unittest.main()
