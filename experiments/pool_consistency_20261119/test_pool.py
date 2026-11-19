import csv,tempfile,unittest
from pathlib import Path
from compare import target_rows,core

class PoolTests(unittest.TestCase):
    def test_pool_and_future_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);ids=[str(1000+i) for i in range(50)]
            fields=['date',*core.old.PRICE,'y']
            for i in range(100):
                with (p/f'{1000+i}.csv').open('w') as f:
                    w=csv.writer(f);w.writerow(fields)
                    for d in ['2026-08-03','2026-08-04','2026-08-05']:
                        w.writerow([d,100+i,103+i,99+i,102+i,1])
            with (p/'global_data.csv').open('w') as f:
                w=csv.writer(f);w.writerow(['date',*core.old.GLOBAL])
                for d in ['2026-08-03','2026-08-04','2026-08-05']:w.writerow([d,*([100]*6)])
            a,b,_=target_rows(p,ids,'2026-08-05','2026-08-04')
            c,d,_=target_rows(p,ids,'2026-08-05','2026-08-04',True)
            self.assertEqual(a,c);self.assertEqual(len(b),50);self.assertEqual(len(d),100)
            self.assertTrue(all(r[3] is None for r in d))
            for f in p.glob('*.csv'):
                lines=f.read_text().splitlines();f.write_text('\n'.join(lines[:-1])+'\n')
            e,g,_=target_rows(p,ids,'2026-08-05','2026-08-04',True)
            self.assertEqual(c,e);self.assertEqual(d,g)
if __name__=='__main__':unittest.main()
