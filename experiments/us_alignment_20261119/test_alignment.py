import unittest
from run import us_features,replace,US
class Alignment(unittest.TestCase):
 def test_future_and_asia_ignored(self):
  rows=[dict(date=d,**{k:str(v) for k in US},**{'^KS11':'999999'}) for d,v in [('2026-11-16',100),('2026-11-17',102),('2026-11-18',999)]]
  values,sources=us_features(rows,'2026-11-17')
  self.assertEqual(sources,['2026-11-17']*3)
  for v in values:self.assertAlmostEqual(v,.02)
  self.assertEqual(us_features(rows[:-1],'2026-11-17'),(values,sources))
 def test_only_us_features_change(self):
  g=[dict(date=d,**{k:str(v) for k in US}) for d,v in [('2026-11-16',100),('2026-11-17',102)]]
  old=[('2330','2026-11-17',list(range(26)),.01)]
  new=replace(old,g)
  self.assertEqual(old[0][2][:20],new[0][2][:20]);self.assertEqual(old[0][2][23:],new[0][2][23:]);self.assertEqual(old[0][3],new[0][3])
 def test_stale_rejected(self):
  g=[dict(date=d,**{k:'100' for k in US}) for d in ['2026-10-01','2026-10-02']]
  self.assertEqual(us_features(g,'2026-11-17')[0],[None]*3)
if __name__=='__main__':unittest.main()
