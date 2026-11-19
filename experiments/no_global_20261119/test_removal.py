import unittest
from run import replace,fit
class Removal(unittest.TestCase):
 def test_input_and_answer_preserved(self):
  rows=[('2330','2026-11-17',list(range(26)),.01)]
  r=replace(rows,[])
  self.assertEqual(r[0][2][:20],rows[0][2][:20]);self.assertEqual(r[0][2][20:],[0.]*6);self.assertEqual(r[0][3],.01)
 def test_external_values_do_not_change_fit(self):
  rows=[(str(i%2),'2026-11-17',[float(i+j) for j in range(26)],i*.001) for i in range(10)]
  changed=[(s,d,x[:20]+[9999.]*6,y) for s,d,x,y in rows]
  a,_=fit(replace(rows,[]),'tiered','2026-11-17');b,_=fit(replace(changed,[]),'tiered','2026-11-17')
  self.assertEqual(a,b)
  for part in ['relative','market']:self.assertTrue(all(v==0 for v in a[part]['coefficients'][21:]))
if __name__=='__main__':unittest.main()
