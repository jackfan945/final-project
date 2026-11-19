import unittest
from run import GROUPS,remove,fit
class Groups(unittest.TestCase):
 def test_only_selected_columns_change(self):
  rows=[('2330','2026-11-17',list(range(26)),.01)]
  for name,(lo,hi) in GROUPS.items():
   r=remove(rows,name)[0];self.assertEqual(r[2][:lo],rows[0][2][:lo]);self.assertEqual(r[2][hi:],rows[0][2][hi:]);self.assertEqual(r[2][lo:hi],[0.]*(hi-lo));self.assertEqual(r[3],.01)
 def test_removed_values_do_not_affect_fit(self):
  rows=[(str(i%2),'2026-11-17',[float(i+j) for j in range(26)],i*.001) for i in range(10)]
  for name,(lo,hi) in GROUPS.items():
   changed=[(s,d,x[:lo]+[99999.]*(hi-lo)+x[hi:],y) for s,d,x,y in rows]
   self.assertEqual(fit(remove(rows,name),'tiered','2026-11-17')[0],fit(remove(changed,name),'tiered','2026-11-17')[0])
if __name__=='__main__':unittest.main()
