import unittest,numpy as np
from run import state,core,fit
class Weights(unittest.TestCase):
 def test_reference(self):
  rows=[('x',d,[float(i+j) if (i+j)%5 else None for j in range(26)],i*.001) for i,d in enumerate(['2024-12-31','2025-01-02','2026-10-01','2026-11-18'])]
  a=state(rows,'tiered','2026-11-18');b=core.sufficient(rows)
  for k in ['median','mean','std','gram','rhs']:np.testing.assert_allclose(a[k],b[k],atol=1e-12)
 def test_decay_age(self):
  rows=[('x','2025-11-18',[0.]*26,0.),('x','2026-11-18',[0.]*26,.1)]
  self.assertAlmostEqual(state(rows,'decay365','2026-11-18')['rhs'][0],.1/1.5)
if __name__=='__main__':unittest.main()
