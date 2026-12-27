"""Capture production inputs before tree training, compare two TX_OI values."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/up_count_workflows'))
import forecast


def inputs(folder):
    class Captured(Exception):
        pass

    def capture(x,y,test):
        raise Captured(x,y,test)

    args = ['forecast.py','--merged-dir',str(ROOT/folder),'--as-of','2026-12-16',
            '--date','2026-12-17','--template',str(ROOT/'templates/phase2/2026-12-17.csv'),
            '--output-dir',str(ROOT/'unused_beta_check')]
    with patch.object(sys,'argv',args), patch.object(forecast,'mlp',capture):
        try:
            forecast.main()
        except Captured as result:
            return result.args
    raise RuntimeError('No MLP input')


def check():
    x,y,t = inputs('data/merged')
    x2,y2,t2 = inputs('data/experiments/txoi_20261218/merged')
    assert np.array_equal(x,x2) and np.array_equal(y,y2) and len(y)==1659
    assert np.array_equal(t[:-1],t2[:-1]) and t[-1]!=t2[-1]
    p = np.clip(forecast.mlp(x,y,np.stack([t,t2])),0,1)
    return [dict(numpy=np.__version__,tx_oi=v,predicted=float(a),k=int(50*a+.5))
            for v,a in zip([0,-99571],p)]


if __name__=='__main__':
    print(check())
