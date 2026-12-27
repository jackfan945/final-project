import numpy as np
def check(lib,ptr):
    ends=np.array([0,3,6],dtype='i')
    y=np.array([.1,-.02,.1,.02,-.03,.04])
    w=np.repeat([1.,2.],3)
    p=np.arange(6)*.17
    for mode in [1,2,3]:
        pairs=[(i,j) for i in range(6) for j in range(6) if i//3==j//3 and y[i]>y[j]]
        v=np.array([1. if mode==1 else y[i]-y[j] for i,j in pairs])
        v*=np.array([w[i] for i,j in pairs])
        if mode==2:v*=18/v.sum()
        else:
            v[:2]*=6/v[:2].sum()
            v[2:]*=12/v[2:].sum()
        def loss(x):return sum(a*np.logaddexp(0,x[j]-x[i]) for a,(i,j) in zip(v,pairs))
        g,h=np.zeros((2,6))
        lib.derivatives(mode,2,*map(ptr,[ends,y,w,p,g,h]))
        for i,e in enumerate(np.eye(6)*1e-4):
            assert abs((loss(p-e)-loss(p+e))/2e-4-g[i])<1e-7
            assert abs((loss(p-e)+loss(p+e)-2*loss(p))/1e-8-h[i])<2e-6
        assert g[1]<0 and g[-1]>0 and abs(g[:3].sum())<1e-10
    print('Gradient checks passed',flush=True)
if __name__=='__main__':
    import ctypes,sys
    from pathlib import Path
    lib=ctypes.CDLL(str(Path(sys.argv[1]).resolve()))
    def ptr(x):return ctypes.c_void_p(x.ctypes.data)
    check(lib,ptr)
    ends=np.array([0,3,6],dtype='i')
    w=np.repeat([1.,2.],3)
    for mode in (1,2,3):
        def compute(p,y):
            g,h=np.zeros((2,6))
            lib.derivatives(mode,2,*map(ptr,[ends,y,w,p,g,h]))
            return np.stack([g,h])
        y=np.array([0.,.1,.02,-.1,0.,.09])
        init=compute(np.zeros(6),y)
        assert abs(init[1].sum()-9)<1e-12
        assert np.allclose(compute(np.zeros(6),np.ones(6)),0)
        assert np.allclose(init,compute(np.repeat([1.,-2.],3),y))
        assert np.allclose(init,compute(np.zeros(6),y*2))
        if mode!=2:assert np.allclose(init,compute(np.zeros(6),y*w))
    print('Scale, no pairs, within-day shifts, normalization OK')
