"""From up_count_workflows/models.py. Only the seed is parameterized."""
import numpy as np
def mlp(x, y, test, seed=17):
    """One ReLU layer, squared error + L2. Full-batch L-BFGS, Armijo search."""
    n, d = x.shape
    size = d*8
    rng = np.random.default_rng(seed)
    theta = np.r_[rng.uniform(-1,1,size)*np.sqrt(6/(d+8)),np.zeros(8),
                  rng.uniform(-1,1,8)*np.sqrt(6/9), y.mean()]
    def evaluate(t):
        w, b, v = t[:size].reshape(d,8), t[size:size+8], t[-9:-1]
        hidden = np.maximum(x@w+b, 0)
        residual = hidden@v+t[-1]-y
        back = residual[:,None]*v*(hidden>0)
        loss = (residual@residual + .01*(np.sum(w*w)+v@v))/(2*n)
        gradient = np.r_[(x.T@back+.01*w).ravel(),back.sum(0),hidden.T@residual+.01*v,residual.sum()]/n
        return loss,gradient
    loss,g = evaluate(theta)
    history = []
    for _ in range(300):
        if max(abs(g)) <= 1e-5:
            break
        h = g.copy()
        factors = []
        for s,z,rho in reversed(history):
            a = rho*(s@h)
            factors.append(a)
            h -= a*z
        if history:
            s,z,_ = history[-1]
            h *= (s@z)/(z@z)
        for (s,z,rho),a in zip(history,reversed(factors)):
            h += s*(a-rho*(z@h))
        direction = -h if g@h>0 else -g
        step = 1.
        while step > 1e-12:
            move = step*direction
            new_loss,new_g = evaluate(theta+move)
            if new_loss <= loss + 1e-4*(g@move):
                break
            step *= .5
        else:
            break
        change = new_g-g
        curvature = move@change
        if curvature > 1e-14:
            history.append((move,change,1/curvature))
            history = history[-10:]
        theta += move
        loss,g = new_loss,new_g
    return np.maximum(test@theta[:size].reshape(d,8)+theta[size:size+8],0)@theta[-9:-1]+theta[-1]
