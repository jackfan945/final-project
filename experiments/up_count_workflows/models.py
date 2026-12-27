"""Small daily breadth regressors. Inputs are standardized using training days."""
import numpy as np


def ridge(x, y, test):
    centered = x - x.mean(axis=0)
    beta = np.linalg.solve(centered.T @ centered + np.eye(x.shape[1]), centered.T @ (y-y.mean()))
    return y.mean() + (test-x.mean(axis=0)) @ beta


def cart(x, y, test, depth=2):
    if not depth or len(y) < 60:
        return y.mean()
    best = 0.
    split = None
    for j in range(x.shape[1]):
        order = np.argsort(x[:, j], kind='stable')
        values = x[order, j]
        sizes = np.arange(30, len(y)-29)
        sizes = sizes[values[sizes-1] < values[sizes]]
        if not sizes.size:
            continue
        left = np.cumsum(y[order]-y.mean())[sizes-1]
        gain = left**2 * (1/sizes + 1/(len(y)-sizes))
        i = np.argmax(gain)
        if gain[i] > best:
            best = gain[i]
            k = sizes[i]
            split = j, (values[k-1]+values[k])/2
    if split is None:
        return y.mean()
    j, threshold = split
    take = (x[:, j] <= threshold) == (test[j] <= threshold)
    return cart(x[take], y[take], test, depth-1)


def mlp(x, y, test):
    """One ReLU layer, squared error + L2. Full-batch L-BFGS, Armijo search."""
    n, d = x.shape
    size = d*8
    rng = np.random.default_rng(17)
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


def market_logistic(x, y, test):
    """Grouped binomial log loss with 50 trials per date and C=1."""
    design = np.column_stack((np.ones(len(y)), x))
    ups = np.rint(50 * y)
    beta = np.zeros(design.shape[1])
    penalty = np.ones_like(beta)
    penalty[0] = 0
    history = []
    def evaluate(b):
        logits = design @ b
        probabilities = np.exp(-np.logaddexp(0, -logits))
        loss = np.sum(50 * np.logaddexp(0, logits) - ups * logits)
        return loss + .5 * (penalty*b) @ b, design.T @ (50*probabilities - ups) + penalty*b
    loss, gradient = evaluate(beta)
    for _ in range(1000):
        if np.max(np.abs(gradient))/(50*len(y)) < 1e-8:
            break
        direction = gradient.copy()
        coefficients = []
        for step, change, rho in reversed(history):
            alpha = rho * (step @ direction)
            coefficients.append(alpha)
            direction -= alpha * change
        if history:
            step, change, _ = history[-1]
            direction *= (step @ change)/(change @ change)
        for (step, change, rho), alpha in zip(history, reversed(coefficients)):
            direction += step * (alpha - rho * (change @ direction))
        slope = gradient @ direction
        rate = 1.
        while rate >= 1e-14:
            step = -rate * direction
            next_loss, next_gradient = evaluate(beta + step)
            if next_loss <= loss - 1e-4 * rate * slope:
                break
            rate *= .5
        else:
            raise RuntimeError('Market logistic line search failed')
        change = next_gradient - gradient
        curvature = step @ change
        if curvature > 1e-14:
            history.append((step, change, 1/curvature))
            history = history[-10:]
        beta += step
        loss, gradient = next_loss, next_gradient
    else:
        raise RuntimeError('Market logistic did not converge')
    return np.exp(-np.logaddexp(0, -(beta[0] + test @ beta[1:])))
