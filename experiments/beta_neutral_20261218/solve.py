"""Branch and bound for the binary linear model. Input in stock code order."""
from math import inf


def optimize(scores, beta, cap):
    n = len(scores)
    k = n//2
    assert n == 2*k and len(beta)==n
    center = sum(beta)/2
    lo, hi = center-k*cap, center+k*cap

    def top(lam):
        return sorted(range(n), key=lambda i: lam*beta[i]-scores[i])

    def exposure(order):
        return sum(beta[i] for i in order[:k])

    order = top(0)
    if lo <= exposure(order) <= hi:
        return set(order[:k]), False

    # For any multiplier, bound the remaining score by taking the largest
    # m adjusted scores, then adding lambda times the remaining beta budget.
    target = hi if exposure(order)>hi else lo
    left, right = -1., 1.
    for _ in range(48):
        mid = (left+right)/2
        if exposure(top(mid))>target:
            left = mid
        else:
            right = mid
    lam = (left+right)/2
    order = top(lam)
    prefix = [0.]
    for i in order:
        prefix.append(prefix[-1]+scores[i]-lam*beta[i])
    low, high = [], []
    for j in range(n+1):
        v = sorted(beta[i] for i in order[j:])
        low.append([sum(v[:m]) for m in range(k+1)])
        high.append([sum(v[len(v)-m:]) for m in range(k+1)])

    best, distance, answer = -inf, inf, None
    chosen = []

    def visit(j, m, b, value, fallback):
        nonlocal best, distance, answer
        if n-j<m:
            return
        gap = max(b+low[j][m]-center, center-b-high[j][m])
        if gap > (distance if fallback else k*cap)+1e-12:
            return
        if not fallback and value+prefix[j+m]-prefix[j]+lam*(target-b)<=best+1e-14:
            return
        if not m:
            d = abs(b-center)
            if (fallback and d<distance-1e-12) or value>best:
                distance, best, answer = d, value, set(chosen)
            return
        i = order[j]
        chosen.append(i)
        visit(j+1,m-1,b+beta[i],value+scores[i],fallback)
        chosen.pop()
        visit(j+1,m,b,value,fallback)

    visit(0,k,0.,0.,False)
    fallback = answer is None
    if fallback:
        visit(0,k,0.,0.,True)
    return answer, fallback
