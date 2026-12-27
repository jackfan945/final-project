import numpy as np
def tree(x, y, w, test):
    if len(x)>200000:
        raise ValueError('Offline binner supports up to 200000 rows; use sklearn')
    bins = np.full((x.shape[1],len(x)),63,np.uint8)
    future = np.full((x.shape[1],len(test)),63,np.uint8)
    for j in range(x.shape[1]):
        valid = np.isfinite(x[:, j])
        values = x[valid, j]
        if not len(values):
            continue
        order = np.argsort(values)
        sorted_values = values[order]
        unique = np.unique(sorted_values)
        if len(unique)<=63:
            edges = (unique[:-1]+unique[1:])/2
        else:
            cumulative = np.cumsum(w[valid][order])
            targets = np.linspace(0,100,64)[1:-1]/100*cumulative[-1]
            k = np.searchsorted(cumulative,targets)
            edges = np.where(cumulative[k]-targets>np.finfo(float).eps,sorted_values[k],
                             (sorted_values[k]+sorted_values[k+1])/2)
            edges = np.unique(edges)
        bins[j,valid] = np.searchsorted(edges,values)
        keep = np.isfinite(test[:,j])
        future[j,keep] = np.searchsorted(edges,test[keep,j])
    return bins,future
