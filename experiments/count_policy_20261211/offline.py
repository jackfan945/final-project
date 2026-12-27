"""Numerical replay for Linux environments without scikit-learn. Build the shared
library from the adjacent histogram.cpp. Canonical Windows runs use sklearn."""
import ctypes
import os
from pathlib import Path

import numpy as np


def logistic(x, y, w, test):
    # Same weighted binomial likelihood and intercept-exempt C=10 penalty.
    beta = np.zeros(x.shape[1]+1)
    for _ in range(30):
        z = x @ beta[:-1] + beta[-1]
        prob = 1 / (1 + np.exp(-np.clip(z, -700, 700)))
        residual = w * (prob-y)
        gradient = np.r_[x.T @ residual + .1*beta[:-1], residual.sum()]
        if np.max(np.abs(gradient)) < 1e-9:
            return test @ beta[:-1] + beta[-1]
        v = w * prob * (1-prob)
        h = np.empty((len(beta), len(beta)))
        h[:-1, :-1] = (x.T*v) @ x + np.eye(x.shape[1])*.1
        h[-1, :-1] = h[:-1, -1] = x.T @ v
        h[-1, -1] = v.sum()
        beta -= np.linalg.solve(h, gradient)
    raise ValueError('Logistic Newton iterations did not converge')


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
    lib = ctypes.CDLL(str(Path(os.environ['COUNT_POLICY_HIST_LIB']).resolve()))
    buffer = np.ctypeslib.ndpointer
    lib.forecast_tree.argtypes = [ctypes.c_int]*3 + [buffer(dtype=np.uint8, flags='C_CONTIGUOUS')]*2 + [buffer(dtype=np.float64, flags='C_CONTIGUOUS')]*3
    lib.forecast_tree.restype = None
    out = np.empty(len(test))
    lib.forecast_tree(len(x),x.shape[1],len(test),bins,future,y,w,out)
    return out
