"""Censoring and heavy-tail helpers."""

from __future__ import annotations

import numpy as np
from scipy import optimize, stats


def rank_gaussian(y: np.ndarray) -> np.ndarray:
    """Van der Waerden normal scores (robustness check for heavy-tailed species)."""
    r = stats.rankdata(y, method="average")
    return stats.norm.ppf(r / (len(y) + 1.0))


def tobit_impute(y_cap: np.ndarray, censored: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Replace left-censored values (y_cap = detection limit) by E[y | y < DL] under a Tobit
    regression on X (e.g. intercept, season, logQ, time). Deterministic conditional means,
    so repeated runs give identical answers. Use only for modest censoring (< ~40%)."""
    cens = np.asarray(censored, bool)
    y = np.asarray(y_cap, float).copy()
    if cens.sum() == 0:
        return y
    p = X.shape[1]

    Xo, Xc, yo, yc = X[~cens], X[cens], y[~cens], y[cens]

    def nll(th):
        b, ls = th[:p], th[p]
        s = np.exp(ls)
        r = (yo - Xo @ b) / s
        a = (yc - Xc @ b) / s
        lc = stats.norm.logcdf(a)
        lam = np.exp(stats.norm.logpdf(a) - lc)                       # inverse Mills ratio
        f = -(np.sum(-0.5 * r * r - ls) + np.sum(lc))
        gb = -(Xo.T @ r / s - Xc.T @ lam / s)
        gs = -(np.sum(r * r - 1.0) - np.sum(lam * a))
        return f, np.append(gb, gs)

    b0 = np.linalg.lstsq(X, y, rcond=None)[0]
    th0 = np.append(b0, np.log(np.std(y - X @ b0) + 1e-6))
    th = optimize.minimize(nll, th0, jac=True, method="BFGS").x
    mu, s = X @ th[:p], np.exp(th[p])
    a = (y[cens] - mu[cens]) / s
    y[cens] = mu[cens] - s * stats.norm.pdf(a) / np.maximum(stats.norm.cdf(a), 1e-12)
    return y
