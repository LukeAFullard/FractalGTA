"""Comparison methods used by the validation scripts: the trend tests in common use, and simple treatments of
values below a reporting limit. None of these is part of fgta_wq; they are here so that every comparison in
docs/validation.md can be rerun.

Trend tests (each given the same mean model as fgta_wq):
  ols_fit            ordinary least squares and its t-test (serial correlation ignored)
  block_boot         OLS slope with a moving-block bootstrap SE (blocks of about 200 days of consecutive samples),
                     as in the WRTDS bootstrap test (Hirsch, Archfield and De Cicco 2015)
  seasonal_kendall   Seasonal Kendall test (12 monthly seasons) on the residuals of the mean model
  hamed_rao          Hamed and Rao (1998) autocorrelation-corrected Mann-Kendall test
  car1               REML GLS with continuous-time AR(1) (exponential) errors + nugget and a plug-in t-test, the
                     error model of GAM-based trend tools
Censored values:
  half_limit         substitute half the reporting limit (log10 scale: limit - log10 2)
  tobit_impute       conditional mean under an independent-errors Tobit regression
"""
import numpy as np
from scipy import optimize, stats
from scipy.linalg import cho_factor, cho_solve

LOG10_HALF = np.log10(2.0)


def ols_fit(X, y):
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ b
    s2 = r @ r / (len(y) - X.shape[1])
    cov = s2 * np.linalg.inv(X.T @ X)
    return b, cov, r


def mk_s_var(x):
    n = len(x)
    d = np.sign(x[None, :] - x[:, None])
    s = np.triu(d, 1).sum()
    _, c = np.unique(x, return_counts=True)
    var = (n * (n - 1) * (2 * n + 5) - np.sum(c * (c - 1) * (2 * c + 5))) / 18.0
    return s, var


def seasonal_kendall(t, r):
    month = (np.floor((t % 365.25) / 365.25 * 12)).astype(int)
    S = V = 0.0
    for m in range(12):
        x = r[month == m]
        if len(x) > 2:
            s, v = mk_s_var(x)
            S += s
            V += v
    z = (S - np.sign(S)) / np.sqrt(V)
    return 2 * stats.norm.sf(abs(z))


def hamed_rao(x):
    n = len(x)
    s, var = mk_s_var(x)
    i = np.arange(n)
    sen = np.median([(x[j] - x[k]) / (j - k) for k in range(n) for j in range(k + 1, n)])
    rk = stats.rankdata(x - sen * i)
    rk = rk - rk.mean()
    acf = np.array([np.sum(rk[:n - k] * rk[k:]) for k in range(n)]) / np.sum(rk * rk)
    lim = stats.norm.ppf(0.975) / np.sqrt(n)
    ks = np.arange(1, n - 1)
    sig = np.abs(acf[1:n - 1]) > lim
    corr = 1 + 2 / (n * (n - 1) * (n - 2)) * np.sum(((n - ks) * (n - ks - 1) * (n - ks - 2) * acf[1:n - 1])[sig])
    z = (s - np.sign(s)) / np.sqrt(var * max(corr, 1e-6))
    return 2 * stats.norm.sf(abs(z))


def block_boot(t, y, X, j, rng, B=200, block_days=200.0):
    n = len(y)
    L = max(2, int(round(block_days / np.median(np.diff(t)))))
    nb = int(np.ceil(n / L))
    slopes = np.empty(B)
    for b in range(B):
        starts = rng.integers(0, n - L + 1, nb)
        idx = (starts[:, None] + np.arange(L)[None, :]).ravel()[:n]
        bb, *_ = np.linalg.lstsq(X[idx], y[idx], rcond=None)
        slopes[b] = bb[j]
    return slopes.std(ddof=1)


TAUS = np.logspace(0.5, 3.7, 25)
FRACS = np.array([0.0, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8])


def car1(t, y, X, j):
    lag = np.abs(t[:, None] - t[None, :])
    n, p = X.shape
    best = None
    for tau in TAUS:
        R = np.exp(-lag / tau)
        for f in FRACS:
            K = (1 - f) * R + f * np.eye(n)
            cf = cho_factor(K, lower=True)
            KiX = cho_solve(cf, X)
            XtKiX = X.T @ KiX
            b = np.linalg.solve(XtKiX, KiX.T @ y)
            r = y - X @ b
            q = r @ cho_solve(cf, r)
            ll = -0.5 * (2 * np.sum(np.log(np.diag(cf[0]))) + np.linalg.slogdet(XtKiX)[1] + (n - p) * np.log(q))
            if best is None or ll > best[0]:
                best = (ll, b[j], np.sqrt(q / (n - p) * np.linalg.inv(XtKiX)[j, j]))
    _, bj, se = best
    return 2 * stats.t.sf(abs(bj / se), n - p)


def half_limit(y, censored, dl):
    """Half-limit substitution on a log10 scale."""
    return np.where(np.asarray(censored, bool), np.asarray(dl, float) - LOG10_HALF, np.asarray(y, float))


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
