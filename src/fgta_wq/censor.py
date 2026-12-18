"""Left-censored data (values below a reporting / detection limit), roadmap C2.

The exact censored REML likelihood under a 1/f covariance needs multivariate normal probabilities of dimension equal
to the number of non-detects, which is out of reach for hundreds of them. Two pieces replace it:

1. Kriging imputation (`impute_censored(..., method="kriging")`), an approximate EM for the censored likelihood.
   Each non-detect is replaced by E[y_i | y_i < DL_i, all other values] under the fitted 1/f + nugget model with the
   full mean design (season, flow, trend ...): the leave-one-out universal-kriging mean and variance of y_i,
   truncated at its limit. The imputations and the REML fit are iterated. Unlike an independent-errors Tobit
   (`tobit_impute`), a non-detect in a low period is imputed low, and one between two high values is imputed near
   its limit.
2. A censoring-aware bootstrap (`censored_signal_test`). Every null (and interval) replicate is simulated in data
   space around the fitted mean, censored at the SAME limits as the data, and re-imputed with the same method
   before it is refitted. The p-value therefore accounts for whatever the censoring and imputation do, including
   a reporting limit that changes during the record.

Leave-one-out kriging in contrast space: with C0 = U0' C U0 = sigma2 V diag(lam + eta) V' (the engine's
eigendecomposition), the REML precision Q = U0 C0^-1 U0' gives the conditional mean y_i - (Q y)_i / Q_ii and
variance 1 / Q_ii of y_i given the others, with the mean coefficients profiled out (universal kriging).
"""

from __future__ import annotations

import numpy as np
from scipy import stats

from .engine import FractalEngine, FitResult
from .preprocess import tobit_impute
from .trend import SignalTest, confidence_category

LOG10_HALF = np.log10(2.0)


def _trunc_mean(m, s, dl):
    """E[Y | Y < dl] for Y ~ N(m, s^2)."""
    a = (dl - m) / s
    lam = np.exp(stats.norm.logpdf(a) - stats.norm.logcdf(a))     # inverse Mills ratio, stable for a << 0
    return np.minimum(m - s * lam, dl)


class _Imputer:
    """Kriging imputation for one fixed design (engine with the full mean design as X0, no X1), batched over the
    columns of Y so that bootstrap replicates are imputed together. Starts from half the limit; each outer step
    refits (beta, eta, sigma2) at the REML optimum, then runs damped Jacobi sweeps of the truncated leave-one-out
    kriging mean."""

    def __init__(self, eng: FractalEngine, n_outer: int = 5, n_inner: int = 8, damp: float = 0.7):
        self.eng, self.n_outer, self.n_inner, self.damp = eng, n_outer, n_inner, damp
        self._W = {}

    def W(self, bi):
        if bi not in self._W:
            self._W[bi] = self.eng.U0 @ self.eng.V[bi]                   # (n, m0)
        return self._W[bi]

    def batch(self, Y, Cm, dl):
        """Y, Cm: (n, B) values and censoring flags; dl: (n,) limits. Returns imputed Y."""
        eng = self.eng
        Y = np.array(Y, float, copy=True)
        Cm = np.asarray(Cm, bool)
        D = np.broadcast_to(dl[:, None], Y.shape)
        Y[Cm] = D[Cm] - LOG10_HALF
        live = np.where(Cm.any(axis=0))[0]
        if live.size == 0:
            return Y
        nb, ne = eng.lam.shape[0], eng.etas.size
        for _ in range(self.n_outer):
            Yl = Y[:, live]
            ll, _, _, s2 = eng.loglik_grid(eng._rotate(eng.U0.T @ Yl), False)
            flat = ll.reshape(nb * ne, live.size).argmax(axis=0)
            bi, ei = np.unravel_index(flat, (nb, ne))
            s2b = s2[bi, ei, np.arange(live.size)]
            for b in np.unique(bi):
                g = np.where(bi == b)[0]
                cols = live[g]
                W = self.W(int(b))
                d = 1.0 / (s2b[g][None, :] * (eng.lam[b][:, None] + eng.etas[ei[g]][None, :]))   # (m0, g)
                qd = (W ** 2) @ d                                                                 # (n, g)
                sd = 1.0 / np.sqrt(qd)
                Yg, Cg, Dg = Y[:, cols], Cm[:, cols], D[:, cols]
                for _ in range(self.n_inner):
                    M = Yg - (W @ (d * (W.T @ Yg))) / qd
                    Yg = np.where(Cg, (1 - self.damp) * Yg + self.damp * _trunc_mean(M, sd, Dg), Yg)
                Y[:, cols] = Yg
        return Y

    def __call__(self, y, cens, dl):
        y = self.batch(np.asarray(y, float)[:, None], np.asarray(cens, bool)[:, None], dl)[:, 0]
        return y, self.eng.fit(False, z=self.eng.U0.T @ y)


def impute_censored(t_days, y, censored, dl, X, method: str = "kriging", engine: FractalEngine | None = None,
                    **engine_kw):
    """Impute left-censored values. y holds the limit (or anything) where censored; dl the limit per sample
    (same scale as y, e.g. log10). X: full mean design (intercept, season, flow, trend ...).

    method "kriging": conditional mean given all other values under the fitted 1/f model (default).
           "tobit":   conditional mean under an independent-errors Tobit regression on X (the old default).
           "half":    substitution of half the limit (log10 scale: dl - log10 2), for comparison only.
    Returns (imputed y, REML fit of the full design on the imputed data)."""
    y = np.asarray(y, float)
    cens = np.asarray(censored, bool)
    dl = np.broadcast_to(np.asarray(dl, float), y.shape).astype(float)
    eng = engine if engine is not None else FractalEngine(t_days, y, X, None, **engine_kw)
    if method == "half":
        yi = np.where(cens, dl - LOG10_HALF, y)
    elif method == "tobit":
        yi = tobit_impute(np.where(cens, dl, y), cens, X)
    elif method == "kriging":
        return _Imputer(eng)(y, cens, dl)
    else:
        raise ValueError("method must be 'kriging', 'tobit' or 'half'")
    return yi, eng.fit(False, z=eng.U0.T @ yi)


def censored_signal_test(t_days, y, censored, dl, X0, x1, B: int = 499, rng=None, method: str = "kriging",
                         ci: bool = True, engines=None, **engine_kw) -> SignalTest:
    """Calibrated test of the single column x1 (e.g. a trend) on left-censored data.

    The data are imputed with `method`; every bootstrap replicate is simulated around the fitted mean (x1 set to 0
    for the null, to its estimate for the interval), censored at the same limits `dl`, re-imputed with the same
    method and refitted. Noise of the replicates: the REML fit with x1 (as in `signal_test`, null="h1").
    engines: optional (imputation engine with design [X0, x1] and no X1, test engine with X0 and X1 = x1), to reuse
    eigendecompositions across calls on the same sampling and design.
    Returns a SignalTest; its power / mdt use the null replicates and are approximate here (censoring changes when
    a trend is added)."""
    rng = np.random.default_rng(rng)
    t = np.asarray(t_days, float)
    y = np.asarray(y, float)
    cens = np.asarray(censored, bool)
    dl = np.broadcast_to(np.asarray(dl, float), y.shape).astype(float)
    x1 = np.asarray(x1, float)
    X = np.column_stack([X0, x1])
    if method not in ("kriging", "tobit", "half"):
        raise ValueError("method must be 'kriging', 'tobit' or 'half'")
    if engines is not None:
        eng_i, eng = engines
    else:
        eng_i = FractalEngine(t, y, X, None, **engine_kw) if method == "kriging" else None   # imputation engine
        eng = FractalEngine(t, y, X0, x1[:, None], **engine_kw)                            # test engine
    imp = _Imputer(eng_i) if method == "kriging" else None

    def impute(Y, Cm):
        """Impute the columns of Y (n, B) censored where Cm."""
        if method == "kriging":
            return imp.batch(Y, Cm, dl)
        out = Y.copy()
        for j in np.where(Cm.any(axis=0))[0]:
            c = Cm[:, j]
            out[:, j] = (np.where(c, dl - LOG10_HALF, Y[:, j]) if method == "half"
                         else tobit_impute(np.where(c, dl, Y[:, j]), c, X))
        return out

    yi = impute(y[:, None], cens[:, None])[:, 0]
    z = eng.U0.T @ yi
    f1 = eng.fit(True, z=z)
    f0 = eng.fit(False, z=z)
    est, se, t_obs, _ = eng.refit_tstats(z[:, None])[0]
    p_plug = 2 * stats.t.sf(abs(t_obs), f1.df)
    b = np.linalg.lstsq(X, yi, rcond=None)[0]            # OLS level: unbiased, enough to place the replicates
    mu0 = X0 @ b[:-1]                                     # relative to the limits

    def replicates(theta):
        Zn = eng.simulate_contrasts(f1.bi, f1.eta, f1.sigma2, None, B, rng)    # (m0, B)
        Ys = mu0[:, None] + theta * x1[:, None] + eng.U0 @ Zn
        Cs = Ys < dl[:, None]
        Ys = np.where(Cs, dl[:, None], Ys)
        return eng.refit_tstats(eng.U0.T @ impute(Ys, Cs))

    rb = replicates(0.0)
    tb = rb[:, 2]
    p_boot = (1 + np.sum(np.abs(tb) >= abs(t_obs))) / (B + 1)
    p_up = (1 + np.sum(tb >= t_obs)) / (B + 1)
    p_inc = 1.0 - p_up
    p_dir = max(p_inc, 1.0 - p_inc)
    tstar = None
    ci95 = (np.nan, np.nan)
    if ci:
        r1 = replicates(est)
        tstar = (r1[:, 0] - est) / r1[:, 1]
        q_lo, q_hi = np.quantile(tstar, [0.025, 0.975])
        ci95 = (est - q_hi * se, est - q_lo * se)
    return SignalTest(float(est), float(se), float(t_obs), float(p_boot), float(p_plug), ci95, float(p_inc),
                      float(p_dir), confidence_category(p_dir), f1, f0, B, t_null=tb, se_null=rb[:, 1], tstar=tstar)
