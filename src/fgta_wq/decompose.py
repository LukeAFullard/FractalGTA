"""Additive decomposition of an irregular water-quality record:

    y(t) = level + seasonal(t) + flow(t) + sponge(t) + trend(t) + fractal(t) + noise(t)

* seasonal : annual / semi-annual harmonics
* flow     : same-day discharge terms (the WRTDS-like 'climatic' influence)
* sponge   : antecedent-storage filters of daily discharge (e.g. 90 d and 3 yr memories)
* trend    : linear time trend
* fractal_slow : multi-year part of the 1/f^beta residual (periods > `slow_cutoff_days`, default 1 yr),
                 kriged (BLUP). This is the persistence that competes with trend and sponge.
* fractal_fast : sub-annual part of the 1/f^beta residual (storm-to-storm, month-to-month variation)
* noise        : white nugget (assay and grab-scale variability not shared between days)

On real USGS data REML often puts the nugget near zero: a daily-resolution 1/f process already
contains grab-scale scatter, so it lands in fractal_fast rather than noise. Read fractal_fast + noise
together as "short-term residual".

Covariate blocks are estimated jointly by GLS under the REML-fitted 1/f^beta + nugget covariance,
so persistence does not leak into the coefficients the way it does with OLS. Any user block (e.g.
rainfall, temperature) can be added by name.

Caveat on interpretation: blocks that vary slowly (the 3-yr sponge, the trend, the fractal part)
compete for the same low-frequency variance. Their split is estimated with uncertainty (returned)
and changes if a block is added or removed. Always report the raw series alongside.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from .covariance import acf_row_band, cov_matrix, lag_matrix
from .design import harmonics, trend_column
from .engine import FractalEngine, FitResult


@dataclass
class Decomposition:
    t: np.ndarray
    y: np.ndarray
    components: dict            # name -> (n,) at sample times; sums to y
    component_se: dict          # name -> (n,) pointwise SE of the regression components
    coef: dict                  # block name -> (coefficients, SEs, column names)
    fit: FitResult
    variance_share: dict        # var(component) / var(y)
    daily: dict = field(default=None)   # same components on a daily grid (if requested)

    def table(self, level: float = 0.95) -> str:
        lo, hi = self.fit.beta_ci(level)
        lines = [f"beta = {self.fit.beta:.2f} ({100 * level:g}% CI {lo:.2f}-{hi:.2f}), "
                 f"nugget fraction = {self.fit.nugget_fraction:.2f}"]
        for k, v in self.variance_share.items():
            lines.append(f"  {k:9s} var share {v:6.1%}")
        for k, (c, s, names) in self.coef.items():
            lines.append("  " + k + ": " + ", ".join(f"{n}={ci:+.3g}±{si:.2g}" for n, ci, si in zip(names, c, s)))
        return "\n".join(lines)


def decompose(t_days, y, blocks: dict | None = None, block_names: dict | None = None, n_harmonics: int = 2,
              trend: bool = True, daily: dict | None = None, nugget_prior=None, slow_cutoff_days: float = 365.25,
              **engine_kw) -> Decomposition:
    """Fit the joint REML-GLS model and split y into additive components.

    blocks : ordered dict name -> (n, k) covariate matrix at the sample times, e.g.
             {"flow": feats["flow"], "sponge": feats["sponge"]}.
    daily  : optional {"day": int days, name: (n_days, k) matrix for each block} to also return a
             daily reconstruction (regression components + kriged fractal part).
    """
    t = np.asarray(t_days, float)
    y = np.asarray(y, float)
    n = t.size
    blocks = dict(blocks or {})
    cols, slices, names = [np.ones((n, 1))], {}, {}
    j = 1

    def add(name, M, nm):
        nonlocal j
        M = np.atleast_2d(np.asarray(M, float).T).T
        cols.append(M); slices[name] = slice(j, j + M.shape[1]); names[name] = nm; j += M.shape[1]

    if n_harmonics:
        add("seasonal", harmonics(t, n_harmonics), [f"h{i}" for i in range(2 * n_harmonics)])
    for name, M in blocks.items():
        M = np.atleast_2d(np.asarray(M, float).T).T
        add(name, M, (block_names or {}).get(name, [f"{name}{i}" for i in range(M.shape[1])]))
    if trend:
        add("trend", trend_column(t), ["per_yr"])
    X = np.column_stack(cols)

    if engine_kw.get("support") is not None:
        raise ValueError("observations that are means over days (support) are not supported here")
    eng = FractalEngine(t, y, X, None, **engine_kw)
    fit = eng.fit(False, nugget_prior=nugget_prior)
    K = cov_matrix(eng.betas[fit.bi], lag_matrix(t), eng.M) / eng.sc[fit.bi]
    Sig = K + (fit.eta + 1e-9) * np.eye(n)
    cf = cho_factor(Sig)
    SiX = cho_solve(cf, X)
    XtSiX = X.T @ SiX
    b = np.linalg.solve(XtSiX, SiX.T @ y)
    r = y - X @ b
    cov_b = fit.sigma2 * np.linalg.inv(XtSiX)
    alpha = cho_solve(cf, r)
    bsel = eng.betas[fit.bi]
    lags = lag_matrix(t)
    K_slow = acf_row_band(bsel, 1.0 / slow_cutoff_days, eng.M)[lags] / eng.sc[fit.bi]
    fractal_slow = K_slow @ alpha
    fractal_fast = (K - K_slow) @ alpha
    noise = r - fractal_slow - fractal_fast

    comps, ses, coef = {}, {}, {}
    level = b[0]
    centers = {}
    for name, sl in slices.items():
        Xb = X[:, sl]
        c = Xb.mean(axis=0) if name != "trend" else np.zeros(Xb.shape[1])
        centers[name] = c
        comps[name] = (Xb - c) @ b[sl]
        level += c @ b[sl]
        ses[name] = np.sqrt(np.einsum("ij,jk,ik->i", Xb - c, cov_b[sl, sl], Xb - c))
        coef[name] = (b[sl], np.sqrt(np.diag(cov_b[sl, sl])), names[name])
    comps = {"level": np.full(n, level), **comps, "fractal_slow": fractal_slow, "fractal_fast": fractal_fast,
             "noise": noise}
    total = sum(comps.values())
    assert np.allclose(total, y), "decomposition does not sum to y"
    vy = np.var(y)
    share = {k: float(np.var(v) / vy) for k, v in comps.items() if k != "level"}

    out_daily = None
    if daily is not None:
        dd = np.asarray(daily["day"], float)
        dcomp = {"level": np.full(dd.size, level)}
        if "seasonal" in slices:
            dcomp["seasonal"] = (harmonics(dd, n_harmonics) - centers["seasonal"]) @ b[slices["seasonal"]]
        for name in blocks:
            if name in daily:
                dcomp[name] = (np.atleast_2d(daily[name].T).T - centers[name]) @ b[slices[name]]
        if trend:
            dcomp["trend"] = ((dd - t.mean()) / 365.25) * b[slices["trend"]][0]
        lag_d = lag_matrix(dd, t)
        Kd = cov_matrix(bsel, lag_d, eng.M) / eng.sc[fit.bi]
        Kd_slow = acf_row_band(bsel, 1.0 / slow_cutoff_days, eng.M)[lag_d] / eng.sc[fit.bi]
        dcomp["fractal_slow"] = Kd_slow @ alpha
        dcomp["fractal_fast"] = (Kd - Kd_slow) @ alpha
        out_daily = {"day": dd, **dcomp}
    return Decomposition(t, y, comps, ses, coef, fit, share, out_daily)


@dataclass
class Prediction:
    mean: np.ndarray            # kriged prediction (regression + BLUP of the 1/f residual)
    sd: np.ndarray              # prediction SD of a new grab (includes the nugget and coefficient uncertainty)
    regression: np.ndarray      # regression part only (what a model without residual kriging predicts)
    sd_regression: np.ndarray   # prediction SD of the regression-only predictor
    fit: FitResult


def predict(t_days, y, X, t_new, X_new, nugget_prior=None, **engine_kw) -> Prediction:
    """Universal-kriging prediction of new grabs at t_new from the REML-GLS fit of y on X.

    X and X_new must be built the same way (same columns, same centring: e.g. time measured from a fixed origin, not
    from each set's own mean). The 1/f residual is kriged from the training samples, so nearby samples inform the
    prediction exactly as the fitted covariance says they should (the analogue of WRTDS-K's AR(1) residual kriging).
    """
    t = np.asarray(t_days, float)
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    tn = np.asarray(t_new, float)
    Xn = np.atleast_2d(np.asarray(X_new, float))
    if engine_kw.get("support") is not None:
        raise ValueError("observations that are means over days (support) are not supported here")
    eng = FractalEngine(t, y, X, None, **engine_kw)
    fit = eng.fit(False, nugget_prior=nugget_prior)
    bsel, sc = eng.betas[fit.bi], eng.sc[fit.bi]
    K = cov_matrix(bsel, lag_matrix(t), eng.M) / sc
    Sig = K + (fit.eta + 1e-9) * np.eye(t.size)
    cf = cho_factor(Sig)
    SiX = cho_solve(cf, X)
    A = np.linalg.inv(X.T @ SiX)
    b = A @ (SiX.T @ y)
    k = cov_matrix(bsel, lag_matrix(tn, t), eng.M) / sc          # (n_new, n)
    Sik = cho_solve(cf, k.T)                                     # (n, n_new)
    reg = Xn @ b
    mean = reg + Sik.T @ (y - X @ b)
    c0 = cov_matrix(bsel, np.zeros((1, 1), np.int64), eng.M)[0, 0] / sc + fit.eta
    u = Xn - Sik.T @ X                                           # universal-kriging correction
    var_k = c0 - np.einsum("ij,ji->i", k, Sik) + np.einsum("ij,jk,ik->i", u, A, u)
    var_r = c0 + np.einsum("ij,jk,ik->i", Xn, A, Xn)
    s2 = fit.sigma2
    return Prediction(mean, np.sqrt(np.maximum(s2 * var_k, 0)), reg, np.sqrt(s2 * var_r), fit)
