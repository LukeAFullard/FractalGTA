"""Frozen copy of fgta_wq.sen with the studentised Sen test of SEN_SLOPE_REVISION_PROTOCOL.md (sen_test, sen_draws),
which failed that protocol and was withdrawn from the package. Kept so that sen_slope_revision.py and
validation/usgs/sen_placebo_revision.py reproduce their results; the package keeps only the descriptive sen_slope.

The Sen slope (Theil 1950; Sen 1968) and the seasonal Sen slope (Hirsch, Slack and Smith 1982), with an interval,
p-value and confidence in direction that allow for persistence.

The point estimate is the usual one: the median of the pairwise slopes (within calendar months, pooled, for the
seasonal slope), equal to MannKS / LWP-TRENDS for records without non-detects. Only its uncertainty is new. The
classical rank-based interval and the Mann-Kendall confidence assume independent samples and are far too narrow
for persistent records.

The uncertainty is a studentised (bootstrap-t) test from the persistence model fitted by `FractalEngine`, built as
`signal_test` is for the GLS slope:

  1. fit the 1/f + nugget model to y with design [X0, x1]; theta = (beta, eta, sigma^2) at the REML maximum.
     Flow / storage columns named in `adjust` are removed from y by GLS at theta (r = A y).
  2. T = S(r) / s(theta), with s(theta)^2 = w' A Sigma_theta A' w, the model variance of the least-squares slope on
     x1 (with season indicators for the seasonal estimator): a scale that tracks the noise level and beta.
  3. B replicates y* = fitted mean without x1 + noise at theta. On each, theta* is re-estimated by REML and
     T* = S(A_theta* y*) / s(theta*).
  4. p = (1 + #|T*| >= |T|) / (B + 1); P(true slope < 0) = (1 + #T* > T) / (B + 2); interval S +- q(|T*|) s(theta),
     the test inverted (adding c x1 adds c to S and changes neither theta, A nor s, since x1 is in the design).

Protocols and validation: validation/simulation/SEN_SLOPE_PROTOCOL.md (stage 1, whose unstudentised replicates
failed) and SEN_SLOPE_REVISION_PROTOCOL.md (this test).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve

from fgta_wq.covariance import acf_row, lag_matrix
from fgta_wq.engine import FractalEngine
from fgta_wq.trend import SignalTest, confidence_category


def months(t_days, epoch: str = "1970-01-01") -> np.ndarray:
    """Calendar month (1-12) of integer days since `epoch`: the seasons of the seasonal Sen slope."""
    d = np.datetime64(epoch, "D") + np.rint(np.asarray(t_days, float)).astype(np.int64).astype("timedelta64[D]")
    return d.astype("datetime64[M]").astype(int) % 12 + 1


def _pairs(x, seasons=None):
    """Index pairs (i < j) with x_j != x_i, within a season if seasons is given, and their dx."""
    x = np.asarray(x, float)
    groups = [np.arange(x.size)] if seasons is None else [np.flatnonzero(seasons == s) for s in np.unique(seasons)]
    I, J = [], []
    for g in groups:
        if g.size < 2:
            continue
        a, b = np.triu_indices(g.size, 1)
        I.append(g[a]); J.append(g[b])
    if not I:
        raise ValueError("no pairs to compute a Sen slope from")
    i, j = np.concatenate(I), np.concatenate(J)
    dx = x[j] - x[i]
    ok = dx != 0
    return i[ok], j[ok], dx[ok]


def _sen(Y, pairs, max_cells: int = 20_000_000):
    """Median pairwise slope of each column of Y (n,) or (n, m)."""
    i, j, dx = pairs
    Y = np.asarray(Y, float)
    if Y.ndim == 1:
        return float(np.median((Y[j] - Y[i]) / dx))
    m = Y.shape[1]
    out = np.empty(m)
    step = max(1, max_cells // max(i.size, 1))
    for a in range(0, m, step):
        Z = Y[:, a:a + step]
        out[a:a + step] = np.median((Z[j] - Z[i]) / dx[:, None], axis=0)
    return out


def sen_slope(x, y, seasons=None) -> float:
    """Sen slope of y on x (median of pairwise slopes; pairs with equal x skipped). With seasons (one label per value,
    e.g. months()), the seasonal Sen slope: the median of the within-season pairwise slopes, pooled."""
    return _sen(y, _pairs(x, None if seasons is None else np.asarray(seasons)))


def _ls_weights(x1, seasons=None):
    """w with w @ y = least-squares slope of y on x1, with an intercept or (seasons) one intercept per season."""
    x1 = np.asarray(x1, float)
    if seasons is None:
        xr = x1 - x1.mean()
    else:
        xr = x1.copy()
        for g in np.unique(seasons):
            m = seasons == g
            xr[m] -= x1[m].mean()
    ss = xr @ xr
    if ss <= 0:
        raise ValueError("x1 has no variation (within seasons)")
    return xr / ss


@dataclass
class SenTest(SignalTest):
    """Result of sen_test. The fields and methods of SignalTest (site_report, ci, power, mdt, equivalence and
    statement work unchanged), with:
      estimate  the Sen (or seasonal Sen) slope per unit of x1 (per year for a trend column in years); with
                raw_percent, the slope of base**r as % of its median per unit x1;
      se        the model scale s(theta) of the studentised statistic; t = estimate / se (log scale);
      t_null, se_null   the replicate statistics T* and scales s(theta*);
      ci(level) the test inverted, S +- q(|T*|) se; with raw_percent, the log-scale interval as
                100 (base**end - 1) % per unit x1 (power and mdt stay in log units);
      p_plugin  NaN (there is no plug-in test).
    """
    estimator: str = "sen"                 # "sen" or "seasonal_sen"
    raw_percent: bool = False
    log_estimate: float = float("nan")     # the slope on the scale of y (log10 units when y is log10)
    log_base: float = 10.0

    def ci(self, level: float = 0.95) -> tuple:
        c = self.critical(1 - level)
        lo, hi = self.log_estimate - c * self.se, self.log_estimate + c * self.se
        if self.raw_percent:
            return (100.0 * (self.log_base ** lo - 1), 100.0 * (self.log_base ** hi - 1))
        return (lo, hi)

    def summary(self, units: str = "per yr") -> str:
        lo, hi = self.ci95
        name = {"sen": "Sen slope", "seasonal_sen": "seasonal Sen slope"}[self.estimator]
        ci_units = ""
        if self.raw_percent:
            units, ci_units = "% of median per yr", " % per yr, from the log-scale slope"
        return (f"{name} {self.estimate:+.4g} {units} (95% CI {lo:+.4g} to {hi:+.4g}{ci_units}; persistence-calibrated), "
                f"p = {self.p_boot:.3f}, {self.category} {'increasing' if self.p_increase >= 0.5 else 'decreasing'} "
                f"(C = {self.p_direction:.2f}); beta = {self.fit_h1.beta:.2f}, "
                f"nugget fraction = {self.fit_h1.nugget_fraction:.2f}")


@dataclass
class SenDraws:
    """The persistence fit and the refitted null replicates behind sen_test, shared by the Sen and seasonal Sen
    estimators (and their raw-percent versions) on one record."""
    key: tuple
    fit: object
    seasons: np.ndarray       # season labels used for the seasonal estimator
    r: np.ndarray             # y after the adjustment at the fit's theta
    scale: dict               # estimator -> s(theta) of the data
    R: np.ndarray             # (n, B) replicates after their own adjustment
    scales: dict              # estimator -> (B,) s(theta*) of the replicates
    x1: np.ndarray
    B: int


def _key(t, y, X0, x1, adj, seasons):
    return (t.tobytes(), y.tobytes(), X0.tobytes(), x1.tobytes(), adj.tobytes(), np.asarray(seasons).tobytes())


def _prep(X0, x1, adjust):
    X0 = np.atleast_2d(np.asarray(X0, float).T).T
    x1 = np.asarray(x1, float).ravel()
    adj = np.zeros(X0.shape[1] + 1, bool)
    if adjust is not None:
        a = np.asarray(adjust)
        adj[:X0.shape[1]][a if a.dtype == bool else a.astype(int)] = True
    return X0, x1, adj


def sen_draws(t_days, y, X0, x1, adjust=None, B: int = 499, rng=None, seasons=None, epoch: str = "1970-01-01",
              chunk: int = 100, **engine_kw) -> SenDraws:
    """Fit the persistence model with design [X0, x1], and simulate and refit B null replicates (see sen_test)."""
    rng = np.random.default_rng(rng)
    if engine_kw.get("noise", "powerlaw") != "powerlaw" or engine_kw.get("extra_shapes") or engine_kw.get("support"):
        raise ValueError("sen_test supports the power-law noise family on point samples only")
    t = np.asarray(t_days, float)
    y = np.asarray(y, float)
    X0, x1, adj = _prep(X0, x1, adjust)
    seasons = months(t, epoch) if seasons is None else np.asarray(seasons)
    n, p0 = X0.shape
    D = np.column_stack([X0, x1])
    W = {"sen": _ls_weights(x1, None), "seasonal_sen": _ls_weights(x1, seasons)}

    eng = FractalEngine(t, y, D, None, **engine_kw)
    fit = eng.fit(False)
    betas, scs, etas, M = eng.betas, eng.sc, eng.etas, eng.M
    ne = etas.size
    lag = lag_matrix(t)
    eye = np.eye(n)
    Kc = {}

    def K(bi):
        if bi not in Kc:
            Kc[bi] = acf_row(betas[bi], M)[lag] / scs[bi]
        return Kc[bi]

    def operator(bi, ei):
        """unit covariance K/sc + eta I, the adjustment A (as Y -> A Y and w -> A' w) and the GLS map H (b = H y)."""
        Su = K(bi) + (etas[ei] + 1e-9) * eye
        cf = cho_factor(Su)
        SiD = cho_solve(cf, D)
        H = solve(D.T @ SiD, SiD.T, assume_a="pos")
        if not adj.any():
            return Su, (lambda Y: Y), (lambda w: w), H
        Ha, Da = H[adj], D[:, adj]
        return Su, (lambda Y: Y - Da @ (Ha @ Y)), (lambda w: w - Ha.T @ (Da.T @ w)), H

    def scale_of(Su, At, s2):
        out = {}
        for nm, w in W.items():
            v = At(w)
            out[nm] = np.sqrt(np.asarray(s2) * float(v @ Su @ v))
        return out

    Su, A, At, H = operator(fit.bi, fit.ei)
    r = A(y)
    scale = {k: float(v) for k, v in scale_of(Su, At, fit.sigma2).items()}
    mean0 = X0 @ (H @ y)[:p0]                                # fitted mean without the regressor

    # null replicates at the fit's theta, exact on the sample days
    L = np.linalg.cholesky(K(fit.bi) + (etas[fit.ei] + 1e-10 * np.trace(K(fit.bi)) / n) * eye)
    Ystar = mean0[:, None] + np.sqrt(fit.sigma2) * (L @ rng.standard_normal((n, B)))

    # REML refit of every replicate: the maximum over the (beta, eta) grid, as FractalEngine.fit
    bstar, estar, s2star = np.empty(B, int), np.empty(B, int), np.empty(B)
    for a in range(0, B, chunk):
        Z = eng._rotate(eng.U0.T @ Ystar[:, a:a + chunk])
        ll, _, _, s2 = eng.loglik_grid(Z, False)
        nb = ll.shape[0]
        flat = ll.reshape(nb * ne, -1)
        k = np.argmax(flat, axis=0)
        bstar[a:a + chunk], estar[a:a + chunk] = np.divmod(k, ne)
        s2star[a:a + chunk] = s2.reshape(nb * ne, -1)[k, np.arange(k.size)]
    del eng

    R = np.empty_like(Ystar)
    scales = {nm: np.empty(B) for nm in W}
    pk = bstar * ne + estar
    for u in np.unique(pk):
        cols = np.flatnonzero(pk == u)
        Su, A, At, _ = operator(*divmod(int(u), ne))
        R[:, cols] = A(Ystar[:, cols])
        for nm, v in scale_of(Su, At, s2star[cols]).items():
            scales[nm][cols] = v
    return SenDraws(_key(t, y, X0, x1, adj, seasons), fit, seasons, r, scale, R, scales, x1, B)


def sen_test(t_days, y, X0, x1, adjust=None, seasonal: bool = True, seasons=None, epoch: str = "1970-01-01",
             B: int = 499, rng=None, raw_percent: bool = False, log_base: float = 10.0,
             confidence_scale: str = "lwp", draws: SenDraws | None = None, **engine_kw) -> SenTest:
    """Sen slope of y against x1 (a trend column in years, or any regressor), with persistence-calibrated uncertainty.

    t_days : sample days (integer days since `epoch`).  y : values (log10 concentrations recommended).
    X0 : nuisance design of the persistence fit (must include the intercept): season harmonics, and flow / storage
         terms for a flow-adjusted slope.  x1 : the regressor whose slope is estimated (trend_column(t)).
    adjust : columns of X0 removed from y before the slope (boolean mask or indices; e.g. the flow and storage
         columns), with GLS coefficients from the fit that includes x1, so the adjustment cannot absorb the trend.
         None: the slope of y as given (the MannKS / LWP-TRENDS slope).
    seasonal : seasonal Sen slope, pairs within calendar months (seasons=None) or within the given season labels.
    raw_percent : the estimate is the slope of base**r (r = y after adjustment) as a percentage of its median per
         unit x1, as LAWA's percent annual change. Its p-value and confidence in direction are those of the log-scale
         test (base**r is increasing in r, so the two slopes have the same sign); its interval is the log-scale one,
         as 100 (base**end - 1) %.
    B : replicates (each is refitted).  confidence_scale : wording of the confidence in direction (CONFIDENCE_SCALES).
    draws : sen_draws(t_days, y, X0, x1, adjust, B, rng, seasons, epoch) to share one fit and one set of refitted
         replicates between estimators on the same record; B and rng are then ignored.
    """
    t = np.asarray(t_days, float)
    y = np.asarray(y, float)
    if draws is None:
        draws = sen_draws(t, y, X0, x1, adjust, B, rng, seasons, epoch, **engine_kw)
    else:
        X0a, x1a, adj = _prep(X0, x1, adjust)
        sea = months(t, epoch) if seasons is None else np.asarray(seasons)
        if draws.key != _key(t, y, X0a, x1a, adj, sea):
            raise ValueError("draws were made for other data, design, adjustment or seasons")
    estimator = "seasonal_sen" if seasonal else "sen"
    pairs = _pairs(draws.x1, draws.seasons if seasonal else None)
    B = draws.B
    s_hat = float(_sen(draws.r, pairs))
    se = draws.scale[estimator]
    T = s_hat / se
    Tn = _sen(draws.R, pairs) / draws.scales[estimator]
    p_boot = (1 + np.sum(np.abs(Tn) >= abs(T))) / (B + 1)
    p_dec = (1 + np.sum(Tn > T)) / (B + 2)
    p_inc = 1.0 - p_dec
    p_dir = max(p_inc, p_dec)
    est = s_hat
    if raw_percent:
        Rv = log_base ** draws.r
        est = float(100.0 * _sen(Rv, pairs) / np.median(Rv))
    fit = draws.fit
    res = SenTest(est, se, T, float(p_boot), float("nan"), (np.nan, np.nan), float(p_inc), float(p_dir),
                  confidence_category(p_dir, confidence_scale), fit, fit, B, t_null=Tn,
                  se_null=np.asarray(draws.scales[estimator]), estimator=estimator, raw_percent=raw_percent,
                  log_estimate=s_hat, log_base=log_base)
    res.ci95 = res.ci(0.95)
    return res
