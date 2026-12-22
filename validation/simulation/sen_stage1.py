"""Frozen copy of fgta_wq.sen as used for stage 1 of SEN_SLOPE_PROTOCOL.md (unstudentised replicates with
posterior-drawn noise parameters), kept so that sen_slope.py and validation/nz/sen_placebo.py reproduce the stage-1
results. The package now carries the revised test (SEN_SLOPE_REVISION_PROTOCOL.md).

The Sen slope (Theil 1950; Sen 1968) and the seasonal Sen slope (Hirsch, Slack and Smith 1982), with an interval,
p-value and confidence in direction that allow for persistence.

The point estimate is the usual one: the median of the pairwise slopes (within calendar months, pooled, for the
seasonal slope), equal to MannKS / LWP-TRENDS for records without non-detects. Only its uncertainty is new. The
classical rank-based interval and the Mann-Kendall confidence assume independent samples and are far too narrow
for persistent records.

The uncertainty comes from the persistence model fitted by `FractalEngine`. The Sen slope is regression
equivariant: adding c x (regressor) to the data adds exactly c to the slope. The seasonal slope is too, and so is
the slope after removing flow terms with a fixed linear (GLS) operator whose design contains the regressor. So the
estimation error S - s has the distribution of the slope of the fitted mean without the trend plus noise drawn
from the model, whatever the true slope s:

  1. fit the 1/f + nugget model to y with design [X0, x1] (REML grid);
  2. for each of B replicates draw (beta, eta, sigma^2) from its posterior, simulate the noise on the sample days,
     add the fitted mean without the trend, and take the replicate's Sen slope S*;
  3. interval [S - q_hi(S*), S - q_lo(S*)]; p = (1 + #|S*| >= |S|) / (B + 1);
     P(true slope < 0) = (1 + #S* > S) / (B + 2).

Protocol and validation: validation/simulation/SEN_SLOPE_PROTOCOL.md.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve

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


@dataclass
class SenTest(SignalTest):
    """Result of sen_test. Same fields and methods as SignalTest (so site_report and the power / detectable-change
    methods work unchanged), with:
      estimate  the Sen (or seasonal Sen) slope, per unit of x1 (per year for a trend column in years);
      se = 1 and t_null = the replicate slopes S* (estimation errors), so critical, power and mdt are in slope units;
      ci(level) the equal-tailed interval of the pivot, [S - q_hi(S*), S - q_lo(S*)];
      p_plugin  NaN (there is no plug-in test).
    """
    estimator: str = "sen"                 # "sen" or "seasonal_sen"
    raw_percent: bool = False              # estimate is 100 x Sen slope of 10**r / median(10**r)
    alt_draws: np.ndarray | None = None    # raw_percent: replicate slopes simulated with the fitted trend

    def ci(self, level: float = 0.95) -> tuple:
        a = (1 - level) / 2
        if self.raw_percent:              # basic bootstrap around the fitted trend
            lo, hi = np.quantile(self.alt_draws, [a, 1 - a])
            return (2 * self.estimate - hi, 2 * self.estimate - lo)
        lo, hi = np.quantile(self.t_null, [a, 1 - a])
        return (self.estimate - hi, self.estimate - lo)

    def summary(self, units: str = "per yr") -> str:
        lo, hi = self.ci95
        name = {"sen": "Sen slope", "seasonal_sen": "seasonal Sen slope"}[self.estimator]
        if self.raw_percent:
            units = "% of median per yr"
        return (f"{name} {self.estimate:+.4g} {units} (95% CI {lo:+.4g} to {hi:+.4g}; persistence-calibrated), "
                f"p = {self.p_boot:.3f}, {self.category} {'increasing' if self.p_increase >= 0.5 else 'decreasing'} "
                f"(C = {self.p_direction:.2f}); beta = {self.fit_h1.beta:.2f}, "
                f"nugget fraction = {self.fit_h1.nugget_fraction:.2f}")


@dataclass
class SenDraws:
    """The persistence fit and noise replicates behind sen_test, reusable for several estimators on one record."""
    key: tuple
    fit: object
    E: np.ndarray            # (n, B) noise replicates on the sample days
    mean0: np.ndarray        # fitted mean without the regressor
    slope_gls: float         # GLS coefficient of the regressor
    resid: object            # y -> y with the adjustment columns removed (fixed GLS operator)
    x1: np.ndarray
    B: int


def sen_draws(t_days, y, X0, x1, adjust=None, B: int = 499, rng=None, **engine_kw) -> SenDraws:
    """Fit the persistence model with design [X0, x1] and draw B noise replicates (see sen_test)."""
    rng = np.random.default_rng(rng)
    if engine_kw.get("noise", "powerlaw") != "powerlaw" or engine_kw.get("extra_shapes") or engine_kw.get("support"):
        raise ValueError("sen_test supports the power-law noise family on point samples only")
    t = np.asarray(t_days, float)
    y = np.asarray(y, float)
    X0 = np.atleast_2d(np.asarray(X0, float).T).T
    x1 = np.asarray(x1, float).ravel()
    n, p0 = X0.shape
    D = np.column_stack([X0, x1])
    adj = np.zeros(p0 + 1, bool)
    if adjust is not None:
        a = np.asarray(adjust)
        adj[:p0][a if a.dtype == bool else a.astype(int)] = True

    eng = FractalEngine(t, y, D, None, **engine_kw)
    fit = eng.fit(False)
    ll, _, _, s2 = eng.loglik_grid(eng._rotate(eng.z[:, None]), False)
    nb, ne = ll.shape[:2]
    w = eng.posterior_weights(ll)[..., 0].ravel()
    picks = rng.choice(nb * ne, size=B, p=w / w.sum())
    betas, scs, etas, M, df = eng.betas, eng.sc, eng.etas, eng.M, eng.m0
    del eng

    # the adjustment (and the fitted mean) at the fit's REML noise parameters: one fixed linear operator
    lag = lag_matrix(t)
    Sig = acf_row(betas[fit.bi], M)[lag] / scs[fit.bi] + (etas[fit.ei] + 1e-9) * np.eye(n)
    cf = cho_factor(Sig)
    SiD = cho_solve(cf, D)
    Gi = np.linalg.inv(D.T @ SiD)

    def gls(Y):
        return Gi @ (SiD.T @ Y)

    def resid(Y):
        if not adj.any():
            return Y
        return Y - D[:, adj] @ gls(Y)[adj]

    bhat = gls(y)
    mean0 = X0 @ bhat[:p0]                                   # fitted mean without the regressor

    # noise on the sample days: exact draws of N(0, sig2 (K_beta / sc + eta I)), the covariance the fit uses
    E = np.empty((n, B))
    col = 0
    chol = {}
    for pk in np.unique(picks):
        m = int(np.sum(picks == pk))
        bi, ei = divmod(int(pk), ne)
        if bi not in chol:
            K = acf_row(betas[bi], M)[lag] / scs[bi]
            chol[bi] = np.linalg.cholesky(K + 1e-10 * np.trace(K) / n * np.eye(n))
        sig2 = df * s2[bi, ei, 0] / rng.chisquare(df, m)
        Z = chol[bi] @ rng.standard_normal((n, m)) + np.sqrt(etas[ei]) * rng.standard_normal((n, m))
        E[:, col:col + m] = Z * np.sqrt(sig2)[None, :]
        col += m
    key = (t.tobytes(), y.tobytes(), X0.tobytes(), x1.tobytes(), adj.tobytes())
    return SenDraws(key, fit, E, mean0, float(bhat[p0]), resid, x1, B)


def sen_test(t_days, y, X0, x1, adjust=None, seasonal: bool = True, seasons=None, epoch: str = "1970-01-01",
             B: int = 499, rng=None, raw_percent: bool = False, log_base: float = 10.0,
             confidence_scale: str = "lwp", draws: SenDraws | None = None, **engine_kw) -> SenTest:
    """Sen slope of y against x1 (a trend column in years, or any regressor), with persistence-calibrated uncertainty.

    t_days : sample days (integer days since `epoch`).  y : values (log10 concentrations recommended).
    X0 : nuisance design of the persistence fit (must include the intercept): season harmonics, and flow / storage
         terms for a flow-adjusted slope.  x1 : the regressor whose slope is estimated (trend_column(t)).
    adjust : columns of X0 removed from y before the slope (boolean mask or indices; e.g. the flow and storage
         columns). Their coefficients are the GLS ones from the fit that includes x1, so the adjustment cannot absorb
         the trend. None: the slope of y as given (the MannKS / LWP-TRENDS slope).
    seasonal : seasonal Sen slope, pairs within calendar months (seasons=None) or within the given season labels.
    raw_percent : the slope of 10**r (r = y after adjustment) as a percentage of its median per unit x1, as LAWA's
         percent annual change on raw values. Its p-value comes from replicates without the trend; its interval and
         confidence from replicates with the fitted trend (basic bootstrap), as no exact pivot exists on that scale.
    B : replicates.  confidence_scale : wording of the confidence in direction (CONFIDENCE_SCALES).
    draws : the result of sen_draws(t_days, y, X0, x1, adjust, B, rng) to reuse one fit and one set of replicates for
         several estimators (seasonal or not, raw_percent) on the same record; B and rng are then ignored.
    """
    t = np.asarray(t_days, float)
    y = np.asarray(y, float)
    if draws is None:
        draws = sen_draws(t, y, X0, x1, adjust, B, rng, **engine_kw)
    else:
        X0a = np.atleast_2d(np.asarray(X0, float).T).T
        x1a = np.asarray(x1, float).ravel()
        adj = np.zeros(X0a.shape[1] + 1, bool)
        if adjust is not None:
            a = np.asarray(adjust)
            adj[:X0a.shape[1]][a if a.dtype == bool else a.astype(int)] = True
        if draws.key != (t.tobytes(), y.tobytes(), X0a.tobytes(), x1a.tobytes(), adj.tobytes()):
            raise ValueError("draws were made for other data, design or adjustment")
    x1, E, mean0, resid, B = draws.x1, draws.E, draws.mean0, draws.resid, draws.B
    if seasonal:
        seasons = months(t, epoch) if seasons is None else np.asarray(seasons)
        estimator = "seasonal_sen"
    else:
        seasons, estimator = None, "sen"
    pairs = _pairs(x1, seasons)

    alt = None
    if raw_percent:
        def est(Y):
            R = log_base ** resid(Y)
            return 100.0 * _sen(R, pairs) / np.median(R, axis=0)
        s_hat = float(est(y))
        snull = est(mean0[:, None] + E)
        alt = est((mean0 + x1 * draws.slope_gls)[:, None] + E)
        p_dec = (1 + np.sum(alt > 2 * s_hat)) / (B + 2)
    else:
        s_hat = float(_sen(resid(y), pairs))
        snull = _sen(resid(mean0[:, None] + E), pairs)
        p_dec = (1 + np.sum(snull > s_hat)) / (B + 2)
    p_boot = (1 + np.sum(np.abs(snull) >= abs(s_hat))) / (B + 1)
    p_inc = 1.0 - p_dec
    p_dir = max(p_inc, p_dec)
    fit = draws.fit
    res = SenTest(s_hat, 1.0, s_hat, float(p_boot), float("nan"), (np.nan, np.nan), float(p_inc), float(p_dir),
                  confidence_category(p_dir, confidence_scale), fit, fit, B, t_null=snull, se_null=np.ones(B),
                  estimator=estimator, raw_percent=raw_percent, alt_draws=alt)
    res.ci95 = res.ci(0.95)
    return res
