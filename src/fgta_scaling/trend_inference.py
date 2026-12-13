"""Trend inference when the persistence (beta) of the series is uncertain.

Problem
-------
A monotonic trend and slow random wandering (a persistent, 1/f^beta process) look alike in one
record. Classical trend tests (Seasonal Kendall, OLS) assume independent samples and give far
too many "significant" trends when the series is persistent. A GLS test that plugs in a single
beta inherits whatever error that beta has, and `estimate_beta` shows that on typical monthly
records beta is poorly determined.

Approach
--------
The trend is a fixed effect in the same REML-Bochner model used by `estimate_beta`:

    y = X0 b0 + slope * t + x(t) + e,   x ~ PSD proportional to f^-beta,   e white (nugget).

For every beta on a grid (and every nugget fraction f on a fine grid) the GLS slope, its
standard error and the REML likelihood are computed exactly from one eigendecomposition per
beta. That gives:

* `p_by_beta`: the trend p-value as a function of beta, with the nugget profiled. This is the
  sensitivity curve: it says for which persistence levels the trend would be significant.
* `p_plugin`: the p-value at the REML estimate of beta. It is powerful, but it ignores the
  uncertainty in beta.
* `p_marginal`: a Bayesian two-sided tail probability. It integrates over beta and the nugget
  with flat priors on beta in [0, 2.9], on f in (0, 1) and on the slope, and the Jeffreys prior
  on the scale.
* `p_robust`: the Berger & Boos (1994) p-value. It is the largest p(beta) over a 1 - gamma
  likelihood-ratio confidence set for beta, plus gamma. It is valid whatever the true beta is
  (up to the usual large-sample approximations), at the cost of power when the data cannot
  rule out strong persistence.

The REML likelihood of beta does not depend on the trend (the slope is a fixed effect), so beta
inference is unaffected by the trend being tested.

Low-frequency tail
------------------
Estimating a slope needs the covariance of the process along a linear function of time. That
depends on power at frequencies far below 1/span, which the beta-only fit never needed because
there the trend is projected out. Below the quadrature's lowest node f_low the Fourier columns
are linear in t, so the missing part is the rank-one term

    tau * x x',   tau = 4 pi^2 S(f_low) f_low^3 / (3 - beta),   x = Q0' (t - mean t).

It leaves the REML likelihood and the GLS slope unchanged and adds sigma^2 (1 - f) tau / s_ref
to the slope's variance. It is the "random trend" part of the persistence and matters for
beta near 3.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any

import numpy as np
from scipy import linalg, special, stats

from .beta_inference import CHI2_1_95, DEFAULT_BETA_GRID, F_MAX, F_MIN, estimate_beta
from .psd_models import F_REF_DAY, eval_psd
from .reml_bochner_gp import _build_workspace
from .types import DAYS_PER_YEAR, _to_builtin, prepare_series

__all__ = ["TrendResult", "TwoSlopeTrendResult", "trend_test", "trend_test_two_slope"]


@dataclass(frozen=True)
class TrendResult:
    """Trend (slope per year) with p-values that account for uncertain persistence.

    Attributes
    ----------
    slope_per_yr : float
        GLS slope at the REML estimate of (beta, nugget), in units of y per year.
    slope_ci95 : tuple of float
        95% interval for the slope at the plug-in estimate (it ignores beta uncertainty).
    p_plugin, p_marginal, p_robust : float
        Two-sided p-values for "no trend": plug-in beta; integrated over beta and the nugget
        (Bayesian tail probability); Berger-Boos worst case over the beta confidence set.
    p_ols : float
        Naive OLS p-value that treats the samples as independent (for comparison only).
    beta_mle : float
        REML estimate of beta (the same likelihood as `estimate_beta`, with the trend removed).
    beta_set : tuple of float
        The 1 - gamma likelihood-ratio confidence set for beta used by `p_robust` (lo, hi).
    beta_grid, profile_loglik, slope_by_beta, se_by_beta, p_by_beta : ndarray
        The sensitivity curve: profile log-likelihood (max 0), slope, standard error and
        two-sided p-value at each beta, with the nugget profiled.
    significant_up_to_beta : float or None
        The largest beta on the grid up to which the trend is significant at `alpha` for every
        beta in between (None if it is not significant even at beta = 0).
    """

    slope_per_yr: float
    slope_ci95: tuple[float, float]
    p_plugin: float
    p_marginal: float
    p_robust: float
    p_ols: float
    beta_mle: float
    beta_set: tuple[float, float]
    gamma: float
    alpha: float
    significant_up_to_beta: float | None
    n_obs: int
    span_yr: float
    runtime_sec: float
    beta_grid: np.ndarray
    profile_loglik: np.ndarray
    slope_by_beta: np.ndarray
    se_by_beta: np.ndarray
    p_by_beta: np.ndarray
    p_boot: float | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self, include_curves: bool = False) -> dict[str, Any]:
        out = {k: getattr(self, k) for k in (
            "slope_per_yr", "p_plugin", "p_marginal", "p_robust", "p_ols", "beta_mle", "gamma",
            "alpha", "significant_up_to_beta", "n_obs", "span_yr", "runtime_sec", "p_boot")}
        out["slope_ci95"] = list(self.slope_ci95)
        out["beta_set"] = list(self.beta_set)
        out["diagnostics"] = _to_builtin(self.diagnostics)
        if include_curves:
            for k in ("beta_grid", "profile_loglik", "slope_by_beta", "se_by_beta", "p_by_beta"):
                out[k] = getattr(self, k).tolist()
        return out

    def summary(self) -> str:
        sig = ("not significant at any beta" if self.significant_up_to_beta is None
               else f"significant at {100 * self.alpha:.0f}% for beta up to {self.significant_up_to_beta:.2f}")
        return (
            f"slope = {self.slope_per_yr:+.4g} per yr (95% CI at beta_hat {self.slope_ci95[0]:+.3g} to "
            f"{self.slope_ci95[1]:+.3g}); p: plug-in {self.p_plugin:.3g}"
            + ("" if self.p_boot is None else f", Monte Carlo-calibrated {self.p_boot:.3g}")
            + f", beta-integrated "
            f"{self.p_marginal:.3g}, robust (Berger-Boos) {self.p_robust:.3g}, naive OLS {self.p_ols:.3g}; "
            f"{sig}; data allow beta in [{self.beta_set[0]:.2f}, {self.beta_set[1]:.2f}] "
            f"({100 * (1 - self.gamma):.0f}% set), beta_hat {self.beta_mle:.2f}; N={self.n_obs}, "
            f"{self.span_yr:.1f} yr"
        )


def _A_from_psd(ws, psd, beta_low: float) -> tuple[np.ndarray, float]:
    """Contrast covariance (U D U' + alias I) for PSD callable `psd`, and the low-frequency tail
    coefficient tau (power law with slope `beta_low` below the lowest quadrature node)."""
    s_res = psd(ws.grid.freqs)
    d = np.concatenate([ws.grid.weights * s_res, ws.grid.weights * s_res])
    alias = 0.0
    if ws.grid.tail_freqs.size > 0:
        alias = float(np.sum(ws.grid.tail_weights * psd(ws.grid.tail_freqs)))
    Us = ws.U * np.sqrt(d)[None, :]
    A = Us @ Us.T
    A[np.diag_indices(ws.m)] += alias
    f_low = float(np.min(ws.grid.freqs))
    s_low = float(psd(np.array([f_low]))[0])
    tau = 4.0 * np.pi ** 2 * s_low * f_low ** 3 / max(3.0 - beta_low, 1e-6)
    return A, tau


def _A_unnormalised(ws, beta: float) -> tuple[np.ndarray, float]:
    """Single power law: contrast covariance and low-frequency tail coefficient."""
    return _A_from_psd(ws, lambda f: eval_psd(f, model="single", beta1=beta, f_ref_day=F_REF_DAY), beta)


def trend_test(
    times: np.ndarray,
    y: np.ndarray,
    *,
    harmonics: int = 2,
    period: float = DAYS_PER_YEAR,
    covariates: np.ndarray | None = None,
    alpha: float = 0.05,
    gamma: float = 0.01,
    beta_grid: np.ndarray | None = None,
    n_nugget: int = 241,
    f_cut_day: float = 0.5,
    max_resolved_modes: int | None = None,
    n_boot: int = 0,
    random_state: int | np.random.Generator | None = None,
    robust: bool = False,
) -> TrendResult:
    """Test for a linear trend in an irregularly sampled series with uncertain persistence.

    Parameters
    ----------
    times, y : arrays of length N
        Sample times in days and values (log-transform concentrations first).
    covariates : array (N, k), optional
        Extra nuisance regressors (e.g. flow terms), removed exactly like the seasonal cycle.
    alpha : float
        Level used for `significant_up_to_beta`.
    gamma : float
        Berger-Boos allowance: the beta confidence set has level 1 - gamma and gamma is added to
        the worst-case p-value.
    n_boot : int
        Number of Monte Carlo null simulations for `p_boot` (0 = off). Trend-free series are drawn
        from the fitted model (REML beta and nugget, including the low-frequency random-trend
        part) and the whole procedure, including the estimation of beta, is repeated on each:
        p_boot = (1 + #{p*_plugin <= p_plugin}) / (n_boot + 1). This calibrates the plug-in test
        for the uncertainty of the estimated beta. The eigendecompositions do not depend on the
        data and are reused, so 499 simulations cost about as much as the fit itself.
    random_state : int or Generator, optional
        Seed for the Monte Carlo null simulations.
    robust : bool
        Remove outliers first with the leave-one-out rejection of `estimate_beta(robust=True)`
        (same model, trend included), then test on the remaining points. Rejected indices (into
        the time-sorted series) are in diagnostics["rejected_index"].

    Returns
    -------
    TrendResult
    """
    t0 = time.perf_counter()
    t, vals, cov = prepare_series(times, y, covariates)
    grid_b = DEFAULT_BETA_GRID if beta_grid is None else np.sort(np.asarray(beta_grid, dtype=np.float64))
    if not (0.0 < gamma < alpha < 1.0):
        raise ValueError("need 0 < gamma < alpha < 1")
    rejected: list[int] = []
    if robust:
        eb = estimate_beta(t, vals, harmonics=harmonics, period=period, covariates=cov, robust=True,
                           f_cut_day=f_cut_day, max_resolved_modes=max_resolved_modes)
        rejected = [int(i) for i in eb.diagnostics.get("rejected_index", [])]
        if rejected:
            keep = np.ones(t.size, dtype=bool)
            keep[rejected] = False
            t, vals = t[keep], vals[keep]
            cov = None if cov is None else cov[keep]
    mrm = max_resolved_modes if max_resolved_modes is not None else int(np.clip(2.6 * t.size + 150, 520, 1400))
    ws = _build_workspace(t, vals, harmonics=harmonics, period=period, include_trend=False,
                          covariates=cov, f_cut_day=f_cut_day, max_resolved_modes=mrm)
    m0 = ws.m
    dof = m0 - 1
    x = ws.Q.T @ (t - float(np.mean(t)))  # slope per day
    z = ws.z

    # naive OLS (V = I)
    a0 = float(x @ x)
    b0 = float(x @ z) / a0
    rss0 = float(z @ z) - a0 * b0 ** 2
    p_ols = float(2.0 * stats.t.sf(abs(b0) / np.sqrt(rss0 / dof / a0), dof))

    u = np.linspace(special.logit(F_MIN), special.logit(F_MAX), n_nugget)
    fn = special.expit(u)
    jac = fn * (1.0 - fn)  # df = f (1 - f) du on the uniform-u grid
    nb = grid_b.size
    prof = np.empty(nb)
    slope_b = np.empty(nb)
    se_b = np.empty(nb)
    f_hat = np.empty(nb)
    ll_all = np.empty((nb, n_nugget))
    tstat_all = np.empty((nb, n_nugget))
    cache = []  # per beta: (E, mu, ux, invlam, sumlog, a, tail_var_factor) for Monte Carlo reuse
    for i, beta in enumerate(grid_b):
        A, tau = _A_unnormalised(ws, float(beta))
        s_ref = float(np.trace(A)) / m0
        mu, E = linalg.eigh(A / s_ref, check_finite=False)
        mu = np.maximum(mu, 0.0)
        w = E.T @ z
        ux = E.T @ x
        lam = (1.0 - fn)[:, None] * mu[None, :] + fn[:, None]
        a = np.sum(ux[None, :] ** 2 / lam, axis=1)
        bz = np.sum((ux * w)[None, :] / lam, axis=1)
        c = np.sum(w[None, :] ** 2 / lam, axis=1)
        bhat = bz / a
        rss = np.maximum(c - bz * bhat, 1e-300)
        ll = -0.5 * (np.sum(np.log(lam), axis=1) + np.log(a) + dof * np.log(rss / dof))
        var = (rss / dof) * (1.0 / a + (1.0 - fn) * tau / s_ref)
        tstat = bhat / np.sqrt(var)
        j = int(np.argmax(ll))
        prof[i], slope_b[i], se_b[i], f_hat[i] = ll[j], bhat[j], np.sqrt(var[j]), fn[j]
        ll_all[i] = ll
        tstat_all[i] = tstat
        if n_boot > 0:
            cache.append((E, mu, ux, 1.0 / lam, np.sum(np.log(lam), axis=1), a, (1.0 - fn) * tau / s_ref))

    l_max = float(np.max(prof))
    prof_n = prof - l_max
    p_b = 2.0 * stats.t.sf(np.abs(slope_b / se_b), dof)
    i_hat = int(np.argmax(prof))

    # Bayesian: integrate over (beta, f) with flat priors; slope posterior is t at each node
    wts = np.exp(ll_all - l_max) * jac[None, :]
    wts /= wts.sum()
    p_pos = float(np.sum(wts * stats.t.cdf(tstat_all, dof)))
    p_marg = float(min(1.0, 2.0 * min(p_pos, 1.0 - p_pos)))

    # Berger-Boos over the 1 - gamma LR confidence set for beta
    cut = float(stats.chi2.ppf(1.0 - gamma, 1))
    in_set = prof_n >= -cut / 2.0
    p_rob = float(min(1.0, np.max(p_b[in_set]) + gamma))
    set_lo, set_hi = float(grid_b[in_set][0]), float(grid_b[in_set][-1])

    sig = p_b < alpha
    if not sig[0]:
        up_to = None
    else:
        k = int(np.argmin(sig)) if not np.all(sig) else nb
        up_to = float(grid_b[k - 1])

    p_boot = None
    if n_boot > 0:
        p_boot = _monte_carlo_p(cache, i_hat, int(np.argmax(ll_all[i_hat])), x, fn, dof,
                                float(p_b[i_hat]), int(n_boot), np.random.default_rng(random_state))

    tq = float(stats.t.ppf(0.975, dof))
    s_hat, se_hat = slope_b[i_hat] * DAYS_PER_YEAR, se_b[i_hat] * DAYS_PER_YEAR
    return TrendResult(
        slope_per_yr=float(s_hat),
        slope_ci95=(float(s_hat - tq * se_hat), float(s_hat + tq * se_hat)),
        p_plugin=float(p_b[i_hat]),
        p_marginal=p_marg,
        p_robust=p_rob,
        p_ols=p_ols,
        beta_mle=float(grid_b[i_hat]),
        beta_set=(set_lo, set_hi),
        gamma=float(gamma),
        alpha=float(alpha),
        significant_up_to_beta=up_to,
        n_obs=int(t.size),
        span_yr=float((t[-1] - t[0]) / DAYS_PER_YEAR),
        runtime_sec=float(time.perf_counter() - t0),
        beta_grid=grid_b.copy(),
        profile_loglik=prof_n,
        slope_by_beta=slope_b * DAYS_PER_YEAR,
        se_by_beta=se_b * DAYS_PER_YEAR,
        p_by_beta=p_b,
        p_boot=p_boot,
        diagnostics={"nugget_fraction_by_beta": f_hat, "n_contrasts": m0, "rejected_index": rejected,
                     "beta_set_open_high": bool(in_set[-1]), "beta_set_open_low": bool(in_set[0]),
                     "chi2_cut": cut, "ci95_beta_cut": CHI2_1_95},
    )


def _monte_carlo_p(cache, i_hat, j_hat, x, fn, dof, p_obs, n_boot, rng) -> float:
    """Parametric-bootstrap calibration of the plug-in p-value (see `trend_test`, n_boot)."""
    E, mu, _ux, _il, _sl, _a, tailf = cache[i_hat]
    f = fn[j_hat]
    lam_hat = (1.0 - f) * mu + f
    G = rng.standard_normal((mu.size, n_boot))
    Z = E @ (np.sqrt(lam_hat)[:, None] * G) + np.sqrt(max(tailf[j_hat], 0.0)) * x[:, None] * rng.standard_normal(n_boot)[None, :]
    best_ll = np.full(n_boot, -np.inf)
    best_t = np.zeros(n_boot)
    for E_b, _mu, ux, invlam, sumlog, a, tailf_b in cache:
        W = E_b.T @ Z                                   # (m, B)
        C = (W * W).T @ invlam.T                        # (B, nf)
        BZ = (W * ux[:, None]).T @ invlam.T             # (B, nf)
        bhat = BZ / a[None, :]
        rss = np.maximum(C - BZ * bhat, 1e-300)
        ll = -0.5 * (sumlog[None, :] + np.log(a)[None, :] + dof * np.log(rss / dof))
        j = np.argmax(ll, axis=1)
        r = np.arange(n_boot)
        llj = ll[r, j]
        var = rss[r, j] / dof * (1.0 / a[j] + tailf_b[j])
        tj = bhat[r, j] / np.sqrt(var)
        better = llj > best_ll
        best_ll[better] = llj[better]
        best_t[better] = tj[better]
    p_star = 2.0 * stats.t.sf(np.abs(best_t), dof)
    return float((1 + np.sum(p_star <= p_obs)) / (n_boot + 1))


# --------------------------------------------------------------------------------------------
# Two-slope (broken power law) trend test
# --------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class TwoSlopeTrendResult:
    """Trend test under a broken power law: slope beta_hi above and beta_lo below a crossover.

    The trend competes with the wandering at timescales near the record length, which the
    single-slope model extrapolates from the shorter timescales. Here the long-timescale slope
    beta_lo is a separate parameter, so a spectrum that steepens at long timescales is allowed for.

    Attributes
    ----------
    p_plugin, p_boot : float
        Two-sided p-values at the REML (beta_hi, beta_lo, nugget); `p_boot` repeats the whole
        two-slope estimation on trend-free series simulated from the fitted model.
    beta_hi_mle, beta_lo_mle : float
        REML estimates of the short- and long-timescale slopes.
    beta_lo_set95 : tuple of float
        95% likelihood-ratio set for beta_lo (beta_hi and nugget profiled).
    beta_lo_grid, profile_loglik_lo, p_by_beta_lo : ndarray
        Sensitivity curve over the long-timescale slope (beta_hi and nugget profiled at each).
    significant_up_to_beta_lo : float or None
        Largest beta_lo up to which the trend is significant at `alpha` for every beta_lo in
        between.
    """

    slope_per_yr: float
    slope_ci95: tuple[float, float]
    p_plugin: float
    p_boot: float | None
    beta_hi_mle: float
    beta_lo_mle: float
    beta_lo_set95: tuple[float, float]
    crossover_days: float
    alpha: float
    significant_up_to_beta_lo: float | None
    n_obs: int
    runtime_sec: float
    beta_lo_grid: np.ndarray
    profile_loglik_lo: np.ndarray
    p_by_beta_lo: np.ndarray
    loglik_grid: np.ndarray  # (beta_hi, beta_lo), max 0
    beta_hi_grid: np.ndarray
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> str:
        sig = ("not significant at any long-timescale beta" if self.significant_up_to_beta_lo is None
               else f"significant at {100 * self.alpha:.0f}% for long-timescale beta up to "
                    f"{self.significant_up_to_beta_lo:.2f}")
        return (
            f"slope = {self.slope_per_yr:+.4g} per yr (95% CI {self.slope_ci95[0]:+.3g} to "
            f"{self.slope_ci95[1]:+.3g}); p: plug-in {self.p_plugin:.3g}"
            + ("" if self.p_boot is None else f", Monte Carlo-calibrated {self.p_boot:.3g}")
            + f"; beta_hi {self.beta_hi_mle:.2f}, beta_lo {self.beta_lo_mle:.2f} (95% set "
            f"[{self.beta_lo_set95[0]:.2f}, {self.beta_lo_set95[1]:.2f}]) with crossover "
            f"{self.crossover_days / DAYS_PER_YEAR:.2g} yr; {sig}; N={self.n_obs}"
        )


def _broken_psd(beta_hi: float, beta_lo: float, f_b: float):
    def psd(f):
        r = np.asarray(f, dtype=np.float64) / f_b
        return np.where(r >= 1.0, r ** (-beta_hi), r ** (-beta_lo))
    return psd


def trend_test_two_slope(
    times: np.ndarray,
    y: np.ndarray,
    *,
    crossover_days: float = DAYS_PER_YEAR,
    harmonics: int = 2,
    period: float = DAYS_PER_YEAR,
    covariates: np.ndarray | None = None,
    alpha: float = 0.05,
    beta_hi_grid: np.ndarray | None = None,
    beta_lo_grid: np.ndarray | None = None,
    n_nugget: int = 121,
    f_cut_day: float = 0.5,
    max_resolved_modes: int | None = None,
    n_boot: int = 0,
    random_state: int | np.random.Generator | None = None,
    robust: bool = False,
) -> TwoSlopeTrendResult:
    """Linear-trend test with a broken power law (separate long-timescale slope).

    Same model and outputs as `trend_test`, but the PSD is (f/f_b)^-beta_hi above the crossover
    frequency f_b = 1/crossover_days and (f/f_b)^-beta_lo below it, on a (beta_hi, beta_lo) grid
    (default 0, 0.2, ..., 2.8 for both). The single-slope model is the diagonal beta_hi = beta_lo.
    """
    t0 = time.perf_counter()
    t, vals, cov = prepare_series(times, y, covariates)
    g_hi = np.round(np.arange(0.0, 2.8001, 0.2), 4) if beta_hi_grid is None else np.asarray(beta_hi_grid, float)
    g_lo = np.round(np.arange(0.0, 2.8001, 0.2), 4) if beta_lo_grid is None else np.asarray(beta_lo_grid, float)
    rejected: list[int] = []
    if robust:
        eb = estimate_beta(t, vals, harmonics=harmonics, period=period, covariates=cov, robust=True,
                           f_cut_day=f_cut_day, max_resolved_modes=max_resolved_modes)
        rejected = [int(i) for i in eb.diagnostics.get("rejected_index", [])]
        if rejected:
            keep = np.ones(t.size, dtype=bool)
            keep[rejected] = False
            t, vals = t[keep], vals[keep]
            cov = None if cov is None else cov[keep]
    mrm = max_resolved_modes if max_resolved_modes is not None else int(np.clip(2.6 * t.size + 150, 520, 1400))
    ws = _build_workspace(t, vals, harmonics=harmonics, period=period, include_trend=False,
                          covariates=cov, f_cut_day=f_cut_day, max_resolved_modes=mrm)
    m0, dof, z = ws.m, ws.m - 1, ws.z
    x = ws.Q.T @ (t - float(np.mean(t)))
    fn = special.expit(np.linspace(special.logit(F_MIN), special.logit(F_MAX), n_nugget))
    f_b = 1.0 / float(crossover_days)
    nh, nl = g_hi.size, g_lo.size
    prof = np.full((nh, nl), -np.inf)
    slope = np.zeros((nh, nl))
    se = np.ones((nh, nl))
    fidx = np.zeros((nh, nl), dtype=int)
    cache, cache_ij = [], []
    for i, bh in enumerate(g_hi):
        for j, bl in enumerate(g_lo):
            A, tau = _A_from_psd(ws, _broken_psd(float(bh), float(bl), f_b), float(bl))
            s_ref = float(np.trace(A)) / m0
            mu, E = linalg.eigh(A / s_ref, check_finite=False)
            mu = np.maximum(mu, 0.0)
            w, ux = E.T @ z, E.T @ x
            lam = (1.0 - fn)[:, None] * mu[None, :] + fn[:, None]
            il = 1.0 / lam
            a = il @ (ux * ux)
            bz = il @ (ux * w)
            c = il @ (w * w)
            bhat = bz / a
            rss = np.maximum(c - bz * bhat, 1e-300)
            sumlog = np.sum(np.log(lam), axis=1)
            ll = -0.5 * (sumlog + np.log(a) + dof * np.log(rss / dof))
            tailf = (1.0 - fn) * tau / s_ref
            k = int(np.argmax(ll))
            prof[i, j], slope[i, j], fidx[i, j] = ll[k], bhat[k], k
            se[i, j] = np.sqrt(rss[k] / dof * (1.0 / a[k] + tailf[k]))
            if n_boot > 0:
                cache.append((E, mu, ux, il, sumlog, a, tailf))
                cache_ij.append((i, j))
    l_max = float(np.max(prof))
    prof_n = prof - l_max
    ih, jl = np.unravel_index(int(np.argmax(prof)), prof.shape)
    p_grid = 2.0 * stats.t.sf(np.abs(slope / se), dof)
    p_plug = float(p_grid[ih, jl])
    # sensitivity over beta_lo: beta_hi profiled at each beta_lo
    best_hi = np.argmax(prof, axis=0)
    prof_lo = prof_n[best_hi, np.arange(nl)]
    p_lo = p_grid[best_hi, np.arange(nl)]
    in95 = prof_lo >= -CHI2_1_95 / 2.0
    sig = p_lo < alpha
    up_to = None if not sig[0] else float(g_lo[(int(np.argmin(sig)) if not np.all(sig) else nl) - 1])
    p_boot = None
    if n_boot > 0:
        k_hat = cache_ij.index((int(ih), int(jl)))
        p_boot = _monte_carlo_p(cache, k_hat, int(fidx[ih, jl]), x, fn, dof, p_plug, int(n_boot),
                                np.random.default_rng(random_state))
    tq = float(stats.t.ppf(0.975, dof))
    s_hat, se_hat = slope[ih, jl] * DAYS_PER_YEAR, se[ih, jl] * DAYS_PER_YEAR
    return TwoSlopeTrendResult(
        slope_per_yr=float(s_hat), slope_ci95=(float(s_hat - tq * se_hat), float(s_hat + tq * se_hat)),
        p_plugin=p_plug, p_boot=p_boot, beta_hi_mle=float(g_hi[ih]), beta_lo_mle=float(g_lo[jl]),
        beta_lo_set95=(float(g_lo[in95][0]), float(g_lo[in95][-1])), crossover_days=float(crossover_days),
        alpha=float(alpha), significant_up_to_beta_lo=up_to, n_obs=int(t.size),
        runtime_sec=float(time.perf_counter() - t0), beta_lo_grid=g_lo.copy(), profile_loglik_lo=prof_lo,
        p_by_beta_lo=p_lo, loglik_grid=prof_n, beta_hi_grid=g_hi.copy(),
        diagnostics={"rejected_index": rejected, "n_contrasts": m0},
    )
