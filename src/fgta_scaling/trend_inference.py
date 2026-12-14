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

* `p_by_beta`: the trend p-value as a function of beta, with the nugget fraction integrated
  out (below). This is the sensitivity curve: it says for which persistence levels the trend
  would be significant.
* `p_plugin`: the p-value at the REML estimate of beta. It is powerful, but it ignores the
  uncertainty in beta; `p_boot` (Monte Carlo) calibrates it for that.
* `p_marginal`: a Bayesian two-sided tail probability. It integrates over beta and the nugget
  with flat priors on beta over the grid (0 to 2 by default), on f in (0, 1) and on the slope,
  and the Jeffreys prior on the scale.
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

Nugget uncertainty
------------------
At fixed beta the slope's standard error depends on the nugget fraction f through the share
(1 - f) of persistent wandering, which dominates the slope variance. When the wandering is weak
relative to the white noise (f above about 0.5) f is poorly determined, and a t-test that plugs
in the profiled f is anti-conservative: simulating from the model itself at the true beta 1.6,
it rejects 14-15% of trend-free series at f 0.65-0.9 (6-9% at f 0.08-0.3). Same-bottle
controls or other covariates that remove most of the wandering push records into this regime,
and some real nitrate records are in it. Each p-value at a fixed beta is therefore the
two-sided tail probability of the slope with f integrated out (flat prior on f, flat prior on
the slope, Jeffreys prior on the scale), which in the same simulations rejects 6%, 6% and 1% at
f 0.3, 0.65 and 0.9. The slope estimate, its standard error and `slope_ci95` stay at the
profiled f; the profiled-f p-values are in diagnostics["p_profile_by_beta"].

That fixes the test at a known beta, but not the Monte Carlo calibration at an estimated beta.
With much white noise the record cannot tell strong persistence plus noise from weak
persistence plus less noise; the REML beta then comes out too low and null series drawn from
that fit have too little low-frequency wandering. `p_boot` (slope-free fit) rejected 10-18% of
trend-free series with 65-90% white noise. `p_boot_null` draws the null series from the fit
with the slope fixed at 0, as recommended for bootstrap tests; a trend-like excursion must
then be explained as wandering. It rejected 0-7.5% in nearly every case tested (10.5% for a
random walk hidden in 82% white noise), but it also explains part of a real trend as
persistence and so has less power (15% against 35% for a 2-SD trend at beta 1 in a 12-yr
monthly record). `p_decision` uses `p_boot_null` when the fitted nugget
fraction is at least NOISE_DOMINATED_F (0.2), else `p_boot`. The switch is not watertight:
for a random walk hidden in 82-93% white noise `p_decision` rejected 10.5-16% of trend-free
series (docs/fgta_trend_inference.md, study 10).

Beta cap
--------
At low beta monthly data cannot separate weak persistence from white noise either, so the
switch also fires in about half of weakly persistent records. There `p_boot_null` explains a
trend as near-random-walk wandering. With beta allowed up to 2.9, `p_decision` found a
1 SD/decade trend at beta 0.5 45% of the time in 40 yr, against 86% for `p_boot` (which is valid
there). With the grid capped at 2 it found it 92% of the time, and false trends did not rise in
any case tested (docs/fgta_trend_inference.md, study 7). The default grid is therefore 0 to 2
(TREND_BETA_MAX). Published spectral slopes of stream solute concentrations are mostly 0.5-1.5,
and the twelve USGS nitrate records used here gave 0.8-1.7. If a record's 95% beta interval
reaches 2, the summary says so: the cap is then an assumption, and a wider `beta_grid` should be
passed if steeper persistence is plausible (it costs power). `estimate_beta` keeps its 0-2.9
grid.

Smallest detectable trend
-------------------------
Every result reports the smallest slope the record could have detected with probability
`mdt_power` (0.8) at level alpha, three ways:

* `mdt_known_beta`: (t_{1-alpha/2} + z_power) slope standard errors at beta-hat, the textbook
  formula. It is what the record could do if beta were known, and is a lower bound.
* `mdt_beta_hi`: the same at the upper end of the 95% beta interval (the most persistent beta
  the data allow), where the standard error is largest.
* `mdt_test` (only with `n_boot`): the slope at which the Monte Carlo test actually used
  (`p_decision`) reaches that power. Slopes are added to the record's own simulated null series
  (the slope-free fit), each is tested with the same statistic, and a rejection is counted when
  its p-value is below the alpha quantile of the null p-values. The power curve is in
  diagnostics["power_curve"]. It is the honest number: it includes the cost of not knowing beta
  and the nugget. It is `inf` if the power is never reached within 15 standard errors.

A trend-free result with a large detectable trend says the record cannot answer the question; it
is not evidence that there is no trend.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any

import numpy as np
from scipy import linalg, special, stats

from .beta_inference import CHI2_1_95, F_MAX, F_MIN, estimate_beta
from .psd_models import F_REF_DAY, eval_psd
from .reml_bochner_gp import _build_workspace
from .types import DAYS_PER_YEAR, _to_builtin, prepare_series

__all__ = ["TrendResult", "trend_test"]

#: Fitted nugget fraction (at beta-hat) at or above which `p_decision` uses `p_boot_null`.
NOISE_DOMINATED_F = 0.2
#: Upper end of trend_test's default beta grid (see the module docstring, "Beta cap").
TREND_BETA_MAX = 2.0
DEFAULT_TREND_BETA_GRID = np.round(np.arange(0.0, TREND_BETA_MAX + 1e-4, 0.05), 4)
#: Trend sizes, in multiples of the plug-in slope SE, at which the Monte Carlo power curve is evaluated.
_MDT_SE_MULTIPLES = np.array([0.0, 1, 1.5, 2, 2.5, 2.8, 3, 3.5, 4, 4.5, 5, 6, 7, 8, 10, 12, 15])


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
        The sensitivity curve: profile log-likelihood (max 0), slope and standard error (nugget
        profiled) and two-sided p-value (nugget integrated out) at each beta.
    significant_up_to_beta : float or None
        The largest beta on the grid up to which the trend is significant at `alpha` for every
        beta in between (None if it is not significant even at beta = 0).
    p_boot, p_boot_null : float or None
        Monte Carlo-calibrated p-values (None unless n_boot > 0), with trend-free series drawn
        from the slope-free REML fit (`p_boot`) or from the fit with the slope fixed at 0
        (`p_boot_null`). See `trend_test`.
    p_decision : float or None (property)
        `p_boot_null` if the fitted nugget fraction at beta-hat is at least NOISE_DOMINATED_F
        (diagnostics["noise_dominated"]), else `p_boot`.
    mdt_known_beta, mdt_beta_hi : float
        Smallest trend (absolute slope per year) detected with probability `mdt_power` at level
        `alpha` by the GLS test if beta and the nugget were known: at beta-hat, and at the upper
        end of the 95% likelihood-ratio interval for beta. Each is a floor for its beta: no test
        on this record does better if the noise really is as assumed.
    mdt_test : float or None
        The same for the Monte Carlo-calibrated decision test (needs n_boot > 0; inf if not
        reached at 15 SE). Approximate: trend series are drawn from the slope-free fit and the
        critical value is taken from this record's Monte Carlo null. The power curve is in
        diagnostics["power_curve"].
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
    p_boot_null: float | None = None
    mdt_known_beta: float = float("nan")
    mdt_beta_hi: float = float("nan")
    mdt_test: float | None = None
    mdt_power: float = 0.8
    diagnostics: dict[str, Any] = field(default_factory=dict)

    @property
    def p_decision(self) -> float | None:
        if self.p_boot is None:
            return None
        return self.p_boot_null if self.diagnostics.get("noise_dominated") else self.p_boot

    def to_dict(self, include_curves: bool = False) -> dict[str, Any]:
        out = {k: getattr(self, k) for k in (
            "slope_per_yr", "p_plugin", "p_marginal", "p_robust", "p_ols", "beta_mle", "gamma",
            "alpha", "significant_up_to_beta", "n_obs", "span_yr", "runtime_sec", "p_boot", "p_boot_null",
            "p_decision", "mdt_known_beta", "mdt_beta_hi", "mdt_test", "mdt_power")}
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
            + ("" if self.p_boot is None else
               f", Monte Carlo-calibrated {self.p_boot:.3g} (null-restricted {self.p_boot_null:.3g}; "
               f"decision p {self.p_decision:.3g}"
               + (", white noise dominates" if self.diagnostics.get("noise_dominated") else "") + ")")
            + f", beta-integrated "
            f"{self.p_marginal:.3g}, robust (Berger-Boos) {self.p_robust:.3g}, naive OLS {self.p_ols:.3g}; "
            f"{sig}; data allow beta in [{self.beta_set[0]:.2f}, {self.beta_set[1]:.2f}] "
            f"({100 * (1 - self.gamma):.0f}% set), beta_hat {self.beta_mle:.2f}"
            + (f" (the data do not rule out beta at the grid's upper end {self.beta_grid[-1]:.2f}, an "
               "assumption)" if self.diagnostics.get("beta_set_open_high") else "")
            + f"; N={self.n_obs}, {self.span_yr:.1f} yr. Smallest trend detected {100 * self.mdt_power:.0f}% "
            f"of the time: {self.mdt_known_beta:.3g} per yr if beta were known (beta_hat), "
            f"{self.mdt_beta_hi:.3g} at the top of the 95% beta interval"
            + ("" if self.mdt_test is None else
               (f", about {self.mdt_test:.3g} for the Monte Carlo test" if np.isfinite(self.mdt_test)
                else ", above 15 slope SEs for the Monte Carlo test"))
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
    mdt_power: float = 0.8,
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
    beta_grid : array, optional
        Values of beta considered. Default DEFAULT_TREND_BETA_GRID, 0 to TREND_BETA_MAX (2.0)
        in steps of 0.05: the "beta cap" of the module docstring. Pass e.g.
        np.arange(0, 2.9001, 0.05) to allow steeper persistence (much less power for weakly
        persistent records; see the module docstring).
    n_boot : int
        Number of Monte Carlo null simulations (0 = off). Trend-free series are drawn from a
        fitted model (beta, nugget and the low-frequency random-trend part) and the whole
        procedure, including the estimation of beta, is repeated on each:
        p = (1 + #{p*_plugin <= p_plugin}) / (n_boot + 1). Two versions are returned:
        `p_boot` draws from the REML fit with the slope free; `p_boot_null` from the
        maximum-likelihood fit with the slope fixed at 0 (the null imposed). They agree when
        the persistent wandering dominates the white noise. When the white noise is large, beta
        is poorly identified and is underestimated, and `p_boot` is anti-conservative (10-18%
        false trends at 5% in simulations with 65-90% white noise); `p_boot_null` mostly stays
        valid (0-7.5%; 10.5% in the worst case found) but has less power, because a real trend
        is then partly explained as persistence. `p_decision` picks `p_boot_null` when the fitted nugget fraction is at
        least NOISE_DOMINATED_F. For weakly persistent records this costs much power unless
        `beta_grid` is capped, as it is by default (see the module docstring). The same
        simulations, with trends added, give `mdt_test`. The eigendecompositions do not depend
        on the data and are reused; n_boot=499 takes 1-3 s for a 20-40 yr monthly record.
    random_state : int or Generator, optional
        Seed for the Monte Carlo null simulations.
    robust : bool
        Remove outliers first with the leave-one-out rejection of `estimate_beta(robust=True)`
        (same model, trend included), then test on the remaining points. Rejected indices (into
        the time-sorted series) are in diagnostics["rejected_index"].
    mdt_power : float
        Target power for the smallest detectable trends (`mdt_known_beta`, `mdt_beta_hi`,
        `mdt_test`).

    Returns
    -------
    TrendResult
    """
    t0 = time.perf_counter()
    t, vals, cov = prepare_series(times, y, covariates)
    grid_b = DEFAULT_TREND_BETA_GRID if beta_grid is None else np.sort(np.asarray(beta_grid, dtype=np.float64))
    if not (0.0 < gamma < alpha < 1.0):
        raise ValueError("need 0 < gamma < alpha < 1")
    if not (alpha < mdt_power < 1.0):
        raise ValueError("need alpha < mdt_power < 1")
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
    sigma_b = np.empty(nb)
    ll_all = np.empty((nb, n_nugget))
    ll0_all = np.empty((nb, n_nugget))  # log-likelihood with the slope fixed at 0 (tail included)
    tstat_all = np.empty((nb, n_nugget))
    p_b = np.empty(nb)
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
        sigma_b[i] = np.sqrt(rss[j] / dof)  # REML scale of the fit (the Monte Carlo draws have scale 1)
        ll_all[i] = ll
        tstat_all[i] = tstat
        # null (slope = 0): V = Lambda + c x x' with c the tail factor; the trend is not projected out
        ctail = (1.0 - fn) * tau / s_ref
        q0 = np.maximum(c - ctail * bz ** 2 / (1.0 + ctail * a), 1e-300)
        ll0_all[i] = -0.5 * (np.sum(np.log(lam), axis=1) + np.log1p(ctail * a) + m0 * np.log(q0 / m0))
        p_b[i] = _p_nugget_integrated(ll, tstat, jac, dof)
        if n_boot > 0:
            cache.append((E, mu, ux, 1.0 / lam, np.sum(np.log(lam), axis=1), a, (1.0 - fn) * tau / s_ref))

    l_max = float(np.max(prof))
    prof_n = prof - l_max
    p_profile = 2.0 * stats.t.sf(np.abs(slope_b / se_b), dof)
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

    i0, j0 = np.unravel_index(int(np.argmax(ll0_all)), ll0_all.shape)
    noise_dom = bool(f_hat[i_hat] >= NOISE_DOMINATED_F)

    # smallest detectable trends with beta known (at beta-hat and at the top of the 95% interval)
    k_mdt = float(stats.t.ppf(1.0 - alpha / 2.0, dof) + stats.norm.ppf(mdt_power))
    i_hi95 = int(np.nonzero(prof_n >= -CHI2_1_95 / 2.0)[0][-1])
    mdt_known = k_mdt * se_b[i_hat] * DAYS_PER_YEAR
    mdt_hi = k_mdt * se_b[i_hi95] * DAYS_PER_YEAR

    p_boot = p_boot_null = mdt_test = None
    power_curve = None
    if n_boot > 0:
        rng = np.random.default_rng(random_state)
        p_obs = float(p_b[i_hat])
        deltas = _MDT_SE_MULTIPLES * se_b[i_hat]  # slope per day, in units of y
        # the simulated series have unit scale, so the slopes are added in units of sigma-hat
        bp_free = _simulate_best_p(cache, i_hat, int(np.argmax(ll_all[i_hat])), x, fn, jac, dof,
                                   int(n_boot), rng, deltas / sigma_b[i_hat])
        bp_null = _simulate_best_p(cache, int(i0), int(j0), x, fn, jac, dof, int(n_boot), rng, deltas[:1])[0]
        p_boot = float((1 + np.sum(bp_free[0] <= p_obs)) / (n_boot + 1))
        p_boot_null = float((1 + np.sum(bp_null <= p_obs)) / (n_boot + 1))
        # power of the decision test: it rejects when at most K null replicates have best_p <= p_obs
        K = int(np.floor(alpha * (n_boot + 1) - 1.0 + 1e-9))
        ref = np.sort(bp_null if noise_dom else bp_free[0])
        power = np.zeros(deltas.size) if K < 0 else np.mean(bp_free < ref[K], axis=1)
        mdt_test = _first_crossing(deltas * DAYS_PER_YEAR, power, mdt_power)
        power_curve = {"slope_per_yr": deltas * DAYS_PER_YEAR, "power": power}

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
        p_boot_null=p_boot_null,
        mdt_known_beta=float(mdt_known),
        mdt_beta_hi=float(mdt_hi),
        mdt_test=mdt_test,
        mdt_power=float(mdt_power),
        diagnostics={"nugget_fraction_by_beta": f_hat, "p_profile_by_beta": p_profile,
                     "noise_dominated": noise_dom, "beta_hi95": float(grid_b[i_hi95]),
                     "power_curve": power_curve,
                     "beta_null": float(grid_b[i0]), "nugget_fraction_null": float(fn[j0]),
                     "n_contrasts": m0, "rejected_index": rejected,
                     "beta_set_open_high": bool(in_set[-1]), "beta_set_open_low": bool(in_set[0]),
                     "chi2_cut": cut, "ci95_beta_cut": CHI2_1_95},
    )


def _p_nugget_integrated(ll, tstat, jac, dof):
    """Two-sided p-value of the slope at fixed beta with the nugget fraction integrated out.

    The last axis of `ll` (REML log-likelihood) and `tstat` runs over the nugget grid; `jac`
    turns the uniform logit grid into a flat prior on f. The posterior probability that the
    slope is positive (Student t at each f) is averaged over f and doubled at the smaller tail.
    """
    w = np.exp(ll - np.max(ll, axis=-1, keepdims=True)) * jac
    prob = np.sum(w * special.stdtr(dof, tstat), axis=-1) / np.sum(w, axis=-1)
    return np.minimum(1.0, 2.0 * np.minimum(prob, 1.0 - prob))


def _simulate_best_p(cache, i_sim, j_sim, x, fn, jac, dof, n_boot, rng, deltas) -> np.ndarray:
    """Monte Carlo replicates of the plug-in p-value (see `trend_test`, n_boot).

    Series are drawn at beta index `i_sim` and nugget index `j_sim` (with the low-frequency
    tail), a slope `delta` (per day) is added for each entry of `deltas` (the same draws for
    every delta), and the whole procedure (beta estimation, nugget-integrated p at beta-hat) is
    repeated. Returns best_p, shape (len(deltas), n_boot). Adding delta * x shifts the GLS slope
    by delta at every (beta, nugget) and leaves the residual sum of squares unchanged.
    """
    E, mu, _ux, _il, _sl, _a, tailf = cache[i_sim]
    f = fn[j_sim]
    lam_hat = (1.0 - f) * mu + f
    G = rng.standard_normal((mu.size, n_boot))
    Z = E @ (np.sqrt(lam_hat)[:, None] * G) + np.sqrt(max(tailf[j_sim], 0.0)) * x[:, None] * rng.standard_normal(n_boot)[None, :]
    deltas = np.asarray(deltas, dtype=np.float64)
    # The REML likelihood, hence beta-hat, does not depend on the added slope (the residual sum
    # of squares is unchanged), so each replicate's beta-hat is found once and its p-values for
    # every delta are computed only there.
    nf = fn.size
    best_ll = np.full(n_boot, -np.inf)
    ll_b = np.empty((n_boot, nf))
    bhat_b = np.empty((n_boot, nf))
    rss_b = np.empty((n_boot, nf))
    den_b = np.empty((n_boot, nf))
    for E_b, _mu, ux, invlam, sumlog, a, tailf_b in cache:
        W = E_b.T @ Z                                   # (m, B)
        C = (W * W).T @ invlam.T                        # (B, nf)
        BZ = (W * ux[:, None]).T @ invlam.T             # (B, nf)
        bhat = BZ / a[None, :]
        rss = np.maximum(C - BZ * bhat, 1e-300)
        ll = -0.5 * (sumlog[None, :] + np.log(a)[None, :] + dof * np.log(rss / dof))
        llj = np.max(ll, axis=1)
        better = llj > best_ll
        if not np.any(better):
            continue
        best_ll[better] = llj[better]
        ll_b[better], bhat_b[better], rss_b[better] = ll[better], bhat[better], rss[better]
        den_b[better] = 1.0 / a[None, :] + tailf_b[None, :]
    best_p = np.ones((deltas.size, n_boot))
    ok = np.isfinite(best_ll)                           # a failed replicate counts as p = 1
    for k, d in enumerate(deltas):
        tt = (bhat_b[ok] + d) / np.sqrt(rss_b[ok] / dof * den_b[ok])
        best_p[k, ok] = _p_nugget_integrated(ll_b[ok], tt, jac, dof)
    return best_p


def _first_crossing(xs, ys, level) -> float:
    """Smallest x at which the (roughly increasing) curve ys first reaches `level`, linearly
    interpolated; inf if it never does."""
    above = np.nonzero(ys >= level)[0]
    if above.size == 0:
        return float("inf")
    k = int(above[0])
    if k == 0:
        return float(xs[0])
    x0, x1, y0, y1 = xs[k - 1], xs[k], ys[k - 1], ys[k]
    return float(x0 + (level - y0) * (x1 - x0) / (y1 - y0)) if y1 > y0 else float(x1)
