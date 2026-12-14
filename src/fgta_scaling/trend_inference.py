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
then be explained as wandering. It rejected 0-6% in every case tested, but it also explains
part of a real trend as persistence and so has less power (15% against 35% for a 2-SD trend at
beta 1 in a 12-yr monthly record). `p_decision` uses `p_boot_null` when the fitted nugget
fraction is at least NOISE_DOMINATED_F (0.2), else `p_boot`.

At low beta monthly data cannot separate weak persistence from white noise either, so the
switch also fires in about half of weakly persistent records. There `p_boot_null` explains a
trend as near-random-walk wandering. At beta 0.5 `p_decision` found a 1 SD/decade trend 45% of
the time in 40 yr, against 86% for `p_boot` (which is valid there). Capping `beta_grid` at 2
restored 92% without raising false trends in any case tested. Do that when a bound beta < 2 can
be justified from outside the record (docs/fgta_trend_inference.md, study 7).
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

__all__ = ["TrendResult", "trend_test"]

#: Fitted nugget fraction (at beta-hat) at or above which `p_decision` uses `p_boot_null`.
NOISE_DOMINATED_F = 0.2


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
            "p_decision")}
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
        Number of Monte Carlo null simulations (0 = off). Trend-free series are drawn from a
        fitted model (beta, nugget and the low-frequency random-trend part) and the whole
        procedure, including the estimation of beta, is repeated on each:
        p = (1 + #{p*_plugin <= p_plugin}) / (n_boot + 1). Two versions are returned:
        `p_boot` draws from the REML fit with the slope free; `p_boot_null` from the
        maximum-likelihood fit with the slope fixed at 0 (the null imposed). They agree when
        the persistent wandering dominates the white noise. When the white noise is large, beta
        is poorly identified and is underestimated, and `p_boot` is anti-conservative (10-18%
        false trends at 5% in simulations with 65-90% white noise); `p_boot_null` stays valid
        (0-6%) but has less power, because a real trend is then partly explained as
        persistence. `p_decision` picks `p_boot_null` when the fitted nugget fraction is at
        least NOISE_DOMINATED_F. For weakly persistent records this costs much power unless
        `beta_grid` is capped (see the module docstring). The eigendecompositions do not
        depend on the data and are reused, so each version costs about as much as the fit
        itself.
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
    p_boot = p_boot_null = None
    if n_boot > 0:
        rng = np.random.default_rng(random_state)
        p_boot = _monte_carlo_p(cache, i_hat, int(np.argmax(ll_all[i_hat])), x, fn, jac, dof,
                                float(p_b[i_hat]), int(n_boot), rng)
        p_boot_null = _monte_carlo_p(cache, int(i0), int(j0), x, fn, jac, dof,
                                     float(p_b[i_hat]), int(n_boot), rng)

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
        diagnostics={"nugget_fraction_by_beta": f_hat, "p_profile_by_beta": p_profile,
                     "noise_dominated": bool(f_hat[i_hat] >= NOISE_DOMINATED_F),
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


def _monte_carlo_p(cache, i_sim, j_sim, x, fn, jac, dof, p_obs, n_boot, rng) -> float:
    """Parametric-bootstrap calibration of the plug-in p-value (see `trend_test`, n_boot).

    Null series are drawn at beta index `i_sim` and nugget index `j_sim` (with the low-frequency
    tail); the whole procedure (beta estimation, nugget-integrated p at beta-hat) is repeated.
    """
    E, mu, _ux, _il, _sl, _a, tailf = cache[i_sim]
    f = fn[j_sim]
    lam_hat = (1.0 - f) * mu + f
    G = rng.standard_normal((mu.size, n_boot))
    Z = E @ (np.sqrt(lam_hat)[:, None] * G) + np.sqrt(max(tailf[j_sim], 0.0)) * x[:, None] * rng.standard_normal(n_boot)[None, :]
    best_ll = np.full(n_boot, -np.inf)
    best_p = np.ones(n_boot)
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
        tt = bhat[better] / np.sqrt(rss[better] / dof * (1.0 / a[None, :] + tailf_b[None, :]))
        best_ll[better] = llj[better]
        best_p[better] = _p_nugget_integrated(ll[better], tt, jac, dof)
    return float((1 + np.sum(best_p <= p_obs)) / (n_boot + 1))

