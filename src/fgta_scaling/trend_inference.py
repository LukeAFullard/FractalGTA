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

from .beta_inference import CHI2_1_95, DEFAULT_BETA_GRID, F_MAX, F_MIN
from .psd_models import F_REF_DAY, eval_psd
from .reml_bochner_gp import _build_workspace
from .types import DAYS_PER_YEAR, _to_builtin, prepare_series

__all__ = ["ChangeResult", "TrendResult", "realized_change", "trend_test"]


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
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self, include_curves: bool = False) -> dict[str, Any]:
        out = {k: getattr(self, k) for k in (
            "slope_per_yr", "p_plugin", "p_marginal", "p_robust", "p_ols", "beta_mle", "gamma",
            "alpha", "significant_up_to_beta", "n_obs", "span_yr", "runtime_sec")}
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
            f"{self.slope_ci95[1]:+.3g}); p: plug-in {self.p_plugin:.3g}, beta-integrated "
            f"{self.p_marginal:.3g}, robust (Berger-Boos) {self.p_robust:.3g}, naive OLS {self.p_ols:.3g}; "
            f"{sig}; data allow beta in [{self.beta_set[0]:.2f}, {self.beta_set[1]:.2f}] "
            f"({100 * (1 - self.gamma):.0f}% set), beta_hat {self.beta_mle:.2f}; N={self.n_obs}, "
            f"{self.span_yr:.1f} yr"
        )


def _A_unnormalised(ws, beta: float) -> tuple[np.ndarray, float]:
    """Contrast covariance (U D U' + alias I) and the low-frequency tail coefficient tau."""
    s_res = eval_psd(ws.grid.freqs, model="single", beta1=beta, f_ref_day=F_REF_DAY)
    d = np.concatenate([ws.grid.weights * s_res, ws.grid.weights * s_res])
    alias = 0.0
    if ws.grid.tail_freqs.size > 0:
        alias = float(np.sum(ws.grid.tail_weights * eval_psd(ws.grid.tail_freqs, "single", beta1=beta,
                                                              f_ref_day=F_REF_DAY)))
    Us = ws.U * np.sqrt(d)[None, :]
    A = Us @ Us.T
    A[np.diag_indices(ws.m)] += alias
    f_low = float(np.min(ws.grid.freqs))
    s_low = float(eval_psd(np.array([f_low]), model="single", beta1=beta, f_ref_day=F_REF_DAY)[0])
    tau = 4.0 * np.pi ** 2 * s_low * f_low ** 3 / max(3.0 - beta, 1e-6)
    return A, tau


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

    Returns
    -------
    TrendResult
    """
    t0 = time.perf_counter()
    t, vals, cov = prepare_series(times, y, covariates)
    grid_b = DEFAULT_BETA_GRID if beta_grid is None else np.sort(np.asarray(beta_grid, dtype=np.float64))
    if not (0.0 < gamma < alpha < 1.0):
        raise ValueError("need 0 < gamma < alpha < 1")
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
        diagnostics={"nugget_fraction_by_beta": f_hat, "n_contrasts": m0,
                     "beta_set_open_high": bool(in_set[-1]), "beta_set_open_low": bool(in_set[0]),
                     "chi2_cut": cut, "ci95_beta_cut": CHI2_1_95},
    )


# --------------------------------------------------------------------------------------------
# Realized change between two windows
# --------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class ChangeResult:
    """Realized change in the deseasonalized signal between two time windows.

    The target is D = mean over the late window of [trend + x(t)] minus the same mean over the
    early window, where x is the persistent (1/f^beta) component. It is what actually happened
    to the underlying level, excluding white measurement noise and the seasonal cycle. Whether
    the change came from a deterministic trend or from persistent wandering does not matter for
    D, so D is much less sensitive to beta than a trend test is.

    Attributes
    ----------
    change : float
        Universal-kriging estimate of D at the REML (beta, nugget), in units of y.
    ci95 : tuple of float
        95% interval for D at the plug-in estimate.
    ci95_robust : tuple of float
        Union of the 95% intervals over the 1 - gamma likelihood-ratio set of beta.
    change_by_beta, se_by_beta : ndarray
        Estimate and standard error at each beta (nugget profiled).
    """

    change: float
    se: float
    ci95: tuple[float, float]
    ci95_robust: tuple[float, float]
    early: tuple[float, float]
    late: tuple[float, float]
    beta_mle: float
    beta_set: tuple[float, float]
    n_obs: int
    runtime_sec: float
    beta_grid: np.ndarray
    change_by_beta: np.ndarray
    se_by_beta: np.ndarray

    def summary(self) -> str:
        return (
            f"realized change (late - early) = {self.change:+.4g} (95% CI {self.ci95[0]:+.3g} to "
            f"{self.ci95[1]:+.3g}; robust over beta in [{self.beta_set[0]:.2f}, {self.beta_set[1]:.2f}]: "
            f"{self.ci95_robust[0]:+.3g} to {self.ci95_robust[1]:+.3g}); windows (days) "
            f"{self.early} vs {self.late}; N={self.n_obs}"
        )


def _fourier_rows(s: np.ndarray, freqs: np.ndarray, centre: float) -> np.ndarray:
    tc = (s - centre)[:, None] * freqs[None, :]
    return np.hstack([-2.0 * np.sin(np.pi * tc) ** 2, np.sin(2.0 * np.pi * tc)])


def realized_change(
    times: np.ndarray,
    y: np.ndarray,
    early: tuple[float, float] | None = None,
    late: tuple[float, float] | None = None,
    *,
    harmonics: int = 2,
    period: float = DAYS_PER_YEAR,
    covariates: np.ndarray | None = None,
    gamma: float = 0.01,
    beta_grid: np.ndarray | None = None,
    n_nugget: int = 241,
    f_cut_day: float = 0.5,
    max_resolved_modes: int | None = None,
    grid_step_day: float = 1.0,
) -> ChangeResult:
    """Estimate the realized change in the deseasonalized level between two windows.

    Parameters
    ----------
    early, late : (start, end) in days, optional
        Windows to compare. Default: the first and last quarter of the record.
    grid_step_day : float
        Spacing of the dense grid on which the window means of the latent signal are defined.

    Returns
    -------
    ChangeResult
    """
    t0 = time.perf_counter()
    t, vals, cov = prepare_series(times, y, covariates)
    grid_b = DEFAULT_BETA_GRID if beta_grid is None else np.sort(np.asarray(beta_grid, dtype=np.float64))
    span = float(t[-1] - t[0])
    early = (float(t[0]), float(t[0] + 0.25 * span)) if early is None else (float(early[0]), float(early[1]))
    late = (float(t[-1] - 0.25 * span), float(t[-1])) if late is None else (float(late[0]), float(late[1]))
    if not (early[1] > early[0] and late[1] > late[0]):
        raise ValueError("windows must have positive length")
    mrm = max_resolved_modes if max_resolved_modes is not None else int(np.clip(2.6 * t.size + 150, 520, 1400))
    ws = _build_workspace(t, vals, harmonics=harmonics, period=period, include_trend=False,
                          covariates=cov, f_cut_day=f_cut_day, max_resolved_modes=mrm)
    m0, dof, z = ws.m, ws.m - 1, ws.z
    centre = float(np.mean(t))
    x = ws.Q.T @ (t - centre)
    se_ = np.arange(early[0], early[1] + 1e-9, grid_step_day)
    sl_ = np.arange(late[0], late[1] + 1e-9, grid_step_day)
    fc = _fourier_rows(sl_, ws.grid.freqs, centre).mean(axis=0) - _fourier_rows(se_, ws.grid.freqs, centre).mean(axis=0)
    ds = float(sl_.mean() - se_.mean())  # trend part of the target: slope * ds
    c2 = 1.0 / sl_.size + 1.0 / se_.size

    u = np.linspace(special.logit(F_MIN), special.logit(F_MAX), n_nugget)
    fn = special.expit(u)
    nb = grid_b.size
    prof = np.empty(nb)
    est = np.empty(nb)
    sd = np.empty(nb)
    for i, beta in enumerate(grid_b):
        A, _tau = _A_unnormalised(ws, float(beta))
        s_ref = float(np.trace(A)) / m0
        mu, E = linalg.eigh(A / s_ref, check_finite=False)
        mu = np.maximum(mu, 0.0)
        w, ux = E.T @ z, E.T @ x
        lam = (1.0 - fn)[:, None] * mu[None, :] + fn[:, None]
        a = np.sum(ux[None, :] ** 2 / lam, axis=1)
        bz = np.sum((ux * w)[None, :] / lam, axis=1)
        cc = np.sum(w[None, :] ** 2 / lam, axis=1)
        rss = np.maximum(cc - bz * bz / a, 1e-300)
        ll = -0.5 * (np.sum(np.log(lam), axis=1) + np.log(a) + dof * np.log(rss / dof))
        j = int(np.argmax(ll))
        f, prof[i] = float(fn[j]), float(ll[j])
        sig2 = float(rss[j]) / dof
        s_res = eval_psd(ws.grid.freqs, model="single", beta1=float(beta), f_ref_day=F_REF_DAY)
        d = np.concatenate([ws.grid.weights * s_res, ws.grid.weights * s_res])
        alias = 0.0
        if ws.grid.tail_freqs.size > 0:
            alias = float(np.sum(ws.grid.tail_weights * eval_psd(ws.grid.tail_freqs, "single", beta1=float(beta),
                                                                  f_ref_day=F_REF_DAY)))
        k_yd = (1.0 - f) * (ws.U @ (d * fc)) / s_ref            # cov(contrasts, D), units of sigma^2
        k_dd = (1.0 - f) * (float(fc @ (d * fc)) + alias * c2) / s_ref
        li = lam[j]
        kd = E.T @ k_yd
        vinv_k = kd / li
        vinv_x = ux / li
        xvx = float(ux @ vinv_x)
        mult = (ds - float(ux @ vinv_k)) / xvx                    # Lagrange multiplier (unbiasedness)
        eta = vinv_k + mult * vinv_x                              # weights in eigen coordinates
        est[i] = float(eta @ w)
        var = k_dd - float(kd @ vinv_k) + mult ** 2 * xvx
        sd[i] = np.sqrt(max(var, 0.0) * sig2)

    prof_n = prof - float(np.max(prof))
    i_hat = int(np.argmax(prof))
    tq = float(stats.t.ppf(0.975, dof))
    cut = float(stats.chi2.ppf(1.0 - gamma, 1))
    in_set = prof_n >= -cut / 2.0
    lo_r = float(np.min(est[in_set] - tq * sd[in_set]))
    hi_r = float(np.max(est[in_set] + tq * sd[in_set]))
    return ChangeResult(
        change=float(est[i_hat]), se=float(sd[i_hat]),
        ci95=(float(est[i_hat] - tq * sd[i_hat]), float(est[i_hat] + tq * sd[i_hat])),
        ci95_robust=(lo_r, hi_r), early=early, late=late, beta_mle=float(grid_b[i_hat]),
        beta_set=(float(grid_b[in_set][0]), float(grid_b[in_set][-1])), n_obs=int(t.size),
        runtime_sec=float(time.perf_counter() - t0), beta_grid=grid_b.copy(),
        change_by_beta=est, se_by_beta=sd,
    )
