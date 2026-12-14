"""EXPERIMENTAL, NOT RECOMMENDED: trend test under a broken power law (separate long-timescale slope).

Kept outside the fgta_scaling package as a documented negative result (docs/fgta_trend_inference.md,
study 5): 12-40 yr monthly records do not constrain the long-timescale slope (95% set about
2-2.8 wide), so the extra parameter makes the test worse on single-power-law data (false trends
3.7% -> 9.7% at beta 1, 12 yr) without fixing a spectrum that steepens at long timescales.
Used by trend_two_slope.py and record_length.py.
"""
import os as _os, sys as _sys

_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..", ".."))
_sys.path[:0] = [_os.path.join(_ROOT, "src")]

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import linalg, special, stats

from fgta_scaling.beta_inference import CHI2_1_95, F_MAX, F_MIN, estimate_beta
from fgta_scaling.reml_bochner_gp import _build_workspace
from fgta_scaling.trend_inference import _A_from_psd
from fgta_scaling.types import DAYS_PER_YEAR, prepare_series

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


def _monte_carlo_p(cache, i_hat, j_hat, x, fn, dof, p_obs, n_boot, rng) -> float:
    """Parametric-bootstrap calibration of the profiled-nugget plug-in p-value.

    Local copy of the package's original helper (before the nugget-integration fix of
    trend_test), so that this frozen negative-result study stays self-consistent: its own
    p-values profile the nugget.
    """
    E, mu, _ux, _il, _sl, _a, tailf = cache[i_hat]
    f = fn[j_hat]
    lam_hat = (1.0 - f) * mu + f
    G = rng.standard_normal((mu.size, n_boot))
    Z = E @ (np.sqrt(lam_hat)[:, None] * G) + np.sqrt(max(tailf[j_hat], 0.0)) * x[:, None] * rng.standard_normal(n_boot)[None, :]
    best_ll = np.full(n_boot, -np.inf)
    best_t = np.zeros(n_boot)
    for E_b, _mu, ux, invlam, sumlog, a, tailf_b in cache:
        W = E_b.T @ Z
        C = (W * W).T @ invlam.T
        BZ = (W * ux[:, None]).T @ invlam.T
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
