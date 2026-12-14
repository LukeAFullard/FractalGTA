"""How often would Mann-Kendall or Seasonal Kendall report a false trend on a record like yours?

Classical rank trend tests assume independent samples. A persistent (1/f^beta) series wanders,
and the tests read the wandering as trend. How often depends on beta, on the share of white
(measurement) noise, on the sampling dates and on the record length, so a general rule of thumb
cannot answer it for a given record. `kendall_false_trend_rate` answers it by simulation:

1. Fit the persistence model of `trend_test` to the record (REML, seasonal terms and a slope as
   fixed effects): for each beta the nugget fraction f and scale sigma are profiled.
2. At the REML beta and at points across the 95% likelihood-ratio interval for beta, draw
   trend-free series at the record's own sampling times: the fitted mean and seasonal cycle plus
   noise with the fitted (beta, f, sigma), including the low-frequency random-trend part.
3. Apply Mann-Kendall (all samples in time order) and Seasonal Kendall (Hirsch et al. 1982;
   `n_seasons` equal parts of the year) to every simulated series. The share with p < alpha is
   the false-trend rate.

The same simulations give a calibrated p-value for the record's own MK and SK statistics: the
share of trend-free series with a statistic at least as extreme. Beta is uncertain, so the
results are reported across the beta interval as well as at the estimate.

The rates are for the persistence model fitted to this record. They are not a trend test: a
low calibrated p-value at beta-hat but a high one at the upper end of the beta interval says
the evidence depends on persistence the record cannot pin down (use `trend_test`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import linalg, special, stats

from .beta_inference import CHI2_1_95, F_MAX, F_MIN
from .reml_bochner_gp import _build_workspace
from .trend_inference import DEFAULT_TREND_BETA_GRID, _A_unnormalised
from .types import DAYS_PER_YEAR, _to_builtin, build_design_matrix, prepare_series

__all__ = ["KendallCheck", "kendall_false_trend_rate"]


@dataclass(frozen=True)
class KendallCheck:
    """False-trend rates of Mann-Kendall (MK) and Seasonal Kendall (SK) for one record.

    Attributes
    ----------
    p_mk, p_sk : float
        The classical two-sided p-values of the record itself (independence assumed).
    beta_mle : float
        REML estimate of beta (the `trend_test` likelihood).
    beta_ci95 : tuple of float
        95% likelihood-ratio interval for beta on `beta_grid`.
    beta_ci95_open_high : bool
        True if the interval reaches the top of the grid (stronger persistence not ruled out).
    betas : ndarray
        The beta values at which trend-free series were simulated (beta-hat included).
    nugget_fraction, profile_loglik : ndarray
        Profiled nugget fraction and profile log-likelihood (max 0) at `betas`.
    mk_false_rate, sk_false_rate : ndarray
        Share of simulated trend-free series with p < alpha, at each of `betas`.
    mk_p_calibrated, sk_p_calibrated : ndarray
        (1 + #{simulated |z| >= observed |z|}) / (n_sim + 1), at each of `betas`.
    alpha, n_sim : float, int
    """

    p_mk: float
    p_sk: float
    beta_mle: float
    beta_ci95: tuple[float, float]
    beta_ci95_open_high: bool
    betas: np.ndarray
    nugget_fraction: np.ndarray
    profile_loglik: np.ndarray
    mk_false_rate: np.ndarray
    sk_false_rate: np.ndarray
    mk_p_calibrated: np.ndarray
    sk_p_calibrated: np.ndarray
    alpha: float
    n_sim: int
    n_obs: int
    span_years: float

    def _at_mle(self, arr: np.ndarray) -> float:
        return float(arr[int(np.argmin(np.abs(self.betas - self.beta_mle)))])

    @property
    def mk_false_rate_at_mle(self) -> float:
        return self._at_mle(self.mk_false_rate)

    @property
    def sk_false_rate_at_mle(self) -> float:
        return self._at_mle(self.sk_false_rate)

    def summary(self) -> str:
        a = f"{100 * self.alpha:g}%"
        lo, hi = self.beta_ci95
        hi_txt = f"{hi:.2f}" + (" (top of the grid: stronger persistence not ruled out)" if self.beta_ci95_open_high else "")
        lines = [
            f"Record: {self.n_obs} samples over {self.span_years:.1f} yr. beta = {self.beta_mle:.2f} "
            f"(95% interval {lo:.2f} to {hi_txt}).",
            f"On trend-free series like this one, at the {a} level:",
            f"  Mann-Kendall reports a trend {100 * self.mk_false_rate_at_mle:.0f}% of the time at beta-hat, "
            f"{100 * self.mk_false_rate.min():.0f}-{100 * self.mk_false_rate.max():.0f}% across the beta interval.",
            f"  Seasonal Kendall reports a trend {100 * self.sk_false_rate_at_mle:.0f}% of the time at beta-hat, "
            f"{100 * self.sk_false_rate.min():.0f}-{100 * self.sk_false_rate.max():.0f}% across the beta interval.",
            f"This record: MK p = {self.p_mk:.3g} (calibrated {self._at_mle(self.mk_p_calibrated):.3g} at beta-hat, "
            f"up to {self.mk_p_calibrated.max():.3g} across the interval); SK p = {self.p_sk:.3g} (calibrated "
            f"{self._at_mle(self.sk_p_calibrated):.3g}, up to {self.sk_p_calibrated.max():.3g}).",
        ]
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return _to_builtin({k: getattr(self, k) for k in self.__dataclass_fields__})


def _mk_z(Y: np.ndarray) -> np.ndarray:
    """Mann-Kendall z (continuity-corrected, no ties) for each column of Y (rows in time order)."""
    n = Y.shape[0]
    S = np.zeros(Y.shape[1:])
    for i in range(n - 1):
        S += np.sign(Y[i + 1:] - Y[i]).sum(axis=0)
    return S, n * (n - 1) * (2 * n + 5) / 18.0


def _kendall_z(Y: np.ndarray, season: np.ndarray, n_seasons: int, ties: bool) -> tuple[np.ndarray, np.ndarray]:
    """(MK z, SK z) for each column of Y; tie-corrected variances if `ties` (1-column data)."""

    def s_var(V):
        S, var = _mk_z(V)
        if ties:
            _, c = np.unique(V[:, 0], return_counts=True)
            c = c[c > 1]
            var -= np.sum(c * (c - 1) * (2 * c + 5)) / 18.0
        return S, var

    def z(S, var):
        return np.where(var > 0, (S - np.sign(S)) / np.sqrt(np.maximum(var, 1e-300)), 0.0)

    S, var = s_var(Y)
    z_mk = z(S, var)
    S_sk = np.zeros(Y.shape[1:])
    v_sk = 0.0
    for k in range(n_seasons):
        sel = season == k
        if np.sum(sel) < 2:
            continue
        s, v = s_var(Y[sel])
        S_sk += s
        v_sk += v
    return z_mk, z(S_sk, v_sk)


def kendall_false_trend_rate(
    times: np.ndarray,
    y: np.ndarray,
    *,
    n_sim: int = 1000,
    alpha: float = 0.05,
    n_seasons: int = 12,
    harmonics: int = 2,
    period: float = DAYS_PER_YEAR,
    beta_grid: np.ndarray | None = None,
    n_betas: int = 5,
    n_nugget: int = 241,
    f_cut_day: float = 0.5,
    max_resolved_modes: int | None = None,
    random_state: int | np.random.Generator | None = None,
) -> KendallCheck:
    """False-trend rates of Mann-Kendall and Seasonal Kendall on trend-free series like this one.

    Parameters
    ----------
    times, y : array
        Sample times in days and values (e.g. log concentration), as for `trend_test`.
    n_sim : int
        Trend-free series simulated at each beta (Monte Carlo SE of a 5% rate about 0.7 points
        at 1000).
    alpha : float
        Nominal level of the classical tests.
    n_seasons : int
        Seasons for Seasonal Kendall: equal parts of `period` (12 = calendar-month-like).
    harmonics, period, f_cut_day, max_resolved_modes, n_nugget :
        Model settings, as in `trend_test`.
    beta_grid : array, optional
        Beta values considered in the fit (default: `trend_test`'s, 0 to 2).
    n_betas : int
        Number of beta values simulated: beta-hat, the ends of the 95% interval and points in
        between (fewer if the interval is narrow).
    random_state : int or Generator, optional

    Returns
    -------
    KendallCheck
    """
    t, vals, _ = prepare_series(times, y)
    if not 0.0 < alpha < 0.5:
        raise ValueError("alpha must be in (0, 0.5)")
    if n_sim < 1:
        raise ValueError("n_sim must be positive")
    rng = np.random.default_rng(random_state)
    grid_b = DEFAULT_TREND_BETA_GRID if beta_grid is None else np.sort(np.asarray(beta_grid, dtype=np.float64))
    mrm = max_resolved_modes if max_resolved_modes is not None else int(np.clip(2.6 * t.size + 150, 520, 1400))
    ws = _build_workspace(t, vals, harmonics=harmonics, period=period, include_trend=False, covariates=None,
                          f_cut_day=f_cut_day, max_resolved_modes=mrm)
    m, dof = ws.m, ws.m - 1
    x = ws.Q.T @ (t - t.mean())
    fn = special.expit(np.linspace(special.logit(F_MIN), special.logit(F_MAX), n_nugget))

    # 1. profile likelihood over beta (slope free), with f and sigma profiled
    ll_b = np.empty(grid_b.size)
    f_b = np.empty(grid_b.size)
    sig_b = np.empty(grid_b.size)
    sref_b = np.empty(grid_b.size)
    for i, beta in enumerate(grid_b):
        A, _tau = _A_unnormalised(ws, float(beta))
        s_ref = np.trace(A) / m
        mu, E = linalg.eigh(A / s_ref)
        mu = np.maximum(mu, 0.0)
        w, ux = E.T @ ws.z, E.T @ x
        lam = (1.0 - fn)[:, None] * mu[None, :] + fn[:, None]
        il = 1.0 / lam
        a = il @ ux ** 2
        bz = il @ (ux * w)
        rss = np.maximum(il @ (w * w) - bz ** 2 / a, 1e-300)
        ll = -0.5 * (np.log(lam).sum(1) + np.log(a) + dof * np.log(rss / dof))
        j = int(np.argmax(ll))
        ll_b[i], f_b[i], sig_b[i], sref_b[i] = ll[j], fn[j], np.sqrt(rss[j] / dof), s_ref
    ll_b -= ll_b.max()
    i_hat = int(np.argmax(ll_b))
    in95 = np.where(ll_b >= -CHI2_1_95 / 2.0)[0]
    lo, hi = float(grid_b[in95[0]]), float(grid_b[in95[-1]])
    targets = np.linspace(lo, hi, max(n_betas - 1, 2))
    idx = sorted({i_hat} | {int(np.argmin(np.abs(grid_b - v))) for v in targets})

    # 2. trend-free series at the sampling times: mean + seasonal cycle (OLS) + model noise.
    # The noise is drawn in the intercept-only contrast space, so its seasonal-frequency part is
    # kept; its covariance uses the PSD and normalisation of the fit.
    Xs = build_design_matrix(t, harmonics=harmonics, period=period, include_trend=False)
    det = Xs @ np.linalg.lstsq(Xs, vals, rcond=None)[0]
    ws0 = _build_workspace(t, vals, harmonics=0, period=period, include_trend=False, covariates=None,
                           f_cut_day=f_cut_day, max_resolved_modes=mrm)
    x0 = ws0.Q.T @ (t - t.mean())
    season = np.floor((t % period) / period * n_seasons).astype(int) % n_seasons
    z_obs = _kendall_z(vals[:, None], season, n_seasons, ties=True)
    p_mk, p_sk = (float(2.0 * stats.norm.sf(abs(float(z[0])))) for z in z_obs)

    out = {k: [] for k in ("mk_rate", "sk_rate", "mk_cal", "sk_cal")}
    for i in idx:
        A0, tau = _A_unnormalised(ws0, float(grid_b[i]))
        mu0, E0 = linalg.eigh(A0 / sref_b[i])
        f, sig = f_b[i], sig_b[i]
        lam0 = (1.0 - f) * np.maximum(mu0, 0.0) + f
        c_tail = (1.0 - f) * tau / sref_b[i]
        Z = (E0 @ (np.sqrt(lam0)[:, None] * rng.standard_normal((ws0.m, n_sim)))
             + np.sqrt(c_tail) * x0[:, None] * rng.standard_normal(n_sim)[None, :])
        Y = det[:, None] + sig * (ws0.Q @ Z)
        z_mk, z_sk = _kendall_z(Y, season, n_seasons, ties=False)
        crit = stats.norm.ppf(1.0 - alpha / 2.0)
        out["mk_rate"].append(float(np.mean(np.abs(z_mk) > crit)))
        out["sk_rate"].append(float(np.mean(np.abs(z_sk) > crit)))
        out["mk_cal"].append(float((1 + np.sum(np.abs(z_mk) >= abs(float(z_obs[0][0])))) / (n_sim + 1)))
        out["sk_cal"].append(float((1 + np.sum(np.abs(z_sk) >= abs(float(z_obs[1][0])))) / (n_sim + 1)))

    return KendallCheck(
        p_mk=p_mk, p_sk=p_sk, beta_mle=float(grid_b[i_hat]), beta_ci95=(lo, hi),
        beta_ci95_open_high=bool(in95[-1] == grid_b.size - 1),
        betas=grid_b[idx].copy(), nugget_fraction=f_b[idx].copy(), profile_loglik=ll_b[idx].copy(),
        mk_false_rate=np.array(out["mk_rate"]), sk_false_rate=np.array(out["sk_rate"]),
        mk_p_calibrated=np.array(out["mk_cal"]), sk_p_calibrated=np.array(out["sk_cal"]),
        alpha=float(alpha), n_sim=int(n_sim), n_obs=int(t.size), span_years=float((t[-1] - t[0]) / DAYS_PER_YEAR),
    )
