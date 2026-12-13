"""Single-slope beta with honest uncertainty: exact grid inference on the REML-Bochner likelihood.

Why this module exists (docs/fgta_scaling_audit.md, F1-F2)
-----------------------------------------------------------
On 10-15 yr monthly records the REML-Bochner likelihood is almost flat in beta <= 1 once the
nugget (white measurement / aliasing noise) is free. `estimate_reml_bochner_gp` reports a
logit-space posterior mode whose priors then decide the answer, and it reports no interval.
This module keeps the verified likelihood (same contrasts, Bochner quadrature, aliasing tail and
trace normalisation as `reml_bochner_gp`) and replaces the inference layer:

* The covariance of the contrasts is V(beta, f) = (1 - f) A(beta) + f W, with A trace-normalised
  and W = I (or Q' diag(1/w) Q under robust weights). One (generalised) eigendecomposition
  A = W E diag(mu) E' W per beta gives log|V| and z'V^{-1}z for every nugget fraction f in O(m),
  so the likelihood is evaluated exactly on a fine (beta, f) grid: no optimiser, no local optima.
* Frequentist output: profile-likelihood MLE of beta and its likelihood-ratio interval
  (chi-square_1 cut-offs), with the nugget and the scale profiled out.
* Bayesian output: marginal posterior of beta on the grid with a flat prior on beta, a flat
  prior on the nugget fraction f and the Jeffreys prior on the scale (integrated analytically).
* `status` says whether the record determines beta at all ("resolved", "weak", "unresolved").
* Information the user actually has enters explicitly instead of through hidden priors: a known
  measurement-error SD (`nugget_sd`). Outlier rejection is available (`robust=True`).
* When the record does not determine beta, the result says so (`status="unresolved"`) and the
  interval stays wide. Nothing is added to make it look sharper.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any

import numpy as np
from scipy import linalg, optimize, special

from .psd_models import F_REF_DAY, eval_psd
from .reml_bochner_gp import _build_workspace
from .types import DAYS_PER_YEAR, _to_builtin, prepare_series

CHI2_1_95 = 3.841458820694124
CHI2_1_68 = 0.988946481478023  # chi-square_1 quantile at 0.6827
CHI2_1_90 = 2.705543454095404  # two-sided 90% <=> one-sided 95% bounds
DEFAULT_BETA_GRID = np.round(np.arange(0.0, 2.9001, 0.05), 4)
F_MIN = 1.0e-4
F_MAX = 0.999
RESOLVED_WIDTH = 0.8
WEAK_WIDTH = 1.6


@dataclass(frozen=True)
class BetaEstimate:
    """Single-slope spectral exponent beta with likelihood and posterior uncertainty.

    Attributes
    ----------
    beta_mle : float
        Profile-likelihood maximiser of beta (nugget and scale profiled out).
    beta_ci95, beta_ci68 : tuple of float
        Likelihood-ratio intervals {beta : 2 [l_max - l_p(beta)] <= chi2_1(q)}. An end equal to
        the grid bound means the interval is open on that side (`ci95_open`).
    beta_median, beta_mean : float
        Marginal posterior median and mean of beta (flat priors on beta and on the nugget
        fraction, Jeffreys on the scale; or 1/s on the signal variance with a known nugget).
    beta_cri95, beta_cri68 : tuple of float
        Equal-tailed posterior credible intervals.
    status : str
        "resolved" (95% LR interval narrower than 0.8 and closed), "weak" (narrower than 1.6),
        or "unresolved" (the record does not determine beta; report the interval, not a value).
    nugget_mode : str
        "free" or "known" (measurement-error SD supplied).
    nugget_fraction_mle : float
        Share of the contrast variance in the white term (nugget plus measurement error) at the
        MLE. Weakly determined whenever beta is.
    beta_grid, profile_loglik, posterior : ndarray
        The grid, profile log-likelihood (max 0) and posterior density on the grid.
    beta_lower95, beta_upper95 : float or None
        One-sided 95% likelihood-ratio bounds (the ends of the 90% LR interval): "beta >
        beta_lower95" and "beta < beta_upper95" each hold with 95% confidence. None means the data
        give no bound on that side (the profile stays within the cut-off up to the grid edge).
        These carry information even when `status` is "unresolved": a wide record can still
        exclude beta = 0 (white noise) or steep beta.
    """

    beta_mle: float
    beta_ci95: tuple[float, float]
    beta_ci68: tuple[float, float]
    ci95_open: tuple[bool, bool]
    beta_median: float
    beta_mean: float
    beta_cri95: tuple[float, float]
    beta_cri68: tuple[float, float]
    status: str
    nugget_mode: str
    nugget_fraction_mle: float
    n_obs: int
    span_yr: float
    runtime_sec: float
    beta_grid: np.ndarray
    profile_loglik: np.ndarray
    posterior: np.ndarray
    log_marginal: np.ndarray  # log integrated likelihood of beta (nugget integrated out)
    beta_lower95: float | None = None
    beta_upper95: float | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)

    @property
    def ci95_width(self) -> float:
        return float(self.beta_ci95[1] - self.beta_ci95[0])

    def bounds_statement(self) -> str:
        """Plain-language one-sided conclusions at 95% confidence."""
        lo, hi = self.beta_lower95, self.beta_upper95
        top = float(self.beta_grid[-1])
        if lo is not None and hi is not None:
            return f"beta > {lo:.2f} and beta < {hi:.2f} (each one-sided 95%)"
        if lo is not None:
            return f"beta > {lo:.2f} (one-sided 95%); no upper bound below {top:.1f} from these data"
        if hi is not None:
            return f"beta < {hi:.2f} (one-sided 95%); white noise (beta = 0) not excluded"
        return f"no bound on beta in [0, {top:.1f}] from these data"

    def to_dict(self, include_curves: bool = False) -> dict[str, Any]:
        out = {
            "beta_mle": self.beta_mle,
            "beta_ci95": list(self.beta_ci95),
            "beta_ci68": list(self.beta_ci68),
            "ci95_open": list(self.ci95_open),
            "beta_median": self.beta_median,
            "beta_mean": self.beta_mean,
            "beta_cri95": list(self.beta_cri95),
            "beta_cri68": list(self.beta_cri68),
            "beta_lower95": self.beta_lower95,
            "beta_upper95": self.beta_upper95,
            "status": self.status,
            "nugget_mode": self.nugget_mode,
            "nugget_fraction_mle": self.nugget_fraction_mle,
            "n_obs": self.n_obs,
            "span_yr": self.span_yr,
            "runtime_sec": self.runtime_sec,
            "diagnostics": _to_builtin(self.diagnostics),
        }
        if include_curves:
            out["beta_grid"] = self.beta_grid.tolist()
            out["profile_loglik"] = self.profile_loglik.tolist()
            out["posterior"] = self.posterior.tolist()
        return out

    def summary(self) -> str:
        lo, hi = self.beta_ci95
        open_tag = "".join(["<" if self.ci95_open[0] else "", ">" if self.ci95_open[1] else ""])
        return (
            f"beta = {self.beta_mle:.2f} (MLE), 95% LR interval [{lo:.2f}, {hi:.2f}]{open_tag}; "
            f"posterior median {self.beta_median:.2f}, 95% CrI [{self.beta_cri95[0]:.2f}, "
            f"{self.beta_cri95[1]:.2f}]; status={self.status}; nugget={self.nugget_mode} "
            f"(white share at MLE {100 * self.nugget_fraction_mle:.0f}%); N={self.n_obs}, "
            f"{self.span_yr:.1f} yr; {self.bounds_statement()}"
        )


# --------------------------------------------------------------------------------------------
# Likelihood on the grid
# --------------------------------------------------------------------------------------------

def _trace_normalised_A(ws, beta: float) -> np.ndarray:
    """A(beta) = (U D U' + alias I) / s_ref, mean diagonal 1 (as in reml_bochner_gp)."""
    s_res = eval_psd(ws.grid.freqs, model="single", beta1=beta, f_ref_day=F_REF_DAY)
    d = np.concatenate([ws.grid.weights * s_res, ws.grid.weights * s_res])
    alias = 0.0
    if ws.grid.tail_freqs.size > 0:
        alias = float(np.sum(ws.grid.tail_weights * eval_psd(ws.grid.tail_freqs, "single", beta)))
    Us = ws.U * np.sqrt(d)[None, :]
    A = Us @ Us.T
    A[np.diag_indices(ws.m)] += alias
    return A / (np.trace(A) / ws.m)


def _spectral_pieces(A: np.ndarray, W: np.ndarray | None, z: np.ndarray):
    """Return (mu, w2, logdet_W) with V(f) = (1-f) A + f W  <=>  eigenvalues (1-f) mu + f."""
    if W is None:
        mu, E = linalg.eigh(A, check_finite=False)
        logdet_W = 0.0
    else:
        mu, E = linalg.eigh(A, W, check_finite=False)
        logdet_W = float(np.linalg.slogdet(W)[1])
    mu = np.maximum(mu, 0.0)
    w2 = np.square(E.T @ z)
    return mu, w2, logdet_W


def _ll_free(mu, w2, logdet_W, f, m):
    """REML log-likelihood with the scale profiled (equivalently integrated, Jeffreys)."""
    lam = (1.0 - f)[:, None] * mu[None, :] + f[:, None]
    q = np.sum(w2[None, :] / lam, axis=1)
    return -0.5 * (np.sum(np.log(lam), axis=1) + logdet_W) - 0.5 * m * np.log(q / m)


def _ll_known(mu, w2, logdet_W, s, sig2n):
    """Full REML log-likelihood V = s A + sig2n W (no scale profiled)."""
    lam = s[:, None] * mu[None, :] + sig2n
    return -0.5 * (np.sum(np.log(lam), axis=1) + logdet_W) - 0.5 * np.sum(w2[None, :] / lam, axis=1)


def _interval_from_profile(grid, prof, cut):
    """LR interval from a profile (max 0) on a grid; linear interpolation of the crossings."""
    ok = prof >= -cut / 2.0
    idx = np.flatnonzero(ok)
    i0, i1 = int(idx[0]), int(idx[-1])
    def cross(i_in, i_out):
        a, b = prof[i_in] + cut / 2.0, prof[i_out] + cut / 2.0
        return float(grid[i_in] + (grid[i_out] - grid[i_in]) * a / (a - b))
    lo = float(grid[0]) if i0 == 0 else cross(i0, i0 - 1)
    hi = float(grid[-1]) if i1 == grid.size - 1 else cross(i1, i1 + 1)
    return (lo, hi), (i0 == 0, i1 == grid.size - 1)


def _posterior_summaries(grid, logpost):
    p = np.exp(logpost - np.max(logpost))
    area = np.trapezoid(p, grid)
    p = p / area
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (p[1:] + p[:-1]) * np.diff(grid))])
    cdf = cdf / cdf[-1]
    q = lambda a: float(np.interp(a, cdf, grid))
    return p, float(np.trapezoid(p * grid, grid)), q(0.5), (q(0.025), q(0.975)), (q(0.15865), q(0.84135))


def _status(ci, open_):
    width = ci[1] - ci[0]
    if width <= RESOLVED_WIDTH and not any(open_):
        return "resolved"
    if width <= WEAK_WIDTH:
        return "weak"
    return "unresolved"


def _loo_t(ws, A, f_or_s, sig2n):
    """Robustly rescaled leave-one-out standardized residuals at the MLE.

    LOO residual of observation i under the REML model: (P y)_i / sqrt(P_ii sigma^2), with
    P = Q V^{-1} Q'. Outliers inflate the fitted white variance and shrink their own t values,
    so the t values are rescaled by their median (0.6745 under the model) before thresholding.
    """
    if sig2n is None:
        V = (1.0 - f_or_s) * A + f_or_s * np.eye(ws.m)
    else:
        V = f_or_s * A + sig2n * np.eye(ws.m)
    cho = linalg.cho_factor(V + 1e-12 * np.eye(ws.m), lower=True, check_finite=False)
    alpha = linalg.cho_solve(cho, ws.z, check_finite=False)
    sigma2 = float(ws.z @ alpha) / ws.m if sig2n is None else 1.0
    r = ws.Q @ alpha
    LQ = linalg.solve_triangular(cho[0], ws.Q.T, lower=True, check_finite=False)
    p_diag = np.maximum(np.sum(LQ * LQ, axis=0), 1e-15)
    t_abs = np.abs(r) / np.sqrt(sigma2 * p_diag)
    return t_abs / max(float(np.median(t_abs)) / 0.6745, 1e-12)


def _grid_fit(ws, grid_b, known, sig2n, n_nugget):
    """Exact evaluation of the profile and integrated likelihood of beta on the grid."""
    m = ws.m
    if known:
        z2 = float(ws.z @ ws.z) / m  # signal-variance grid relative to the data scale
        u_nodes = np.linspace(np.log(max(z2 * 1e-4, 1e-12)), np.log(max(z2 * 1e2, 10.0 * sig2n)), n_nugget)
        nodes = np.exp(u_nodes)
    else:
        u_nodes = np.linspace(special.logit(F_MIN), special.logit(F_MAX), n_nugget)
        nodes = special.expit(u_nodes)
    du = u_nodes[1] - u_nodes[0]
    prof = np.empty(grid_b.size)
    logmarg = np.empty(grid_b.size)
    argn = np.empty(grid_b.size)
    for i, b in enumerate(grid_b):
        A = _trace_normalised_A(ws, float(b))
        mu, w2, ldW = _spectral_pieces(A, None, ws.z)
        if known:
            ll = _ll_known(mu, w2, ldW, nodes, sig2n)
            fun = lambda u: -float(_ll_known(mu, w2, ldW, np.array([np.exp(u)]), sig2n)[0])
            logmarg[i] = float(special.logsumexp(ll) + np.log(du))  # log-uniform prior on s
        else:
            ll = _ll_free(mu, w2, ldW, nodes, m)
            fun = lambda u: -float(_ll_free(mu, w2, ldW, np.array([special.expit(u)]), m)[0])
            # flat prior on f: df = f (1 - f) du
            logmarg[i] = float(special.logsumexp(ll + np.log(nodes * (1.0 - nodes))) + np.log(du))
        j = int(np.argmax(ll))
        lo_u, hi_u = u_nodes[max(j - 1, 0)], u_nodes[min(j + 1, u_nodes.size - 1)]
        best_u, best = u_nodes[j], float(ll[j])
        if hi_u > lo_u:
            r = optimize.minimize_scalar(fun, bounds=(lo_u, hi_u), method="bounded", options={"xatol": 1e-4})
            if -r.fun > best:
                best_u, best = float(r.x), float(-r.fun)
        prof[i] = best
        argn[i] = np.exp(best_u) if known else special.expit(best_u)
    return prof, logmarg, argn


def estimate_beta(
    times: np.ndarray,
    y: np.ndarray,
    *,
    harmonics: int = 2,
    period: float = DAYS_PER_YEAR,
    include_trend: bool = True,
    covariates: np.ndarray | None = None,
    nugget_sd: float | None = None,
    robust: bool = False,
    reject_threshold: float = 3.5,
    beta_grid: np.ndarray | None = None,
    n_nugget: int = 161,
    f_cut_day: float = 0.5,
    max_resolved_modes: int | None = None,
) -> BetaEstimate:
    """Estimate the single-slope spectral exponent beta of an irregularly sampled series.

    Model: y = X b + x(t) + e, with X = [1, trend, seasonal harmonics, covariates] removed by
    REML contrasts, x an intrinsic Gaussian process with PSD proportional to f^-beta (Bochner
    representation at the actual sample times, high-frequency tail above the resolved band
    folded into white aliasing variance), and e white noise (the nugget).

    Parameters
    ----------
    times, y : arrays of length N
        Sample times in days and values (log-transform concentrations first).
    nugget_sd : float, optional
        Known SD of ALL white variance in y (units of y), used instead of estimating the nugget,
        which is what limits the precision of beta on monthly records. The power law is assumed
        to end at `f_cut_day` (default 0.5 per day), so `nugget_sd` must include natural
        variability faster than that (diel cycles, storm flashes) as well as lab error. A
        lab-replicate SD alone is not enough: in validation, omitting sub-daily variability
        gave 95% coverage of 70-85% and beta biased low at beta 0.8-1.0. Use it only when that
        variance is known independently (e.g. from a high-frequency sensor), or set `f_cut_day`
        to the true bandwidth. See docs/fgta_scaling_beta.md.
    robust : bool
        Outlier rejection: observations whose robustly rescaled leave-one-out |t| exceeds
        `reject_threshold` at the MLE are removed and the fit is repeated (up to 4 passes).
        Rejected indices (into the time-sorted series) are in diagnostics["rejected_index"].
    beta_grid : array, optional
        Grid of beta values (default 0.00, 0.05, ..., 2.90).
    n_nugget : int
        Number of nugget nodes (free nugget: logit-spaced fraction; known nugget: log-spaced
        signal variance). The profile over the nugget is refined continuously at every beta.
    max_resolved_modes : int, optional
        Resolved Bochner modes. Default scales with N (520 for N <= 200, up to 1400), which keeps
        the resolved band at about 2.5 x the median Nyquist frequency on 30-yr monthly records
        (audit F5).

    Returns
    -------
    BetaEstimate
    """
    t0 = time.perf_counter()
    t, vals, cov = prepare_series(times, y, covariates)
    if nugget_sd is not None and not (np.isfinite(nugget_sd) and nugget_sd > 0.0):
        raise ValueError("nugget_sd must be positive and finite")
    grid_b = DEFAULT_BETA_GRID if beta_grid is None else np.sort(np.asarray(beta_grid, dtype=np.float64))
    if grid_b.size < 5 or grid_b[0] < 0.0 or grid_b[-1] > 2.95:
        raise ValueError("beta_grid must have >= 5 points within [0, 2.95]")
    known = nugget_sd is not None
    sig2n = float(nugget_sd) ** 2 if known else None

    keep = np.ones(t.size, dtype=bool)
    for pass_idx in range(5 if robust else 1):
        tk, yk = t[keep], vals[keep]
        ck = None if cov is None else cov[keep]
        mrm = max_resolved_modes if max_resolved_modes is not None else int(np.clip(2.6 * tk.size + 150, 520, 1400))
        ws = _build_workspace(tk, yk, harmonics=harmonics, period=period, include_trend=include_trend,
                              covariates=ck, f_cut_day=f_cut_day, max_resolved_modes=mrm)
        prof, logmarg, argn = _grid_fit(ws, grid_b, known, sig2n, n_nugget)
        i_max = int(np.argmax(prof))
        if not robust or pass_idx == 4:
            break
        tt = _loo_t(ws, _trace_normalised_A(ws, float(grid_b[i_max])), float(argn[i_max]), sig2n)
        bad = tt > reject_threshold
        if not np.any(bad) or keep.sum() - bad.sum() < 12:
            break
        idx = np.flatnonzero(keep)
        keep[idx[bad]] = False
    m = ws.m

    # Refine the MLE between grid points with a parabola through the top three profile values
    beta_mle = float(grid_b[i_max])
    if 0 < i_max < grid_b.size - 1:
        x3 = grid_b[i_max - 1:i_max + 2]
        y3 = prof[i_max - 1:i_max + 2]
        c = np.polyfit(x3, y3, 2)
        if c[0] < 0:
            beta_mle = float(np.clip(-c[1] / (2 * c[0]), x3[0], x3[2]))
    l_max = float(np.max(prof))
    prof_n = prof - l_max
    ci95, open95 = _interval_from_profile(grid_b, prof_n, CHI2_1_95)
    ci68, _ = _interval_from_profile(grid_b, prof_n, CHI2_1_68)
    ci90, open90 = _interval_from_profile(grid_b, prof_n, CHI2_1_90)
    post, mean, median, cri95, cri68 = _posterior_summaries(grid_b, logmarg)

    if known:
        s_hat = float(argn[i_max])
        nug_frac = sig2n / (s_hat + sig2n)
    else:
        nug_frac = float(argn[i_max])
    span_yr = float(t[-1] - t[0]) / float(period)
    diagnostics = {
        "n_contrasts": int(m),
        "n_bochner_nodes": int(ws.grid.freqs.size),
        "f_split_over_f_nyq": float(ws.grid.f_split * 2.0 * ws.grid.dt_med_days),
        "profile_drop_at_bounds": [float(prof_n[0]), float(prof_n[-1])],
        "n_rejected": int((~keep).sum()) if robust else None,
        "rejected_index": np.flatnonzero(~keep).tolist() if robust else None,
    }
    if known:
        diagnostics["signal_var_mle"] = float(argn[i_max])
        diagnostics["nugget_sd"] = float(nugget_sd)
    return BetaEstimate(
        beta_mle=beta_mle,
        beta_ci95=ci95,
        beta_ci68=ci68,
        ci95_open=open95,
        beta_median=median,
        beta_mean=mean,
        beta_cri95=cri95,
        beta_cri68=cri68,
        status=_status(ci95, open95),
        nugget_mode="known" if known else "free",
        nugget_fraction_mle=float(nug_frac),
        n_obs=int(keep.sum()),
        span_yr=span_yr,
        runtime_sec=float(time.perf_counter() - t0),
        beta_grid=grid_b.copy(),
        profile_loglik=prof_n,
        posterior=post,
        log_marginal=logmarg - float(np.max(logmarg)),
        beta_lower95=None if open90[0] else ci90[0],
        beta_upper95=None if open90[1] else ci90[1],
        diagnostics=diagnostics,
    )
