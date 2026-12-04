"""Decoupled roughness-generalized Box-Cox intrinsic variogram, GL rules, and nugget utilities."""

from __future__ import annotations

from dataclasses import dataclass
import warnings
import numpy as np
from scipy import special

# Amendment A10: alpha_min = 0.75 keeps the 30-day crossover residual <= 7% at tau0 = 1 d,
# eliminating multi-year slope distortion and (beta, alpha_f, f) confounding on monthly records.
DEFAULT_MIN_ALPHA = 0.75
DEFAULT_EPS_ALPHA = 0.05
# Exact corner of max(0.75, beta - 1 + 0.05) = max(0.75, beta - 0.95)
ALPHA_F_CORNER_BETA = 1.0 + DEFAULT_MIN_ALPHA - DEFAULT_EPS_ALPHA  # 1.70
# Amendment A14: default nugget prior f ~ Beta(0.5, 1.5) (prior mean 0.25)
DEFAULT_A_F = 0.5
DEFAULT_B_F = 1.5


def alpha_f_lower_bound(
    beta: float,
    min_alpha: float = DEFAULT_MIN_ALPHA,
    eps: float = DEFAULT_EPS_ALPHA,
) -> float:
    """Provably strict CND lower bound on short-scale roughness alpha_f for a given beta.

    With v5.3 defaults (min_alpha=0.75, eps=0.05), alpha_lo(beta) = max(0.75, beta - 0.95),
    which has an exact piecewise-linear corner at beta = 1.70.
    """
    lo = max(min_alpha, (beta - 1.0) + eps)
    if lo > 2.0 + 1e-12:
        raise ValueError(
            f"No feasible alpha_f <= 2.0 for beta={beta:.4f} with eps={eps:.4f} (alpha_lo={lo:.4f})"
        )
    return min(float(lo), 2.0)


def alpha_f_from_eta(
    eta: float,
    beta: float,
    min_alpha: float = DEFAULT_MIN_ALPHA,
    eps: float = DEFAULT_EPS_ALPHA,
) -> float:
    """Smooth unconstrained-to-feasible map eta in R -> alpha_f in [alpha_lo(beta), 2.0]."""
    lo = alpha_f_lower_bound(beta, min_alpha=min_alpha, eps=eps)
    return float(lo + (2.0 - lo) * special.expit(eta))


def eta_from_alpha_f(
    alpha_f: float,
    beta: float,
    min_alpha: float = DEFAULT_MIN_ALPHA,
    eps: float = DEFAULT_EPS_ALPHA,
) -> float:
    """Inverse map alpha_f in (alpha_lo(beta), 2.0) -> eta in R (clipped safely from bounds)."""
    lo = alpha_f_lower_bound(beta, min_alpha=min_alpha, eps=eps)
    span = max(2.0 - lo, 1e-12)
    u = float(np.clip((alpha_f - lo) / span, 1e-6, 1.0 - 1e-6))
    return float(special.logit(u))


def gl_alpha_f_rule(
    beta: float,
    n_nodes: int = 7,
    min_alpha: float = DEFAULT_MIN_ALPHA,
    eps: float = DEFAULT_EPS_ALPHA,
    mode: float | None = None,
    half_width: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Legendre nodes and normalized weights for Uniform(alpha_lo(beta), 2.0).

    Because the conditional prior density is 1 / (2 - alpha_lo), it cancels the affine
    Jacobian (2 - alpha_lo) / 2, yielding exact normalized weights summing to 1.0.

    If both `mode` and `half_width` are provided, builds a non-overlapping mode-centered
    split Gauss-Legendre rule (per limitation L2 for narrow large-N burst posteriors).
    """
    lo = alpha_f_lower_bound(beta, min_alpha=min_alpha, eps=eps)
    hi = 2.0
    total_span = hi - lo
    if total_span <= 1e-10:
        return np.array([0.5 * (lo + hi)], dtype=np.float64), np.array([1.0], dtype=np.float64)

    u_gl, w_gl = np.polynomial.legendre.leggauss(n_nodes)

    if mode is None or half_width is None or half_width <= 0.0:
        nodes = 0.5 * (lo + hi) + 0.5 * total_span * u_gl
        weights = 0.5 * w_gl
        return nodes.astype(np.float64), weights.astype(np.float64)

    # Clip the mode-centred window into [lo, hi]. The mode usually comes from the MAP at a
    # different beta, so it can lie outside this beta's feasible range; without clipping, the
    # window inverts (c_hi < c_lo) and GL nodes fall below alpha_lo (outside the CND domain).
    c_lo = min(max(lo, float(mode) - float(half_width)), hi)
    c_hi = max(min(hi, float(mode) + float(half_width)), lo)
    if c_hi - c_lo <= 1e-4 * total_span:
        nodes = 0.5 * (lo + hi) + 0.5 * total_span * u_gl
        weights = 0.5 * w_gl
        return nodes.astype(np.float64), weights.astype(np.float64)
    subintervals: list[tuple[float, float]] = []
    if c_lo - lo > 1e-4 * total_span:
        subintervals.append((lo, c_lo))
    else:
        c_lo = lo
    if hi - c_hi > 1e-4 * total_span:
        subintervals.append((c_lo, c_hi))
        subintervals.append((c_hi, hi))
    else:
        subintervals.append((c_lo, hi))

    all_nodes: list[np.ndarray] = []
    all_weights: list[np.ndarray] = []
    for a, b in subintervals:
        span = b - a
        if span <= 1e-12:
            continue
        all_nodes.append(0.5 * (a + b) + 0.5 * span * u_gl)
        all_weights.append(0.5 * w_gl * (span / total_span))

    nodes_arr = np.concatenate(all_nodes).astype(np.float64)
    weights_arr = np.concatenate(all_weights).astype(np.float64)
    weights_arr /= np.sum(weights_arr)
    return nodes_arr, weights_arr


@dataclass(frozen=True)
class LagCache:
    """Precomputed upper-triangle log-lags (and optional unique-lag index) for fast variograms.

    Avoids repeating O(N^2) `np.power` calls across hundreds/thousands of quadrature nodes
    while matching `boxcox_variogram(pairwise_lags(times), ...)` to machine precision (~1e-14).
    """

    n: int
    tri_i: np.ndarray
    tri_j: np.ndarray
    pos_mask: np.ndarray
    log_vals: np.ndarray  # log(lag) for unique positive lags if compressed, else all positive upper-tri lags
    inv_idx: np.ndarray | None  # if not None, maps unique positive values back to positive upper-tri entries


def build_lag_cache(times: np.ndarray) -> LagCache:
    """Build a `LagCache` for repeated exact `boxcox_variogram` evaluations on fixed `times`."""
    t = np.asarray(times, dtype=np.float64)
    if t.ndim != 1:
        raise ValueError("times must be 1D")
    n = int(t.size)
    tri_i, tri_j = np.triu_indices(n, k=1)
    lags_tri = np.abs(t[tri_i] - t[tri_j])
    pos_mask = lags_tri > 0.0
    pos_lags = lags_tri[pos_mask]
    # Use unique-lag compression when lags have substantial regularity (e.g. monthly/burst masks)
    if pos_lags.size >= 4000:
        u_vals, inv_idx = np.unique(pos_lags, return_inverse=True)
        if u_vals.size <= int(0.45 * pos_lags.size):
            return LagCache(
                n=n,
                tri_i=tri_i,
                tri_j=tri_j,
                pos_mask=pos_mask,
                log_vals=np.log(u_vals),
                inv_idx=inv_idx,
            )
    return LagCache(
        n=n,
        tri_i=tri_i,
        tri_j=tri_j,
        pos_mask=pos_mask,
        log_vals=np.log(pos_lags),
        inv_idx=None,
    )


def boxcox_variogram(
    delta: np.ndarray | float | LagCache,
    beta: float,
    alpha_f: float,
    tau0: float = 1.0,
) -> np.ndarray:
    """Evaluate the decoupled Box-Cox intrinsic semi-variogram.

    gamma(Delta; beta, alpha_f, tau0) =
        ((1 + (Delta / tau0)^alpha_f)^((beta - 1) / alpha_f) - 1) / (beta - 1)
    with smooth limit (1 / alpha_f) * ln(1 + (Delta / tau0)^alpha_f) at beta = 1.

    Provably strictly CND on R for beta in (0, 3) and alpha_f in (max(0, beta - 1), 2.0].
    Accepts a `LagCache` for 7x-25x faster repeated evaluations on fixed sampling times.
    """
    if not (0.0 < beta < 3.0):
        raise ValueError(f"beta must lie in (0, 3), got {beta}")
    if not (0.0 < alpha_f <= 2.0):
        raise ValueError(f"alpha_f must lie in (0, 2], got {alpha_f}")
    if beta - 1.0 > alpha_f + 1e-12:
        raise ValueError(
            f"Outside provably CND domain: beta - 1 = {beta - 1.0:.4f} > alpha_f = {alpha_f:.4f}"
        )
    if tau0 <= 0.0:
        raise ValueError(f"tau0 must be positive, got {tau0}")

    d = beta - 1.0
    if isinstance(delta, LagCache):
        log_scaled = delta.log_vals if tau0 == 1.0 else (delta.log_vals - np.log(tau0))
        u_vals = np.log1p(np.exp(alpha_f * log_scaled)) / alpha_f
        if abs(d) < 1e-8:
            du = d * u_vals
            g_vals = u_vals * (1.0 + 0.5 * du + (du * du) / 6.0)
        else:
            g_vals = np.expm1(d * u_vals) / d
        pos_g = g_vals if delta.inv_idx is None else g_vals[delta.inv_idx]
        G = np.zeros((delta.n, delta.n), dtype=np.float64)
        if np.all(delta.pos_mask):
            G[delta.tri_i, delta.tri_j] = pos_g
            G[delta.tri_j, delta.tri_i] = pos_g
        else:
            ti = delta.tri_i[delta.pos_mask]
            tj = delta.tri_j[delta.pos_mask]
            G[ti, tj] = pos_g
            G[tj, ti] = pos_g
        return G

    scaled = np.abs(np.asarray(delta, dtype=np.float64)) / tau0
    u = np.log1p(np.power(scaled, alpha_f)) / alpha_f
    if abs(d) < 1e-8:
        du = d * u
        return u * (1.0 + 0.5 * du + (du * du) / 6.0)
    return np.expm1(d * u) / d


def pairwise_lags(times: np.ndarray) -> np.ndarray:
    """Compute symmetric pairwise absolute time lag matrix |t_i - t_j|."""
    t = np.asarray(times, dtype=np.float64)
    if t.ndim != 1:
        raise ValueError("times must be 1D")
    return np.abs(t[:, None] - t[None, :])


def nugget_rho_from_zeta(
    zeta: float,
    beta: float,
    alpha_f: float,
    tau0: float = 1.0,
    delta_ref: float = 30.0,
) -> float:
    """Convert logit nugget fraction zeta = logit(f) at fixed physical lag delta_ref to rho."""
    gamma_ref = float(boxcox_variogram(delta_ref, beta=beta, alpha_f=alpha_f, tau0=tau0))
    return float(np.exp(zeta) * gamma_ref)


def log_physical_ref_scale_sq(
    zeta: float,
    beta: float,
    alpha_f: float,
    tau0: float = 1.0,
    delta_ref: float = 30.0,
) -> float:
    """Log physical semivariogram scale s_ref^2(psi) = gamma(delta_ref) + rho = gamma(delta_ref)/(1-f).

    Overflow-safe for arbitrary zeta via logaddexp(0, zeta) (Amendment A9).
    """
    gamma_ref = float(boxcox_variogram(delta_ref, beta=beta, alpha_f=alpha_f, tau0=tau0))
    return float(np.log(gamma_ref) + np.logaddexp(0.0, zeta))


def physical_ref_scale_sq(
    zeta: float,
    beta: float,
    alpha_f: float,
    tau0: float = 1.0,
    delta_ref: float = 30.0,
) -> float:
    """Physical 30-day semivariogram scale s_ref^2(psi) = gamma(delta_ref) + rho (Amendment A9)."""
    return float(np.exp(log_physical_ref_scale_sq(zeta, beta, alpha_f, tau0=tau0, delta_ref=delta_ref)))


def warn_if_delta_ref_extrapolated(
    times: np.ndarray,
    delta_ref: float,
    min_ratio: float = 0.5,
) -> float:
    """Warn if delta_ref < 0.5 * delta_min (extrapolating nugget anchor below shortest lag, A16).

    Returns the shortest positive lag delta_min (or inf if fewer than 2 distinct timestamps).
    """
    uniq = np.unique(np.asarray(times, dtype=np.float64))
    if uniq.size < 2:
        return float(np.inf)
    delta_min = float(np.min(np.diff(uniq)))
    if delta_ref < min_ratio * delta_min:
        warnings.warn(
            f"delta_ref={delta_ref:.3g} is smaller than {min_ratio:.2g} * delta_min "
            f"(delta_min={delta_min:.3g}); the nugget anchor extrapolates below the record's "
            "shortest observed lag. Consider setting delta_ref near a resolved physical lag.",
            RuntimeWarning,
            stacklevel=3,
        )
    return delta_min


def default_tau0(
    times: np.ndarray,
    max_tau0: float = 1.0,
    min_lag_fraction: float = 0.25,
    quantile: float = 0.05,
    min_floor: float = 1e-6,
) -> float:
    """Geometry-aware default short-scale crossover tau0 (Amendment A18).

    Returns ``min(max_tau0, min_lag_fraction * delta_q05)`` where ``delta_q05`` is the
    5th percentile of strictly positive consecutive inter-sample lags. Using the 5th
    percentile rather than the raw minimum makes ``tau0`` immune to isolated replicate
    grab-sample pairs or burst-boundary intersections, while keeping ``tau0 = 1.0`` day
    on monthly/weekly records and moving the rollover 4x below the burst cadence on
    daily or sub-daily bursts.
    """
    uniq = np.unique(np.asarray(times, dtype=np.float64))
    if uniq.size < 2:
        return float(max_tau0)
    diffs = np.diff(uniq)
    pos = diffs[diffs > 0.0]
    if pos.size == 0:
        return float(max_tau0)
    delta_q = float(np.quantile(pos, quantile, method="lower"))
    return float(max(min(float(max_tau0), float(min_lag_fraction) * delta_q), float(min_floor)))


def default_tau0_grid(
    times: np.ndarray,
    trigger_lag: float = 4.0,
    min_tau0: float = 0.01,
    max_tau0: float = 2.0,
    n_points: int = 6,
    quantile: float = 0.05,
    min_floor: float = 1e-6,
) -> tuple[float, ...]:
    """Conditional log-uniform prior support for tau0 on high-frequency records (Amendments A18–A19).

    - When the 5th percentile of strictly positive inter-sample lags ``delta_q05 >= trigger_lag``
      (monthly, irregular-monthly, weekly records), ``tau0`` is unresolved below the sampling
      cadence and returns the single fixed point ``(1.0,)`` (zero extra compute).
    - When ``delta_q05 < trigger_lag`` (daily or sub-daily bursts), the burst resolves ``tau0``
      directly; returns ``n_points`` log-uniformly spaced knots over
      ``[max(min_floor, min(min_tau0, 0.05 * delta_q05)), max_tau0]`` so Bayesian inference
      covers both smooth rollover processes (tau0 ~ 1 d) and near-pure power-law fBm (tau0 -> 0)
      without truncating the short-scale crossover.
    """
    uniq = np.unique(np.asarray(times, dtype=np.float64))
    if uniq.size < 2:
        return (1.0,)
    diffs = np.diff(uniq)
    pos = diffs[diffs > 0.0]
    if pos.size == 0:
        return (1.0,)
    delta_q = float(np.quantile(pos, quantile, method="lower"))
    if delta_q >= float(trigger_lag):
        return (1.0,)
    lo = max(float(min_floor), min(float(min_tau0), 0.05 * delta_q))
    hi = max(float(max_tau0), lo * 4.0)
    n_pts = max(2, int(n_points))
    return tuple(float(x) for x in np.geomspace(lo, hi, n_pts))


def log_prior_zeta_beta(
    zeta: float,
    a_f: float = DEFAULT_A_F,
    b_f: float = DEFAULT_B_F,
) -> float:
    """Log prior density on zeta = logit(f) induced by f ~ Beta(a_f, b_f) including Jacobian f(1-f).

    pi_zeta(zeta) proportional to f^(a_f) * (1 - f)^(b_f), avoiding boundary singularities.
    Default (Amendment A14): Beta(0.5, 1.5), prior mean 0.25.
    """
    log_f = -np.logaddexp(0.0, -zeta)
    log_1mf = -np.logaddexp(0.0, zeta)
    return float(a_f * log_f + b_f * log_1mf)
