"""Decoupled roughness-generalized Box-Cox intrinsic variogram, GL rules, and nugget utilities."""

from __future__ import annotations

import numpy as np
from scipy import special

DEFAULT_MIN_ALPHA = 0.25
DEFAULT_EPS_ALPHA = 0.05
# Exact corner of max(0.25, beta - 1 + 0.05) = max(0.25, beta - 0.95)
ALPHA_F_CORNER_BETA = 1.0 + DEFAULT_MIN_ALPHA - DEFAULT_EPS_ALPHA  # 1.20


def alpha_f_lower_bound(
    beta: float,
    min_alpha: float = DEFAULT_MIN_ALPHA,
    eps: float = DEFAULT_EPS_ALPHA,
) -> float:
    """Provably strict CND lower bound on short-scale roughness alpha_f for a given beta.

    With defaults (min_alpha=0.25, eps=0.05), alpha_lo(beta) = max(0.25, beta - 0.95),
    which has an exact piecewise-linear corner at beta = 1.20.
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


def boxcox_variogram(
    delta: np.ndarray | float,
    beta: float,
    alpha_f: float,
    tau0: float = 1.0,
) -> np.ndarray:
    """Evaluate the decoupled Box-Cox intrinsic semi-variogram.

    gamma(Delta; beta, alpha_f, tau0) =
        ((1 + (Delta / tau0)^alpha_f)^((beta - 1) / alpha_f) - 1) / (beta - 1)
    with smooth limit (1 / alpha_f) * ln(1 + (Delta / tau0)^alpha_f) at beta = 1.

    Provably strictly CND on R for beta in (0, 3) and alpha_f in (max(0, beta - 1), 2.0].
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

    scaled = np.abs(np.asarray(delta, dtype=np.float64)) / tau0
    u = np.log1p(np.power(scaled, alpha_f)) / alpha_f
    d = beta - 1.0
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


def log_prior_zeta_beta(zeta: float, a_f: float = 1.0, b_f: float = 1.0) -> float:
    """Log prior density on zeta = logit(f) induced by f ~ Beta(a_f, b_f) including Jacobian f(1-f).

    pi_zeta(zeta) proportional to f^(a_f) * (1 - f)^(b_f), avoiding boundary singularities.
    """
    log_f = -np.logaddexp(0.0, -zeta)
    log_1mf = -np.logaddexp(0.0, zeta)
    return float(a_f * log_f + b_f * log_1mf)
