"""Bounded causal Gamma/Erlang transit-time transfer operator and uniform quadrature rules.

Implements the bounded causal transfer operator H_psi = gamma * H_bar(mu_tau, k) specified in
docs/stage2_interferometer_design_note.md §2.1-§2.2:
- Strictly bounded step breakthrough in [0, 1] (no t^(Delta d) divergence).
- Exact contrast-space invariance on continuous linear ramps.
- Uniform-midpoint L-node causal quadrature guaranteeing machine-precision PSD cross-variograms
  on arbitrary asynchronous irregular grids with O(L) auto-block assembly.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy import special


@dataclass(frozen=True)
class CausalQuadratureRule:
    """Discrete uniform-midpoint causal quadrature rule for normalized Gamma/Erlang TTD.

    Attributes
    ----------
    mu_tau : float
        Mean transit-time lag in days (>= 0).
    shape_k : float
        Gamma/Erlang dispersion shape parameter (> 0; default 2.0).
    lags : (L,) ndarray
        Quadrature lag nodes tau_l >= 0 in days.
    weights : (L,) ndarray
        Strictly positive normalized weights summing to 1.0.
    delta_tau : float
        Uniform spacing between consecutive nodes (0.0 for zero-lag L=1 rule).
    autocorr_weights : (L,) ndarray
        Exact discrete autocorrelation a[d] = sum_{l - m = d} w_l w_m for d = 0..L-1,
        satisfying a[0] + 2 * sum(a[1:]) == 1.0 identically.
    is_zero_lag : bool
        True when mu_tau == 0 (exact Dirac delta limit, L = 1).
    """

    mu_tau: float
    shape_k: float
    lags: np.ndarray
    weights: np.ndarray
    delta_tau: float
    autocorr_weights: np.ndarray
    is_zero_lag: bool


def causal_quadrature_rule(
    mu_tau: float,
    shape_k: float = 2.0,
    n_nodes: int = 16,
    tail_sigmas: float = 6.0,
) -> CausalQuadratureRule:
    """Build exact positive-weight uniform-midpoint causal quadrature rule for Gamma(k, mu_tau/k).

    Because nodes are uniformly spaced tau_l = (l + 0.5) * delta_tau with w_l > 0, sum(w_l) = 1:
    1. Any filtered intrinsic covariance block is algebraically identical to W^T (-Gamma_U) W
       on the augmented timestamp vector [t_R; t_Y - tau_1; ...; t_Y - tau_L], guaranteeing
       strict PSD to machine precision on any asynchronous grid for all (beta, alpha_f) in D_CND.
    2. Pairwise lag differences tau_l - tau_m = d * delta_tau take only L unique non-negative
       values, reducing filtered auto-variogram evaluation from O(L^2) to O(L).
    """
    mu = float(mu_tau)
    k = float(shape_k)
    L = int(n_nodes)
    if mu < 0.0:
        raise ValueError(f"mu_tau must be non-negative, got {mu}")
    if k <= 0.0:
        raise ValueError(f"shape_k must be positive, got {k}")
    if L < 1:
        raise ValueError(f"n_nodes must be >= 1, got {L}")

    if mu <= 1e-12:
        lags = np.array([0.0], dtype=np.float64)
        weights = np.array([1.0], dtype=np.float64)
        ac = np.array([1.0], dtype=np.float64)
        return CausalQuadratureRule(
            mu_tau=0.0,
            shape_k=k,
            lags=lags,
            weights=weights,
            delta_tau=0.0,
            autocorr_weights=ac,
            is_zero_lag=True,
        )

    sigma_tau = mu / np.sqrt(k)
    tau_max = mu + float(tail_sigmas) * sigma_tau
    delta_tau = tau_max / float(L)
    lags = (np.arange(L, dtype=np.float64) + 0.5) * delta_tau

    # Numerically stable normalized Gamma density on midpoint nodes
    log_w = (k - 1.0) * np.log(lags) - (k / mu) * lags
    log_w -= np.max(log_w)
    w = np.exp(log_w)
    w_sum = float(np.sum(w))
    if not np.isfinite(w_sum) or w_sum <= 0.0:
        raise ValueError(f"Degenerate quadrature weights for mu_tau={mu}, shape_k={k}")
    weights = (w / w_sum).astype(np.float64)

    # Exact discrete autocorrelation for d = 0..L-1
    full_ac = np.correlate(weights, weights, mode="full")
    ac = np.ascontiguousarray(full_ac[L - 1 :], dtype=np.float64)
    return CausalQuadratureRule(
        mu_tau=mu,
        shape_k=k,
        lags=lags,
        weights=weights,
        delta_tau=float(delta_tau),
        autocorr_weights=ac,
        is_zero_lag=False,
    )


def apply_transfer_step(
    times: np.ndarray,
    t0: float,
    mu_tau: float,
    shape_k: float = 2.0,
) -> np.ndarray:
    """Apply unit-gain causal Gamma/Erlang operator to a step function I(t >= t0).

    Returns exact bounded hydrological breakthrough curve:
        (H_bar s_step)(t; t0) = P(k, k * max(t - t0, 0) / mu_tau) in [0, 1],
    converging uniformly to I(t >= t0) as mu_tau -> 0+.
    """
    t = np.asarray(times, dtype=np.float64)
    mu = float(mu_tau)
    k = float(shape_k)
    if mu < 0.0 or k <= 0.0:
        raise ValueError(f"Invalid transfer parameters mu_tau={mu}, shape_k={k}")
    if mu <= 1e-12:
        return (t >= float(t0)).astype(np.float64)

    u = np.maximum(t - float(t0), 0.0)
    out = np.zeros_like(t, dtype=np.float64)
    pos = u > 0.0
    if np.any(pos):
        out[pos] = special.gammainc(k, (k / mu) * u[pos])
    return out


def apply_transfer_ramp(
    times: np.ndarray,
    t_ref: float,
    span: float,
    mu_tau: float,
    shape_k: float = 2.0,
    t_start: float | None = None,
) -> np.ndarray:
    """Apply unit-gain causal Gamma/Erlang operator to a linear or truncated ramp.

    Parameters
    ----------
    times : (N,) array
        Evaluation timestamps.
    t_ref : float
        Reference origin for continuous ramp (t - t_ref) / span.
    span : float
        Time normalization span (> 0).
    mu_tau : float
        Mean transit lag (>= 0).
    shape_k : float
        Gamma dispersion shape (> 0).
    t_start : float, optional
        If None, evaluates continuous ramp (t - mu_tau - t_ref) / span (whose -mu_tau/span
        constant offset is annihilated identically by any zero-sum contrast Q_0^T).
        If provided, evaluates exact convolved truncated ramp (t - t_start)_+ / span:
            [u * P(k, k*u/mu_tau) - mu_tau * P(k + 1, k*u/mu_tau)] / span.
    """
    t = np.asarray(times, dtype=np.float64)
    mu = float(mu_tau)
    k = float(shape_k)
    sp = float(span)
    if mu < 0.0 or k <= 0.0 or sp <= 0.0:
        raise ValueError(f"Invalid parameters mu_tau={mu}, shape_k={k}, span={sp}")

    if t_start is None:
        return (t - mu - float(t_ref)) / sp

    u = np.maximum(t - float(t_start), 0.0)
    if mu <= 1e-12:
        return u / sp

    out = np.zeros_like(t, dtype=np.float64)
    pos = u > 0.0
    if np.any(pos):
        x = (k / mu) * u[pos]
        out[pos] = (u[pos] * special.gammainc(k, x) - mu * special.gammainc(k + 1.0, x)) / sp
    return out
