"""Continuous power-law / bilinear PSD models and Bochner-Schoenberg quadrature grids."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy import special

from .types import DAYS_PER_YEAR

F_REF_DAY = 1.0 / DAYS_PER_YEAR
DEFAULT_CONVEX_KAPPA = 4.0


@dataclass(frozen=True)
class BochnerQuadratureGrid:
    """Adaptive frequency-domain quadrature grid for Bochner semi-variogram integrals."""

    freqs: np.ndarray  # resolved frequencies in day^-1, shape (K,)
    weights: np.ndarray  # quadrature weights in day^-1, shape (K,)
    tail_freqs: np.ndarray  # unresolved high-frequency tail [f_split, f_cut] in day^-1
    tail_weights: np.ndarray  # quadrature weights for aliasing tail in day^-1
    f_low: float
    f_0: float
    f_split: float
    f_cut: float
    span_days: float
    dt_med_days: float


def _log_psd_and_log_derivs(
    freqs_day: np.ndarray,
    model: str,
    beta1: float,
    beta2: float | None = None,
    f_break_day: float | None = None,
    kappa: float = DEFAULT_CONVEX_KAPPA,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Evaluate unnormalized log S(f) and exact derivatives d(log S)/d(theta)."""
    f = np.asarray(freqs_day, dtype=np.float64)
    if np.any(f <= 0.0):
        raise ValueError("Frequencies must be strictly positive")

    if model == "single":
        ln_f = np.log(f)
        log_s = -float(beta1) * ln_f
        return log_s, {"beta1": -ln_f}

    if beta2 is None or f_break_day is None or f_break_day <= 0.0:
        raise ValueError(f"model={model!r} requires finite beta2 and positive f_break_day")

    b1 = float(beta1)
    b2 = float(beta2)
    x = np.log(f) - np.log(float(f_break_day))

    if model == "convex":
        k = float(kappa)
        kx = k * x
        # softplus(kx)/k = log(1 + exp(kx))/k, computed safely via logaddexp
        phi = np.logaddexp(0.0, kx) / k
        phi_neg = np.logaddexp(0.0, -kx) / k
        sig = special.expit(kx)
        log_s = -b1 * x - (b2 - b1) * phi
        derivs = {
            "beta1": phi_neg,
            "beta2": -phi,
            "log_fb": b1 + (b2 - b1) * sig,
        }
        return log_s, derivs

    if model == "concave":
        # Exact additive superposition: 0.5 * ((f/fb)^(-b1) + (f/fb)^(-b2))
        a1 = -b1 * x
        a2 = -b2 * x
        log_s = np.logaddexp(a1, a2) - np.log(2.0)
        w1 = special.expit(a1 - a2)
        w2 = 1.0 - w1
        derivs = {
            "beta1": -w1 * x,
            "beta2": -w2 * x,
            "log_fb": w1 * b1 + w2 * b2,
        }
        return log_s, derivs

    raise ValueError(f"Unknown PSD model {model!r}; expected 'single', 'convex', or 'concave'")


def eval_psd(
    freqs_day: np.ndarray,
    model: str,
    beta1: float,
    beta2: float | None = None,
    f_break_day: float | None = None,
    kappa: float = DEFAULT_CONVEX_KAPPA,
    f_ref_day: float = F_REF_DAY,
) -> np.ndarray:
    """Evaluate normalized continuous PSD S(f) with S(f_ref_day) == 1.0."""
    log_s, _ = _log_psd_and_log_derivs(
        freqs_day, model=model, beta1=beta1, beta2=beta2, f_break_day=f_break_day, kappa=kappa
    )
    log_s_ref, _ = _log_psd_and_log_derivs(
        np.array([f_ref_day], dtype=np.float64),
        model=model,
        beta1=beta1,
        beta2=beta2,
        f_break_day=f_break_day,
        kappa=kappa,
    )
    return np.exp(np.clip(log_s - float(log_s_ref[0]), -300.0, 300.0))


def eval_psd_and_grads(
    freqs_day: np.ndarray,
    model: str,
    beta1: float,
    beta2: float | None = None,
    f_break_day: float | None = None,
    kappa: float = DEFAULT_CONVEX_KAPPA,
    f_ref_day: float = F_REF_DAY,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Evaluate normalized S(f) and exact derivatives dS/d(theta) with S(f_ref_day) == 1.0."""
    log_s, d_log = _log_psd_and_log_derivs(
        freqs_day, model=model, beta1=beta1, beta2=beta2, f_break_day=f_break_day, kappa=kappa
    )
    log_s_ref, d_log_ref = _log_psd_and_log_derivs(
        np.array([f_ref_day], dtype=np.float64),
        model=model,
        beta1=beta1,
        beta2=beta2,
        f_break_day=f_break_day,
        kappa=kappa,
    )
    s = np.exp(np.clip(log_s - float(log_s_ref[0]), -300.0, 300.0))
    d_s = {k: s * (v - float(d_log_ref[k][0])) for k, v in d_log.items()}
    return s, d_s


def _gl_panel(a: float, b: float, n_gl: int) -> tuple[np.ndarray, np.ndarray]:
    u, w = np.polynomial.legendre.leggauss(n_gl)
    mid = 0.5 * (a + b)
    half = 0.5 * (b - a)
    return mid + half * u, half * w


def build_bochner_grid(
    times: np.ndarray,
    f_cut_day: float = 0.5,
    n_ir_nodes: int = 24,
    max_resolved_modes: int = 520,
) -> BochnerQuadratureGrid:
    """Build multi-panel Gauss-Legendre quadrature grid for Bochner variogram integrals.

    Panels:
      1. Infrared [1e-4 / T, 1 / T]: n_ir_nodes GL points in log(f)
      2. Low-resolved [1 / T, min(6 / T, f_split)]: composite 6-pt GL with subinterval <= 1.5 / T
      3. Mid-to-split [min(6 / T, f_split), f_split]: composite 6-pt GL with subinterval <= 2.8 / T
         (f_split capped if needed to satisfy max_resolved_modes while maintaining oscillation accuracy)
      4. Aliasing tail [f_split, f_cut]: 16-pt GL in log(f) when f_cut > f_split
    """
    t = np.sort(np.asarray(times, dtype=np.float64))
    span = float(t[-1] - t[0])
    if span <= 0.0:
        raise ValueError("Time span must be positive")
    diffs = np.diff(t)
    pos_diffs = diffs[diffs > 0.0]
    dt_med = float(np.median(pos_diffs)) if pos_diffs.size > 0 else span / max(len(t) - 1, 1)
    dt_p10 = float(np.percentile(pos_diffs, 10.0)) if pos_diffs.size > 0 else dt_med

    f_low = 1.0e-4 / span
    f_0 = 1.0 / span
    f_nyq_med = 0.5 / max(dt_med, 1e-6)
    f_split_target = min(
        float(f_cut_day),
        max(2.5 * f_nyq_med, min(0.25 / max(dt_p10, 1.0), 4.0 * f_nyq_med)),
    )
    f_split_target = max(f_split_target, 2.0 * f_0)

    # Panel 1: log-frequency GL on [f_low, f_0]
    u_ir, w_ir_log = _gl_panel(np.log(f_low), np.log(f_0), n_ir_nodes)
    f_ir = np.exp(u_ir)
    w_ir = w_ir_log * f_ir

    # Panel 2: [f_0, f_m] with 6-pt GL on subintervals of width <= 1.5 / T
    f_m = min(6.0 * f_0, f_split_target)
    if f_m > f_0 * (1.0 + 1e-9):
        n_sub1 = max(1, int(np.ceil((f_m - f_0) * span / 1.5)))
        edges1 = np.linspace(f_0, f_m, n_sub1 + 1)
        f_p1_list, w_p1_list = [], []
        for a, b in zip(edges1[:-1], edges1[1:]):
            fp, wp = _gl_panel(float(a), float(b), 6)
            f_p1_list.append(fp)
            w_p1_list.append(wp)
        f_p1 = np.concatenate(f_p1_list)
        w_p1 = np.concatenate(w_p1_list)
    else:
        f_p1 = np.empty(0, dtype=np.float64)
        w_p1 = np.empty(0, dtype=np.float64)

    # Panel 3: [f_m, f_split] with 6-pt GL on subintervals of width <= 2.8 / T
    rem_budget = max(12, int(max_resolved_modes) - f_ir.size - f_p1.size)
    max_sub2 = max(1, rem_budget // 6)
    if f_split_target > f_m * (1.0 + 1e-9):
        needed_sub2 = max(1, int(np.ceil((f_split_target - f_m) * span / 2.8)))
        if needed_sub2 <= max_sub2:
            f_split = f_split_target
            n_sub2 = needed_sub2
        else:
            n_sub2 = max_sub2
            f_split = min(f_split_target, f_m + n_sub2 * (2.8 / span))
        edges2 = np.linspace(f_m, f_split, n_sub2 + 1)
        f_p2_list, w_p2_list = [], []
        for a, b in zip(edges2[:-1], edges2[1:]):
            fp, wp = _gl_panel(float(a), float(b), 6)
            f_p2_list.append(fp)
            w_p2_list.append(wp)
        f_p2 = np.concatenate(f_p2_list)
        w_p2 = np.concatenate(w_p2_list)
    else:
        f_split = f_m
        f_p2 = np.empty(0, dtype=np.float64)
        w_p2 = np.empty(0, dtype=np.float64)

    freqs = np.concatenate([f_ir, f_p1, f_p2]).astype(np.float64)
    weights = np.concatenate([w_ir, w_p1, w_p2]).astype(np.float64)

    # Panel 4: aliasing tail [f_split, f_cut]
    if float(f_cut_day) > f_split * (1.0 + 1e-6):
        ut, wt_log = _gl_panel(np.log(f_split), np.log(float(f_cut_day)), 16)
        tail_freqs = np.exp(ut).astype(np.float64)
        tail_weights = (wt_log * tail_freqs).astype(np.float64)
    else:
        tail_freqs = np.empty(0, dtype=np.float64)
        tail_weights = np.empty(0, dtype=np.float64)

    return BochnerQuadratureGrid(
        freqs=freqs,
        weights=weights,
        tail_freqs=tail_freqs,
        tail_weights=tail_weights,
        f_low=float(f_low),
        f_0=float(f_0),
        f_split=float(f_split),
        f_cut=float(f_cut_day),
        span_days=span,
        dt_med_days=dt_med,
    )


def build_cancellation_free_fourier_basis(
    times: np.ndarray,
    freqs_day: np.ndarray,
) -> np.ndarray:
    """Build F = [-2*sin^2(pi*f*(t-t_mean)), sin(2*pi*f*(t-t_mean))] of shape (N, 2K).

    Because Q^T 1 = 0, replacing cos(2*pi*f*t_c) with cos(2*pi*f*t_c) - 1 = -2*sin^2(pi*f*t_c)
    eliminates catastrophic cancellation in Q^T F as f -> 0.
    """
    t = np.asarray(times, dtype=np.float64)
    tc = t - float(np.mean(t))
    f = np.asarray(freqs_day, dtype=np.float64)
    ang_half = np.pi * tc[:, None] * f[None, :]
    cos_m1 = -2.0 * np.square(np.sin(ang_half))
    sin_part = np.sin(2.0 * ang_half)
    return np.hstack([cos_m1, sin_part])


def eval_bochner_variogram(
    lags_day: np.ndarray | float,
    grid: BochnerQuadratureGrid,
    model: str,
    beta1: float,
    beta2: float | None = None,
    f_break_day: float | None = None,
    kappa: float = DEFAULT_CONVEX_KAPPA,
    include_tail: bool = True,
) -> np.ndarray:
    """Evaluate Bochner semi-variogram gamma(Delta) = int (1 - cos(2*pi*f*Delta)) S(f) df."""
    lags = np.abs(np.asarray(lags_day, dtype=np.float64))
    scalar = lags.ndim == 0
    lags_1d = np.atleast_1d(lags).ravel()

    s_res = eval_psd(
        grid.freqs, model=model, beta1=beta1, beta2=beta2, f_break_day=f_break_day, kappa=kappa
    )
    one_minus_cos = 2.0 * np.square(np.sin(np.pi * lags_1d[:, None] * grid.freqs[None, :]))
    gamma = one_minus_cos @ (grid.weights * s_res)

    if include_tail and grid.tail_freqs.size > 0:
        s_tail = eval_psd(
            grid.tail_freqs,
            model=model,
            beta1=beta1,
            beta2=beta2,
            f_break_day=f_break_day,
            kappa=kappa,
        )
        # For lags == 0, gamma(0) = 0 identically; for lag > 0, unresolved tail adds int S(f) df
        tail_val = float(np.sum(grid.tail_weights * s_tail))
        gamma = np.where(lags_1d > 0.0, gamma + tail_val, 0.0)

    return float(gamma[0]) if scalar else gamma.reshape(lags.shape)
