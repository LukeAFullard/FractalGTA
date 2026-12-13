"""Geometry-aware MAD-Haar fluctuation structure function scaling estimator."""

from __future__ import annotations

import time
import numpy as np
from scipy import optimize

from .types import (
    DAYS_PER_YEAR,
    BilinearScalingResult,
    compute_kozlowski_metrics,
    ols_residuals,
    prepare_series,
)


def compute_mad_haar_curve(
    times: np.ndarray,
    residuals: np.ndarray,
    n_scales: int = 22,
    min_windows: int = 5,
    min_balance: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute centered MAD-Haar fluctuation amplitudes S_H(tau) on irregular timestamps.

    Returns (taus_days, mad_raw, mad_geom_norm, n_windows_used).
    """
    t = np.asarray(times, dtype=np.float64)
    r = np.asarray(residuals, dtype=np.float64)
    span = float(t[-1] - t[0])
    diffs = np.diff(t)
    pos_diffs = diffs[diffs > 0.0]
    dt_med = float(np.median(pos_diffs)) if pos_diffs.size > 0 else span / max(len(t) - 1, 1)
    nu_med = 1.0 / max(dt_med, 1e-6)

    tau_min = max(2.2 * dt_med, 2.0 * (span / max(len(t) - 1, 1)))
    tau_max = max(tau_min * 1.6, span / 2.0)
    if tau_max <= tau_min:
        tau_min = max(1.5 * dt_med, 1.0)
        tau_max = max(tau_min * 1.5, 0.75 * span)

    cand_taus = np.geomspace(tau_min, tau_max, n_scales)
    taus_out: list[float] = []
    mad_raw_out: list[float] = []
    mad_norm_out: list[float] = []
    counts_out: list[int] = []

    for tau in cand_taus:
        half = 0.5 * tau
        stride = max(0.25 * tau, 0.5 * dt_med)
        starts = np.arange(t[0], t[-1] - tau + 1e-9, stride)
        if starts.size < min_windows:
            continue

        left_idx_s = np.searchsorted(t, starts, side="left")
        mid_idx = np.searchsorted(t, starts + half, side="left")
        right_idx_e = np.searchsorted(t, starts + tau, side="right")

        n_l = mid_idx - left_idx_s
        n_r = right_idx_e - mid_idx
        valid = (n_l >= 1) & (n_r >= 1)
        if not np.any(valid):
            continue

        n_l_v = n_l[valid]
        n_r_v = n_r[valid]
        bal = np.minimum(n_l_v, n_r_v) / np.maximum(n_l_v, n_r_v)
        keep_bal = bal >= min_balance
        if int(np.sum(keep_bal)) < min_windows:
            continue

        l_s = left_idx_s[valid][keep_bal]
        m_i = mid_idx[valid][keep_bal]
        r_e = right_idx_e[valid][keep_bal]
        n_l_k = n_l_v[keep_bal].astype(np.float64)
        n_r_k = n_r_v[keep_bal].astype(np.float64)

        # Cumulative sum for O(1) window means
        csum = np.concatenate([[0.0], np.cumsum(r)])
        mean_l = (csum[m_i] - csum[l_s]) / n_l_k
        mean_r = (csum[r_e] - csum[m_i]) / n_r_k
        fluc = mean_r - mean_l

        # Mild white-noise geometry variance normalization relative to uniform cadence
        n_unif = max(1.0, half * nu_med)
        v_unif = 2.0 / n_unif
        v_win = (1.0 / n_l_k) + (1.0 / n_r_k)
        geom_scale = np.sqrt(np.clip(v_unif / v_win, 0.5, 2.0))
        fluc_norm = fluc * geom_scale

        med_raw = float(np.median(fluc))
        mad_raw = 1.4826 * float(np.median(np.abs(fluc - med_raw)))
        med_norm = float(np.median(fluc_norm))
        mad_norm = 1.4826 * float(np.median(np.abs(fluc_norm - med_norm)))

        if mad_raw > 1e-15 and mad_norm > 1e-15:
            taus_out.append(float(tau))
            mad_raw_out.append(mad_raw)
            mad_norm_out.append(mad_norm)
            counts_out.append(int(fluc.size))

    return (
        np.asarray(taus_out, dtype=np.float64),
        np.asarray(mad_raw_out, dtype=np.float64),
        np.asarray(mad_norm_out, dtype=np.float64),
        np.asarray(counts_out, dtype=np.int64),
    )


def estimate_mad_haar(
    times: np.ndarray,
    y: np.ndarray,
    harmonics: int = 2,
    period: float = DAYS_PER_YEAR,
    include_trend: bool = True,
    covariates: np.ndarray | None = None,
    delta_bic_threshold: float = 4.0,
    min_slope_jump: float = 0.30,
    use_geom_norm: bool = False,
) -> BilinearScalingResult:
    """Estimate unbroken or bilinear beta via MAD-Haar fluctuation structure function."""
    t_start = time.perf_counter()
    t, vals, cov = prepare_series(times, y, covariates)
    span = float(t[-1] - t[0])
    diffs = np.diff(t)
    pos_diffs = diffs[diffs > 0.0]
    dt_med = float(np.median(pos_diffs)) if pos_diffs.size > 0 else span / max(len(t) - 1, 1)

    resid = ols_residuals(
        t, vals, harmonics=harmonics, period=period, include_trend=include_trend, covariates=cov
    )
    taus, mad_raw, mad_norm, counts = compute_mad_haar_curve(t, resid)
    if taus.size < 5:
        raise ValueError(f"Insufficient valid Haar scales ({taus.size}) to estimate scaling")

    amp = mad_norm if use_geom_norm else mad_raw
    x = np.log(taus)
    z = np.log(amp)

    # Effective degrees-of-freedom weights proportional to sqrt(T / tau), normalized to sum = len(taus)
    w_raw = np.sqrt(np.clip(span / taus, 1.0, float(len(t))))
    w = w_raw * (taus.size / float(np.sum(w_raw)))
    sqrt_w = np.sqrt(w)

    h_lo, h_hi = -0.475, 0.95  # maps to beta in [0.05, 2.90] via beta = 1 + 2*H
    # Fit single linear slope
    A_lin = np.column_stack([np.ones_like(x), x]) * sqrt_w[:, None]
    res_lin = optimize.lsq_linear(A_lin, z * sqrt_w, bounds=([-np.inf, h_lo], [np.inf, h_hi]))
    h_single = float(res_lin.x[1])
    beta_single = float(np.clip(1.0 + 2.0 * h_single, 0.05, 2.90))
    wrss0 = float(np.sum(w * (z - (res_lin.x[0] + h_single * x)) ** 2))
    n_s = float(taus.size)
    bic0 = n_s * np.log(max(wrss0 / n_s, 1e-30)) + 2.0 * np.log(n_s)

    # Candidate break timescales tau_b in [max(tau_min, 1/(0.4 f_nyq)), T / 2.5]
    # Note: Haar peak frequency is f_peak ~ 0.742 / tau, so f_b <= 0.4 f_nyq <-> tau_b >= 0.742 / (0.4 f_nyq)
    f_nyq_day = 0.5 / max(dt_med, 1e-6)
    tau_b_min = max(float(taus[2]), 0.742 / (0.40 * f_nyq_day))
    tau_b_max = min(float(taus[-3]), span / 2.5)

    best_break: dict | None = None
    if tau_b_max > tau_b_min * 1.15:
        xb_grid = np.linspace(np.log(tau_b_min), np.log(tau_b_max), 25)
        dh_min = 0.5 * min_slope_jump
        for xb in xb_grid:
            # Small tau (tau <= tau_b) corresponds to high-frequency slope H_high;
            # Large tau (tau > tau_b) corresponds to low-frequency slope H_low.
            d_small = np.minimum(x - xb, 0.0)
            d_large = np.maximum(x - xb, 0.0)
            A_bi = np.column_stack([np.ones_like(x), d_small, d_large]) * sqrt_w[:, None]
            res_bi = optimize.lsq_linear(
                A_bi,
                z * sqrt_w,
                bounds=([-np.inf, h_lo, h_lo], [np.inf, h_hi, h_hi]),
            )
            a_hat, h_high_hat, h_low_hat = res_bi.x
            b_high = 1.0 + 2.0 * float(h_high_hat)
            b_low = 1.0 + 2.0 * float(h_low_hat)
            if abs(b_high - b_low) < min_slope_jump:
                continue
            wrss1 = float(np.sum(w * (z - (a_hat + h_high_hat * d_small + h_low_hat * d_large)) ** 2))
            if best_break is None or wrss1 < best_break["wrss"]:
                # Map tau_b -> f_b using exact Haar bandpass peak f ~ 0.742 / tau
                tau_b = float(np.exp(xb))
                f_b_yr = (0.742 / tau_b) * float(period)
                topo = "convex" if b_low < b_high else "concave"
                best_break = {
                    "wrss": wrss1,
                    "beta_low": float(np.clip(b_low, 0.05, 2.90)),
                    "beta_high": float(np.clip(b_high, 0.05, 2.90)),
                    "tau_b_days": tau_b,
                    "f_break_yr": float(f_b_yr),
                    "topology": topo,
                    "dh_min": dh_min,
                }

    selected_model = "single"
    beta_low = beta_single
    beta_high = beta_single
    f_break_yr: float | None = None
    delta_ev = 0.0
    if best_break is not None:
        bic1 = n_s * np.log(max(best_break["wrss"] / n_s, 1e-30)) + 4.0 * np.log(n_s)
        delta_bic = float(bic0 - bic1)
        delta_ev = 0.5 * delta_bic
        if delta_bic > delta_bic_threshold:
            selected_model = str(best_break["topology"])
            beta_low = float(best_break["beta_low"])
            beta_high = float(best_break["beta_high"])
            f_break_yr = float(best_break["f_break_yr"])

    p_b_yr, koz_ratio, resolvable = compute_kozlowski_metrics(span, dt_med, f_break_yr, period=period)
    runtime = time.perf_counter() - t_start
    return BilinearScalingResult(
        method="mad_haar",
        selected_model=selected_model,
        beta_single=beta_single,
        beta_low=beta_low,
        beta_high=beta_high,
        f_break_yr=f_break_yr,
        period_break_yr=p_b_yr,
        kozlowski_ratio=koz_ratio,
        break_resolvable=resolvable,
        nugget_fraction=None,
        delta_evidence=float(delta_ev),
        runtime_sec=float(runtime),
        diagnostics={
            "taus_days": taus,
            "mad_raw": mad_raw,
            "mad_geom_norm": mad_norm,
            "n_windows": counts,
            "best_candidate": best_break,
        },
    )
