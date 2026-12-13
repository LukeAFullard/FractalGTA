"""M^2NuFFT nonuniform DPSS multitaper power spectrum and Gamma-Whittle bilinear estimator."""

from __future__ import annotations

import time
import numpy as np
from scipy import interpolate, linalg, optimize, signal

from .psd_models import DEFAULT_CONVEX_KAPPA, F_REF_DAY, eval_psd
from .types import (
    DAYS_PER_YEAR,
    BilinearScalingResult,
    compute_kozlowski_metrics,
    ols_residuals,
    prepare_series,
)


def compute_irregular_multitaper_psd(
    times: np.ndarray,
    residuals: np.ndarray,
    harmonics: int = 2,
    period: float = DAYS_PER_YEAR,
    n_dpss_grid: int = 4096,
) -> tuple[np.ndarray, np.ndarray, float, int]:
    """Compute M^2NuFFT-style nonuniform DPSS multitaper PSD on irregular timestamps.

    Interpolates exact DPSS tapers onto normalized observation times u_i = (t_i - t_0)/T,
    applies capped Voronoi quadrature weights, QR-orthonormalizes on the irregular grid,
    and evaluates eigenspectra via nonuniform DFT excluding OLS harmonic notch bins.
    """
    t = np.asarray(times, dtype=np.float64)
    r = np.asarray(residuals, dtype=np.float64)
    n = t.size
    span = float(t[-1] - t[0])
    diffs = np.diff(t)
    pos_diffs = diffs[diffs > 0.0]
    dt_med = float(np.median(pos_diffs)) if pos_diffs.size > 0 else span / max(n - 1, 1)

    nw = 2.5 if n < 90 else 3.0
    k_tapers = 4 if n < 90 else 5

    # Interpolate high-res DPSS onto normalized [0, 1] timestamps (M^2NuFFT strategy)
    dpss_dense = signal.windows.dpss(n_dpss_grid, nw, Kmax=k_tapers)
    u_grid = np.linspace(0.0, 1.0, n_dpss_grid)
    u_obs = (t - t[0]) / span

    # Capped Voronoi weights so burst samples do not dominate
    vor = np.empty(n, dtype=np.float64)
    vor[0] = t[1] - t[0]
    vor[-1] = t[-1] - t[-2]
    if n > 2:
        vor[1:-1] = 0.5 * (t[2:] - t[:-2])
    vor = np.clip(vor, 0.1 * dt_med, 3.0 * dt_med)
    vor_sqrt = np.sqrt(vor / float(np.mean(vor)))

    tapers_raw = np.empty((n, k_tapers), dtype=np.float64)
    for k in range(k_tapers):
        cs = interpolate.CubicSpline(u_grid, dpss_dense[k])
        tapers_raw[:, k] = cs(u_obs) * vor_sqrt

    # QR-orthonormalize tapers on the irregular sampling geometry
    tapers_ortho, _ = linalg.qr(tapers_raw, mode="economic")

    f_nyq = 0.5 / max(dt_med, 1e-6)
    f_min = 1.5 / span
    df = 1.0 / span
    if f_nyq <= f_min + df:
        freqs = np.linspace(f_min, max(f_min * 2.0, f_nyq), 8)
    else:
        freqs = np.arange(f_min, f_nyq + 1e-12, df)

    # Exclude narrow bins centered on projected OLS harmonic frequencies
    keep = np.ones(freqs.size, dtype=bool)
    for h in range(1, harmonics + 1):
        f_h = float(h) / float(period)
        keep &= np.abs(freqs - f_h) > 0.75 * df
    if int(np.sum(keep)) >= 6:
        freqs = freqs[keep]

    # Nonuniform DFT of tapered series: shape (n_freq, k_tapers)
    t_c = t - float(np.mean(t))
    phase = -2.0 * np.pi * freqs[:, None] * t_c[None, :]
    cos_p = np.cos(phase)
    sin_p = np.sin(phase)
    tapered_r = tapers_ortho * r[:, None]  # (n, K)
    re_part = cos_p @ tapered_r
    im_part = sin_p @ tapered_r
    psd_mt = float(np.mean(vor)) * np.mean(re_part * re_part + im_part * im_part, axis=1)
    psd_mt = np.maximum(psd_mt, 1e-30)
    return freqs, psd_mt, float(nw), k_tapers


def _fit_mt_whittle_model(
    freqs: np.ndarray,
    psd_mt: np.ndarray,
    model: str,
    k_eff: float,
    m_eff: float,
    f_b_grid: np.ndarray | None = None,
    min_jump: float = 0.30,
    kappa: float = DEFAULT_CONVEX_KAPPA,
) -> dict:
    """Profiled Gamma-Whittle fit for single / convex / concave PSD + additive white floor."""

    def nll_profiled(beta1: float, beta2: float | None, fb: float | None, r_wn: float) -> float:
        s = eval_psd(
            freqs, model=model, beta1=beta1, beta2=beta2, f_break_day=fb, kappa=kappa, f_ref_day=F_REF_DAY
        )
        shape = np.maximum(s + r_wn, 1e-30)
        a_hat = max(float(np.mean(psd_mt / shape)), 1e-30)
        obs_model = a_hat * shape
        return float(k_eff * np.sum(np.log(obs_model) + psd_mt / obs_model))

    if model == "single":
        best_res = None
        for b0 in (0.6, 1.3, 2.0):
            res = optimize.minimize(
                lambda x: nll_profiled(float(x[0]), None, None, float(np.exp(x[1]))),
                x0=np.array([b0, np.log(0.05)], dtype=np.float64),
                method="L-BFGS-B",
                bounds=[(0.05, 2.90), (np.log(1e-6), np.log(10.0))],
            )
            if best_res is None or res.fun < best_res.fun:
                best_res = res
        assert best_res is not None
        nll = float(best_res.fun)
        bic = 2.0 * nll + 2.0 * np.log(max(m_eff, 4.0))
        return {
            "model": "single",
            "beta1": float(best_res.x[0]),
            "beta2": None,
            "f_break_day": None,
            "r_wn": float(np.exp(best_res.x[1])),
            "nll": nll,
            "bic": float(bic),
        }

    assert f_b_grid is not None
    n_fb = len(f_b_grid)
    mid = n_fb // 2
    order = [mid]
    for off in range(1, n_fb):
        if mid - off >= 0:
            order.append(mid - off)
        if mid + off < n_fb:
            order.append(mid + off)

    node_results: dict[int, dict] = {}
    for step_idx, idx in enumerate(order):
        fb = float(f_b_grid[idx])
        if model == "convex":
            def obj(x: np.ndarray) -> float:
                b1 = float(x[0])
                b2 = float(np.clip(b1 + min_jump + x[1], b1 + min_jump, 2.90))
                return nll_profiled(b1, b2, fb, float(np.exp(x[2])))

            bounds = [(0.05, 2.90 - min_jump), (0.0, 2.90 - min_jump), (np.log(1e-6), np.log(10.0))]
            default_starts = [
                np.array([0.5, 0.8, np.log(0.05)]),
                np.array([0.8, 0.7, np.log(0.01)]),
            ]
        else:
            def obj(x: np.ndarray) -> float:
                b2 = float(x[0])
                b1 = float(np.clip(b2 + min_jump + x[1], b2 + min_jump, 2.90))
                return nll_profiled(b1, b2, fb, float(np.exp(x[2])))

            bounds = [(0.20, 2.90 - min_jump), (0.0, 2.90 - min_jump), (np.log(1e-6), np.log(10.0))]
            default_starts = [
                np.array([0.5, 0.8, np.log(0.05)]),
                np.array([0.7, 0.7, np.log(0.01)]),
            ]

        if step_idx == 0:
            starts = default_starts
        else:
            adj_idx = idx + 1 if idx < mid else idx - 1
            starts = [node_results[adj_idx]["x_hat"]]

        local_best = None
        for x0 in starts:
            x0_clip = np.clip(
                x0,
                [b[0] + 1e-6 for b in bounds],
                [b[1] - 1e-6 for b in bounds],
            )
            res = optimize.minimize(
                obj, x0_clip, method="L-BFGS-B", bounds=bounds, options={"maxiter": 35, "ftol": 1e-7}
            )
            if local_best is None or res.fun < local_best.fun:
                local_best = res
        assert local_best is not None
        if model == "convex":
            b1_hat = float(local_best.x[0])
            b2_hat = float(np.clip(b1_hat + min_jump + local_best.x[1], b1_hat + min_jump, 2.90))
        else:
            b2_hat = float(local_best.x[0])
            b1_hat = float(np.clip(b2_hat + min_jump + local_best.x[1], b2_hat + min_jump, 2.90))
        node_results[idx] = {
            "model": model,
            "beta1": b1_hat,
            "beta2": b2_hat,
            "f_break_day": fb,
            "r_wn": float(np.exp(local_best.x[2])),
            "nll": float(local_best.fun),
            "x_hat": local_best.x,
        }

    best = min(node_results.values(), key=lambda d: d["nll"])
    # 4 extra effective parameters (beta1, beta2, fb, r_wn -> total 5 incl profiled A, vs 3 for single)
    best["bic"] = float(2.0 * best["nll"] + 5.0 * np.log(max(m_eff, 6.0)))
    return best


def estimate_multitaper_nufft(
    times: np.ndarray,
    y: np.ndarray,
    harmonics: int = 2,
    period: float = DAYS_PER_YEAR,
    include_trend: bool = True,
    covariates: np.ndarray | None = None,
    delta_bic_threshold: float = 4.0,
    min_slope_jump: float = 0.30,
    kappa: float = DEFAULT_CONVEX_KAPPA,
) -> BilinearScalingResult:
    """Estimate single or bilinear PSD via M^2NuFFT multitaper + Gamma-Whittle fit."""
    t_start = time.perf_counter()
    t, vals, cov = prepare_series(times, y, covariates)
    span = float(t[-1] - t[0])
    diffs = np.diff(t)
    pos_diffs = diffs[diffs > 0.0]
    dt_med = float(np.median(pos_diffs)) if pos_diffs.size > 0 else span / max(len(t) - 1, 1)

    resid = ols_residuals(
        t, vals, harmonics=harmonics, period=period, include_trend=include_trend, covariates=cov
    )
    freqs, psd_mt, nw, k_tapers = compute_irregular_multitaper_psd(
        t, resid, harmonics=harmonics, period=period
    )

    k_eff = float(k_tapers) / (2.0 * nw)
    m_eff = max(float(freqs.size) / (2.0 * nw), 6.0)

    res_single = _fit_mt_whittle_model(freqs, psd_mt, "single", k_eff=k_eff, m_eff=m_eff, kappa=kappa)

    f_nyq_day = 0.5 / max(dt_med, 1e-6)
    f_b_min = max(2.5 / span, 1.0 / (15.0 * period))
    f_b_max = 0.40 * f_nyq_day
    if f_b_max <= f_b_min * 1.05:
        f_b_min = max(float(freqs[1]), 1.5 / span)
        f_b_max = max(f_b_min * 1.5, 0.45 * f_nyq_day)
    fb_grid = np.geomspace(f_b_min, f_b_max, 7)

    res_conv = _fit_mt_whittle_model(
        freqs, psd_mt, "convex", k_eff=k_eff, m_eff=m_eff, f_b_grid=fb_grid, min_jump=min_slope_jump, kappa=kappa
    )
    res_conc = _fit_mt_whittle_model(
        freqs, psd_mt, "concave", k_eff=k_eff, m_eff=m_eff, f_b_grid=fb_grid, min_jump=min_slope_jump, kappa=kappa
    )

    best_bi = res_conv if res_conv["bic"] <= res_conc["bic"] else res_conc
    delta_bic = float(res_single["bic"] - best_bi["bic"])

    if delta_bic > delta_bic_threshold:
        selected = str(best_bi["model"])
        b_low = float(best_bi["beta1"])
        b_high = float(best_bi["beta2"])
        f_b_yr = float(best_bi["f_break_day"] * period)
        r_wn_sel = float(best_bi["r_wn"])
    else:
        selected = "single"
        b_low = float(res_single["beta1"])
        b_high = float(res_single["beta1"])
        f_b_yr = None
        r_wn_sel = float(res_single["r_wn"])

    # Approximate white-noise fraction at reference frequency
    nug_approx = float(r_wn_sel / (1.0 + r_wn_sel))
    p_b_yr, koz_ratio, resolvable = compute_kozlowski_metrics(span, dt_med, f_b_yr, period=period)
    runtime = time.perf_counter() - t_start
    return BilinearScalingResult(
        method="multitaper_nufft",
        selected_model=selected,
        beta_single=float(res_single["beta1"]),
        beta_low=b_low,
        beta_high=b_high,
        f_break_yr=f_b_yr,
        period_break_yr=p_b_yr,
        kozlowski_ratio=koz_ratio,
        break_resolvable=resolvable,
        nugget_fraction=nug_approx,
        delta_evidence=0.5 * delta_bic,
        runtime_sec=float(runtime),
        diagnostics={
            "freqs_yr": freqs * period,
            "psd_mt": psd_mt,
            "nw": nw,
            "k_tapers": k_tapers,
            "bic_single": res_single["bic"],
            "bic_conv": res_conv["bic"],
            "bic_conc": res_conc["bic"],
            "single": res_single,
            "convex": res_conv,
            "concave": res_conc,
        },
    )
