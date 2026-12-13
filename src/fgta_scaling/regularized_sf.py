"""Regularized second-order structure function to bilinear PSD inversion (Bhattacharjee et al. 2026)."""

from __future__ import annotations

import time
import numpy as np
from scipy import optimize

from .psd_models import (
    DEFAULT_CONVEX_KAPPA,
    F_REF_DAY,
    build_bochner_grid,
    eval_psd,
)
from .types import (
    DAYS_PER_YEAR,
    BilinearScalingResult,
    compute_kozlowski_metrics,
    ols_residuals,
    prepare_series,
)


def compute_empirical_sf(
    times: np.ndarray,
    residuals: np.ndarray,
    n_bins: int = 18,
    min_pairs: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute empirical 2nd-order structure function SF(Delta) across log-spaced lag bins."""
    t = np.asarray(times, dtype=np.float64)
    r = np.asarray(residuals, dtype=np.float64)
    n = t.size
    span = float(t[-1] - t[0])
    diffs = np.diff(t)
    pos_diffs = diffs[diffs > 0.0]
    dt_med = float(np.median(pos_diffs)) if pos_diffs.size > 0 else span / max(n - 1, 1)

    iu, ju = np.triu_indices(n, k=1)
    pair_lags = t[ju] - t[iu]
    pair_d2 = np.square(r[ju] - r[iu])

    lag_min = max(0.8 * dt_med, float(np.min(pos_diffs)) if pos_diffs.size > 0 else 1.0)
    lag_max = max(lag_min * 2.0, 0.55 * span)
    edges = np.geomspace(lag_min, lag_max, n_bins + 1)

    bin_lags: list[float] = []
    bin_sf: list[float] = []
    bin_counts: list[int] = []

    idx = np.searchsorted(edges, pair_lags, side="right") - 1
    for b in range(n_bins):
        mask = idx == b
        cnt = int(np.sum(mask))
        if cnt < min_pairs:
            continue
        sf_val = float(np.mean(pair_d2[mask]))
        lag_val = float(np.exp(np.mean(np.log(np.maximum(pair_lags[mask], 1e-6)))))
        if sf_val > 1e-30:
            bin_lags.append(lag_val)
            bin_sf.append(sf_val)
            bin_counts.append(cnt)

    return (
        np.asarray(bin_lags, dtype=np.float64),
        np.asarray(bin_sf, dtype=np.float64),
        np.asarray(bin_counts, dtype=np.int64),
    )


def estimate_regularized_sf(
    times: np.ndarray,
    y: np.ndarray,
    harmonics: int = 2,
    period: float = DAYS_PER_YEAR,
    include_trend: bool = True,
    covariates: np.ndarray | None = None,
    f_cut_day: float = 0.5,
    lambda_reg: float = 0.02,
    delta_bic_threshold: float = 4.0,
    min_slope_jump: float = 0.30,
    kappa: float = DEFAULT_CONVEX_KAPPA,
) -> BilinearScalingResult:
    """Estimate single or bilinear PSD by regularized inversion of the 2nd-order structure function.

    Computes OLS nuisance-detrended residuals, bins pairwise squared increments
    into log-spaced lag bins up to ``0.55 * span``, and fits single/bilinear PSD
    parameters by minimizing weighted log-SF residuals plus a quadratic slope-jump
    regularization penalty.

    Parameters
    ----------
    times : array_like of float, shape (N,)
        Observation timestamps in days.
    y : array_like of float, shape (N,)
        Observed values (typically log-transformed concentrations or flows).
    harmonics : int, default=2
        Number of annual/sub-harmonic Fourier nuisance pairs projected out via OLS.
    period : float, default=365.25
        Fundamental seasonal period in days.
    include_trend : bool, default=True
        If ``True``, include a linear time trend in OLS nuisance removal.
    covariates : array_like of float, shape (N,) or (N, q), optional
        Additional regressors projected out before computing empirical structure functions.
    f_cut_day : float, default=0.5
        Upper frequency cutoff in ``day^-1`` used in the forward Bochner operator.
    lambda_reg : float, default=0.02
        Quadratic penalty weight on ``(beta_high - beta_low)^2`` during bilinear fits.
    delta_bic_threshold : float, default=4.0
        Minimum ``BIC_single - BIC_bilinear`` required to select a bilinear model.
        Returned ``delta_evidence`` is reported on the log-Bayes-factor scale
        ``0.5 * (BIC_single - BIC_bilinear)``.
    min_slope_jump : float, default=0.30
        Minimum slope separation enforced in bilinear models.
    kappa : float, default=4.0
        Smoothness parameter controlling the convex softplus bend.

    Returns
    -------
    BilinearScalingResult
        Scaling estimate with empirical SF lag bins and BIC diagnostics.

    Raises
    ------
    ValueError
        If fewer than 5 populated lag bins remain or input arrays fail validation.

    Notes
    -----
    Because finite-sample OLS detrending suppresses sample variance at lags above
    ``~0.3 * span``, ``estimate_regularized_sf`` has an elevated false convex-break
    rate on steep unbroken spectra (``beta >= 1.5``). Prefer ``estimate_reml_bochner_gp``
    (or ``estimate_scaling`` triage) as the primary model-selection decision rule.
    """
    t_start = time.perf_counter()
    t, vals, cov = prepare_series(times, y, covariates)
    span = float(t[-1] - t[0])
    diffs = np.diff(t)
    pos_diffs = diffs[diffs > 0.0]
    dt_med = float(np.median(pos_diffs)) if pos_diffs.size > 0 else span / max(len(t) - 1, 1)

    resid = ols_residuals(
        t, vals, harmonics=harmonics, period=period, include_trend=include_trend, covariates=cov
    )
    lags, sf_obs, counts = compute_empirical_sf(t, resid)
    if lags.size < 5:
        raise ValueError(f"Insufficient valid SF lag bins ({lags.size}) to estimate scaling")

    # Forward Bochner integral operator A_bm = 2 * w_m * (1 - cos(2*pi*f_m*lag_b))
    grid = build_bochner_grid(t, f_cut_day=f_cut_day, max_resolved_modes=260)
    one_minus_cos = 2.0 * np.square(np.sin(np.pi * lags[:, None] * grid.freqs[None, :]))
    A_fwd = one_minus_cos * (2.0 * grid.weights[None, :])  # shape (n_bins, K)

    log_sf_obs = np.log(sf_obs)
    n_b = float(lags.size)
    w_raw = np.sqrt(np.minimum(counts.astype(np.float64), float(t.size))) / (1.0 + 2.0 * lags / span)
    w = w_raw * (n_b / float(np.sum(w_raw)))

    def eval_wrss(
        model: str, beta1: float, beta2: float | None, fb: float | None, r_nug: float
    ) -> float:
        s_res = eval_psd(
            grid.freqs, model=model, beta1=beta1, beta2=beta2, f_break_day=fb, kappa=kappa, f_ref_day=F_REF_DAY
        )
        sf_sig = A_fwd @ s_res
        if grid.tail_freqs.size > 0:
            s_tail = eval_psd(
                grid.tail_freqs,
                model=model,
                beta1=beta1,
                beta2=beta2,
                f_break_day=fb,
                kappa=kappa,
                f_ref_day=F_REF_DAY,
            )
            sf_sig = sf_sig + 2.0 * float(np.sum(grid.tail_weights * s_tail))
        sf_scale = max(float(np.mean(sf_sig)), 1e-30)
        sf_shape = np.maximum(sf_sig + r_nug * sf_scale, 1e-30)
        log_shape = np.log(sf_shape)
        log_c = float(np.sum(w * (log_sf_obs - log_shape)) / np.sum(w))
        diff = log_sf_obs - log_c - log_shape
        return float(np.sum(w * diff * diff))

    # 1. Fit single model
    best_s = None
    for b0 in (0.6, 1.3, 2.0):
        res = optimize.minimize(
            lambda x: eval_wrss("single", float(x[0]), None, None, float(np.exp(x[1]))),
            x0=np.array([b0, np.log(0.05)]),
            method="L-BFGS-B",
            bounds=[(0.05, 2.90), (np.log(1e-6), np.log(10.0))],
            options={"maxiter": 35, "ftol": 1e-7},
        )
        if best_s is None or res.fun < best_s.fun:
            best_s = res
    assert best_s is not None
    wrss0 = float(best_s.fun)
    bic0 = n_b * np.log(max(wrss0 / n_b, 1e-30)) + 3.0 * np.log(n_b)
    b0_hat = float(best_s.x[0])
    r_nug0 = float(np.exp(best_s.x[1]))

    # 2. Sweep convex & concave models over 7-node f_b grid center-outward
    f_nyq_day = 0.5 / max(dt_med, 1e-6)
    f_b_min = max(2.5 / span, 1.0 / (15.0 * period))
    f_b_max = 0.40 * f_nyq_day
    if f_b_max <= f_b_min * 1.05:
        f_b_min = 1.5 / span
        f_b_max = max(f_b_min * 1.5, 0.45 * f_nyq_day)
    fb_grid = np.geomspace(f_b_min, f_b_max, 7)

    n_fb = fb_grid.size
    mid = n_fb // 2
    order = [mid]
    for off in range(1, n_fb):
        if mid - off >= 0:
            order.append(mid - off)
        if mid + off < n_fb:
            order.append(mid + off)

    def fit_bilinear(model: str) -> dict:
        node_results: dict[int, dict] = {}
        for step_idx, idx in enumerate(order):
            fb = float(fb_grid[idx])
            if model == "convex":
                def obj(x: np.ndarray) -> float:
                    b1 = float(x[0])
                    b2 = float(np.clip(b1 + min_slope_jump + x[1], b1 + min_slope_jump, 2.90))
                    wr = eval_wrss("convex", b1, b2, fb, float(np.exp(x[2])))
                    return wr + float(lambda_reg) * (b2 - b1) ** 2

                default_starts = [np.array([0.5, 0.8, np.log(0.05)]), np.array([0.8, 0.6, np.log(0.01)])]
                bounds = [(0.05, 2.90 - min_slope_jump), (0.0, 2.90 - min_slope_jump), (np.log(1e-6), np.log(10.0))]
            else:
                def obj(x: np.ndarray) -> float:
                    b2 = float(x[0])
                    b1 = float(np.clip(b2 + min_slope_jump + x[1], b2 + min_slope_jump, 2.90))
                    wr = eval_wrss("concave", b1, b2, fb, float(np.exp(x[2])))
                    return wr + float(lambda_reg) * (b1 - b2) ** 2

                default_starts = [np.array([0.5, 0.8, np.log(0.05)]), np.array([0.7, 0.6, np.log(0.01)])]
                bounds = [(0.20, 2.90 - min_slope_jump), (0.0, 2.90 - min_slope_jump), (np.log(1e-6), np.log(10.0))]

            if step_idx == 0:
                starts = default_starts
            else:
                adj_idx = idx + 1 if idx < mid else idx - 1
                starts = [node_results[adj_idx]["x_hat"]]

            local_best = None
            for x0 in starts:
                x0_clip = np.clip(x0, [b[0] + 1e-6 for b in bounds], [b[1] - 1e-6 for b in bounds])
                res = optimize.minimize(
                    obj, x0_clip, method="L-BFGS-B", bounds=bounds, options={"maxiter": 35, "ftol": 1e-7}
                )
                if local_best is None or res.fun < local_best.fun:
                    local_best = res
            assert local_best is not None
            if model == "convex":
                b1_hat = float(local_best.x[0])
                b2_hat = float(np.clip(b1_hat + min_slope_jump + local_best.x[1], b1_hat + min_slope_jump, 2.90))
            else:
                b2_hat = float(local_best.x[0])
                b1_hat = float(np.clip(b2_hat + min_slope_jump + local_best.x[1], b2_hat + min_slope_jump, 2.90))
            r_hat = float(np.exp(local_best.x[2]))
            wrss_clean = eval_wrss(model, b1_hat, b2_hat, fb, r_hat)
            node_results[idx] = {
                "model": model,
                "beta1": b1_hat,
                "beta2": b2_hat,
                "f_break_day": fb,
                "r_nug": r_hat,
                "wrss": wrss_clean,
                "loss": float(local_best.fun),
                "x_hat": local_best.x,
            }
        best_m = min(node_results.values(), key=lambda d: d["loss"])
        best_m["bic"] = float(n_b * np.log(max(best_m["wrss"] / n_b, 1e-30)) + 6.0 * np.log(n_b))
        return best_m

    res_conv = fit_bilinear("convex")
    res_conc = fit_bilinear("concave")
    best_bi = res_conv if res_conv["bic"] <= res_conc["bic"] else res_conc
    delta_bic = float(bic0 - best_bi["bic"])

    if delta_bic > delta_bic_threshold:
        selected = str(best_bi["model"])
        b_low = float(best_bi["beta1"])
        b_high = float(best_bi["beta2"])
        f_b_yr = float(best_bi["f_break_day"] * period)
        r_nug_sel = float(best_bi["r_nug"])
    else:
        selected = "single"
        b_low = b0_hat
        b_high = b0_hat
        f_b_yr = None
        r_nug_sel = r_nug0

    nug_frac = float(r_nug_sel / (1.0 + r_nug_sel))
    p_b_yr, koz_ratio, resolvable = compute_kozlowski_metrics(span, dt_med, f_b_yr, period=period)
    runtime = time.perf_counter() - t_start
    return BilinearScalingResult(
        method="regularized_sf",
        selected_model=selected,
        beta_single=b0_hat,
        beta_low=b_low,
        beta_high=b_high,
        f_break_yr=f_b_yr,
        period_break_yr=p_b_yr,
        kozlowski_ratio=koz_ratio,
        break_resolvable=resolvable,
        nugget_fraction=nug_frac,
        delta_evidence=0.5 * delta_bic,
        runtime_sec=float(runtime),
        diagnostics={
            "lags_days": lags,
            "sf_obs": sf_obs,
            "pair_counts": counts,
            "bic_single": bic0,
            "bic_conv": res_conv["bic"],
            "bic_conc": res_conc["bic"],
            "convex": res_conv,
            "concave": res_conc,
        },
    )
