"""Stage 2 Entry Gate (Amendment A7): Irregular-Grid Band-by-Band Coherence Pilot.

Implements §4.0 of `docs/fgta_end_to_end_plan_v5.md`:
  1. Residualizes deterministic seasonality, linear trend (for coherence purity), and
     Stage 1 nonlinear/antecedent flow covariates (`fgta_stage1.flow_covariates`).
  2. Estimates band-by-band cross-spectral coherence r^2(B) on arbitrary *irregular and
     asynchronous* timestamps (t_X != t_Y) via Foster (1996) weighted local harmonic
     (Morlet-Gaussian WWZ) projections — zero interpolation onto a fake uniform grid.
  3. Quantifies null bias and statistical significance via exact irregular-grid 1/f^{beta_hat}
     parametric surrogates matched to each series' own estimated (beta, f) on its exact
     timestamps (t_X, t_Y).
  4. Evaluates the §4.0 A7 Go/No-Go decision rule (r >= 0.70 and p_surr < 0.05 at
     annual-and-longer bands, plus reference-trend check via Stage 1 FGTA).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import linalg as sp_la

import fgta_stage1 as fg


# Standard hydrological period bands in days (spanning monthly to multi-decadal records)
DEFAULT_COHERENCE_BANDS: tuple[tuple[str, float, float], ...] = (
    ("sub_annual_60_240d", 60.0, 240.0),
    ("annual_240_550d", 240.0, 550.0),
    ("interannual_1.5_4yr", 550.0, 1461.0),
    ("multiyear_4_10yr", 1461.0, 3652.5),
)


@dataclass(frozen=True)
class BandCoherenceResult:
    """Coherence summary for a single frequency/period band (both zero-phase and lag-invariant)."""

    band_name: str
    period_lo_days: float
    period_hi_days: float
    n_freqs: int
    n_valid_windows: int
    r2_obs: float
    r_obs: float
    r2_null_mean: float
    r2_null_q95: float
    r2_excess: float
    p_value_surr: float
    phase_rad: float
    detection_time_change_pct: float | None
    r2_mag_obs: float = float("nan")
    r_mag_obs: float = float("nan")
    r2_mag_null_mean: float = float("nan")
    r2_mag_null_q95: float = float("nan")
    r2_mag_excess: float = float("nan")
    r_mag_excess: float = float("nan")
    p_value_mag_surr: float = float("nan")
    group_delay_days: float = float("nan")


def residualize_series(
    times: np.ndarray,
    values: np.ndarray,
    harmonics: int = 2,
    period: float = 365.25,
    seasonality: str = "stationary",
    covariates: np.ndarray | None = None,
    remove_linear_trend: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Remove deterministic seasonality, covariates (e.g. flow), and optional linear trend via OLS.

    Returns `(residuals, beta_ols)` where `residuals` are centered with zero mean.
    """
    t = np.asarray(times, dtype=np.float64).ravel()
    y = np.asarray(values, dtype=np.float64).ravel()
    if t.size != y.size:
        raise ValueError(f"times and values length mismatch: {t.size} vs {y.size}")

    X0 = fg.build_nuisance_design(
        t,
        harmonics=harmonics,
        period=period,
        covariates=covariates,
        seasonality=seasonality,
    )
    if remove_linear_trend:
        t_c = (t - float(np.mean(t))) / 365.25
        X = np.column_stack([X0, t_c])
    else:
        X = X0

    coef, _, _, _ = sp_la.lstsq(X, y, check_finite=False)
    resid = y - X @ coef
    resid -= float(np.mean(resid))
    return resid, coef


def _weighted_harmonic_operator(
    t: np.ndarray,
    tau_centers: np.ndarray,
    omega: float,
    decay_c: float = 0.0125,
    min_eff_n: float = 5.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build exact linear projection matrix P (n_centers, n_obs) for Foster (1996) WWZ phasors.

    At each center tau_m, WLS fits y(t) ~ c0 + a*cos(w*(t-tau_m)) + b*sin(w*(t-tau_m)) with
    Gaussian weights w_i = exp(-decay_c * (omega * (t_i - tau_m))^2). Since WLS is linear in y,
    `phasor = a - i*b = P @ y` can be evaluated across hundreds of surrogates in a single BLAS gemm.
    """
    n_c = tau_centers.size
    n_obs = t.size
    P = np.zeros((n_c, n_obs), dtype=np.complex128)
    valid = np.zeros(n_c, dtype=bool)
    alpha = decay_c * (omega * omega)
    rhs_basis = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float64)

    for m in range(n_c):
        dt = t - tau_centers[m]
        z = alpha * (dt * dt)
        # Keep only samples within ~5 sigma of window center for speed & numerical stability
        keep = z < 16.0
        if int(np.sum(keep)) < 4:
            continue
        dt_k = dt[keep]
        w_k = np.exp(-z[keep])
        w_max = float(np.max(w_k))
        if w_max <= 0.0:
            continue
        n_eff = float(np.sum(w_k)) / w_max
        if n_eff < min_eff_n:
            continue

        ang = omega * dt_k
        c_vec = np.cos(ang)
        s_vec = np.sin(ang)

        # 3x3 normal equations matrix A for [1, cos, sin]
        w0 = float(np.sum(w_k))
        wc = float(np.dot(w_k, c_vec))
        ws = float(np.dot(w_k, s_vec))
        wcc = float(np.dot(w_k, c_vec * c_vec))
        wss = float(np.dot(w_k, s_vec * s_vec))
        wcs = float(np.dot(w_k, c_vec * s_vec))

        A = np.array(
            [[w0, wc, ws], [wc, wcc, wcs], [ws, wcs, wss]],
            dtype=np.float64,
        )
        # Guard against poorly conditioned local phase geometry (e.g. clustered timestamps)
        if np.linalg.cond(A) > 1e6:
            continue

        # Solve A @ U = [e_1, e_2]; since A is symmetric, u = U[:, 0] - i * U[:, 1]
        U = np.linalg.solve(A, rhs_basis)
        u = U[:, 0] - 1j * U[:, 1]
        P[m, keep] = (u[0] + u[1] * c_vec + u[2] * s_vec) * w_k
        valid[m] = True

    return P, valid


def _weighted_harmonic_phasor(
    t: np.ndarray,
    y: np.ndarray,
    tau_centers: np.ndarray,
    omega: float,
    decay_c: float = 0.0125,
    min_eff_n: float = 5.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate Foster (1996) weighted local harmonic phasor C(tau, omega) at `tau_centers`."""
    P, valid = _weighted_harmonic_operator(
        t, tau_centers, omega, decay_c=decay_c, min_eff_n=min_eff_n
    )
    return P @ y, valid


def _precompute_band_operators(
    t_x: np.ndarray,
    t_y: np.ndarray,
    bands: tuple[tuple[str, float, float], ...] = DEFAULT_COHERENCE_BANDS,
    n_freqs_per_band: int = 8,
    decay_c: float = 0.0125,
    min_eff_n: float = 5.0,
) -> dict[str, dict[str, Any]]:
    """Precompute shared irregular/asynchronous WWZ projection operators for a fixed (t_x, t_y) pair."""
    tx = np.asarray(t_x, dtype=np.float64).ravel()
    ty = np.asarray(t_y, dtype=np.float64).ravel()

    t_start = max(float(np.min(tx)), float(np.min(ty)))
    t_end = min(float(np.max(tx)), float(np.max(ty)))
    span = t_end - t_start
    if span <= 0.0:
        raise ValueError("Series X and Y have no overlapping time window")

    dt_x = float(np.median(np.diff(np.unique(tx))))
    dt_y = float(np.median(np.diff(np.unique(ty))))
    nyquist_period = 2.0 * max(dt_x, dt_y)

    ops: dict[str, dict[str, Any]] = {}
    for name, p_lo, p_hi in bands:
        eff_lo = max(float(p_lo), nyquist_period)
        eff_hi = min(float(p_hi), 0.75 * span)
        freq_pairs: list[tuple[np.ndarray, np.ndarray]] = []
        omegas: list[float] = []
        n_win_tot = 0
        if eff_lo < eff_hi:
            periods = np.geomspace(eff_lo, eff_hi, n_freqs_per_band)
            for per in periods:
                omega = 2.0 * np.pi / float(per)
                step = max(0.5 * float(per), 15.0)
                margin = min(0.25 * float(per), 0.15 * span)
                if t_end - t_start <= 2.0 * margin:
                    centers = np.array([0.5 * (t_start + t_end)], dtype=np.float64)
                else:
                    n_c = max(2, int(np.floor((span - 2.0 * margin) / step)) + 1)
                    centers = np.linspace(t_start + margin, t_end - margin, n_c)

                Px, vx = _weighted_harmonic_operator(
                    tx, centers, omega, decay_c=decay_c, min_eff_n=min_eff_n
                )
                Py, vy = _weighted_harmonic_operator(
                    ty, centers, omega, decay_c=decay_c, min_eff_n=min_eff_n
                )
                both = vx & vy
                n_ok = int(np.sum(both))
                if n_ok < 2:
                    continue
                freq_pairs.append((Px[both], Py[both]))
                omegas.append(omega)
                n_win_tot += n_ok

        ops[name] = {
            "freq_pairs": freq_pairs,
            "omegas": np.asarray(omegas, dtype=np.float64),
            "n_freqs": len(freq_pairs),
            "n_valid_windows": n_win_tot,
            "period_lo_days": float(p_lo),
            "period_hi_days": float(p_hi),
        }
    return ops


def _estimate_group_delay_days(omegas: np.ndarray, rho_f: np.ndarray) -> float:
    """Estimate transit lag tau_g (days, >0 => Target lags Ref) from -d(unwrap(angle(rho_f)))/d(omega)."""
    if omegas.size < 3:
        return float("nan")
    mag2 = np.abs(rho_f) ** 2
    valid = np.isfinite(mag2) & (mag2 > 1e-12)
    if int(np.sum(valid)) < 3:
        return float("nan")
    # Sort by increasing angular frequency before phase unwrapping
    w = omegas[valid]
    r = rho_f[valid]
    order = np.argsort(w)
    w = w[order]
    r = r[order]
    phi = np.unwrap(np.angle(r))
    wt = np.abs(r) ** 2
    w_mean = float(np.sum(wt * w) / np.sum(wt))
    p_mean = float(np.sum(wt * phi) / np.sum(wt))
    denom = float(np.sum(wt * (w - w_mean) ** 2))
    if denom <= 1e-24:
        return float("nan")
    slope = float(np.sum(wt * (w - w_mean) * (phi - p_mean)) / denom)
    return float(-slope)


def _eval_band_coherence_batch(
    ops: dict[str, dict[str, Any]],
    X_mat: np.ndarray,
    Y_mat: np.ndarray,
) -> dict[str, dict[str, Any]]:
    """Evaluate zero-phase AND lag-invariant band coherence simultaneously for `K` realizations."""
    k_cols = X_mat.shape[1]
    out: dict[str, dict[str, Any]] = {}
    for name, meta in ops.items():
        freq_pairs: list[tuple[np.ndarray, np.ndarray]] = meta["freq_pairs"]
        omegas: np.ndarray = meta["omegas"]
        if not freq_pairs:
            out[name] = {
                "r2": np.full(k_cols, np.nan, dtype=np.float64),
                "r2_mag": np.full(k_cols, np.nan, dtype=np.float64),
                "phase_rad": np.full(k_cols, np.nan, dtype=np.float64),
                "group_delay_days": float("nan"),
                "n_freqs": 0,
                "n_valid_windows": 0,
                "period_lo_days": meta["period_lo_days"],
                "period_hi_days": meta["period_hi_days"],
            }
            continue

        s_xy = np.zeros(k_cols, dtype=np.complex128)
        s_mag2 = np.zeros(k_cols, dtype=np.float64)
        n_ok_freq = np.zeros(k_cols, dtype=np.float64)
        rho_obs_f = np.full(len(freq_pairs), np.nan + 0j, dtype=np.complex128)

        for f_idx, (Px, Py) in enumerate(freq_pairs):
            # Complex BLAS matmul: (n_ok, n_obs) @ (n_obs, K) -> (n_ok, K)
            cx = Px @ X_mat
            cy = Py @ Y_mat
            norm_x = np.sum(cx.real * cx.real + cx.imag * cx.imag, axis=0)
            norm_y = np.sum(cy.real * cy.real + cy.imag * cy.imag, axis=0)
            good = (norm_x > 1e-30) & (norm_y > 1e-30)
            if np.any(good):
                cross = np.sum(cx[:, good] * np.conj(cy[:, good]), axis=0)
                rho = cross / np.sqrt(norm_x[good] * norm_y[good])
                s_xy[good] += rho
                s_mag2[good] += rho.real * rho.real + rho.imag * rho.imag
                n_ok_freq[good] += 1.0
                if bool(good[0]):
                    rho_obs_f[f_idx] = rho[0]

        r2 = np.full(k_cols, np.nan, dtype=np.float64)
        r2_mag = np.full(k_cols, np.nan, dtype=np.float64)
        phase = np.full(k_cols, np.nan, dtype=np.float64)
        valid_k = n_ok_freq > 0.0
        if np.any(valid_k):
            r2[valid_k] = np.clip(
                (np.abs(s_xy[valid_k]) ** 2) / (n_ok_freq[valid_k] ** 2),
                0.0,
                1.0,
            )
            r2_mag[valid_k] = np.clip(s_mag2[valid_k] / n_ok_freq[valid_k], 0.0, 1.0)
            phase[valid_k] = np.angle(s_xy[valid_k])

        tau_g = _estimate_group_delay_days(omegas, rho_obs_f)

        out[name] = {
            "r2": r2,
            "r2_mag": r2_mag,
            "phase_rad": phase,
            "group_delay_days": tau_g,
            "n_freqs": int(meta["n_freqs"]),
            "n_valid_windows": int(meta["n_valid_windows"]),
            "period_lo_days": meta["period_lo_days"],
            "period_hi_days": meta["period_hi_days"],
        }
    return out


def compute_irregular_band_coherence(
    t_x: np.ndarray,
    x: np.ndarray,
    t_y: np.ndarray,
    y: np.ndarray,
    bands: tuple[tuple[str, float, float], ...] = DEFAULT_COHERENCE_BANDS,
    n_freqs_per_band: int = 8,
    decay_c: float = 0.0125,
    min_eff_n: float = 5.0,
) -> dict[str, dict[str, float]]:
    """Compute band-averaged irregular/asynchronous cross-spectral coherence (zero-phase & lag-invariant).

    Works natively when `t_x` and `t_y` are asynchronous and irregularly spaced, over their
    shared overlap window `[max(min(t_x), min(t_y)), min(max(t_x), max(t_y))]`.
    """
    xv = np.asarray(x, dtype=np.float64).ravel()[:, None]
    yv = np.asarray(y, dtype=np.float64).ravel()[:, None]
    ops = _precompute_band_operators(
        t_x,
        t_y,
        bands=bands,
        n_freqs_per_band=n_freqs_per_band,
        decay_c=decay_c,
        min_eff_n=min_eff_n,
    )
    batch = _eval_band_coherence_batch(ops, xv, yv)
    return {
        name: {
            "r2": float(d["r2"][0]),
            "r2_mag": float(d["r2_mag"][0]),
            "phase_rad": float(d["phase_rad"][0]),
            "group_delay_days": float(d["group_delay_days"]),
            "n_freqs": int(d["n_freqs"]),
            "n_valid_windows": int(d["n_valid_windows"]),
            "period_lo_days": float(d["period_lo_days"]),
            "period_hi_days": float(d["period_hi_days"]),
        }
        for name, d in batch.items()
    }


def fit_null_cholesky_for_surrogates(
    t: np.ndarray,
    resid: np.ndarray,
    harmonics: int = 2,
    period: float = 365.25,
    tau0: float | None = None,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Fit null FGTA intrinsic covariance on residuals to draw matched 1/f^{beta_hat} surrogates."""
    t_arr = np.asarray(t, dtype=np.float64).ravel()
    cs0 = fg.build_contrast_space(fg.build_nuisance_design(t_arr, harmonics=harmonics, period=period))
    z0 = cs0.Q.T @ np.asarray(resid, dtype=np.float64).ravel()
    lag = fg.build_lag_cache(t_arr)
    if tau0 is None:
        dts = np.diff(np.sort(t_arr))
        tau0_eff = 1.0 if (dts.size > 0 and float(np.min(dts)) >= 0.99) else fg.default_tau0(t_arr)
    else:
        tau0_eff = float(tau0)
    mle = fg.fit_joint_z0_mle(
        lag,
        cs0,
        z0,
        None,
        objective="z0_m0",
        tau0=tau0_eff,
        starts=[(0.7, -2.5, 0.0), (1.4, -2.5, 0.0)],
        audit_cond=False,
    )
    b_hat = float(mle["beta"])
    af_hat = float(mle["alpha_f"])
    zt_hat = float(mle["zeta"])
    f_hat = float(1.0 / (1.0 + np.exp(-zt_hat)))
    chol = fg.factorize_intrinsic_cov(
        lag,
        cs0,
        beta=b_hat,
        alpha_f=af_hat,
        zeta=zt_hat,
        tau0=tau0_eff,
        audit_cond=False,
    )
    L0 = fg.extract_cholesky_lower(chol.cho_factor)
    return cs0.Q, L0, b_hat, f_hat


# Backward-compatible internal alias
_fit_null_cholesky_for_surrogates = fit_null_cholesky_for_surrogates


def _design_with_trend_qr(
    times: np.ndarray,
    harmonics: int = 2,
    period: float = 365.25,
    seasonality: str = "stationary",
    covariates: np.ndarray | None = None,
) -> np.ndarray:
    """Thin orthonormal basis Q for [nuisance design, linear trend] to project residuals cleanly."""
    X0 = fg.build_nuisance_design(
        times, harmonics=harmonics, period=period, covariates=covariates, seasonality=seasonality
    )
    t_c = (times - float(np.mean(times))) / 365.25
    X = np.column_stack([X0, t_c])
    Q_orth, _ = np.linalg.qr(X, mode="reduced")
    return Q_orth


def run_a7_coherence_pilot_pair(
    t_target: np.ndarray,
    y_target: np.ndarray,
    t_ref: np.ndarray,
    y_ref: np.ndarray,
    target_covariates: np.ndarray | None = None,
    ref_covariates: np.ndarray | None = None,
    harmonics: int = 2,
    period: float = 365.25,
    seasonality: str = "stationary",
    bands: tuple[tuple[str, float, float], ...] = DEFAULT_COHERENCE_BANDS,
    n_surrogates: int = 150,
    run_ref_trend_check: bool = True,
    precomputed_ref_trend: dict[str, Any] | None = None,
    precomputed_target_null: tuple[np.ndarray, np.ndarray, float, float] | None = None,
    precomputed_ref_null: tuple[np.ndarray, np.ndarray, float, float] | None = None,
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Execute the full §4.0 Amendment A7 coherence pilot on one (target, reference) pair.

    Returns a dictionary containing:
      - `bands`: list of `BandCoherenceResult` dicts with observed r^2, surrogate null 95%,
        p-value, and theoretical detection-time reduction `(1 - r^2)^{1/(3 - beta)} - 1`.
      - `target_beta_hat`, `ref_beta_hat`: estimated 1/f^beta slopes on residuals.
      - `ref_trend_check`: Stage 1 FGTA Bayesian ramp result on the reference series itself
        (testing whether Model 1A's theta_R == 0 assumption is tenable).
      - `a7_decision`: `"GO_MODEL_1A"`, `"GO_MODEL_1B_FORCED_REF"`, or `"NO_GO_STAY_STAGE1"`.
    """
    gen = np.random.default_rng(202607) if rng is None else rng
    ty = np.asarray(t_target, dtype=np.float64).ravel()
    yy = np.asarray(y_target, dtype=np.float64).ravel()
    tr = np.asarray(t_ref, dtype=np.float64).ravel()
    yr = np.asarray(y_ref, dtype=np.float64).ravel()

    # 1. Residualize seasonality, covariates (flow), and linear trend for pure noise coherence
    ry, _ = residualize_series(
        ty, yy, harmonics=harmonics, period=period, seasonality=seasonality,
        covariates=target_covariates, remove_linear_trend=True,
    )
    rr, _ = residualize_series(
        tr, yr, harmonics=harmonics, period=period, seasonality=seasonality,
        covariates=ref_covariates, remove_linear_trend=True,
    )

    # 2. Precompute exact irregular/asynchronous WWZ projection operators ONCE for (ty, tr)
    ops = _precompute_band_operators(ty, tr, bands=bands)

    # 3. Matched irregular-grid 1/f^{beta_hat} independent surrogates (batched matrix multiply)
    if precomputed_target_null is not None:
        Qy, Ly, beta_y, f_y = precomputed_target_null
    else:
        Qy, Ly, beta_y, f_y = fit_null_cholesky_for_surrogates(ty, ry, harmonics=harmonics, period=period)
    if precomputed_ref_null is not None:
        Qr, Lr, beta_r, f_r = precomputed_ref_null
    else:
        Qr, Lr, beta_r, f_r = fit_null_cholesky_for_surrogates(tr, rr, harmonics=harmonics, period=period)

    n_s = int(n_surrogates)
    if n_s > 0:
        Sy = Qy @ (Ly @ gen.normal(size=(Ly.shape[0], n_s)))
        Sr = Qr @ (Lr @ gen.normal(size=(Lr.shape[0], n_s)))
        # Project out the exact same [nuisance, covariates, linear trend] subspace on surrogates
        Q_ols_y = _design_with_trend_qr(
            ty, harmonics=harmonics, period=period, seasonality=seasonality, covariates=target_covariates
        )
        Q_ols_r = _design_with_trend_qr(
            tr, harmonics=harmonics, period=period, seasonality=seasonality, covariates=ref_covariates
        )
        Sy = Sy - Q_ols_y @ (Q_ols_y.T @ Sy)
        Sr = Sr - Q_ols_r @ (Q_ols_r.T @ Sr)
        X_all = np.column_stack([ry, Sy])
        Y_all = np.column_stack([rr, Sr])
    else:
        X_all = ry[:, None]
        Y_all = rr[:, None]

    batch_res = _eval_band_coherence_batch(ops, X_all, Y_all)

    # 4. Reference-trend check via Stage 1 FGTA (tests Model 1A theta_R == 0 assumption)
    ref_trend_check: dict[str, Any] | None = None
    ref_has_trend = False
    if precomputed_ref_trend is not None:
        ref_trend_check = dict(precomputed_ref_trend)
        ref_has_trend = bool(ref_trend_check.get("detectable_ref_trend", False))
    elif run_ref_trend_check:
        s_ref = (tr - float(np.mean(tr))) / 365.25
        res_ref = fg.fit_case_a_bayesian(
            tr, yr, s_ref, harmonics=harmonics, period=period,
            covariates=ref_covariates, seasonality=seasonality, integrator="rotated_is",
        )
        ref_has_trend = bool(res_ref.p_tail <= 0.05)
        ref_trend_check = {
            "theta_median_per_yr": float(res_ref.theta_median),
            "cri_95": [float(res_ref.cri_95[0]), float(res_ref.cri_95[1])],
            "p_tail": float(res_ref.p_tail),
            "beta_mean": float(res_ref.beta_mean),
            "f_mean": float(res_ref.f_mean),
            "detectable_ref_trend": ref_has_trend,
        }

    # 5. Assemble band summaries + A7 Go/No-Go decision (zero-phase OR lag-invariant excess)
    band_summaries: list[dict[str, Any]] = []
    long_band_pass = False
    max_long_r = 0.0
    max_long_r_mag_excess = 0.0

    for b_name, p_lo, p_hi in bands:
        b_out = batch_res[b_name]
        r2_o = float(b_out["r2"][0])
        r2_m_o = float(b_out["r2_mag"][0])
        phase_o = float(b_out["phase_rad"][0])
        tau_g = float(b_out["group_delay_days"])
        r_o = float(np.sqrt(r2_o)) if np.isfinite(r2_o) else float("nan")
        r_m_o = float(np.sqrt(r2_m_o)) if np.isfinite(r2_m_o) else float("nan")

        n_raw = b_out["r2"][1:]
        n_arr = n_raw[np.isfinite(n_raw)]
        if n_arr.size > 0 and np.isfinite(r2_o):
            r2_nm = float(np.mean(n_arr))
            r2_q95 = float(np.quantile(n_arr, 0.95))
            p_val = float((1 + np.sum(n_arr >= r2_o)) / (1 + n_arr.size))
            r2_ex = float(max(0.0, (r2_o - r2_nm) / max(1.0 - r2_nm, 1e-6)))
        else:
            r2_nm, r2_q95, p_val, r2_ex = float("nan"), float("nan"), float("nan"), float("nan")

        nm_raw = b_out["r2_mag"][1:]
        nm_arr = nm_raw[np.isfinite(nm_raw)]
        if nm_arr.size > 0 and np.isfinite(r2_m_o):
            r2_m_nm = float(np.mean(nm_arr))
            r2_m_q95 = float(np.quantile(nm_arr, 0.95))
            p_m_val = float((1 + np.sum(nm_arr >= r2_m_o)) / (1 + nm_arr.size))
            r2_m_ex = float(max(0.0, (r2_m_o - r2_m_nm) / max(1.0 - r2_m_nm, 1e-6)))
            r_m_ex = float(np.sqrt(r2_m_ex))
        else:
            r2_m_nm, r2_m_q95, p_m_val, r2_m_ex, r_m_ex = (
                float("nan"), float("nan"), float("nan"), float("nan"), float("nan")
            )

        # §4.0 detection-time scaling using best honest r^2 (max of zero-phase r2_o and bias-adjusted r2_m_ex)
        dt_chg = None
        r2_eff = max(
            r2_o if np.isfinite(r2_o) else 0.0,
            r2_m_ex if np.isfinite(r2_m_ex) else 0.0,
        )
        if np.isfinite(r2_o) and beta_y < 2.95:
            dt_chg = float(100.0 * (((1.0 - min(r2_eff, 0.999)) ** (1.0 / (3.0 - beta_y))) - 1.0))

        # Annual-and-longer bands (period_hi >= 550 d -> annual, interannual, multiyear)
        if p_hi >= 550.0:
            if np.isfinite(r_o):
                max_long_r = max(max_long_r, r_o)
                if r_o >= 0.70 and np.isfinite(p_val) and p_val <= 0.05:
                    long_band_pass = True
            if np.isfinite(r_m_ex):
                max_long_r_mag_excess = max(max_long_r_mag_excess, r_m_ex)
                if r_m_ex >= 0.70 and np.isfinite(p_m_val) and p_m_val <= 0.05:
                    long_band_pass = True

        band_summaries.append(
            BandCoherenceResult(
                band_name=b_name,
                period_lo_days=float(p_lo),
                period_hi_days=float(p_hi),
                n_freqs=int(b_out["n_freqs"]),
                n_valid_windows=int(b_out["n_valid_windows"]),
                r2_obs=float(r2_o),
                r_obs=r_o,
                r2_null_mean=r2_nm,
                r2_null_q95=r2_q95,
                r2_excess=r2_ex,
                p_value_surr=p_val,
                phase_rad=phase_o,
                detection_time_change_pct=dt_chg,
                r2_mag_obs=r2_m_o,
                r_mag_obs=r_m_o,
                r2_mag_null_mean=r2_m_nm,
                r2_mag_null_q95=r2_m_q95,
                r2_mag_excess=r2_m_ex,
                r_mag_excess=r_m_ex,
                p_value_mag_surr=p_m_val,
                group_delay_days=tau_g,
            ).__dict__
        )

    if long_band_pass and not ref_has_trend:
        decision = "GO_MODEL_1A"
    elif long_band_pass and ref_has_trend:
        decision = "GO_MODEL_1B_FORCED_REF"
    else:
        decision = "NO_GO_STAY_STAGE1"

    return {
        "n_target": int(ty.size),
        "n_ref": int(tr.size),
        "overlap_years": float((min(ty.max(), tr.max()) - max(ty.min(), tr.min())) / 365.25),
        "target_beta_hat": beta_y,
        "target_f_hat": f_y,
        "ref_beta_hat": beta_r,
        "ref_f_hat": f_r,
        "max_long_band_r": float(max_long_r),
        "max_long_band_r_mag_excess": float(max_long_r_mag_excess),
        "ref_trend_check": ref_trend_check,
        "a7_decision": decision,
        "bands": band_summaries,
    }


def run_a7_mimo_coherence_pilot(
    t_target: np.ndarray,
    y_target: np.ndarray,
    references: list[dict[str, Any]],
    target_covariates: np.ndarray | None = None,
    harmonics: int = 2,
    period: float = 365.25,
    seasonality: str = "stationary",
    bands: tuple[tuple[str, float, float], ...] = DEFAULT_COHERENCE_BANDS,
    n_freqs_per_band: int = 8,
    decay_c: float = 0.0125,
    min_eff_n: float = 5.0,
    n_surrogates: int = 200,
    precomputed_target_null: tuple[np.ndarray, np.ndarray, float, float] | None = None,
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Multi-reference (MIMO) irregular/asynchronous band-by-band multiple coherence R^2(B).

    Each entry in `references` is a dict with keys:
      - `"name"`: str label
      - `"t"`: 1D timestamp array (days)
      - `"y"`: 1D observation array
      - `"covariates"`: optional 2D nuisance covariate matrix for that reference

    Conditioning on the observed complex reference phasors preserves exact inter-reference
    collinearity, while generating `n_surrogates` matched irregular 1/f^{beta_hat} target
    surrogates quantifies exact null finite-sample R^2_null and bias-adjusted R_excess.
    """
    if not references:
        raise ValueError("`references` must contain at least one reference series")

    gen = np.random.default_rng(2026079) if rng is None else rng
    ty = np.asarray(t_target, dtype=np.float64).ravel()
    yy = np.asarray(y_target, dtype=np.float64).ravel()
    ry, _ = residualize_series(
        ty, yy, harmonics=harmonics, period=period, seasonality=seasonality,
        covariates=target_covariates, remove_linear_trend=True,
    )

    ref_names: list[str] = []
    ref_ts: list[np.ndarray] = []
    ref_rs: list[np.ndarray] = []
    for ref in references:
        tr_i = np.asarray(ref["t"], dtype=np.float64).ravel()
        yr_i = np.asarray(ref["y"], dtype=np.float64).ravel()
        rr_i, _ = residualize_series(
            tr_i, yr_i, harmonics=harmonics, period=period, seasonality=seasonality,
            covariates=ref.get("covariates"), remove_linear_trend=True,
        )
        ref_names.append(str(ref.get("name", f"ref_{len(ref_names)}")))
        ref_ts.append(tr_i)
        ref_rs.append(rr_i)

    p_refs = len(ref_ts)
    t_start = max([float(np.min(ty))] + [float(np.min(tr_i)) for tr_i in ref_ts])
    t_end = min([float(np.max(ty))] + [float(np.max(tr_i)) for tr_i in ref_ts])
    span = t_end - t_start
    if span <= 0.0:
        raise ValueError("Target and references have no common overlapping time window")

    dts = [float(np.median(np.diff(np.unique(ty))))] + [
        float(np.median(np.diff(np.unique(tr_i)))) for tr_i in ref_ts
    ]
    nyquist_period = 2.0 * max(dts)

    # Fit null FGTA covariance on target ONCE and draw batched surrogates
    if precomputed_target_null is not None:
        Qy, Ly, beta_y, f_y = precomputed_target_null
    else:
        Qy, Ly, beta_y, f_y = fit_null_cholesky_for_surrogates(
            ty, ry, harmonics=harmonics, period=period
        )

    n_s = int(n_surrogates)
    if n_s > 0:
        Sy = Qy @ (Ly @ gen.normal(size=(Ly.shape[0], n_s)))
        Q_ols_y = _design_with_trend_qr(
            ty, harmonics=harmonics, period=period, seasonality=seasonality, covariates=target_covariates
        )
        Sy = Sy - Q_ols_y @ (Q_ols_y.T @ Sy)
        Y_all = np.column_stack([ry, Sy])
    else:
        Y_all = ry[:, None]
    k_cols = Y_all.shape[1]

    band_summaries: list[dict[str, Any]] = []
    long_band_pass = False
    max_long_r_excess = 0.0

    for b_name, p_lo, p_hi in bands:
        eff_lo = max(float(p_lo), nyquist_period)
        eff_hi = min(float(p_hi), 0.75 * span)

        r2_sum = np.zeros(k_cols, dtype=np.float64)
        n_ok_freq = np.zeros(k_cols, dtype=np.float64)
        n_win_tot = 0
        n_freq_used = 0

        if eff_lo < eff_hi:
            periods = np.geomspace(eff_lo, eff_hi, n_freqs_per_band)
            for per in periods:
                omega = 2.0 * np.pi / float(per)
                step = max(0.5 * float(per), 15.0)
                margin = min(0.25 * float(per), 0.15 * span)
                if t_end - t_start <= 2.0 * margin:
                    centers = np.array([0.5 * (t_start + t_end)], dtype=np.float64)
                else:
                    n_c = max(2, int(np.floor((span - 2.0 * margin) / step)) + 1)
                    centers = np.linspace(t_start + margin, t_end - margin, n_c)

                Py, vy = _weighted_harmonic_operator(
                    ty, centers, omega, decay_c=decay_c, min_eff_n=min_eff_n
                )
                valid_all = vy.copy()
                ref_phasors_full: list[np.ndarray] = []
                for tr_i, rr_i in zip(ref_ts, ref_rs):
                    Pr_i, vr_i = _weighted_harmonic_operator(
                        tr_i, centers, omega, decay_c=decay_c, min_eff_n=min_eff_n
                    )
                    valid_all &= vr_i
                    ref_phasors_full.append(Pr_i @ rr_i)

                n_ok = int(np.sum(valid_all))
                # Require genuine residual degrees of freedom beyond P references
                if n_ok < max(4, p_refs + 2):
                    continue

                # Orthonormalize complex reference phasor columns via SVD (collinearity-safe)
                C_R_cols = []
                for c_r in ref_phasors_full:
                    v_r = c_r[valid_all]
                    nrm = float(np.linalg.norm(v_r))
                    if nrm > 1e-15:
                        C_R_cols.append(v_r / nrm)
                if not C_R_cols:
                    continue
                C_R = np.column_stack(C_R_cols)
                U_r, s_r, _ = np.linalg.svd(C_R, full_matrices=False)
                rank_r = int(np.sum(s_r > 1e-6 * float(s_r[0])))
                if rank_r == 0 or rank_r >= n_ok - 1:
                    continue
                Q_R = U_r[:, :rank_r]

                C_Y = Py[valid_all] @ Y_all  # (n_ok, 1 + n_surr)
                norm_y2 = np.sum(C_Y.real * C_Y.real + C_Y.imag * C_Y.imag, axis=0)
                good = norm_y2 > 1e-30
                if np.any(good):
                    proj = Q_R.conj().T @ C_Y[:, good]
                    proj_n2 = np.sum(proj.real * proj.real + proj.imag * proj.imag, axis=0)
                    r2_sum[good] += np.clip(proj_n2 / norm_y2[good], 0.0, 1.0)
                    n_ok_freq[good] += 1.0
                    n_win_tot += n_ok
                    n_freq_used += 1

        r2_vec = np.full(k_cols, np.nan, dtype=np.float64)
        valid_k = n_ok_freq > 0.0
        if np.any(valid_k):
            r2_vec[valid_k] = np.clip(r2_sum[valid_k] / n_ok_freq[valid_k], 0.0, 1.0)

        r2_o = float(r2_vec[0])
        r_o = float(np.sqrt(r2_o)) if np.isfinite(r2_o) else float("nan")
        n_arr = r2_vec[1:]
        n_arr = n_arr[np.isfinite(n_arr)]
        if n_arr.size > 0 and np.isfinite(r2_o):
            r2_nm = float(np.mean(n_arr))
            r2_q95 = float(np.quantile(n_arr, 0.95))
            p_val = float((1 + np.sum(n_arr >= r2_o)) / (1 + n_arr.size))
            r2_ex = float(max(0.0, (r2_o - r2_nm) / max(1.0 - r2_nm, 1e-6)))
            r_ex = float(np.sqrt(r2_ex))
        else:
            r2_nm, r2_q95, p_val, r2_ex, r_ex = (
                float("nan"), float("nan"), float("nan"), float("nan"), float("nan")
            )

        dt_chg = None
        if np.isfinite(r2_ex) and beta_y < 2.95:
            dt_chg = float(100.0 * (((1.0 - min(r2_ex, 0.999)) ** (1.0 / (3.0 - beta_y))) - 1.0))

        if p_hi >= 550.0 and np.isfinite(r_ex):
            max_long_r_excess = max(max_long_r_excess, r_ex)
            if r_ex >= 0.70 and np.isfinite(p_val) and p_val <= 0.05:
                long_band_pass = True

        band_summaries.append({
            "band_name": b_name,
            "period_lo_days": float(p_lo),
            "period_hi_days": float(p_hi),
            "n_freqs": int(n_freq_used),
            "n_valid_windows": int(n_win_tot),
            "R2_obs": r2_o,
            "R_obs": r_o,
            "R2_null_mean": r2_nm,
            "R2_null_q95": r2_q95,
            "R2_excess": r2_ex,
            "R_excess": r_ex,
            "p_value_surr": p_val,
            "detection_time_change_pct": dt_chg,
        })

    return {
        "n_target": int(ty.size),
        "n_refs": int(p_refs),
        "ref_names": ref_names,
        "overlap_years": float(span / 365.25),
        "target_beta_hat": beta_y,
        "target_f_hat": f_y,
        "max_long_band_R_excess": float(max_long_r_excess),
        "a7_decision": "GO_MIMO_INTERFEROMETER" if long_band_pass else "NO_GO_STAY_STAGE1",
        "bands": band_summaries,
    }
