"""Unit tests for Stage 2 Entry Gate (Amendment A7) irregular-grid coherence pilot."""

from __future__ import annotations

import numpy as np

import fgta_stage1 as fg
from benchmarks.a7_coherence import (
    compute_irregular_band_coherence,
    run_a7_coherence_pilot_pair,
    run_a7_mimo_coherence_pilot,
)
from benchmarks.generators import generate_fgta_variogram


def test_a7_detects_coherent_asynchronous_1f_pair_and_flags_ref_trend() -> None:
    """Two coherent 1/f^1.2 series on asynchronous irregular monthly dates trigger A7 GO."""
    rng = np.random.default_rng(20260701)
    # 18 years of monthly sampling on DIFFERENT (asynchronous) dates + missing gaps
    t_shared = np.arange(0.0, 18.0 * 365.25, 15.0)
    Z_common, _ = generate_fgta_variogram(t_shared, beta=1.2, alpha_f=1.0, zeta=-3.0, n_reps=1, rng=rng)
    Z_indep_y, _ = generate_fgta_variogram(t_shared, beta=1.2, alpha_f=1.0, zeta=-3.0, n_reps=1, rng=rng)
    Z_indep_r, _ = generate_fgta_variogram(t_shared, beta=1.2, alpha_f=1.0, zeta=-3.0, n_reps=1, rng=rng)

    # Target sampled on even biweekly indices (~monthly), reference on odd indices (15d asynchronous!)
    idx_y = np.arange(0, t_shared.size, 2)
    idx_r = np.arange(1, t_shared.size, 2)
    # Drop a few gaps from each independently
    idx_y = idx_y[(idx_y < 100) | (idx_y > 110)]
    idx_r = idx_r[(idx_r < 220) | (idx_r > 232)]

    ty, tr = t_shared[idx_y], t_shared[idx_r]
    rho_true = 0.90
    y_target = rho_true * Z_common[0, idx_y] + np.sqrt(1.0 - rho_true**2) * Z_indep_y[0, idx_y]
    y_ref = Z_common[0, idx_r] + 0.15 * Z_indep_r[0, idx_r]

    res = run_a7_coherence_pilot_pair(
        ty, y_target, tr, y_ref, n_surrogates=60, run_ref_trend_check=True, rng=rng
    )
    assert res["overlap_years"] > 17.0
    assert res["max_long_band_r"] >= 0.70, f"Expected high multi-year coherence, got {res['max_long_band_r']}"
    assert res["a7_decision"] in ("GO_MODEL_1A", "GO_MODEL_1B_FORCED_REF")

    # Inject a strong trend (~5+ SE relative to std(Z_common) ~ 5) into reference -> must flag GO_MODEL_1B_FORCED_REF
    y_ref_forced = y_ref + 2.5 * ((tr - tr.mean()) / 365.25)
    res_forced = run_a7_coherence_pilot_pair(
        ty, y_target, tr, y_ref_forced, n_surrogates=60, run_ref_trend_check=True, rng=rng
    )
    assert res_forced["ref_trend_check"]["detectable_ref_trend"] is True
    assert res_forced["a7_decision"] == "GO_MODEL_1B_FORCED_REF"

    # Verify precomputed_ref_trend bypasses redundant Stage 1 fit cleanly
    res_pre = run_a7_coherence_pilot_pair(
        ty,
        y_target,
        tr,
        y_ref_forced,
        n_surrogates=30,
        run_ref_trend_check=False,
        precomputed_ref_trend=res_forced["ref_trend_check"],
        rng=rng,
    )
    assert res_pre["a7_decision"] == "GO_MODEL_1B_FORCED_REF"


def test_a7_rejects_independent_1f_pair_despite_shared_seasonality_and_flow() -> None:
    """Independent 1/f^1.2 residuals sharing strong seasonality + flow must return NO_GO."""
    rng = np.random.default_rng(20260702)
    t_y = np.sort(np.arange(180, dtype=np.float64) * 30.0 + rng.uniform(-4.0, 4.0, size=180))
    t_r = np.sort(np.arange(180, dtype=np.float64) * 30.0 + rng.uniform(-4.0, 4.0, size=180))

    # Shared continuous daily discharge driving both sites strongly
    t_daily = np.arange(-10.0, max(t_y.max(), t_r.max()) + 10.0, 1.0)
    log_q_daily = 1.5 * np.sin(2.0 * np.pi * t_daily / 365.25) + 0.4 * rng.normal(size=t_daily.size)
    q_daily = np.exp(log_q_daily)
    q_y = np.interp(t_y, t_daily, q_daily)
    q_r = np.interp(t_r, t_daily, q_daily)

    # Independent 1/f^1.2 fractal residuals
    ey, _ = generate_fgta_variogram(t_y, beta=1.2, alpha_f=1.0, zeta=-2.5, n_reps=1, rng=rng)
    er, _ = generate_fgta_variogram(t_r, beta=1.2, alpha_f=1.0, zeta=-2.5, n_reps=1, rng=rng)

    y_target = 3.0 * np.cos(2.0 * np.pi * t_y / 365.25) + 1.8 * np.log(q_y) + ey[0]
    y_ref = 3.0 * np.cos(2.0 * np.pi * t_r / 365.25) + 1.8 * np.log(q_r) + er[0]

    cov_y = fg.flow_covariates(q_y, times=t_y, continuous_times=t_daily, continuous_discharge=q_daily, antecedent_taus=(30.0,))
    cov_r = fg.flow_covariates(q_r, times=t_r, continuous_times=t_daily, continuous_discharge=q_daily, antecedent_taus=(30.0,))

    res = run_a7_coherence_pilot_pair(
        t_y, y_target, t_r, y_ref,
        target_covariates=cov_y, ref_covariates=cov_r,
        n_surrogates=60, run_ref_trend_check=False, rng=rng,
    )
    assert res["a7_decision"] == "NO_GO_STAY_STAGE1", f"False GO on independent pair: {res}"


def test_a7_lag_invariant_coherence_and_group_delay() -> None:
    """Lag-invariant coherence recovers r~1 and group delay ~150d when zero-phase band sum cancels."""
    rng = np.random.default_rng(20260703)
    t_grid = np.arange(0.0, 25.0 * 365.25, 10.0)
    Z, _ = generate_fgta_variogram(t_grid, beta=1.4, alpha_f=1.0, zeta=-4.0, n_reps=1, rng=rng)
    idx = np.arange(20, t_grid.size, 3)  # ~monthly (30d)
    t = t_grid[idx]
    ref = Z[0, idx]
    tgt = Z[0, idx - 15]  # Target lags Reference by exact 150 days

    coh = compute_irregular_band_coherence(t, tgt, t, ref)
    # Zero-phase band sum suffers strong phase-wrapping cancellation at 150d lag,
    # whereas lag-invariant per-frequency r2_mag stays high (bounded only by wavelet overlap ~exp(-lag^2/4*sigma_t^2))
    assert coh["sub_annual_60_240d"]["r2"] < 0.15
    assert coh["sub_annual_60_240d"]["r2_mag"] > 0.45
    assert coh["annual_240_550d"]["r2"] < 0.60
    assert coh["annual_240_550d"]["r2_mag"] > 0.85
    assert coh["interannual_1.5_4yr"]["r2_mag"] > 0.95
    assert 125.0 <= coh["sub_annual_60_240d"]["group_delay_days"] <= 175.0
    assert 125.0 <= coh["annual_240_550d"]["group_delay_days"] <= 175.0


def test_a7_mimo_detects_split_references_and_rejects_null() -> None:
    """MIMO multiple coherence detects target split across 2 orthogonal refs and rejects null."""
    rng = np.random.default_rng(20260704)
    t_grid = np.arange(0.0, 22.0 * 365.25, 15.0)
    R1, _ = generate_fgta_variogram(t_grid, beta=1.4, alpha_f=1.0, zeta=-3.5, n_reps=1, rng=rng)
    R2, _ = generate_fgta_variogram(t_grid, beta=1.4, alpha_f=1.0, zeta=-3.5, n_reps=1, rng=rng)
    E_null, _ = generate_fgta_variogram(t_grid, beta=1.4, alpha_f=1.0, zeta=-3.5, n_reps=1, rng=rng)

    idx = np.arange(12, t_grid.size, 2)  # ~monthly (30d)
    t = t_grid[idx]
    r1 = R1[0, idx] / np.std(R1[0, idx])
    r2 = R2[0, idx] / np.std(R2[0, idx])
    r1_lag = R1[0, idx - 6] / np.std(R1[0, idx])  # 90d lagged
    e_n = E_null[0, idx] / np.std(E_null[0, idx])

    y_split = 0.68 * r1_lag + 0.68 * r2 + 0.25 * e_n
    refs = [{"name": "R1", "t": t, "y": r1}, {"name": "R2", "t": t, "y": r2}]

    res_sig = run_a7_mimo_coherence_pilot(t, y_split, refs, n_surrogates=80, rng=rng)
    assert res_sig["max_long_band_R_excess"] >= 0.70, f"Expected MIMO GO, got {res_sig}"
    assert res_sig["a7_decision"] == "GO_MIMO_INTERFEROMETER"

    # Pure independent target must return NO_GO
    res_null = run_a7_mimo_coherence_pilot(t, e_n, refs, n_surrogates=80, rng=rng)
    assert res_null["a7_decision"] == "NO_GO_STAY_STAGE1", f"False MIMO GO on null: {res_null}"
