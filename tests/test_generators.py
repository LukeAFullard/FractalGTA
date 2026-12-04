"""Verification tests for Stage 1 neutral calibration DGPs and sampling masks (A3 & A15)."""

from __future__ import annotations

import numpy as np

from benchmarks.generators import (
    DEFAULT_OU_LAMBDA_MAX,
    DEFAULT_PHYSICAL_CUTOFF_DAYS,
    generate_exact_fgn_fbm_ou,
    generate_fgta_variogram,
    generate_spectral_fft,
    make_core_masks,
)


def test_core_masks_geometry() -> None:
    masks = make_core_masks(burst_step_hours=7.0)
    assert set(masks) == {"regular_monthly", "jittered_gaps", "cadence_switch", "burst"}
    assert masks["regular_monthly"].size == 150
    assert masks["burst"].size > 1200
    for name, t in masks.items():
        assert np.all(np.diff(t) > 1e-6), f"Duplicate or near-duplicate timestamps in mask {name}"


def test_calibration_dgps_mask_invariant_cutoff_and_finite() -> None:
    masks = make_core_masks(burst_step_hours=24.0)
    rng = np.random.default_rng(77)

    # DGP 1 (extended 10xT FFT) — verify mask-invariant physical cutoff & finite outputs
    for beta in [0.2, 1.0, 2.4]:
        y_mon, meta_mon = generate_spectral_fft(masks["regular_monthly"], beta=beta, n_reps=4, rng=rng)
        y_b, meta_b = generate_spectral_fft(masks["burst"], beta=beta, n_reps=4, rng=rng)
        assert y_mon.shape == (4, masks["regular_monthly"].size)
        assert y_b.shape == (4, masks["burst"].size)
        assert np.all(np.isfinite(y_mon)) and np.all(np.isfinite(y_b))
        assert meta_mon["delta_cut_days"] == DEFAULT_PHYSICAL_CUTOFF_DAYS
        assert meta_b["delta_cut_days"] == DEFAULT_PHYSICAL_CUTOFF_DAYS
        assert meta_mon["extend_ratio"] >= 10.0

    # DGP 2 (exact fGn/fBm + dense OU at beta=1.0)
    for beta in [0.2, 1.0, 2.0]:
        y_mon, meta_mon = generate_exact_fgn_fbm_ou(masks["regular_monthly"], beta=beta, n_reps=4, rng=rng)
        y_b, meta_b = generate_exact_fgn_fbm_ou(masks["burst"], beta=beta, n_reps=4, rng=rng)
        assert np.all(np.isfinite(y_mon)) and np.all(np.isfinite(y_b))
        if beta == 1.0:
            assert meta_mon["lambda_max"] == DEFAULT_OU_LAMBDA_MAX
            assert meta_b["lambda_max"] == DEFAULT_OU_LAMBDA_MAX
        elif beta < 1.0:
            assert meta_mon["delta_cut_days"] == DEFAULT_PHYSICAL_CUTOFF_DAYS
            assert meta_b["delta_cut_days"] == DEFAULT_PHYSICAL_CUTOFF_DAYS

    # DGP 3 (FGTA variogram)
    y_fg, _ = generate_fgta_variogram(masks["cadence_switch"], beta=1.5, alpha_f=1.0, zeta=-2.5, n_reps=3, rng=rng)
    assert y_fg.shape == (3, masks["cadence_switch"].size)
    assert np.all(np.isfinite(y_fg))


def test_layer1_contrast_diagnostic_monthly_and_burst() -> None:
    import fgta_stage1 as fg

    rng = np.random.default_rng(88)
    masks = make_core_masks(burst_step_hours=24.0)
    t_mon = masks["regular_monthly"]
    y_f, _ = generate_exact_fgn_fbm_ou(t_mon, beta=1.5, n_reps=1, rng=rng)
    diag = fg.layer1_contrast_diagnostic(t_mon, y_f[0], beta_pilot=1.5)
    assert diag["taus"].size >= 5
    assert np.all(np.isfinite(diag["s_hat"])) and np.all(diag["s_hat"] > 0.0)
    # Persistent beta=1.5 should show larger fluctuations at multi-year vs short scales
    assert float(diag["s_hat"][-1]) > float(diag["s_hat"][0])


def test_dgp1_fft_burst_7h_variogram_fidelity() -> None:
    """Amendment A19: DGP 1 cubic 1.5h FFT preserves 7h-to-14h Brownian variogram scaling."""
    masks = make_core_masks(burst_step_hours=7.0)
    t_b = masks["burst"]
    rng = np.random.default_rng(202619)
    Y, meta = generate_spectral_fft(t_b, beta=2.0, n_reps=16, rng=rng)
    assert meta["delta_cut_days"] == DEFAULT_PHYSICAL_CUTOFF_DAYS <= 0.0625
    bi = np.where((t_b >= 2005.0) & (t_b <= 2360.0))[0]
    g1 = 0.5 * float(np.mean((Y[:, bi[1:]] - Y[:, bi[:-1]]) ** 2))
    g2 = 0.5 * float(np.mean((Y[:, bi[2:]] - Y[:, bi[:-2]]) ** 2))
    beta_eff = 1.0 + float(np.log(g2 / g1) / np.log(2.0))
    # Old 0.25d linear interpolation gave g1=0.0059 and beta_eff=2.38; A19 gives g1~0.0091, beta_eff~2.04
    assert g1 > 0.0078, f"7h variance overly attenuated: g1={g1:.5f}"
    assert 1.85 <= beta_eff <= 2.15, f"7h-to-14h slope distorted: beta_eff={beta_eff:.3f}"


