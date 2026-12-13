"""Mathematical verification and end-to-end tests for fgta_scaling."""

from __future__ import annotations

import json
import numpy as np
import pytest
from scipy import integrate, linalg, special

import fgta_stage1 as fg
from fgta_scaling import (
    DAYS_PER_YEAR,
    F_REF_DAY,
    BilinearScalingResult,
    ScalingAssessment,
    build_bochner_grid,
    build_cancellation_free_fourier_basis,
    build_contrast_basis,
    build_design_matrix,
    estimate_mad_haar,
    estimate_multitaper_nufft,
    estimate_regularized_sf,
    estimate_reml_bochner_gp,
    estimate_scaling,
    eval_bochner_variogram,
    eval_psd,
    make_irregular_mask,
    simulate_continuous_psd,
)
from fgta_scaling.reml_bochner_gp import (
    _build_workspace,
    _eval_reml_loglik_and_grad,
    _optimize_and_laplace,
    _pack_params,
    _unpack_params_and_prior,
)
from fgta_scaling.workflow import _build_triage


def test_bochner_quadrature_exact_drw_and_quad() -> None:
    """Verify Bochner variogram matches analytical DRW and scipy.integrate.quad."""
    rng = np.random.default_rng(101)
    t = make_irregular_mask("long_30yr_jitter", rng)
    grid = build_bochner_grid(t, f_cut_day=0.5)

    # 1. Exact analytical Ornstein-Uhlenbeck / DRW: beta1=0, beta2=2, kappa=2
    f_b_yr = 0.5
    f_b_day = f_b_yr / DAYS_PER_YEAR
    # Unnormalized S_drw(f) = 1 / (1 + (f / fb)^2); eval_psd divides by S_unnorm(F_REF_DAY)
    s_ref_unnorm = 1.0 / (1.0 + (F_REF_DAY / f_b_day) ** 2)
    lags = np.array([90.0, 365.0, 1500.0, 5000.0])

    # Analytical integral over [0, inf): (pi * fb / 2) * (1 - exp(-2*pi*fb*Delta))
    # Subtract unresolved upper tail [0.5, inf) for exact comparison with f_cut=0.5
    gamma_num = eval_bochner_variogram(
        lags, grid, model="convex", beta1=0.0, beta2=2.0, f_break_day=f_b_day, kappa=2.0
    ) * s_ref_unnorm
    gamma_inf = 0.5 * np.pi * f_b_day * (1.0 - np.exp(-2.0 * np.pi * f_b_day * lags))
    tail_above_cut = (f_b_day**2) / 0.5  # int_0.5^inf (fb/f)^2 df
    gamma_analytic = gamma_inf - tail_above_cut
    rel_err_drw = np.max(np.abs(gamma_num - gamma_analytic) / gamma_analytic)
    assert rel_err_drw < 1.0e-2, f"DRW variogram rel error {rel_err_drw:.4e} exceeded 1%"

    # 2. Match scipy.integrate.quad on resolved domain [f_low, f_split] across models & beta up to 2.5
    cases = [
        ("single", 0.5, None, None),
        ("single", 1.0, None, None),
        ("single", 1.8, None, None),
        ("single", 2.5, None, None),
        ("convex", 0.4, 1.8, 0.6 / DAYS_PER_YEAR),
        ("concave", 1.8, 0.5, 0.6 / DAYS_PER_YEAR),
    ]
    test_lags = np.array([15.0, 30.0, 180.0, 1000.0, 5000.0, 9500.0])
    for model, b1, b2, fb in cases:
        g_grid = eval_bochner_variogram(
            test_lags, grid, model=model, beta1=b1, beta2=b2, f_break_day=fb, include_tail=False
        )
        for lag, val in zip(test_lags, g_grid):
            ref, _ = integrate.quad(
                lambda f: float(
                    (1.0 - np.cos(2.0 * np.pi * f * lag))
                    * eval_psd(np.array([f]), model=model, beta1=b1, beta2=b2, f_break_day=fb)[0]
                ),
                grid.f_low,
                grid.f_split,
                limit=500,
                epsrel=1e-6,
            )
            rel_err = abs(val - ref) / max(ref, 1e-12)
            assert rel_err < 1.0e-3, f"Quad mismatch for {model} b1={b1}, lag={lag}: {rel_err:.4e}"


def test_cancellation_free_contrast_equivalence() -> None:
    """Verify Q^T (-Gamma_resolved) Q == U D U^T to <1e-10 even at beta=2.7."""
    rng = np.random.default_rng(102)
    t = make_irregular_mask("med_10yr_gapped", rng)
    X = build_design_matrix(t, harmonics=2, period=DAYS_PER_YEAR, include_trend=True)
    Q, _ = build_contrast_basis(X)
    grid = build_bochner_grid(t, f_cut_day=0.5)
    F = build_cancellation_free_fourier_basis(t, grid.freqs)
    U = Q.T @ F

    lag_mat = np.abs(t[:, None] - t[None, :])
    for beta in (0.3, 1.0, 2.0, 2.7):
        Gamma = eval_bochner_variogram(lag_mat, grid, model="single", beta1=beta, include_tail=False)
        V_exact = -(Q.T @ Gamma @ Q)
        s = eval_psd(grid.freqs, model="single", beta1=beta)
        d = np.concatenate([grid.weights * s, grid.weights * s])
        V_basis = (U * d[None, :]) @ U.T
        rel_err = linalg.norm(V_exact - V_basis) / max(linalg.norm(V_exact), 1e-12)
        assert rel_err < 1.0e-10, f"Contrast equivalence error {rel_err:.2e} at beta={beta}"


def test_reml_analytic_gradients() -> None:
    """Verify analytical REML gradients match central finite differences to <1e-7."""
    rng = np.random.default_rng(103)
    t = make_irregular_mask("med_10yr_gapped", rng)
    sim = simulate_continuous_psd(t, "convex", 0.5, rng, beta2=1.8, f_break_yr=0.8)
    ws = _build_workspace(t, sim["y"], harmonics=2, period=DAYS_PER_YEAR, include_trend=True, covariates=None, f_cut_day=0.5, max_resolved_modes=450)

    for use_wnug in (False, True):
        if use_wnug:
            inv_w = 1.0 + rng.uniform(0.0, 2.0, size=t.size)
            ws.W_nug = (ws.Q.T * inv_w[None, :]) @ ws.Q
        else:
            ws.W_nug = None

        for model, b1, b2, fb in [
            ("single", 1.35, None, None),
            ("convex", 0.55, 1.85, 0.7 / DAYS_PER_YEAR),
            ("concave", 1.75, 0.65, 0.7 / DAYS_PER_YEAR),
        ]:
            f_nug = 0.14
            ll, grads, _ = _eval_reml_loglik_and_grad(ws, model, b1, b2, fb, f_nug, compute_grad=True)
            assert np.isfinite(ll)
            eps = 1e-6

            ll_p, _, _ = _eval_reml_loglik_and_grad(ws, model, b1 + eps, b2, fb, f_nug, compute_grad=False)
            ll_m, _, _ = _eval_reml_loglik_and_grad(ws, model, b1 - eps, b2, fb, f_nug, compute_grad=False)
            assert abs(grads["beta1"] - (ll_p - ll_m) / (2 * eps)) < 1e-6

            if model != "single" and b2 is not None:
                ll_p, _, _ = _eval_reml_loglik_and_grad(ws, model, b1, b2 + eps, fb, f_nug, compute_grad=False)
                ll_m, _, _ = _eval_reml_loglik_and_grad(ws, model, b1, b2 - eps, fb, f_nug, compute_grad=False)
                assert abs(grads["beta2"] - (ll_p - ll_m) / (2 * eps)) < 1e-6

            ll_p, _, _ = _eval_reml_loglik_and_grad(ws, model, b1, b2, fb, f_nug + eps, compute_grad=False)
            ll_m, _, _ = _eval_reml_loglik_and_grad(ws, model, b1, b2, fb, f_nug - eps, compute_grad=False)
            assert abs(grads["f_nug"] - (ll_p - ll_m) / (2 * eps)) < 1e-6


def test_spd_and_dpocon_conditioning_all_masks() -> None:
    """Verify strict SPD, zero jitter, and healthy dpocon conditioning across all masks and beta in (0.1, 2.8)."""
    rng = np.random.default_rng(104)
    for mask_kind in ("short_4yr", "med_10yr_gapped", "cadence_switch_15yr", "long_30yr_jitter"):
        t = make_irregular_mask(mask_kind, rng)
        y = rng.normal(size=t.size)
        ws = _build_workspace(t, y, harmonics=2, period=DAYS_PER_YEAR, include_trend=True, covariates=None, f_cut_day=0.5, max_resolved_modes=650)
        for beta in (0.1, 0.5, 1.0, 1.5, 2.2, 2.8):
            ll, _, info = _eval_reml_loglik_and_grad(
                ws, "single", beta, None, None, 0.05, compute_grad=False, audit_cond=True
            )
            assert np.isfinite(ll)
            assert info["jitter_used"] == 0.0
        for model, b1, b2 in [("convex", 0.3, 2.3), ("concave", 2.3, 0.4)]:
            ll, _, info = _eval_reml_loglik_and_grad(
                ws, model, b1, b2, 0.6 / DAYS_PER_YEAR, 0.05, compute_grad=False, audit_cond=True
            )
            assert np.isfinite(ll)
            assert info["jitter_used"] == 0.0
        assert ws.jitter_count == 0
        assert ws.max_cond_pocon < 1.0e8, f"High condition number {ws.max_cond_pocon:.2e} on {mask_kind}"


def test_laplace_evidence_vs_2d_quadrature() -> None:
    """Verify M0 Laplace marginal evidence matches 2D Gauss-Legendre integration within 0.3 nats."""
    rng = np.random.default_rng(105)
    t = make_irregular_mask("med_10yr_gapped", rng)[:80]
    sim = simulate_continuous_psd(t, "single", 1.15, rng, nugget_30d_frac=0.10)
    ws = _build_workspace(t, sim["y"], harmonics=2, period=DAYS_PER_YEAR, include_trend=True, covariates=None, f_cut_day=0.5, max_resolved_modes=450)

    starts = [_pack_params(0.6, None, 0.10, "single", 0.3), _pack_params(1.4, None, 0.10, "single", 0.3)]
    lap = _optimize_and_laplace(ws, "single", None, starts, min_jump=0.3, kappa=4.0)

    # Brute-force 2D Gauss-Legendre over unit-square (s1, sn) in (0, 1)^2
    n_gl = 24
    u_gl, w_gl = np.polynomial.legendre.leggauss(n_gl)
    s_nodes = 0.5 * (u_gl + 1.0)
    w_nodes = 0.5 * w_gl

    log_terms = []
    for i, s1 in enumerate(s_nodes):
        for j, sn in enumerate(s_nodes):
            u_vec = np.array([special.logit(s1), special.logit(sn)], dtype=np.float64)
            b1, _, fn, log_p_u, _, _ = _unpack_params_and_prior(u_vec, "single", None, 0.3)
            # p_s(s1, sn) = p_u(u) * (1 / (s1*(1-s1)*sn*(1-sn)))
            log_p_s = log_p_u - np.log(s1 * (1.0 - s1)) - np.log(sn * (1.0 - sn))
            ll, _, _ = _eval_reml_loglik_and_grad(ws, "single", b1, None, None, fn, compute_grad=False)
            log_terms.append(ll + log_p_s + np.log(w_nodes[i] * w_nodes[j]))
    log_z_quad = float(special.logsumexp(log_terms))
    diff = abs(lap["log_z"] - log_z_quad)
    assert diff < 0.30, f"Laplace log Z ({lap['log_z']:.3f}) vs 2D quad ({log_z_quad:.3f}) diff={diff:.3f}"


def test_end_to_end_recovery_all_estimators() -> None:
    """Smoke & recovery test for all 4 estimators + Student-t GP on 30-yr irregular series."""
    rng = np.random.default_rng(106)
    t_long = make_irregular_mask("long_30yr_jitter", rng)

    # 1. Single beta = 1.10
    sim_single = simulate_continuous_psd(t_long, "single", 1.10, rng, nugget_30d_frac=0.08)
    for fn in (
        estimate_reml_bochner_gp,
        lambda t, y: estimate_reml_bochner_gp(t, y, robust_t_df=4.0),
        estimate_mad_haar,
        estimate_multitaper_nufft,
        estimate_regularized_sf,
    ):
        res = fn(t_long, sim_single["y"])
        assert np.isfinite(res.beta_single)
        assert abs(res.beta_single - 1.10) < 0.45, f"{res.method} beta_single={res.beta_single:.2f}"

    # 2. Strong convex break 0.30 -> 2.00 at f_b = 0.7 / yr
    sim_conv = simulate_continuous_psd(
        t_long, "convex", 0.30, rng, beta2=2.00, f_break_yr=0.70, nugget_30d_frac=0.05
    )
    gp_conv = estimate_reml_bochner_gp(t_long, sim_conv["y"])
    assert gp_conv.selected_model == "convex"
    assert gp_conv.delta_evidence > 2.0
    assert gp_conv.beta_low < gp_conv.beta_high - 0.4
    assert gp_conv.break_resolvable

    # 3. Verify outlier-contaminated series triggers tail-thresholded Student-t weights
    sim_out = simulate_continuous_psd(
        t_long, "single", 1.10, rng, nugget_30d_frac=0.08, outlier_frac=0.03, outlier_scale_sd=4.0
    )
    gp_out_t = estimate_reml_bochner_gp(t_long, sim_out["y"], robust_t_df=4.0)
    assert gp_out_t.diagnostics["obs_weights_min"] is not None
    assert gp_out_t.diagnostics["obs_weights_min"] < 0.5
    assert np.isfinite(gp_out_t.beta_low) and np.isfinite(gp_out_t.beta_high)

    # 4. Verify all 4 estimators execute cleanly on all 4 masks
    for mask_kind in ("short_4yr", "med_10yr_gapped", "cadence_switch_15yr", "long_30yr_jitter"):
        t_m = make_irregular_mask(mask_kind, rng)
        y_m = simulate_continuous_psd(t_m, "concave", 1.8, rng, beta2=0.5, f_break_yr=0.8)["y"]
        for fn in (estimate_reml_bochner_gp, estimate_mad_haar, estimate_multitaper_nufft, estimate_regularized_sf):
            r = fn(t_m, y_m)
            assert np.isfinite(r.beta_low) and np.isfinite(r.beta_high)


def test_estimate_scaling_workflow_and_serialization() -> None:
    """Verify estimate_scaling workflow returns valid ScalingAssessment, summary(), and JSON-safe to_dict()."""
    rng = np.random.default_rng(106)
    t_long = make_irregular_mask("long_30yr_jitter", rng)

    sim_single = simulate_continuous_psd(t_long, "single", 1.10, rng, nugget_30d_frac=0.08)
    res_single = estimate_scaling(t_long, sim_single["y"])
    assert isinstance(res_single, ScalingAssessment)
    assert res_single.selected_model == "single"
    assert res_single.cross_check is not None
    assert res_single.topology_agreement is True
    assert res_single.confidence == "high"
    assert abs(res_single.beta_single - 1.10) < 0.40
    assert "reml_bochner_gp:" in res_single.primary.summary()
    assert "Confidence" in res_single.summary()

    d_single = res_single.to_dict()
    encoded = json.dumps(d_single)
    decoded = json.loads(encoded)
    assert decoded["selected_model"] == "single"
    assert decoded["cross_check"]["method"] == "regularized_sf"
    assert json.loads(json.dumps(res_single.primary.to_dict()))["method"] == "reml_bochner_gp"

    sim_conv = simulate_continuous_psd(
        t_long, "convex", 0.30, rng, beta2=2.00, f_break_yr=0.70, nugget_30d_frac=0.05
    )
    res_conv = estimate_scaling(t_long, sim_conv["y"])
    assert res_conv.selected_model == "convex"
    assert res_conv.break_resolvable is True
    assert res_conv.f_break_yr is not None and res_conv.period_break_yr is not None
    assert res_conv.beta_low < res_conv.beta_high
    assert json.loads(json.dumps(res_conv.to_dict()))["selected_model"] == "convex"


def test_estimate_scaling_robust_and_options() -> None:
    """Verify robust=True, cross_check=False, and invalid parameter errors in estimate_scaling."""
    rng = np.random.default_rng(208)
    t_med = make_irregular_mask("med_10yr_gapped", rng)
    sim_out = simulate_continuous_psd(
        t_med, "single", 1.10, rng, nugget_30d_frac=0.08, outlier_frac=0.05, outlier_scale_sd=4.5
    )

    res_rob = estimate_scaling(t_med, sim_out["y"], robust=True)
    assert res_rob.primary.method == "reml_bochner_gp_t"
    w_min = res_rob.primary.diagnostics.get("obs_weights_min")
    assert w_min is not None and w_min < 0.8
    assert any("down-weighted" in n for n in res_rob.notes)

    sim_clean = simulate_continuous_psd(t_med, "single", 1.10, rng, nugget_30d_frac=0.08)
    res_no_cc = estimate_scaling(t_med, sim_clean["y"], cross_check=False)
    assert res_no_cc.cross_check is None
    assert res_no_cc.topology_agreement is None
    assert res_no_cc.beta_single_diff is None
    # Without the cross-check the tier is at most "moderate"; estimate_beta caps it further
    # when the record does not determine beta (audit F1).
    expected = {"resolved": "moderate", "weak": "moderate", "unresolved": "low"}[res_no_cc.beta.status]
    assert res_no_cc.confidence == expected
    assert res_no_cc.beta_single == res_no_cc.beta.beta_mle
    assert estimate_scaling(t_med, sim_clean["y"], cross_check=False, beta_interval=False).beta is None
    assert "disabled/unavailable" in res_no_cc.summary()

    with pytest.raises(ValueError, match="robust_t_df"):
        estimate_scaling(t_med, sim_clean["y"], robust_t_df=0.0)
    with pytest.raises(ValueError, match="robust_t_df"):
        estimate_scaling(t_med, sim_clean["y"], robust_t_df=-2.0)
    with pytest.raises(ValueError, match="period"):
        estimate_scaling(t_med, sim_clean["y"], period=0.0)


def test_fgta_stage1_flow_covariates_interop() -> None:
    """Verify fgta_stage1.flow_covariates passes directly into estimate_scaling with zero jitter."""
    rng = np.random.default_rng(209)
    t_med = make_irregular_mask("med_10yr_gapped", rng)
    q = np.exp(simulate_continuous_psd(t_med, "single", 1.0, rng)["y"] * 0.5 + 2.0)
    y = simulate_continuous_psd(t_med, "single", 1.1, rng)["y"] + 0.6 * np.log(q)

    cov1 = fg.flow_covariates(q, times=t_med, log_transform=True, seasonal_interaction=False)
    res1 = estimate_scaling(t_med, y, covariates=cov1)
    assert np.isfinite(res1.beta_single)
    assert res1.selected_model in {"single", "convex", "concave"}
    assert res1.primary.diagnostics["jitter_count"] == 0

    cov2 = fg.flow_covariates(
        q, times=t_med, log_transform=True, seasonal_interaction=True, harmonics=2
    )
    res2 = estimate_scaling(t_med, y, covariates=cov2)
    assert np.isfinite(res2.beta_single)
    assert res2.selected_model in {"single", "convex", "concave"}
    assert res2.primary.diagnostics["jitter_count"] == 0


def test_duplicate_timestamps_and_unsorted_inputs() -> None:
    """Verify same-day duplicate samples and unsorted input arrays execute cleanly and identically."""
    rng = np.random.default_rng(210)
    t_base = make_irregular_mask("med_10yr_gapped", rng)[:60]
    y_base = simulate_continuous_psd(t_base, "single", 1.15, rng)["y"]
    cov_base = rng.normal(size=(t_base.size, 1))

    dup_idx = np.array([5, 22, 47])
    t_dup = np.concatenate([t_base, t_base[dup_idx]])
    y_dup = np.concatenate([y_base, y_base[dup_idx] + rng.normal(0.0, 0.05, size=3)])
    cov_dup = np.vstack([cov_base, cov_base[dup_idx]])

    order = np.argsort(t_dup, kind="mergesort")
    t_sorted, y_sorted, cov_sorted = t_dup[order], y_dup[order], cov_dup[order]
    res_sorted = estimate_scaling(t_sorted, y_sorted, covariates=cov_sorted, cross_check=True)

    perm = rng.permutation(t_dup.size)
    res_perm = estimate_scaling(t_dup[perm], y_dup[perm], covariates=cov_dup[perm], cross_check=True)

    assert np.isfinite(res_sorted.beta_single)
    assert res_sorted.primary.diagnostics["jitter_count"] == 0
    assert res_sorted.selected_model == res_perm.selected_model
    assert abs(res_sorted.beta_single - res_perm.beta_single) < 1e-8
    assert abs(res_sorted.delta_evidence - res_perm.delta_evidence) < 1e-6


def _mk_res(
    method: str,
    model: str,
    beta_single: float,
    *,
    beta_low: float | None = None,
    beta_high: float | None = None,
    f_break_yr: float | None = None,
    resolvable: bool = False,
    delta_evidence: float = 0.0,
    obs_weights_min: float | None = None,
) -> BilinearScalingResult:
    b_l = beta_single if beta_low is None else beta_low
    b_h = beta_single if beta_high is None else beta_high
    p_b = None if f_break_yr is None else 1.0 / f_break_yr
    return BilinearScalingResult(
        method=method,
        selected_model=model,
        beta_single=beta_single,
        beta_low=b_l,
        beta_high=b_h,
        f_break_yr=f_break_yr,
        period_break_yr=p_b,
        kozlowski_ratio=10.0 if p_b is not None and resolvable else None,
        break_resolvable=resolvable,
        nugget_fraction=0.10,
        delta_evidence=delta_evidence,
        runtime_sec=0.5,
        diagnostics={"obs_weights_min": obs_weights_min} if obs_weights_min is not None else {},
    )


def test_triage_rules_deterministic() -> None:
    """Unit-test _build_triage across confidence tiers and diagnostic warning branches."""
    # 1. High-confidence agreement
    gp = _mk_res("reml_bochner_gp", "single", 1.15)
    sf = _mk_res("regularized_sf", "single", 1.05)
    agree, diff, conf, notes = _build_triage(gp, sf, span_yr=30.0)
    assert agree is True and abs(diff - 0.10) < 1e-12 and conf == "high" and notes == ()

    # 2. Short span single vs bilinear
    _, _, conf_short_s, notes_short_s = _build_triage(gp, sf, span_yr=4.0)
    assert conf_short_s == "moderate"
    assert any("Short record span" in n for n in notes_short_s)
    gp_conv_res = _mk_res("reml_bochner_gp", "convex", 1.1, beta_low=0.5, beta_high=1.8, f_break_yr=0.8, resolvable=True)
    sf_conv_res = _mk_res("regularized_sf", "convex", 1.0, beta_low=0.5, beta_high=1.7, f_break_yr=0.8, resolvable=True)
    _, _, conf_short_c, _ = _build_triage(gp_conv_res, sf_conv_res, span_yr=4.0)
    assert conf_short_c == "low"

    # 3. Steep unbroken GP vs Reg. SF false convex break
    gp_steep = _mk_res("reml_bochner_gp", "single", 1.65)
    sf_false = _mk_res("regularized_sf", "convex", 1.45, beta_low=0.8, beta_high=1.7, f_break_yr=0.5, resolvable=True, delta_evidence=5.0)
    agree_st, _, conf_st, notes_st = _build_triage(gp_steep, sf_false, span_yr=30.0)
    assert agree_st is False and conf_st == "moderate"
    assert any("steep unbroken spectra" in n for n in notes_st)

    # 4. Unresolvable break + topology disagreement -> low confidence
    gp_unres = _mk_res("reml_bochner_gp", "convex", 1.2, beta_low=0.6, beta_high=1.9, f_break_yr=0.15, resolvable=False, delta_evidence=3.0)
    agree_ur, _, conf_ur, notes_ur = _build_triage(gp_unres, sf, span_yr=20.0)
    assert agree_ur is False and conf_ur == "low"
    assert any("Kozlowski/Nyquist" in n for n in notes_ur)
    assert any("Topology disagreement" in n for n in notes_ur)

    # 5. Break-frequency spread > 0.35 decades + outlier weight note
    gp_b = _mk_res("reml_bochner_gp_t", "convex", 1.2, beta_low=0.5, beta_high=2.0, f_break_yr=1.0, resolvable=True, obs_weights_min=0.25)
    sf_b = _mk_res("regularized_sf", "convex", 1.1, beta_low=0.5, beta_high=1.8, f_break_yr=0.35, resolvable=True)
    agree_fb, _, conf_fb, notes_fb = _build_triage(gp_b, sf_b, span_yr=30.0)
    assert agree_fb is True and conf_fb == "high"
    assert any("Break-frequency spread" in n for n in notes_fb)
    assert any("Student-t IRLS" in n for n in notes_fb)

