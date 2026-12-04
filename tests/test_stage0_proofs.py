"""Stage 0 numerical verification suite for the v5.3 specification (Amendments A1–A17)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import linalg

from fgta_stage1.matched_filter import (
    _select_time_separated_peaks,
    composite_simpson_1d,
    fit_case_a_bayesian,
    fit_case_a_frequentist,
    fit_case_a_gprior_bayesian,
    fit_case_b_frequentist,
    fit_case_b_gprior_bayesian,
    fit_case_b_sup_lr_statistic,
    make_adaptive_panels,
    time_uniform_date_prior,
    trim_candidate_dates_by_time,
)
from fgta_stage1.reml import (
    build_contrast_space,
    build_nuisance_design,
    eval_common_z0_stats,
    extract_cholesky_lower,
    factorize_intrinsic_cov,
    profile_alpha_f,
    project_intrinsic_variogram,
)
from fgta_stage1.variograms import (
    ALPHA_F_CORNER_BETA,
    DEFAULT_A_F,
    DEFAULT_B_F,
    DEFAULT_EPS_ALPHA,
    DEFAULT_MIN_ALPHA,
    alpha_f_lower_bound,
    boxcox_variogram,
    gl_alpha_f_rule,
    log_prior_zeta_beta,
    nugget_rho_from_zeta,
    pairwise_lags,
    physical_ref_scale_sq,
    warn_if_delta_ref_extrapolated,
)


def make_burst_mask(step_hours: float = 7.0) -> np.ndarray:
    """Monthly 12.4-year record + 1-year high-frequency burst around year 5.5."""
    monthly = np.arange(0.0, 4530.0, 30.0)
    n_b = int(np.ceil(365.0 * 24.0 / step_hours))
    burst = 2000.0 + np.arange(n_b, dtype=np.float64) * (step_hours / 24.0)
    burst = burst[burst < 2365.0 - 1e-9]
    return np.unique(np.round(np.concatenate([monthly, burst]), 9))


def test_decoupled_cnd_and_beta1_continuity() -> None:
    """Verify strict PD across D_CND (A10: alpha_min=0.75, corner=1.70) and smooth beta=1 continuity."""
    assert np.isclose(DEFAULT_MIN_ALPHA, 0.75)
    assert np.isclose(DEFAULT_EPS_ALPHA, 0.05)
    assert np.isclose(ALPHA_F_CORNER_BETA, 1.70)
    assert np.isclose(DEFAULT_A_F, 0.5)
    assert np.isclose(DEFAULT_B_F, 1.5)

    rng = np.random.default_rng(42)
    t = np.sort(rng.uniform(0.0, 3650.0, size=80))
    lag = pairwise_lags(t)
    X0 = build_nuisance_design(t, harmonics=2)
    cs0 = build_contrast_space(X0)

    for beta in [0.05, 0.5, 1.0, 1.70, 2.0, 2.5, 2.9]:
        lo_af = alpha_f_lower_bound(beta)
        for af in [lo_af, 0.5 * (lo_af + 2.0), 2.0]:
            Gamma = boxcox_variogram(lag, beta=beta, alpha_f=af, tau0=1.0)
            V = project_intrinsic_variogram(Gamma, cs0)
            min_eig = float(linalg.eigvalsh(V)[0])
            assert min_eig > 0.0, f"CND failed at beta={beta}, alpha_f={af}: min_eig={min_eig}"

    deltas = np.array([0.0, 0.1, 1.0, 30.0, 365.0])
    g_exact = np.log1p(deltas)
    g_left = boxcox_variogram(deltas, beta=1.0 - 1e-10, alpha_f=1.0, tau0=1.0)
    g_right = boxcox_variogram(deltas, beta=1.0 + 1e-10, alpha_f=1.0, tau0=1.0)
    assert np.allclose(g_left, g_exact, rtol=1e-9, atol=1e-12)
    assert np.allclose(g_right, g_exact, rtol=1e-9, atol=1e-12)


def test_compact_wy_householder_projection_matches_dense() -> None:
    """Stage 0 gate (A13/CR14): compact WY O(r N^2) projection matches dense Q^T Gamma Q to machine tol."""
    rng = np.random.default_rng(11)
    t = make_burst_mask(step_hours=48.0)
    lag = pairwise_lags(t)
    X0 = build_nuisance_design(t, harmonics=2, seasonality="modulated")
    cs0 = build_contrast_space(X0)
    assert np.max(np.abs(cs0.Q.T @ X0)) < 1e-12
    assert np.max(np.abs(cs0.Q.T @ cs0.Q - np.eye(cs0.m))) < 1e-12

    for beta, af in [(0.4, 0.8), (1.0, 1.0), (1.9, 1.2), (2.5, 1.7)]:
        Gamma = boxcox_variogram(lag, beta=beta, alpha_f=af, tau0=1.0)
        V_wy = project_intrinsic_variogram(Gamma, cs0)
        V_dense = project_intrinsic_variogram(Gamma, cs0.Q)
        scale = float(np.max(np.abs(V_dense)))
        assert np.max(np.abs(V_wy - V_dense)) <= 1e-12 * max(scale, 1.0)
        assert np.allclose(V_wy, V_wy.T, atol=1e-14)


def test_dpocon_accuracy_and_conditioning_gate() -> None:
    """Verify dpocon tracks true 1-norm cond closely and flags extreme burst conditioning > 1e10."""
    t_small = make_burst_mask(step_hours=48.0)
    lag = pairwise_lags(t_small)
    cs0 = build_contrast_space(build_nuisance_design(t_small, harmonics=2))

    for beta, af, zeta in [(0.8, 0.8, -5.0), (1.5, 1.0, -5.0), (2.2, 1.4, -4.0)]:
        chol = factorize_intrinsic_cov(lag, cs0, beta=beta, alpha_f=af, zeta=zeta)
        Gamma = boxcox_variogram(lag, beta=beta, alpha_f=af, tau0=1.0)
        rho = nugget_rho_from_zeta(zeta, beta=beta, alpha_f=af, tau0=1.0)
        V = project_intrinsic_variogram(Gamma, cs0)
        V[np.diag_indices(cs0.m)] += rho
        true_cond_1 = float(np.linalg.cond(V, p=1))
        ratio = chol.cond_pocon / true_cond_1
        assert 0.1 <= ratio <= 10.0, f"dpocon mismatch: est={chol.cond_pocon:.2e}, true={true_cond_1:.2e}"
        assert not chol.ill_conditioned, f"Unexpected ill-conditioning at {(beta, af, zeta)}"

    # Extreme regime (L1): near-zero nugget at beta=2.9 on dense burst triggers ill_conditioned flag
    t_dense = make_burst_mask(step_hours=7.0)
    lag_d = pairwise_lags(t_dense)
    cs_d = build_contrast_space(build_nuisance_design(t_dense, harmonics=2))
    chol_ext = factorize_intrinsic_cov(lag_d, cs_d, beta=2.9, alpha_f=1.95, zeta=-11.0, cond_limit=1e10)
    assert chol_ext.cond_pocon > 1e10
    assert chol_ext.ill_conditioned is True


def test_nested_determinant_and_rss1_identities() -> None:
    """Verify exact log|V1| and RSS1 identities against explicit Q1 construction using dpocon tol."""
    rng = np.random.default_rng(7)
    t = np.sort(rng.uniform(0.0, 3650.0, size=75))
    y = rng.normal(size=75)
    s = (t - t.mean()) / 365.25
    lag = pairwise_lags(t)

    X0 = build_nuisance_design(t, harmonics=2)
    X1 = np.column_stack([X0, s])
    cs0 = build_contrast_space(X0)
    cs1 = build_contrast_space(X1)

    z0 = cs0.Q.T @ y
    s0 = cs0.Q.T @ s
    z1 = cs1.Q.T @ y

    for beta, af in [(0.4, 0.8), (1.0, 1.0), (1.9, 1.0), (2.4, 1.6)]:
        st = eval_common_z0_stats(lag, cs0, z0, s0, beta=beta, alpha_f=af, zeta=-2.0)
        chol1 = factorize_intrinsic_cov(lag, cs1, beta=beta, alpha_f=af, zeta=-2.0)
        rss1_direct = float(z1 @ linalg.cho_solve(chol1.cho_factor, z1))

        tol = max(1e-10, 1e2 * st["cond_pocon"] * np.finfo(np.float64).eps)
        assert abs(st["logdet1"] - chol1.logdet) <= tol * max(1.0, abs(chol1.logdet))
        assert abs(st["rss1"] - rss1_direct) <= tol * max(1.0, rss1_direct)


def test_common_z0_lr_has_zero_date_tilt() -> None:
    """Verify common-z0 LR has ~1 null mean at edge and mid dates using np.tril(L)."""
    rng = np.random.default_rng(123)
    t = np.arange(120, dtype=np.float64) * 30.0
    lag = pairwise_lags(t)
    X0 = build_nuisance_design(t, harmonics=1)
    cs0 = build_contrast_space(X0)

    beta, af, zeta = 1.2, 1.0, -2.5
    chol0 = factorize_intrinsic_cov(lag, cs0, beta=beta, alpha_f=af, zeta=zeta)
    L = extract_cholesky_lower(chol0.cho_factor)
    assert np.allclose(np.triu(L, k=1), 0.0)

    edge_s0 = cs0.Q.T @ (t >= t[18]).astype(np.float64)
    mid_s0 = cs0.Q.T @ (t >= t[60]).astype(np.float64)

    lr_edge, lr_mid = [], []
    for _ in range(400):
        z0 = L @ rng.normal(size=cs0.m)
        st_e = eval_common_z0_stats(lag, cs0, z0, edge_s0, beta, af, zeta, audit_cond=False)
        st_m = eval_common_z0_stats(lag, cs0, z0, mid_s0, beta, af, zeta, audit_cond=False)
        lr_edge.append(2.0 * (st_e["loglik_z0_m1"] - st_e["loglik_z0_m0"]))
        lr_mid.append(2.0 * (st_m["loglik_z0_m1"] - st_m["loglik_z0_m0"]))

    assert abs(np.mean(lr_edge) - 1.0) < 0.25
    assert abs(np.mean(lr_mid) - 1.0) < 0.25
    assert abs(np.mean(lr_edge) - np.mean(lr_mid)) < 0.25


def test_time_trimming_and_time_uniform_prior_on_burst_mask() -> None:
    """Verify time trimming survives burst AND time-uniform prior puts ~11% (not ~92%) in burst (A1)."""
    t_burst = make_burst_mask(step_hours=7.0)
    cands, (t_lo, t_hi) = trim_candidate_dates_by_time(t_burst, p0=5, trim_frac=0.12)
    assert cands.min() < 1000.0
    assert cands.max() > 3500.0
    assert t_lo < 600.0 and t_hi > 3900.0

    prior = time_uniform_date_prior(cands, (t_lo, t_hi), times=t_burst)
    obs = np.unique(t_burst)
    prev = np.array([obs[obs < c].max() for c in cands])
    expected = cands - np.maximum(prev, t_lo)
    assert np.allclose(prior, expected / expected.sum(), atol=1e-12)
    assert np.isclose(np.sum(prior), 1.0, atol=1e-12)

    in_burst = (cands >= 2000.0) & (cands <= 2365.0)
    burst_prior_mass = float(np.sum(prior[in_burst]))
    burst_time_share = 365.0 / (t_hi - t_lo)
    assert abs(burst_prior_mass - burst_time_share) < 0.015


def test_time_separated_peak_selection_survives_burst() -> None:
    """Stage 0 gate (A12): non-maximum suppression prevents top-k from collapsing inside 7h burst."""
    t_burst = make_burst_mask(step_hours=7.0)
    cands, _ = trim_candidate_dates_by_time(t_burst, p0=5, trim_frac=0.12)
    # Create a broad synthetic peak inside the burst AND a secondary peak at t=1000
    scores = 10.0 * np.exp(-0.5 * ((cands - 2180.0) / 15.0) ** 2) + 6.0 * np.exp(
        -0.5 * ((cands - 1000.0) / 40.0) ** 2
    )
    # Raw top-10 would all fall inside [2177, 2183] inside the burst!
    raw_top10 = np.argsort(scores)[::-1][:10]
    assert np.ptp(cands[raw_top10]) < 5.0

    # Time-separated NMS must recover BOTH the burst peak and the t=1000 peak
    nms_top10 = _select_time_separated_peaks(
        cands, scores, top_k=10, min_sep=0.03 * float(t_burst.max() - t_burst.min())
    )
    assert np.min(np.abs(cands[nms_top10] - 2180.0)) < 1.0
    assert np.min(np.abs(cands[nms_top10] - 1000.0)) < 35.0
    assert np.ptp(cands[nms_top10]) > 1000.0


def test_composite_simpson_corner_break_and_beta_prior_normalization() -> None:
    """Verify composite Simpson accuracy, forced beta=1.70 break (A10), and Beta(0.5, 1.5) prior."""
    panels = make_adaptive_panels(
        0.02, 2.90, mode=1.0, half_width=0.40, required_breaks=(ALPHA_F_CORNER_BETA,)
    )
    panel_edges = {p[0] for p in panels} | {p[1] for p in panels}
    assert any(np.isclose(e, ALPHA_F_CORNER_BETA, atol=1e-12) for e in panel_edges)

    x, w = composite_simpson_1d([(0.0, 0.35, 6), (0.35, 0.70, 12), (0.70, 1.0, 6)])
    assert np.isclose(np.sum(w * (x ** 3)), 0.25, atol=1e-12)

    # Beta(1, 1) integrates to 1; Beta(0.5, 1.5) integrates to B(0.5, 1.5) = pi / 2
    z, wz = composite_simpson_1d([(-20.0, -5.0, 60), (-5.0, 5.0, 160), (5.0, 20.0, 60)])
    int_11 = float(np.sum(wz * np.exp([log_prior_zeta_beta(zi, 1.0, 1.0) for zi in z])))
    assert np.isclose(int_11, 1.0, rtol=1e-6)
    int_0515 = float(np.sum(wz * np.exp([log_prior_zeta_beta(zi, 0.5, 1.5) for zi in z])))
    assert np.isclose(int_0515, 0.5 * np.pi, rtol=1e-4)


def test_gl_alpha_f_integration_rules() -> None:
    """Verify 7- vs 13-node GL and mode-centered split GL integrate smooth functions cleanly."""
    for beta in [0.5, 1.70, 2.1]:
        lo = alpha_f_lower_bound(beta)
        n7, w7 = gl_alpha_f_rule(beta, n_nodes=7)
        n13, w13 = gl_alpha_f_rule(beta, n_nodes=13)
        ns, ws = gl_alpha_f_rule(beta, n_nodes=7, mode=0.5 * (lo + 2.0), half_width=0.15)
        assert np.isclose(np.sum(w7), 1.0, atol=1e-12)
        assert np.isclose(np.sum(w13), 1.0, atol=1e-12)
        assert np.isclose(np.sum(ws), 1.0, atol=1e-12)
        exact = (2.0 ** 3 - lo ** 3) / (3.0 * (2.0 - lo))
        assert np.isclose(np.sum(w7 * n7 ** 2), exact, rtol=1e-12)
        assert np.isclose(np.sum(w13 * n13 ** 2), exact, rtol=1e-12)
        assert np.isclose(np.sum(ws * ns ** 2), exact, rtol=1e-12)


def test_split_gl_rule_stays_inside_cnd_domain_when_mode_is_infeasible() -> None:
    """Regression (CR8): split rule clips infeasible modes and stays inside D_CND."""
    for beta, mode in [(2.0, 0.75), (2.5, 0.40), (2.9, 1.0), (0.5, 2.6), (1.7, 1.95)]:
        lo = alpha_f_lower_bound(beta)
        nodes, weights = gl_alpha_f_rule(beta, n_nodes=7, mode=mode, half_width=0.20)
        assert np.all(nodes >= lo - 1e-12) and np.all(nodes <= 2.0 + 1e-12)
        assert np.isclose(np.sum(weights), 1.0, atol=1e-12)
        exact = (2.0 ** 3 - lo ** 3) / (3.0 * (2.0 - lo))
        assert np.isclose(np.sum(weights * nodes ** 2), exact, rtol=1e-10)
        boxcox_variogram(np.array([[0.0, 30.0], [30.0, 0.0]]), beta=beta, alpha_f=float(nodes.min()))


def test_profile_alpha_f_api_validation_and_delta_ref_guard() -> None:
    """Verify profile_alpha_f validation and A16 delta_ref < 0.5 * delta_min warning."""
    t = np.arange(30, dtype=np.float64) * 30.0
    lag = pairwise_lags(t)
    cs0 = build_contrast_space(build_nuisance_design(t, harmonics=1))
    z0 = cs0.Q.T @ np.linspace(0.0, 1.0, 30)
    af, st = profile_alpha_f(lag, cs0, z0, None, beta=1.0, zeta=-2.0)
    assert 0.75 <= af <= 2.0 and "loglik_z0_m0" in st
    with pytest.raises(ValueError):
        profile_alpha_f(lag, cs0, z0, None, beta=1.0, zeta=-2.0, objective="reml_m1")

    t_annual = np.arange(20, dtype=np.float64) * 365.25
    with pytest.warns(RuntimeWarning, match="delta_ref"):
        d_min = warn_if_delta_ref_extrapolated(t_annual, delta_ref=30.0)
    assert np.isclose(d_min, 365.25)


def test_a18_default_tau0_geometry_rule() -> None:
    """Stage 0 gate (A18): geometry-aware default_tau0 and conditional burst default_tau0_grid."""
    from fgta_stage1 import default_tau0, default_tau0_grid

    t_mon = np.arange(120, dtype=np.float64) * 30.0
    assert np.isclose(default_tau0(t_mon), 1.0)
    assert default_tau0_grid(t_mon) == (1.0,)

    t_burst24 = make_burst_mask(step_hours=24.0)
    assert np.isclose(default_tau0(t_burst24), 0.25)
    g24 = default_tau0_grid(t_burst24)
    assert len(g24) == 6 and np.isclose(g24[0], 0.01) and np.isclose(g24[-1], 2.0)

    t_burst7 = make_burst_mask(step_hours=7.0)
    assert np.isclose(default_tau0(t_burst7), 0.25 * (7.0 / 24.0), rtol=1e-6)
    g7 = default_tau0_grid(t_burst7)
    assert len(g7) == 6 and np.isclose(g7[0], 0.01) and np.isclose(g7[-1], 2.0)

    # Duplicate timestamps are ignored (uses shortest strictly positive lag)
    t_dup = np.array([0.0, 0.0, 1.0, 2.0, 2.0, 10.0], dtype=np.float64)
    assert np.isclose(default_tau0(t_dup), 0.25)

    # Single stray 15-minute replicate grab pair in a monthly record must NOT collapse tau0 or trigger burst grid
    t_grab = np.sort(np.concatenate([t_mon, [t_mon[50] + 15.0 / (24.0 * 60.0)]]))
    assert np.isclose(default_tau0(t_grab), 1.0)
    assert default_tau0_grid(t_grab) == (1.0,)


def test_a9_physical_step_prior_white_noise_limit_and_burst_invariance() -> None:
    """Stage 0 gate (A9): g_eff = c_theta^2 * s_ref^2 * D_t0 equals N in iid white-noise limit
    and stays invariant at a monthly step when a distant 7-hourly burst is added."""
    # 1. Exact white-noise limit (f -> 1, no seasonality, balanced step): g_eff -> N at c_theta = 2
    n = 100
    t = np.arange(n, dtype=np.float64) * 30.0
    lag = pairwise_lags(t)
    cs0 = build_contrast_space(build_nuisance_design(t, seasonality="none"))
    s_mid = cs0.Q.T @ (t >= t[n // 2]).astype(np.float64)
    zeta_wn = 18.0  # f = 1 - 1.5e-8
    st_wn = eval_common_z0_stats(lag, cs0, np.ones(cs0.m), s_mid, beta=1.0, alpha_f=1.0, zeta=zeta_wn, audit_cond=False)
    s_ref_sq = physical_ref_scale_sq(zeta_wn, beta=1.0, alpha_f=1.0)
    g_eff_wn = (2.0**2) * s_ref_sq * st_wn["D"]
    assert np.isclose(g_eff_wn, float(n), rtol=1e-4)

    # 2. Distant-burst invariance: adding a 24-hour burst in year 10 must NOT shift g_eff at year 3
    t_mon = np.arange(0.0, 4530.0, 30.0)
    t_burst = np.unique(np.concatenate([t_mon, np.arange(3500.0, 3865.0, 1.0)]))
    g_vals = []
    for t_cur in (t_mon, t_burst):
        cs = build_contrast_space(build_nuisance_design(t_cur, harmonics=1))
        s_yr3 = cs.Q.T @ (t_cur >= 1000.0).astype(np.float64)
        st = eval_common_z0_stats(
            pairwise_lags(t_cur), cs, np.ones(cs.m), s_yr3, beta=1.4, alpha_f=1.0, zeta=-3.0, audit_cond=False
        )
        g_vals.append((2.0**2) * physical_ref_scale_sq(-3.0, 1.4, 1.0) * st["D"])
    # Under fixed g=m0, the ratio would be 510/148 = 3.45x; under physical g_eff, it stays ~1.00x!
    assert abs(g_vals[1] / g_vals[0] - 1.0) < 0.05


def test_case_a_bayesian_rotated_is_matches_simpson_and_zeta_stability_n120() -> None:
    """Stage 0 gate (A13): rotated_is matches gold-standard simpson_gl within 1% SD / 1e-3 prob,
    and remains stable as zeta_max shifts 10 -> 16."""
    rng = np.random.default_rng(2026)
    t = np.arange(120, dtype=np.float64) * 30.0
    lag = pairwise_lags(t)
    X0 = build_nuisance_design(t, harmonics=2)
    cs0 = build_contrast_space(X0)
    chol = factorize_intrinsic_cov(lag, cs0, beta=1.2, alpha_f=1.0, zeta=-2.5)
    L = extract_cholesky_lower(chol.cho_factor)
    y = cs0.Q @ (L @ rng.normal(size=cs0.m))
    s = (t - t.mean()) / 365.25

    res_is = fit_case_a_bayesian(t, y, s, integrator="rotated_is", n_is_samples=512)
    res_ref = fit_case_a_bayesian(
        t, y, s, integrator="simpson_gl", n_gl_coarse=5, n_gl_fine=9, audit_cond=False
    )

    assert res_is.integrator == "rotated_is"
    assert res_is.quad_converged is True
    assert res_is.psis_khat is not None and res_is.psis_khat <= 0.5
    assert res_is.ess is not None and res_is.ess >= 200.0
    assert res_ref.quad_converged is True
    assert res_is.n_jittered_nodes == 0

    sd_ref = max(res_ref.theta_sd, 1e-12)
    assert abs(res_is.theta_median - res_ref.theta_median) / sd_ref < 0.02
    assert abs(res_is.cri_95[0] - res_ref.cri_95[0]) / sd_ref < 0.02
    assert abs(res_is.cri_95[1] - res_ref.cri_95[1]) / sd_ref < 0.02
    assert abs(res_is.p_tail - res_ref.p_tail) < 0.005

    # Zeta truncation stability (10 -> 16)
    res10 = fit_case_a_bayesian(t, y, s, zeta_bounds=(-10.0, 10.0), integrator="rotated_is")
    res16 = fit_case_a_bayesian(t, y, s, zeta_bounds=(-16.0, 16.0), integrator="rotated_is")
    assert res10.quad_converged and res16.quad_converged
    assert abs(res10.theta_median - res16.theta_median) / max(res16.theta_sd, 1e-12) < 0.02
    assert abs(res10.p_tail - res16.p_tail) < 0.01


def test_case_a_g_unit_invariance_and_case_b_rotated_is_vs_simpson() -> None:
    """Verify Case A-g unit invariance (A9), Case B Cauchy-JZS, and rotated_is vs simpson_gl."""
    rng = np.random.default_rng(99)
    t = np.arange(60, dtype=np.float64) * 30.0
    lag = pairwise_lags(t)
    X0 = build_nuisance_design(t, harmonics=1)
    cs0 = build_contrast_space(X0)
    chol = factorize_intrinsic_cov(lag, cs0, beta=1.1, alpha_f=1.0, zeta=-2.0)
    L = extract_cholesky_lower(chol.cho_factor)
    step = (t >= t[30]).astype(np.float64)
    y = 2.5 * step + cs0.Q @ (L @ rng.normal(size=cs0.m))

    # Case A-g unit invariance: scaling ramp from days to years must give identical BF10
    ramp_yr = (t - t.mean()) / 365.25
    ramp_day = t - t.mean()
    ag_yr = fit_case_a_gprior_bayesian(t, y, ramp_yr, harmonics=1, n_is_samples=256)
    ag_day = fit_case_a_gprior_bayesian(t, y, ramp_day, harmonics=1, n_is_samples=256)
    assert np.isclose(float(ag_yr["log_bf10"]), float(ag_day["log_bf10"]), rtol=1e-4, atol=1e-4)

    # Case B rotated_is vs simpson_gl agreement
    cb_is = fit_case_b_gprior_bayesian(t, y, harmonics=1, integrator="rotated_is", n_is_samples=512)
    cb_ref = fit_case_b_gprior_bayesian(
        t, y, harmonics=1, integrator="simpson_gl", n_gl_coarse=5, n_gl_fine=7, auto_refine=False
    )
    assert cb_is["integrator"] == "rotated_is"
    assert np.isclose(np.sum(cb_is["t0_probs"]), 1.0, atol=1e-10)
    assert np.isclose(np.sum(cb_is["date_prior"]), 1.0, atol=1e-10)
    assert abs(float(cb_is["p_m1"]) - float(cb_ref["p_m1"])) < 0.01
    assert abs(float(cb_is["log_bf10"]) - float(cb_ref["log_bf10"])) < 0.08
    assert cb_is["t0_map"] == cb_ref["t0_map"]

    # Cauchy-JZS scale mixture runs cleanly with zero extra Choleskys
    cb_jzs = fit_case_b_gprior_bayesian(
        t, y, harmonics=1, prior_type="cauchy_jzs", integrator="rotated_is", n_is_samples=256
    )
    assert cb_jzs["prior_type"] == "cauchy_jzs"
    assert float(cb_jzs["p_m1"]) > 0.5


def test_case_a_and_case_b_frequentist_ci_coherence() -> None:
    """Stage 0 gate (A11 & A12): verify REML LR-inverted Case A CI and Case B simultaneous CI
    satisfy exact null coherence 0 in CI <=> p_boot > 0.05."""
    rng = np.random.default_rng(2027)
    t = np.arange(60, dtype=np.float64) * 30.0
    lag = pairwise_lags(t)
    X0 = build_nuisance_design(t, harmonics=1)
    cs0 = build_contrast_space(X0)
    chol = factorize_intrinsic_cov(lag, cs0, beta=1.1, alpha_f=1.0, zeta=-2.0)
    L = extract_cholesky_lower(chol.cho_factor)
    step = (t >= t[30]).astype(np.float64)

    # Strong step (~4x 30-day SD) -> Case A rejects and excludes 0; Case B rejects and excludes 0
    y_sig = 10.0 * step + cs0.Q @ (L @ rng.normal(size=cs0.m))
    res_fa = fit_case_a_frequentist(t, y_sig, step, harmonics=1, n_boot=19, rng=rng, strict_nesting=True)
    assert res_fa.lr_stat >= 0.0
    assert res_fa.ci_method == "profile_lr_inversion_reml"
    assert res_fa.p_value_boot is not None and res_fa.ci_95_boot is not None
    assert res_fa.ci_95_boot[0] < res_fa.theta_hat < res_fa.ci_95_boot[1]
    assert res_fa.p_value_boot <= 0.05 and res_fa.ci_95_boot[0] > 0.0

    res_fb_sig = fit_case_b_frequentist(
        t, y_sig, harmonics=1, top_k=5, n_boot=19, compute_cond_ci=True, rng=rng, strict_nesting=True
    )
    assert res_fb_sig["p_value_boot"] <= 0.05
    ci_sim_sig = res_fb_sig["ci_95_simultaneous_t0_hat"]
    ci_cond_sig = res_fb_sig["ci_95_cond_t0_hat"]
    assert ci_sim_sig is not None and ci_cond_sig is not None
    assert ci_sim_sig[0] > 0.0  # exact duality with p_boot <= 0.05

    # Pure null -> check exact duality: 0 in ci_95_simultaneous_t0_hat <=> p_boot > 0.05
    y_null = cs0.Q @ (L @ rng.normal(size=cs0.m))
    res_fb_null = fit_case_b_frequentist(
        t, y_null, harmonics=1, top_k=5, n_boot=19, compute_cond_ci=False, rng=rng, strict_nesting=True
    )
    ci_sim_null = res_fb_null["ci_95_simultaneous_t0_hat"]
    assert ci_sim_null is not None
    zero_in_ci = (ci_sim_null[0] <= 0.0 <= ci_sim_null[1])
    assert zero_in_ci == (float(res_fb_null["p_value_boot"]) > 0.05)


@pytest.mark.slow
def test_stage0_burst_n1500_quadrature_convergence() -> None:
    """Stage 0 gate (A13): fast rotated_is + compact WY converges cleanly on N~1400 burst mask."""
    rng = np.random.default_rng(314)
    t = make_burst_mask(step_hours=7.0)
    lag = pairwise_lags(t)
    X0 = build_nuisance_design(t, harmonics=2)
    cs0 = build_contrast_space(X0)
    chol = factorize_intrinsic_cov(lag, cs0, beta=1.3, alpha_f=1.0, zeta=-3.0)
    L = extract_cholesky_lower(chol.cho_factor)
    y = cs0.Q @ (L @ rng.normal(size=cs0.m))
    s = (t - t.mean()) / 365.25

    res = fit_case_a_bayesian(t, y, s, harmonics=2, integrator="rotated_is", n_is_samples=512)
    assert res.integrator == "rotated_is"
    assert res.quad_converged is True
    assert res.psis_khat is not None and res.psis_khat <= 0.5
    assert res.ess is not None and res.ess >= 200.0
    assert res.n_jittered_nodes == 0
