"""Stage 0 numerical verification suite for the reconciled v5.1 specification."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import linalg

from fgta_stage1.matched_filter import (
    composite_simpson_1d,
    fit_case_a_bayesian,
    fit_case_a_frequentist,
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
)
from fgta_stage1.variograms import (
    ALPHA_F_CORNER_BETA,
    DEFAULT_EPS_ALPHA,
    alpha_f_lower_bound,
    boxcox_variogram,
    gl_alpha_f_rule,
    log_prior_zeta_beta,
    nugget_rho_from_zeta,
    pairwise_lags,
)


def make_burst_mask(step_hours: float = 7.0) -> np.ndarray:
    """Monthly 12.4-year record + 1-year high-frequency burst around year 5.5."""
    monthly = np.arange(0.0, 4530.0, 30.0)
    burst = np.arange(2000.0, 2365.0, step_hours / 24.0)
    return np.unique(np.concatenate([monthly, burst]))


def test_decoupled_cnd_and_beta1_continuity() -> None:
    """Verify strict PD across D_CND (eps_alpha=0.05) and smooth beta=1 continuity."""
    assert np.isclose(DEFAULT_EPS_ALPHA, 0.05)
    assert np.isclose(ALPHA_F_CORNER_BETA, 1.20)

    rng = np.random.default_rng(42)
    t = np.sort(rng.uniform(0.0, 3650.0, size=80))
    lag = pairwise_lags(t)
    X0 = build_nuisance_design(t, harmonics=2)
    cs0 = build_contrast_space(X0)

    for beta in [0.05, 0.5, 1.0, 1.20, 1.5, 2.0, 2.5, 2.9]:
        lo_af = alpha_f_lower_bound(beta)
        for af in [lo_af, 0.5 * (lo_af + 2.0), 2.0]:
            Gamma = boxcox_variogram(lag, beta=beta, alpha_f=af, tau0=1.0)
            V = -(cs0.Q.T @ (Gamma @ cs0.Q))
            V = 0.5 * (V + V.T)
            min_eig = float(linalg.eigvalsh(V)[0])
            assert min_eig > 0.0, f"CND failed at beta={beta}, alpha_f={af}: min_eig={min_eig}"

    deltas = np.array([0.0, 0.1, 1.0, 30.0, 365.0])
    g_exact = np.log1p(deltas)
    g_left = boxcox_variogram(deltas, beta=1.0 - 1e-10, alpha_f=1.0, tau0=1.0)
    g_right = boxcox_variogram(deltas, beta=1.0 + 1e-10, alpha_f=1.0, tau0=1.0)
    assert np.allclose(g_left, g_exact, rtol=1e-9, atol=1e-12)
    assert np.allclose(g_right, g_exact, rtol=1e-9, atol=1e-12)


def test_dpocon_accuracy_and_conditioning_gate() -> None:
    """Verify dpocon tracks true 1-norm cond closely and flags extreme burst conditioning > 1e10."""
    t_small = make_burst_mask(step_hours=48.0)
    lag = pairwise_lags(t_small)
    cs0 = build_contrast_space(build_nuisance_design(t_small, harmonics=2))

    # 1. Operational regime: dpocon agrees within a modest factor of exact 1-norm cond and <= 1e10
    for beta, af, zeta in [(0.8, 0.8, -5.0), (1.5, 1.0, -5.0), (2.2, 1.4, -4.0)]:
        chol = factorize_intrinsic_cov(lag, cs0.Q, beta=beta, alpha_f=af, zeta=zeta)
        Gamma = boxcox_variogram(lag, beta=beta, alpha_f=af, tau0=1.0)
        rho = nugget_rho_from_zeta(zeta, beta=beta, alpha_f=af, tau0=1.0)
        V = -(cs0.Q.T @ (Gamma @ cs0.Q))
        V = 0.5 * (V + V.T)
        V[np.diag_indices(cs0.m)] += rho
        true_cond_1 = float(np.linalg.cond(V, p=1))
        ratio = chol.cond_pocon / true_cond_1
        assert 0.1 <= ratio <= 10.0, f"dpocon mismatch: est={chol.cond_pocon:.2e}, true={true_cond_1:.2e}"
        assert not chol.ill_conditioned, f"Unexpected ill-conditioning at {(beta, af, zeta)}"

    # 2. Extreme regime (L1): near-zero nugget at beta=2.9 on dense burst triggers ill_conditioned flag
    t_dense = make_burst_mask(step_hours=7.0)
    lag_d = pairwise_lags(t_dense)
    cs_d = build_contrast_space(build_nuisance_design(t_dense, harmonics=2))
    chol_ext = factorize_intrinsic_cov(lag_d, cs_d.Q, beta=2.9, alpha_f=1.95, zeta=-11.0, cond_limit=1e10)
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
        st = eval_common_z0_stats(lag, cs0.Q, z0, s0, beta=beta, alpha_f=af, zeta=-2.0)
        chol1 = factorize_intrinsic_cov(lag, cs1.Q, beta=beta, alpha_f=af, zeta=-2.0)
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
    chol0 = factorize_intrinsic_cov(lag, cs0.Q, beta=beta, alpha_f=af, zeta=zeta)
    L = extract_cholesky_lower(chol0.cho_factor)
    assert np.allclose(np.triu(L, k=1), 0.0)

    edge_s0 = cs0.Q.T @ (t >= t[18]).astype(np.float64)
    mid_s0 = cs0.Q.T @ (t >= t[60]).astype(np.float64)

    lr_edge, lr_mid = [], []
    for _ in range(400):
        z0 = L @ rng.normal(size=cs0.m)
        st_e = eval_common_z0_stats(lag, cs0.Q, z0, edge_s0, beta, af, zeta)
        st_m = eval_common_z0_stats(lag, cs0.Q, z0, mid_s0, beta, af, zeta)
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

    # Exact A1 rule: candidate k carries the interval (t_prev(k), t_k] clipped to the window
    prior = time_uniform_date_prior(cands, (t_lo, t_hi), times=t_burst)
    obs = np.unique(t_burst)
    prev = np.array([obs[obs < c].max() for c in cands])
    expected = cands - np.maximum(prev, t_lo)
    assert np.allclose(prior, expected / expected.sum(), atol=1e-12)
    assert np.isclose(np.sum(prior), 1.0, atol=1e-12)

    in_burst = (cands >= 2000.0) & (cands <= 2365.0)
    burst_prior_mass = float(np.sum(prior[in_burst]))
    burst_time_share = 365.0 / (t_hi - t_lo)
    # Count-uniform would be ~0.925; time-uniform must track elapsed share (~0.106) within 1.5 pp
    assert abs(burst_prior_mass - burst_time_share) < 0.015


def test_composite_simpson_corner_break_and_beta_prior_normalization() -> None:
    """Verify composite Simpson accuracy, forced beta=1.20 break, and Beta-logit normalization."""
    panels = make_adaptive_panels(
        0.02, 2.90, mode=1.0, half_width=0.40, required_breaks=(ALPHA_F_CORNER_BETA,)
    )
    panel_edges = {p[0] for p in panels} | {p[1] for p in panels}
    assert any(np.isclose(e, ALPHA_F_CORNER_BETA, atol=1e-12) for e in panel_edges)

    x, w = composite_simpson_1d([(0.0, 0.35, 6), (0.35, 0.70, 12), (0.70, 1.0, 6)])
    assert np.isclose(np.sum(w * (x ** 3)), 0.25, atol=1e-12)

    # Refined central panel (h = 0.0625) resolves Beta(1,1) logit density to < 1e-6
    # (h = 0.125 gives a Simpson error of ~1.3e-6, which is why 160 subintervals are used here)
    z, wz = composite_simpson_1d([(-20.0, -5.0, 60), (-5.0, 5.0, 160), (5.0, 20.0, 60)])
    integral = float(np.sum(wz * np.exp([log_prior_zeta_beta(zi, 1.0, 1.0) for zi in z])))
    assert np.isclose(integral, 1.0, rtol=1e-6)


def test_gl_alpha_f_integration_rules() -> None:
    """Verify 7- vs 13-node GL and mode-centered split GL integrate smooth functions cleanly."""
    for beta in [0.5, 1.20, 2.1]:
        lo = alpha_f_lower_bound(beta)
        n7, w7 = gl_alpha_f_rule(beta, n_nodes=7)
        n13, w13 = gl_alpha_f_rule(beta, n_nodes=13)
        ns, ws = gl_alpha_f_rule(beta, n_nodes=7, mode=0.5 * (lo + 2.0), half_width=0.15)
        assert np.isclose(np.sum(w7), 1.0, atol=1e-12)
        assert np.isclose(np.sum(w13), 1.0, atol=1e-12)
        assert np.isclose(np.sum(ws), 1.0, atol=1e-12)
        # Exact expectation of alpha_f^2 under Uniform(lo, 2)
        exact = (2.0 ** 3 - lo ** 3) / (3.0 * (2.0 - lo))
        assert np.isclose(np.sum(w7 * n7 ** 2), exact, rtol=1e-12)
        assert np.isclose(np.sum(w13 * n13 ** 2), exact, rtol=1e-12)
        assert np.isclose(np.sum(ws * ns ** 2), exact, rtol=1e-12)


def test_split_gl_rule_stays_inside_cnd_domain_when_mode_is_infeasible() -> None:
    """Regression (v5.1.1): a mode taken from another beta's MAP may lie outside
    [alpha_lo(beta), 2]; the split rule must clip, never place nodes below alpha_lo."""
    for beta, mode in [(2.0, 0.75), (2.5, 0.40), (2.9, 1.0), (0.5, 2.6), (1.5, 1.95)]:
        lo = alpha_f_lower_bound(beta)
        nodes, weights = gl_alpha_f_rule(beta, n_nodes=7, mode=mode, half_width=0.20)
        assert np.all(nodes >= lo - 1e-12) and np.all(nodes <= 2.0 + 1e-12)
        assert np.isclose(np.sum(weights), 1.0, atol=1e-12)
        exact = (2.0 ** 3 - lo ** 3) / (3.0 * (2.0 - lo))
        assert np.isclose(np.sum(weights * nodes ** 2), exact, rtol=1e-10)
        boxcox_variogram(np.array([[0.0, 30.0], [30.0, 0.0]]), beta=beta, alpha_f=float(nodes.min()))


def test_profile_alpha_f_api_validation() -> None:
    """Verify profile_alpha_f defaults safely when s0_tilde=None and rejects invalid combos."""
    t = np.arange(30, dtype=np.float64) * 30.0
    lag = pairwise_lags(t)
    cs0 = build_contrast_space(build_nuisance_design(t, harmonics=1))
    z0 = cs0.Q.T @ np.linspace(0.0, 1.0, 30)
    af, st = profile_alpha_f(lag, cs0.Q, z0, None, beta=1.0, zeta=-2.0)
    assert 0.25 <= af <= 2.0 and "loglik_z0_m0" in st
    with pytest.raises(ValueError):
        profile_alpha_f(lag, cs0.Q, z0, None, beta=1.0, zeta=-2.0, objective="reml_m1")


def test_case_a_bayesian_convergence_and_zeta_max_stability_n120() -> None:
    """Stage 0 gate: N=120 quadrature convergence + stability as zeta_max shifts 10 -> 16."""
    rng = np.random.default_rng(2026)
    t = np.arange(120, dtype=np.float64) * 30.0
    lag = pairwise_lags(t)
    X0 = build_nuisance_design(t, harmonics=2)
    cs0 = build_contrast_space(X0)
    chol = factorize_intrinsic_cov(lag, cs0.Q, beta=1.2, alpha_f=1.0, zeta=-2.5)
    L = extract_cholesky_lower(chol.cho_factor)
    y = cs0.Q @ (L @ rng.normal(size=cs0.m))
    s = (t - t.mean()) / 365.25

    res10 = fit_case_a_bayesian(t, y, s, zeta_bounds=(-10.0, 10.0), n_gl_coarse=5, n_gl_fine=9)
    res16 = fit_case_a_bayesian(t, y, s, zeta_bounds=(-16.0, 16.0), n_gl_coarse=5, n_gl_fine=9)

    assert res10.quad_converged is True
    assert res16.quad_converged is True
    assert res10.n_jittered_nodes == 0
    assert abs(res10.theta_median - res16.theta_median) / max(res16.theta_sd, 1e-12) < 0.02
    assert abs(res10.p_tail - res16.p_tail) < 0.01


def test_case_a_frequentist_and_case_b_smoke() -> None:
    """Smoke test Case A frequentist (A4), Case B Bayesian (A1 + GL), and Case B top-k sup-LR."""
    rng = np.random.default_rng(99)
    t = np.arange(60, dtype=np.float64) * 30.0
    lag = pairwise_lags(t)
    X0 = build_nuisance_design(t, harmonics=1)
    cs0 = build_contrast_space(X0)
    chol = factorize_intrinsic_cov(lag, cs0.Q, beta=1.1, alpha_f=1.0, zeta=-2.0)
    L = extract_cholesky_lower(chol.cho_factor)
    step = (t >= t[30]).astype(np.float64)
    y = 2.5 * step + cs0.Q @ (L @ rng.normal(size=cs0.m))

    res_fa = fit_case_a_frequentist(t, y, step, harmonics=1, n_boot=3, rng=rng, strict_nesting=True)
    assert res_fa.lr_stat >= 0.0
    assert res_fa.p_value_boot is not None and res_fa.ci_95_boot is not None

    res_slr = fit_case_b_sup_lr_statistic(t, y, harmonics=1, top_k=6, strict_nesting=True)
    assert float(res_slr["sup_lr"]) >= 0.0
    assert int(res_slr["n_nesting_violations"]) == 0

    res_gb = fit_case_b_gprior_bayesian(
        t, y, harmonics=1, n_gl_coarse=5, n_gl_fine=7, auto_refine=False
    )
    assert np.isclose(np.sum(res_gb["t0_probs"]), 1.0, atol=1e-10)
    assert np.isclose(np.sum(res_gb["date_prior"]), 1.0, atol=1e-10)


@pytest.mark.slow
def test_stage0_burst_n1500_quadrature_convergence() -> None:
    """Stage 0 gate (slow): verify quadrature convergence on N~1400 burst mask."""
    rng = np.random.default_rng(314)
    t = make_burst_mask(step_hours=7.0)
    lag = pairwise_lags(t)
    X0 = build_nuisance_design(t, harmonics=2)
    cs0 = build_contrast_space(X0)
    chol = factorize_intrinsic_cov(lag, cs0.Q, beta=1.3, alpha_f=1.0, zeta=-3.0)
    L = extract_cholesky_lower(chol.cho_factor)
    y = cs0.Q @ (L @ rng.normal(size=cs0.m))
    s = (t - t.mean()) / 365.25

    res = fit_case_a_bayesian(t, y, s, harmonics=2, n_gl_coarse=7, n_gl_fine=13)
    assert res.quad_converged is True
    assert res.n_jittered_nodes == 0
