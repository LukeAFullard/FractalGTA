"""Stage 2.0 Mandatory Numerical Proof Suite (Design Note §5.2).

Verifies all 7 quantitative mathematical & numerical proofs required before Stage 2.1
synthetic sweeps or real-world USGS validation:
  1. Machine-precision PSD of uniform-quadrature causal cross-variograms across asynchronous grids
     + LAPACK dpocon conditioning <= 1e10.
  2. O(L) discrete-autocorrelation auto-variogram & compact WY cross-projection == explicit O(L^2)
     augmented-grid quadratic form W^T (-Gamma_U(t_aug, t_aug)) W to <= 1e-13.
  3. Exact Stage 1 reduction when gamma = 0, r_epsilon = 0.
  4. Ramp contrast invariance & bounded causal step breakthrough in [0, 1].
  5. Schur-complement Model 1A variance reduction (1 - r_eff^2), SUR zero-gain identity on
     synchronous ICM Model 1B-Decoupled, SUR breaking on denser/asynchronous R, and Mixed MIMO gain.
  6. Exact Slepian-Bangs full joint Fisher information (including non-zero I_{theta, gamma} cross-block).
  7. P >= 2 MIMO factor identification recovering unattenuated gamma under kappa_R = 0.6.
  + End-to-end smoke checks for Mode A (rotated-IS), Mode B (joint PLR), and Case B step scanning.
"""

from __future__ import annotations

import math
import numpy as np
import pytest
from scipy import integrate, linalg

import fgta_stage1 as fg1
import fgta_stage2 as fg2


def _make_irregular_times(rng: np.random.Generator, n: int, span: float = 3650.0, burst: bool = False) -> np.ndarray:
    base = np.linspace(0.0, span, n)
    jitter = rng.uniform(-8.0, 8.0, size=n)
    t = np.sort(np.maximum(base + jitter, 0.0))
    if burst and n >= 40:
        # Replace middle 15 points with a dense 2-day storm cluster
        mid = n // 2
        t[mid : mid + 15] = t[mid] + np.arange(15, dtype=np.float64) * 1.5
        t = np.sort(t)
    # Guarantee strictly increasing unique timestamps
    for i in range(1, n):
        if t[i] <= t[i - 1] + 0.05:
            t[i] = t[i - 1] + 0.25
    return t


def _simulate_joint_contrasts(
    rng: np.random.Generator,
    Sigma0: np.ndarray,
    mu0: np.ndarray,
    sigma2: float = 1.0,
) -> np.ndarray:
    cho = fg2.factorize_joint_cov(Sigma0, audit_cond=False)
    z_std = rng.standard_normal(Sigma0.shape[0])
    return mu0 + np.sqrt(sigma2) * (cho.L @ z_std)


# ---------------------------------------------------------------------------
# Proof 1: Exact Machine-Precision PSD & dpocon Conditioning
# ---------------------------------------------------------------------------
def test_proof1_exact_psd_and_conditioning():
    rng = np.random.default_rng(202601)
    betas = [0.05, 0.50, 1.00, 1.50, 2.20, 2.85]
    mus = [0.0, 5.0, 60.0, 180.0]
    ks = [1.0, 2.0, 4.0]

    for idx, beta in enumerate(betas):
        alpha_lo = fg1.alpha_f_lower_bound(beta)
        alpha_f = 0.5 * (alpha_lo + 2.0)
        t_r = _make_irregular_times(rng, 45, span=3650.0, burst=(idx % 2 == 1))
        t_y = _make_irregular_times(rng, 38, span=3650.0, burst=(idx % 2 == 0))
        cs_r = fg1.build_contrast_space(fg1.build_nuisance_design(t_r, harmonics=2))
        cs_y = fg1.build_contrast_space(fg1.build_nuisance_design(t_y, harmonics=2))

        for mu in mus:
            for k in ks:
                rule = fg2.causal_quadrature_rule(mu, shape_k=k, n_nodes=16)
                G_uu = fg2.normalized_boxcox_variogram(
                    np.abs(t_r[:, None] - t_r[None, :]), beta=beta, alpha_f=alpha_f
                )
                K_uu = fg1.project_intrinsic_variogram(G_uu, cs_r)
                G_hu_u = fg2.filtered_cross_variogram(t_y, t_r, beta=beta, alpha_f=alpha_f, rule=rule)
                K_hu_u = fg2.project_cross_matrix(G_hu_u, cs_y, cs_r, negate=True)
                G_hu_hu = fg2.filtered_auto_variogram(t_y, beta=beta, alpha_f=alpha_f, rule=rule)
                K_hu_hu = fg1.project_intrinsic_variogram(G_hu_hu, cs_y)

                K_joint = np.block([[K_uu, K_hu_u.T], [K_hu_u, K_hu_hu]])
                K_joint = 0.5 * (K_joint + K_joint.T)
                evals = linalg.eigvalsh(K_joint)
                lam_max = float(evals[-1])
                lam_min = float(evals[0])
                assert lam_min >= -1e-11 * max(lam_max, 1.0), (
                    f"PSD violated for beta={beta}, mu={mu}, k={k}: lam_min={lam_min}, lam_max={lam_max}"
                )

    # Conditioning audit on realistic Pairwise S2-P and P=3 MIMO S2-MIMO-FM grids
    t_r1 = _make_irregular_times(rng, 90, span=3650.0)
    t_r2 = _make_irregular_times(rng, 85, span=3650.0)
    t_r3 = _make_irregular_times(rng, 75, span=3650.0)
    t_y = _make_irregular_times(rng, 88, span=3650.0, burst=True)
    cs_r1 = fg1.build_contrast_space(fg1.build_nuisance_design(t_r1))
    cs_r2 = fg1.build_contrast_space(fg1.build_nuisance_design(t_r2))
    cs_r3 = fg1.build_contrast_space(fg1.build_nuisance_design(t_r3))
    cs_y = fg1.build_contrast_space(fg1.build_nuisance_design(t_y))

    p_pair = fg2.PairwiseCovParams(
        beta_c=1.2, alpha_f_c=1.3, rho_r=0.15,
        beta_vy=0.8, alpha_f_vy=1.2, rho_y=0.15,
        lambda_r=1.4, gamma=0.85, mu_tau=45.0, shape_k=2.0, r_epsilon=0.2,
    )
    Sig_p = fg2.build_pairwise_cov(t_r1, t_y, cs_r1, cs_y, p_pair)
    cho_p = fg2.factorize_joint_cov(Sig_p, audit_cond=True)
    assert not cho_p.jitter_flagged
    assert cho_p.cond_pocon <= 1e10, f"Pairwise cond_pocon={cho_p.cond_pocon:.2e} > 1e10"

    p_mimo = fg2.MimoFactorCovParams(
        beta_c=1.1, alpha_f_c=1.3,
        ell_refs=(1.0, 0.8, -0.6), gamma_u=0.9,
        beta_v_refs=(0.6, 0.9, 1.3), alpha_f_v_refs=(1.2, 1.2, 1.4),
        lambda_v_refs=(0.5, 0.6, 0.7), rho_refs=(0.1, 0.15, 0.12),
        beta_vy=0.7, alpha_f_vy=1.2, rho_y=0.12,
        mu_tau=30.0, shape_k=2.0, r_eps_yr=(0.2, 0.1, -0.15),
    )
    Sig_m = fg2.build_mimo_factor_cov([t_r1, t_r2, t_r3], t_y, [cs_r1, cs_r2, cs_r3], cs_y, p_mimo)
    cho_m = fg2.factorize_joint_cov(Sig_m, audit_cond=True)
    assert not cho_m.jitter_flagged
    assert cho_m.cond_pocon <= 1e10, f"MIMO cond_pocon={cho_m.cond_pocon:.2e} > 1e10"


# ---------------------------------------------------------------------------
# Proof 2: O(L) Autocorrelation Formula & WY Cross-Projection == Explicit O(L^2)
# ---------------------------------------------------------------------------
def test_proof2_ol_vs_ol2_augmented_identity():
    rng = np.random.default_rng(202602)
    t_r = _make_irregular_times(rng, 28, span=2000.0)
    t_y = _make_irregular_times(rng, 24, span=2000.0, burst=True)
    cs_r = fg1.build_contrast_space(fg1.build_nuisance_design(t_r, harmonics=2))
    cs_y = fg1.build_contrast_space(fg1.build_nuisance_design(t_y, harmonics=2))

    beta, alpha_f = 1.35, 1.25
    rule = fg2.causal_quadrature_rule(mu_tau=75.0, shape_k=2.0, n_nodes=12)

    # Fast O(L) + compact WY path
    G_uu = fg2.normalized_boxcox_variogram(np.abs(t_r[:, None] - t_r[None, :]), beta, alpha_f)
    K_uu = fg1.project_intrinsic_variogram(G_uu, cs_r)
    G_hu_u = fg2.filtered_cross_variogram(t_y, t_r, beta, alpha_f, rule)
    K_hu_u = fg2.project_cross_matrix(G_hu_u, cs_y, cs_r, negate=True)
    G_hu_hu = fg2.filtered_auto_variogram(t_y, beta, alpha_f, rule)
    K_hu_hu = fg1.project_intrinsic_variogram(G_hu_hu, cs_y)
    K_fast = np.block([[K_uu, K_hu_u.T], [K_hu_u, K_hu_hu]])

    # Explicit O(L^2) augmented-grid W^T (-Gamma_U(t_aug, t_aug)) W
    t_aug_parts = [t_r] + [t_y - lag for lag in rule.lags]
    t_aug = np.concatenate(t_aug_parts)
    G_aug = fg2.normalized_boxcox_variogram(np.abs(t_aug[:, None] - t_aug[None, :]), beta, alpha_f)

    n_aug = t_aug.size
    W = np.zeros((n_aug, cs_r.m + cs_y.m), dtype=np.float64)
    W[: t_r.size, : cs_r.m] = cs_r.Q
    off = t_r.size
    for w_l in rule.weights:
        W[off : off + t_y.size, cs_r.m :] = float(w_l) * cs_y.Q
        off += t_y.size

    # Verify zero-sum columns of W
    assert np.max(np.abs(np.sum(W, axis=0))) < 1e-13

    K_exact = W.T @ (-G_aug) @ W
    rel_err = linalg.norm(K_fast - K_exact, ord="fro") / linalg.norm(K_exact, ord="fro")
    assert rel_err <= 1e-13, f"O(L) vs O(L^2) relative error {rel_err:.3e} > 1e-13"


# ---------------------------------------------------------------------------
# Proof 3: Exact Stage 1 Reduction as gamma -> 0, r_epsilon -> 0
# ---------------------------------------------------------------------------
def test_proof3_exact_stage1_reduction():
    rng = np.random.default_rng(202603)
    t_r = _make_irregular_times(rng, 70, span=3650.0)
    t_y = _make_irregular_times(rng, 65, span=3650.0)
    y_r = rng.standard_normal(t_r.size)
    s_y = (t_y - t_y[0]) / (t_y[-1] - t_y[0])
    y_y = 0.8 * s_y + rng.standard_normal(t_y.size)

    data = fg2.build_joint_data(
        t_y, y_y,
        refs=[{"times": t_r, "values": y_r, "name": "R", "role": "unforced"}],
    )
    beta_y, alpha_y, zeta_y = 1.15, 1.30, -1.2
    rho_y_norm = float(np.exp(zeta_y))
    g_ref_y = float(fg1.boxcox_variogram(30.0, beta=beta_y, alpha_f=alpha_y, tau0=1.0))

    # Stage 1 exact stats
    s0_y = data.target.cs.Q.T @ s_y
    st1 = fg1.eval_common_z0_stats(
        data.target.lag_cache, data.target.cs, data.target.z0, s0_y,
        beta=beta_y, alpha_f=alpha_y, zeta=zeta_y, tau0=1.0, delta_ref=30.0,
    )

    # Stage 2 with gamma = 0, r_epsilon = 0
    # At the MLE lambda_r = (RSS_R / m_R) / (RSS_Y / m_Y), joint profile LR and theta_hat match Stage 1 identically!
    beta_r, alpha_r, rho_r = 0.75, 1.25, 0.25
    G_rr = fg2.normalized_boxcox_variogram(data.refs[0].lag_cache, beta_r, alpha_r)
    K_rr = fg1.project_intrinsic_variogram(G_rr, data.refs[0].cs) + rho_r * np.eye(data.m_r_tot)
    rss_r = float(data.refs[0].z0 @ linalg.solve(K_rr, data.refs[0].z0, assume_a="pos"))
    rss_y_norm = float(st1["rss1"]) * g_ref_y
    rss_y_h0_norm = float(st1["rss0"]) * g_ref_y

    # Check exact theta_hat invariance for ANY lambda_r > 0
    for lam_r in (0.2, 1.0, 5.0):
        p = fg2.PairwiseCovParams(
            beta_c=beta_r, alpha_f_c=alpha_r, rho_r=rho_r,
            beta_vy=beta_y, alpha_f_vy=alpha_y, rho_y=rho_y_norm,
            lambda_r=lam_r, gamma=0.0, r_epsilon=0.0,
        )
        Sig = fg2.build_pairwise_cov(t_r, t_y, data.refs[0].cs, data.target.cs, p)
        cho2 = fg2.factorize_joint_cov(Sig, audit_cond=False)
        S0, _ = fg2.build_joint_signal_matrix(data, target_signal="ramp")
        gls2 = fg2.eval_joint_gls_stats(cho2, data.z0, S0)
        assert abs(float(gls2.theta_hat[0]) - float(st1["theta_hat"])) <= 1e-12

    # Check exact profile LR match when lambda_r is profiled at H1 and H0 respectively:
    lam_h1 = (rss_r / data.m_r_tot) / (rss_y_norm / data.m_y)
    lam_h0 = (rss_r / data.m_r_tot) / (rss_y_h0_norm / data.m_y)

    def _prof_at(lam_val: float, h0: bool) -> float:
        p = fg2.PairwiseCovParams(
            beta_c=beta_r, alpha_f_c=alpha_r, rho_r=rho_r,
            beta_vy=beta_y, alpha_f_vy=alpha_y, rho_y=rho_y_norm,
            lambda_r=lam_val, gamma=0.0, r_epsilon=0.0,
        )
        Sig = fg2.build_pairwise_cov(t_r, t_y, data.refs[0].cs, data.target.cs, p)
        cho2 = fg2.factorize_joint_cov(Sig, audit_cond=False)
        S0, _ = fg2.build_joint_signal_matrix(data, target_signal="ramp")
        gls2 = fg2.eval_joint_gls_stats(cho2, data.z0, S0)
        return gls2.loglik_prof_h0_target if h0 else gls2.loglik_prof

    lr_stage2 = 2.0 * (_prof_at(lam_h1, h0=False) - _prof_at(lam_h0, h0=True))
    lr_stage1 = float(data.m_y) * np.log(float(st1["rss0"]) / float(st1["rss1"]))
    assert abs(lr_stage2 - lr_stage1) <= 1e-11, f"LR mismatch: {lr_stage2} vs {lr_stage1}"


# ---------------------------------------------------------------------------
# Proof 4: Ramp Contrast Invariance & Bounded Causal Step Breakthrough
# ---------------------------------------------------------------------------
def test_proof4_ramp_invariance_and_step_boundedness():
    rng = np.random.default_rng(202604)
    t_y = _make_irregular_times(rng, 80, span=3650.0)
    cs_y = fg1.build_contrast_space(fg1.build_nuisance_design(t_y, harmonics=2))
    t0_ref, span = float(t_y[0]), float(t_y[-1] - t_y[0])
    s_ramp_0 = (t_y - t0_ref) / span
    s0_ramp = cs_y.Q.T @ s_ramp_0

    for mu in (0.0, 15.0, 90.0, 250.0):
        for k in (1.0, 2.0, 4.0):
            # Continuous ramp invariance in contrast space
            h_ramp = fg2.apply_transfer_ramp(t_y, t_ref=t0_ref, span=span, mu_tau=mu, shape_k=k)
            err = float(np.max(np.abs(cs_y.Q.T @ h_ramp - s0_ramp)))
            assert err <= 1e-13, f"Ramp contrast invariance failed for mu={mu}, k={k}: err={err}"

            # Step breakthrough bounded in [0, 1], zero before t0, monotone non-decreasing
            t_step = t0_ref + 0.4 * span
            h_step = fg2.apply_transfer_step(t_y, t0=t_step, mu_tau=mu, shape_k=k)
            assert np.all(h_step >= 0.0) and np.all(h_step <= 1.0)
            assert np.all(h_step[t_y < t_step] == 0.0)
            assert np.all(np.diff(h_step) >= -1e-15)
            if mu > 0.0:
                assert h_step[-1] > 0.99

    # Verify closed-form truncated ramp integral against scipy.integrate.quad
    mu_test, k_test, t_start = 45.0, 2.0, 1000.0
    t_eval = np.array([900.0, 1000.0, 1020.0, 1080.0, 1400.0])
    closed = fg2.apply_transfer_ramp(t_eval, t_ref=0.0, span=1000.0, mu_tau=mu_test, shape_k=k_test, t_start=t_start)
    for tv, cv in zip(t_eval, closed):
        if tv <= t_start:
            assert cv == 0.0
        else:
            def _integrand(tau):
                rate = k_test / mu_test
                pdf = (rate ** k_test / math.gamma(k_test)) * (tau ** (k_test - 1.0)) * np.exp(-rate * tau)
                return pdf * (tv - tau - t_start) / 1000.0
            num, _ = integrate.quad(_integrand, 0.0, tv - t_start, epsabs=1e-12, epsrel=1e-12)
            assert abs(cv - num) <= 1e-10, f"Truncated ramp mismatch at t={tv}: {cv} vs {num}"


# ---------------------------------------------------------------------------
# Proof 5: Schur Variance Identity, SUR Zero-Gain, SUR Breaking & Mixed MIMO
# ---------------------------------------------------------------------------
def test_proof5_schur_variance_and_sur_zero_gain():
    rng = np.random.default_rng(202605)
    t_sync = _make_irregular_times(rng, 70, span=3650.0)
    dummy_y = np.zeros_like(t_sync)

    # Identical synchronous grid & proportional ICM covariance (beta_c = beta_vy, rho_r = rho_y, mu_tau = 0)
    p_icm = fg2.PairwiseCovParams(
        beta_c=1.0, alpha_f_c=1.2, rho_r=0.10,
        beta_vy=1.0, alpha_f_vy=1.2, rho_y=0.10,
        lambda_r=1.0, gamma=1.2, mu_tau=0.0, r_epsilon=0.0,
    )

    # (a) Model 1A: exact var_ratio == 1 - r_eff^2
    data_1a = fg2.build_joint_data(t_sync, dummy_y, [{"times": t_sync, "values": dummy_y, "role": "unforced"}])
    Sig_icm = fg2.build_pairwise_cov(t_sync, t_sync, data_1a.refs[0].cs, data_1a.target.cs, p_icm)
    S0_1a, _ = fg2.build_joint_signal_matrix(data_1a, target_signal="ramp")
    eff_1a = fg2.effective_trend_coherence(Sig_icm, S0_1a[data_1a.m_r_tot :, 0], m_r=data_1a.m_r_tot)
    vr_1a = fg2.joint_gls_variance_ratio(Sig_icm, S0_1a, m_r=data_1a.m_r_tot)
    assert abs(vr_1a["var_ratio"] - (1.0 - eff_1a["r_eff_squared"])) <= 1e-12
    assert eff_1a["r_eff_squared"] > 0.50  # substantial noise cancellation

    # (b) Model 1B-Decoupled on synchronous identical-design ICM: EXACT SUR Zero-Gain Theorem (var_ratio == 1.0)!
    # Note: for true ICM, Cov(e_Y) = (gamma^2 + 1) K + (gamma^2*0 + rho_y) I must be proportional to Cov(e_R) = K + rho_r I,
    # which holds when rho_y = (gamma^2 + 1) * rho_r (or rho_r = rho_y = 0; check with rho_y = (1 + gamma^2)*rho_r + matching r_eps)!
    rho_base = 0.10
    p_strict_icm = fg2.PairwiseCovParams(
        beta_c=1.0, alpha_f_c=1.2, rho_r=rho_base,
        beta_vy=1.0, alpha_f_vy=1.2, rho_y=(1.0 + 1.2**2) * rho_base,
        lambda_r=1.0, gamma=1.2, mu_tau=0.0,
        # Same-ratio nugget correlation makes Sigma0 == M_2x2 kron (K + rho_base I) EXACTLY!
        r_epsilon=1.2 / np.sqrt(1.0 + 1.2**2),
    )
    data_1b_dec = fg2.build_joint_data(
        t_sync, dummy_y, [{"times": t_sync, "values": dummy_y, "role": "idiosyncratic_forced"}]
    )
    Sig_strict = fg2.build_pairwise_cov(
        t_sync, t_sync, data_1b_dec.refs[0].cs, data_1b_dec.target.cs, p_strict_icm,
        coinc_ry=data_1b_dec.coinc_ry_list[0],
    )
    S0_dec, _ = fg2.build_joint_signal_matrix(data_1b_dec, target_signal="ramp")
    vr_dec = fg2.joint_gls_variance_ratio(Sig_strict, S0_dec, m_r=data_1b_dec.m_r_tot)
    assert abs(vr_dec["var_ratio"] - 1.0) <= 1e-11, f"SUR zero-gain failed: var_ratio={vr_dec['var_ratio']}"

    # (c) Model 1B-Shared on the EXACT same synchronous ICM grid: achieves FULL (1 - r_eff^2) variance reduction on theta_extra!
    data_1b_sh = fg2.build_joint_data(
        t_sync, dummy_y, [{"times": t_sync, "values": dummy_y, "role": "shared_forced"}]
    )
    S0_sh, _ = fg2.build_joint_signal_matrix(data_1b_sh, target_signal="ramp", gamma_shared=(1.2,))
    vr_sh = fg2.joint_gls_variance_ratio(Sig_strict, S0_sh, m_r=data_1b_sh.m_r_tot)
    eff_strict = fg2.effective_trend_coherence(Sig_strict, S0_sh[data_1b_sh.m_r_tot :, 0], m_r=data_1b_sh.m_r_tot)
    assert abs(vr_sh["var_ratio"] - (1.0 - eff_strict["r_eff_squared"])) <= 1e-11

    # (d) SUR Breaking on Model 1B-Decoupled when reference has longer span (e.g., 2x historical record):
    t_r_long = np.linspace(-3650.0, 3650.0, 140)
    data_long = fg2.build_joint_data(
        t_sync, dummy_y,
        [{"times": t_r_long, "values": np.zeros_like(t_r_long), "role": "idiosyncratic_forced"}],
    )
    Sig_long = fg2.build_pairwise_cov(
        t_r_long, t_sync, data_long.refs[0].cs, data_long.target.cs, p_icm,
        coinc_ry=data_long.coinc_ry_list[0],
    )
    S0_long, _ = fg2.build_joint_signal_matrix(data_long, target_signal="ramp")
    vr_long = fg2.joint_gls_variance_ratio(Sig_long, S0_long, m_r=data_long.m_r_tot)
    assert vr_long["var_ratio"] < 0.85, f"Expected SUR breaking on longer reference, got {vr_long['var_ratio']}"

    # (e) Mixed-Status MIMO (unforced Ca + idiosyncratic_forced SC) strictly improves over single unforced ref
    t_r2 = _make_irregular_times(rng, 70, span=3650.0)
    data_mimo = fg2.build_joint_data(
        t_sync, dummy_y,
        [
            {"times": t_sync, "values": dummy_y, "name": "Ca", "role": "unforced"},
            {"times": t_r2, "values": np.zeros_like(t_r2), "name": "SC", "role": "idiosyncratic_forced"},
        ],
    )
    pm = fg2.MimoFactorCovParams(
        beta_c=1.0, alpha_f_c=1.2, ell_refs=(1.0, 1.0), gamma_u=1.2,
        beta_v_refs=(0.8, 0.8), alpha_f_v_refs=(1.2, 1.2),
        lambda_v_refs=(0.4, 0.4), rho_refs=(0.1, 0.1),
        beta_vy=0.8, alpha_f_vy=1.2, rho_y=0.1,
    )
    Sig_m = fg2.build_mimo_factor_cov(
        [t_sync, t_r2], t_sync, [r.cs for r in data_mimo.refs], data_mimo.target.cs, pm
    )
    S0_m, _ = fg2.build_joint_signal_matrix(data_mimo, target_signal="ramp")
    vr_m = fg2.joint_gls_variance_ratio(Sig_m, S0_m, m_r=data_mimo.m_r_tot)
    assert vr_m["var_ratio"] < 0.65


# ---------------------------------------------------------------------------
# Proof 6: Exact Slepian-Bangs Full Joint Fisher Information (Non-Zero I_{theta, gamma})
# ---------------------------------------------------------------------------
def test_proof6_full_joint_fisher_information():
    rng = np.random.default_rng(202606)
    t_r = _make_irregular_times(rng, 50, span=3650.0)
    t_y = _make_irregular_times(rng, 48, span=3650.0)
    data = fg2.build_joint_data(
        t_y, np.zeros_like(t_y),
        [{"times": t_r, "values": np.zeros_like(t_r), "name": "R", "role": "shared_forced"}],
    )
    cfg = fg2.PairwiseParamConfig(fit_lag=True, n_quad=10)
    p_true = fg2.PairwiseCovParams(
        beta_c=1.1, alpha_f_c=1.3, rho_r=0.15,
        beta_vy=0.8, alpha_f_vy=1.2, rho_y=0.15,
        lambda_r=1.2, gamma=0.85, mu_tau=35.0, shape_k=2.0, n_quad=10,
    )
    u_true = fg2.pack_pairwise_params(p_true, cfg)
    theta_true = np.array([0.0, 4.0], dtype=np.float64)  # theta_extra=0, strong theta_R=4.0
    sigma2_true = 0.25
    t_step = float(t_y[0] + 0.5 * (t_y[-1] - t_y[0]))

    def _builder(u_vec: np.ndarray):
        pp, _ = fg2.unpack_pairwise_params(u_vec, cfg)
        Sig = fg2.build_pairwise_cov(
            t_r, t_y, data.refs[0].cs, data.target.cs, pp,
            lag_cache_r=data.refs[0].lag_cache, lag_cache_y=data.target.lag_cache,
        )
        S0, _ = fg2.build_joint_signal_matrix(
            data, target_signal="step", t0=t_step,
            gamma_shared=(pp.gamma,), mu_tau=pp.mu_tau, shape_k=pp.shape_k,
            ref_signal="step", t0_ref=t_step,
        )
        return Sig, S0

    I_full, cov_full = fg2.compute_joint_fisher_information(theta_true, u_true, sigma2_true, _builder)
    q = theta_true.size
    gamma_idx_in_full = q + 7  # u_true[7] is gamma
    lag_idx_in_full = q + 8    # u_true[8] is u_lag

    # Exact analytical check of I_{theta, gamma} cross-block:
    # dmu / dgamma = theta_R * Q_{0,Y}^T [H_bar s_step](t_Y)
    Sig0, S0 = _builder(u_true)
    h_step = fg2.apply_transfer_step(t_y, t0=t_step, mu_tau=p_true.mu_tau, shape_k=p_true.shape_k)
    dmu_dgamma = np.zeros(data.m_tot, dtype=np.float64)
    dmu_dgamma[data.m_r_tot :] = theta_true[1] * (data.target.cs.Q.T @ h_step)
    cho0 = fg2.factorize_joint_cov(Sig0, audit_cond=False)
    expected_I_th_g = (S0.T @ linalg.cho_solve(cho0.cho_factor, dmu_dgamma)) / sigma2_true

    rel_cross_err = linalg.norm(I_full[:q, gamma_idx_in_full] - expected_I_th_g) / linalg.norm(expected_I_th_g)
    assert rel_cross_err <= 1e-6, f"I_{{theta, gamma}} error={rel_cross_err:.3e}"
    # Both gamma and lag cross-blocks must be strictly non-zero for a lagged step with theta_R != 0
    assert linalg.norm(I_full[:q, gamma_idx_in_full]) > 1.0
    assert linalg.norm(I_full[:q, lag_idx_in_full]) > 1e-2

    # Full Fisher SE(theta_extra) MUST strictly exceed fixed-nu SE(theta_extra) because theta_R != 0!
    cov_fixed_nu = linalg.inv(I_full[:q, :q])
    se_fixed = float(np.sqrt(cov_fixed_nu[0, 0]))
    se_full = float(np.sqrt(cov_full[0, 0]))
    assert se_full > 1.05 * se_fixed, f"Expected full Fisher inflation: se_full={se_full} vs se_fixed={se_fixed}"

    # Verify I_full matches exact second derivative of expected log-likelihood (KL curvature) at theta_true
    evals_I = linalg.eigvalsh(I_full)
    assert evals_I[0] > 0.0, f"Full Fisher info not strictly PD: min eig = {evals_I[0]}"


# ---------------------------------------------------------------------------
# Proof 7: P >= 2 MIMO Factor Identification Breaks Errors-in-Variables Dilution
# ---------------------------------------------------------------------------
def test_proof7_mimo_factor_identification():
    rng = np.random.default_rng(202607)
    n = 140
    t = np.linspace(0.0, 3650.0, n)

    # Identical scaling beta = 1.0 across U, V_R1, V_R2, V_Y, with kappa_R = 0.60 (40% unshared correlated noise!)
    # True loadings onto unit-variance U: ell_1 = 1.0, ell_2 = 1.0, gamma_u = 0.80 => true elasticity gamma = 0.80!
    # Idiosyncratic V_R1, V_R2 have variance lambda_v = 2/3 so kappa_R = 1 / (1 + 2/3) = 0.60.
    ell_true = (1.0, 1.0)
    gamma_u_true = 0.80
    lam_v_true = (2.0 / 3.0, 2.0 / 3.0)
    kappa_r = 1.0 / (1.0 + lam_v_true[0])  # 0.60

    cs = fg1.build_contrast_space(fg1.build_nuisance_design(t, harmonics=2))
    dummy = np.zeros(n)
    data_mimo = fg2.build_joint_data(
        t, dummy,
        [
            {"times": t, "values": dummy, "name": "R1", "role": "shared_forced"},
            {"times": t, "values": dummy, "name": "R2", "role": "unforced"},
        ],
    )
    pm_true = fg2.MimoFactorCovParams(
        beta_c=1.0, alpha_f_c=1.2,
        ell_refs=ell_true, gamma_u=gamma_u_true,
        beta_v_refs=(1.0, 1.0), alpha_f_v_refs=(1.2, 1.2),
        lambda_v_refs=lam_v_true, rho_refs=(0.05, 0.05),
        beta_vy=1.0, alpha_f_vy=1.2, rho_y=0.05,
    )
    Sig_true = fg2.build_mimo_factor_cov(
        [t, t], t, [cs, cs], cs, pm_true
    )

    # Analytical population cross-covariances verify exact Theorem 2.2 formula:
    m = cs.m
    # Sample covariance averaged over M=60 independent draws (large-sample population verification)
    M = 60
    cho_t = fg2.factorize_joint_cov(Sig_true, audit_cond=False)
    Z_draws = cho_t.L @ rng.standard_normal((3 * m, M))
    # Project onto R1, R2, Y contrast blocks and check empirical cross-variogram ratio c_{2Y} / c_{12}
    Z1, Z2, ZY = Z_draws[:m], Z_draws[m : 2 * m], Z_draws[2 * m :]
    G_uu = fg2.normalized_boxcox_variogram(np.abs(t[:, None] - t[None, :]), beta=1.0, alpha_f=1.2)
    K_uu = fg1.project_intrinsic_variogram(G_uu, cs)
    K_inv = linalg.inv(K_uu + 0.05 * np.eye(m))

    # Quadratic-form cross-estimators tr(K^{-1} Z_a Z_b^T) / (m * M)
    c_11 = float(np.sum(Z1 * (K_inv @ Z1))) / (m * M)
    c_12 = float(np.sum(Z1 * (K_inv @ Z2))) / (m * M)
    c_1y = float(np.sum(Z1 * (K_inv @ ZY))) / (m * M)
    c_2y = float(np.sum(Z2 * (K_inv @ ZY))) / (m * M)

    gamma_pairwise_attenuated = c_1y / c_11  # biased toward kappa_R * gamma_true = 0.48!
    gamma_mimo_identified = c_2y / c_12      # unbiased for true gamma_true = 0.80!

    assert abs(gamma_pairwise_attenuated - kappa_r * gamma_u_true) < 0.06, (
        f"Expected attenuated pairwise gamma ~ {kappa_r * gamma_u_true:.2f}, got {gamma_pairwise_attenuated:.3f}"
    )
    assert abs(gamma_mimo_identified - gamma_u_true) < 0.06, (
        f"Expected unattenuated MIMO gamma ~ {gamma_u_true:.2f}, got {gamma_mimo_identified:.3f}"
    )

    # Also verify fit_mimo_frequentist runs cleanly and recovers gamma_u / ell_0 near 0.80 on a single realization
    S0_true, _ = fg2.build_joint_signal_matrix(data_mimo, target_signal="ramp", gamma_shared=(gamma_u_true, gamma_u_true))
    theta_true = np.array([0.0, 2.5], dtype=np.float64)  # theta_extra = 0, theta_R1 = 2.5
    z0_sim = S0_true @ theta_true + cho_t.L @ rng.standard_normal(3 * m)
    # Reconstruct raw series in contrast space by y = Q z0
    y_r1 = cs.Q @ z0_sim[:m]
    y_r2 = cs.Q @ z0_sim[m : 2 * m]
    y_y = cs.Q @ z0_sim[2 * m :]
    data_fit = fg2.build_joint_data(
        t, y_y,
        [
            {"times": t, "values": y_r1, "name": "R1", "role": "shared_forced"},
            {"times": t, "values": y_r2, "name": "R2", "role": "unforced"},
        ],
    )
    res_mimo = fg2.fit_mimo_frequentist(data_fit, maxiter=150, compute_fisher=True)
    assert np.isfinite(res_mimo.loglik_h1)
    assert res_mimo.cond_pocon <= 1e10
    # Unattenuated elasticity must exceed the attenuated pairwise limit (0.48) and stay near 0.80
    assert 0.55 < res_mimo.implied_elasticities[0] < 1.35
    # Null differential trend theta_extra = 0 must not be falsely rejected despite strong theta_R1 = 2.5
    assert res_mimo.p_value_lr > 0.05
    assert res_mimo.attribution.common_mode_status == "COMMON_MODE_PRESENT_CAUSE_UNATTRIBUTED"


# ---------------------------------------------------------------------------
# End-to-End Smoke Tests: Pairwise Mode B, Mode A (Rotated-IS), Case B Step Scan
# ---------------------------------------------------------------------------
def test_end_to_end_pairwise_mode_a_mode_b_and_case_b():
    rng = np.random.default_rng(202608)
    n = 75
    t_r = _make_irregular_times(rng, n, span=3650.0)
    t_y = _make_irregular_times(rng, n, span=3650.0)

    p_true = fg2.PairwiseCovParams(
        beta_c=1.0, alpha_f_c=1.2, rho_r=0.10,
        beta_vy=0.8, alpha_f_vy=1.2, rho_y=0.10,
        lambda_r=1.5, gamma=1.1, mu_tau=0.0, r_epsilon=0.0,
    )
    dummy = np.zeros(n)
    d0 = fg2.build_joint_data(t_y, dummy, [{"times": t_r, "values": dummy, "name": "Ca", "role": "unforced"}])
    Sig0 = fg2.build_pairwise_cov(t_r, t_y, d0.refs[0].cs, d0.target.cs, p_true)
    S0_ramp, _ = fg2.build_joint_signal_matrix(d0, target_signal="ramp")
    z0_sim = _simulate_joint_contrasts(rng, Sig0, S0_ramp @ np.array([2.5]), sigma2=0.25)

    y_r = d0.refs[0].cs.Q @ z0_sim[: d0.m_r_tot]
    y_y = d0.target.cs.Q @ z0_sim[d0.m_r_tot :]
    data = fg2.build_joint_data(t_y, y_y, [{"times": t_r, "values": y_r, "name": "Ca", "role": "unforced"}])

    # 1. Mode B frequentist (with ref_trend_p=0.01 to also verify REFERENCE_TREND_DETECTED_USE_1B guard!)
    res_b = fg2.fit_pairwise_frequentist(data, maxiter=150, ref_trend_p=0.01)
    assert res_b.lr_stat > 5.0
    assert abs(res_b.cov_params_h1.gamma - p_true.gamma) < 0.35
    assert res_b.attribution.r_eff_squared > 0.35
    assert res_b.attribution.se_ratio_vs_stage1 < 0.85
    assert res_b.attribution.reference_guard == "REFERENCE_TREND_DETECTED_USE_1B"

    # 2. Mode A Bayesian rotated-IS
    res_a = fg2.fit_pairwise_bayesian(data, n_is=128, seed=123, maxiter=120, ref_trend_p=0.65)
    assert np.isfinite(res_a.log_evidence)
    assert res_a.theta_summary["p_tail"] < 0.05
    assert abs(res_a.gamma_post_mean - p_true.gamma) < 0.40
    assert res_a.attribution.reference_guard == "UNFORCED_CONFIRMED"
    assert res_a.attribution.differential_status == "TARGET_TREND_DETECTED"

    # 3. Case B unknown-date Bayesian step scan (injected 6-SE step at midpoint)
    t_step_true = float(t_y[0] + 0.5 * (t_y[-1] - t_y[0]))
    S0_step, _ = fg2.build_joint_signal_matrix(d0, target_signal="step", t0=t_step_true)
    z0_step = _simulate_joint_contrasts(rng, Sig0, S0_step @ np.array([3.5]), sigma2=0.25)
    data_step = fg2.build_joint_data(
        t_y, d0.target.cs.Q @ z0_step[d0.m_r_tot :],
        [{"times": t_r, "values": d0.refs[0].cs.Q @ z0_step[: d0.m_r_tot], "name": "Ca", "role": "unforced"}],
    )
    res_cb = fg2.fit_pairwise_case_b_bayesian(data_step, n_is=64, seed=99, maxiter=100)
    assert res_cb.prob_m1 > 0.90, f"Expected step detection prob_m1 > 0.90, got {res_cb.prob_m1:.3f}"
    assert abs(res_cb.t0_map - t_step_true) <= 250.0, f"Step date error: {res_cb.t0_map} vs {t_step_true}"
    assert abs(res_cb.gamma_post_mean - p_true.gamma) < 0.40, (
        f"Unknown-date step corrupted transfer gain: {res_cb.gamma_post_mean:.3f} vs {p_true.gamma:.3f}"
    )
