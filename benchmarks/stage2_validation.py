"""Stage 2.1 Synthetic Gate Validation & Real-World USGS Interferometer Benchmark Engine.

Implements:
  - Stage 2.1a Synthetic Gates (Design Note §3.3 & §4.2):
      A1: Model 1A efficiency, unbiasedness, and SE reduction vs Stage 1.
      A2: Model 1B-Shared common-mode dilution gate (|bias(theta_extra)| < 0.1 SE)
          comparing well-specified S2-P (kappa_R=1), misspecified S2-P (kappa_R=0.65),
          and P=2 MIMO Factor Model S2-MIMO-FM breaking errors-in-variables dilution.
      A3: Road-salt contamination gate (Model 1B-Decoupled vs naive Model 1A under strong
          idiosyncratic reference trend theta_R = 6 SE).
      A4: Same-bottle high-frequency storm-noise guard (r_epsilon = 0.75, gamma = 0.0).
      A5: Lagged causal transfer recovery (mu_tau = 45 d, shape k = 2) on asynchronous grids.
      A6: Step-safe Case B calibration under 6-SE unknown-date differential step.
  - Stage 2.1b Real-World USGS Evaluation (Head-to-Head vs Stage 1 A16):
      Full-record Pairwise (1A / 1B-Shared / 1B-Decoupled) and Mixed-Status MIMO fits +
      Stage 1 Case B reference-step guard + leakage-free 70/30 holdout Universal Kriging
      CRPS / RMSE / 95% PI coverage and trend stability |theta_70 - theta_full|.
"""

from __future__ import annotations

import time
from typing import Any
import numpy as np
from scipy import linalg

import fgta_stage1 as fg1
import fgta_stage2 as fg2


def _make_async_grid(rng: np.random.Generator, n: int, span: float = 3650.0) -> np.ndarray:
    t = np.sort(np.maximum(np.linspace(0.0, span, n) + rng.uniform(-7.0, 7.0, size=n), 0.0))
    for i in range(1, n):
        if t[i] <= t[i - 1] + 0.1:
            t[i] = t[i - 1] + 0.25
    return t


def _sim_pairwise_data(
    rng: np.random.Generator,
    t_r: np.ndarray,
    t_y: np.ndarray,
    params: fg2.PairwiseCovParams,
    role: str,
    theta_vec: np.ndarray,
    sigma2: float = 0.25,
    target_signal: str = "ramp",
    t0: float | None = None,
    ref_signal: str | None = None,
) -> fg2.JointContrastData:
    dummy_r = np.zeros_like(t_r)
    dummy_y = np.zeros_like(t_y)
    d0 = fg2.build_joint_data(
        t_y, dummy_y, [{"times": t_r, "values": dummy_r, "name": "R", "role": role}]
    )
    Sig0 = fg2.build_pairwise_cov(
        t_r, t_y, d0.refs[0].cs, d0.target.cs, params,
        coinc_ry=d0.coinc_ry_list[0], lag_cache_r=d0.refs[0].lag_cache, lag_cache_y=d0.target.lag_cache,
    )
    S0, _ = fg2.build_joint_signal_matrix(
        d0, target_signal=target_signal, t0=t0,
        gamma_shared=(params.gamma,), mu_tau=params.mu_tau, shape_k=params.shape_k,
        ref_signal=ref_signal,
    )
    cho = fg2.factorize_joint_cov(Sig0, audit_cond=False)
    z0 = S0 @ np.asarray(theta_vec, dtype=np.float64) + np.sqrt(sigma2) * (cho.L @ rng.standard_normal(d0.m_tot))
    y_r = d0.refs[0].cs.Q @ z0[: d0.m_r_tot]
    y_y = d0.target.cs.Q @ z0[d0.m_r_tot :]
    return fg2.build_joint_data(
        t_y, y_y, [{"times": t_r, "values": y_r, "name": "R", "role": role}]
    )


def run_gate_a1_model1a(n_mc: int = 30, n: int = 100, seed: int = 101) -> dict[str, Any]:
    """Gate A1: Model 1A null calibration (theta_Y=0), SE reduction vs Stage 1, and gamma recovery."""
    rng = np.random.default_rng(seed)
    p_true = fg2.PairwiseCovParams(
        beta_c=1.1, alpha_f_c=1.25, rho_r=0.10,
        beta_vy=0.8, alpha_f_vy=1.2, rho_y=0.10,
        lambda_r=1.5, gamma=1.1, mu_tau=0.0, r_epsilon=0.0,
    )
    thetas, ses, pvals, gammas, se_ratios, r_effs = [], [], [], [], [], []
    t_start = time.perf_counter()
    for rep in range(n_mc):
        t_r = _make_async_grid(rng, n)
        t_y = _make_async_grid(rng, n)
        data = _sim_pairwise_data(rng, t_r, t_y, p_true, role="unforced", theta_vec=np.array([0.0]), sigma2=0.25)
        res = fg2.fit_pairwise_frequentist(data, maxiter=140)
        thetas.append(float(res.theta_hat[0]))
        ses.append(float(res.se_full_fisher[0]))
        pvals.append(float(res.p_value_lr))
        gammas.append(float(res.cov_params_h1.gamma))
        se_ratios.append(float(res.attribution.se_ratio_vs_stage1))
        r_effs.append(float(res.attribution.r_eff_squared))

    th_arr, se_arr = np.asarray(thetas), np.asarray(ses)
    emp_sd = float(np.std(th_arr, ddof=1))
    bias_se = abs(float(np.mean(th_arr))) / max(emp_sd, 1e-12)
    return {
        "gate": "A1_Model_1A_Null_Efficiency",
        "n_mc": n_mc,
        "n": n,
        "theta_true": 0.0,
        "gamma_true": p_true.gamma,
        "bias_theta": float(np.mean(th_arr)),
        "emp_sd_theta": emp_sd,
        "mean_se_full": float(np.mean(se_arr)),
        "bias_in_se": bias_se,
        "type1_err_lr_05": float(np.mean(np.asarray(pvals) < 0.05)),
        "mean_gamma_hat": float(np.mean(gammas)),
        "mean_se_ratio_vs_stage1": float(np.mean(se_ratios)),
        "mean_r_eff_sq": float(np.mean(r_effs)),
        "elapsed_sec": float(time.perf_counter() - t_start),
    }


def run_gate_a2_dilution(n_mc: int = 25, n: int = 100, seed: int = 202) -> dict[str, Any]:
    """Gate A2: Model 1B-Shared common-mode dilution gate (|bias(theta_extra)| < 0.1 SE).

    Tests:
      (i) Well-specified S2-P (kappa_R = 1.0) under strong common forcing theta_R = 4.0 (theta_extra = 0).
      (ii) Misspecified S2-P (kappa_R = 0.65) vs theoretical dilution bias (1 - kappa_R) * gamma * theta_R.
      (iii) P=2 MIMO Factor Model (S2-MIMO-FM) under kappa_R1 = kappa_R2 = 0.65 breaking dilution!
    """
    rng = np.random.default_rng(seed)
    gamma_true = 0.85
    theta_r_true = 4.0
    t_start = time.perf_counter()

    # (i) Well-specified S2-P (kappa_R = 1.0)
    p_well = fg2.PairwiseCovParams(
        beta_c=1.0, alpha_f_c=1.2, rho_r=0.10,
        beta_vy=0.8, alpha_f_vy=1.2, rho_y=0.10,
        lambda_r=1.2, gamma=gamma_true,
    )
    w_thetas, w_ses, w_pvals, w_gammas = [], [], [], []
    for _ in range(n_mc):
        t_r = _make_async_grid(rng, n)
        t_y = _make_async_grid(rng, n)
        data = _sim_pairwise_data(
            rng, t_r, t_y, p_well, role="shared_forced",
            theta_vec=np.array([0.0, theta_r_true]), sigma2=0.25,
        )
        res = fg2.fit_pairwise_frequentist(data, maxiter=140)
        w_thetas.append(float(res.theta_hat[0]))
        w_ses.append(float(res.se_full_fisher[0]))
        w_pvals.append(float(res.p_value_lr))
        w_gammas.append(float(res.cov_params_h1.gamma))

    # (ii) & (iii) Unshared correlated noise kappa_R = 0.65 on P=2 identical-beta MIMO DGP
    kappa_r = 0.65
    lam_v = (1.0 - kappa_r) / kappa_r
    pm_true = fg2.MimoFactorCovParams(
        beta_c=1.0, alpha_f_c=1.2, ell_refs=(1.0, 1.0), gamma_u=gamma_true,
        beta_v_refs=(1.0, 1.0), alpha_f_v_refs=(1.2, 1.2),
        lambda_v_refs=(lam_v, lam_v), rho_refs=(0.08, 0.08),
        beta_vy=1.0, alpha_f_vy=1.2, rho_y=0.08,
    )
    m_pair_th, m_pair_g, m_mimo_th, m_mimo_g, m_mimo_p = [], [], [], [], []
    n_mimo_reps = max(n_mc // 2, 10)
    t_sync = np.linspace(0.0, 3650.0, n)
    dummy = np.zeros(n)
    d_tmpl = fg2.build_joint_data(
        t_sync, dummy,
        [
            {"times": t_sync, "values": dummy, "name": "R1", "role": "shared_forced"},
            {"times": t_sync, "values": dummy, "name": "R2", "role": "unforced"},
        ],
    )
    Sig_m = fg2.build_mimo_factor_cov(
        [t_sync, t_sync], t_sync, [r.cs for r in d_tmpl.refs], d_tmpl.target.cs, pm_true
    )
    S0_m, _ = fg2.build_joint_signal_matrix(d_tmpl, target_signal="ramp", gamma_shared=(gamma_true, gamma_true))
    cho_m = fg2.factorize_joint_cov(Sig_m, audit_cond=False)
    m = d_tmpl.target.cs.m

    for _ in range(n_mimo_reps):
        z0 = S0_m @ np.array([0.0, theta_r_true]) + np.sqrt(0.25) * (cho_m.L @ rng.standard_normal(3 * m))
        y_r1 = d_tmpl.refs[0].cs.Q @ z0[:m]
        y_r2 = d_tmpl.refs[1].cs.Q @ z0[m : 2 * m]
        y_y = d_tmpl.target.cs.Q @ z0[2 * m :]

        # Misspecified pairwise using R1 alone
        d_p1 = fg2.build_joint_data(t_sync, y_y, [{"times": t_sync, "values": y_r1, "name": "R1", "role": "shared_forced"}])
        rp1 = fg2.fit_pairwise_frequentist(d_p1, maxiter=120)
        m_pair_th.append(float(rp1.theta_hat[0]))
        m_pair_g.append(float(rp1.cov_params_h1.gamma))

        # Correctly identified P=2 MIMO
        d_m2 = fg2.build_joint_data(
            t_sync, y_y,
            [
                {"times": t_sync, "values": y_r1, "name": "R1", "role": "shared_forced"},
                {"times": t_sync, "values": y_r2, "name": "R2", "role": "unforced"},
            ],
        )
        rm2 = fg2.fit_mimo_frequentist(d_m2, maxiter=140, compute_fisher=False)
        m_mimo_th.append(float(rm2.theta_hat[0]))
        m_mimo_g.append(float(rm2.implied_elasticities[0]))
        m_mimo_p.append(float(rm2.p_value_lr))

    w_th_arr = np.asarray(w_thetas)
    w_sd = float(np.std(w_th_arr, ddof=1))
    theo_dilution = (1.0 - kappa_r) * gamma_true * theta_r_true
    return {
        "gate": "A2_Model_1B_Shared_Common_Mode_Dilution",
        "well_specified_s2p": {
            "n_mc": n_mc,
            "bias_theta_extra": float(np.mean(w_th_arr)),
            "emp_sd": w_sd,
            "mean_se_full_fisher": float(np.mean(w_ses)),
            "bias_in_se": abs(float(np.mean(w_th_arr))) / max(w_sd, 1e-12),
            "type1_err_lr_05": float(np.mean(np.asarray(w_pvals) < 0.05)),
            "mean_gamma_hat": float(np.mean(w_gammas)),
        },
        "misspecified_s2p_kappa065": {
            "n_mc": n_mimo_reps,
            "theoretical_dilution_bias": float(theo_dilution),
            "measured_bias_theta_extra": float(np.mean(m_pair_th)),
            "mean_gamma_attenuated": float(np.mean(m_pair_g)),
            "theoretical_gamma_attenuated": float(kappa_r * gamma_true),
        },
        "mimo_p2_kappa065_unattenuated": {
            "n_mc": n_mimo_reps,
            "measured_bias_theta_extra": float(np.mean(m_mimo_th)),
            "emp_sd": float(np.std(m_mimo_th, ddof=1)),
            "mean_gamma_mimo": float(np.mean(m_mimo_g)),
            "gamma_true": gamma_true,
            "type1_err_lr_05": float(np.mean(np.asarray(m_mimo_p) < 0.05)),
        },
        "elapsed_sec": float(time.perf_counter() - t_start),
    }


def run_gate_a3_road_salt_guard(n_mc: int = 25, n: int = 100, seed: int = 303) -> dict[str, Any]:
    """Gate A3: Road-salt contamination guard (Model 1B-Decoupled vs naive Model 1A)."""
    rng = np.random.default_rng(seed)
    p_true = fg2.PairwiseCovParams(
        beta_c=0.9, alpha_f_c=1.2, rho_r=0.12,
        beta_vy=0.7, alpha_f_vy=1.2, rho_y=0.12,
        lambda_r=1.3, gamma=0.95,
    )
    theta_r_salt = 5.0  # Strong idiosyncratic road-salt trend in SC (NOT affecting NO3: theta_Y = 0!)
    t_start = time.perf_counter()

    dec_th, dec_p, naive1a_th, naive1a_p = [], [], [], []
    for _ in range(n_mc):
        t_r = _make_async_grid(rng, n)
        t_y = _make_async_grid(rng, n)
        data_dec = _sim_pairwise_data(
            rng, t_r, t_y, p_true, role="idiosyncratic_forced",
            theta_vec=np.array([0.0, theta_r_salt]), sigma2=0.25,
        )
        r_dec = fg2.fit_pairwise_frequentist(data_dec, maxiter=140)
        dec_th.append(float(r_dec.theta_hat[0]))
        dec_p.append(float(r_dec.p_value_lr))

        # Naive Model 1A ignoring road-salt trend in R
        data_1a = fg2.build_joint_data(
            t_y, data_dec.target.values,
            [{"times": t_r, "values": data_dec.refs[0].values, "name": "SC", "role": "unforced"}],
        )
        r_1a = fg2.fit_pairwise_frequentist(data_1a, maxiter=120)
        naive1a_th.append(float(r_1a.theta_hat[0]))
        naive1a_p.append(float(r_1a.p_value_lr))

    dec_arr = np.asarray(dec_th)
    dec_sd = float(np.std(dec_arr, ddof=1))
    return {
        "gate": "A3_Road_Salt_Contamination_Guard",
        "n_mc": n_mc,
        "theta_y_true": 0.0,
        "theta_r_salt": theta_r_salt,
        "model_1b_decoupled": {
            "bias_theta_y": float(np.mean(dec_arr)),
            "emp_sd": dec_sd,
            "bias_in_se": abs(float(np.mean(dec_arr))) / max(dec_sd, 1e-12),
            "type1_err_lr_05": float(np.mean(np.asarray(dec_p) < 0.05)),
        },
        "naive_model_1a_misapplied": {
            "bias_theta_y": float(np.mean(naive1a_th)),
            "false_positive_rate_05": float(np.mean(np.asarray(naive1a_p) < 0.05)),
        },
        "elapsed_sec": float(time.perf_counter() - t_start),
    }


def run_gate_a4_same_bottle_guard(n_mc: int = 20, n: int = 120, seed: int = 404) -> dict[str, Any]:
    """Gate A4: High-frequency same-bottle storm correlation (r_eps=0.75, gamma=0) guard."""
    rng = np.random.default_rng(seed)
    p_true = fg2.PairwiseCovParams(
        beta_c=1.0, alpha_f_c=1.2, rho_r=0.45,
        beta_vy=1.0, alpha_f_vy=1.2, rho_y=0.45,
        lambda_r=1.0, gamma=0.0, r_epsilon=0.75,
    )
    cfg_guarded = fg2.PairwiseParamConfig(fit_same_bottle_nugget=True)
    cfg_unguarded = fg2.PairwiseParamConfig(fit_same_bottle_nugget=False)
    t_start = time.perf_counter()

    g_guarded, re_guarded, g_unguarded = [], [], []
    for _ in range(n_mc):
        t_sync = _make_async_grid(rng, n)
        data = _sim_pairwise_data(rng, t_sync, t_sync, p_true, role="unforced", theta_vec=np.array([0.0]), sigma2=0.25)
        rg = fg2.fit_pairwise_frequentist(data, cfg=cfg_guarded, maxiter=150)
        ru = fg2.fit_pairwise_frequentist(data, cfg=cfg_unguarded, maxiter=120)
        g_guarded.append(float(rg.cov_params_h1.gamma))
        re_guarded.append(float(rg.cov_params_h1.r_epsilon))
        g_unguarded.append(float(ru.cov_params_h1.gamma))

    return {
        "gate": "A4_Same_Bottle_Storm_Noise_Guard",
        "n_mc": n_mc,
        "true_gamma": 0.0,
        "true_r_epsilon": 0.75,
        "guarded_mean_gamma_hat": float(np.mean(g_guarded)),
        "guarded_mean_r_eps_hat": float(np.mean(re_guarded)),
        "unguarded_spurious_gamma_hat": float(np.mean(g_unguarded)),
        "elapsed_sec": float(time.perf_counter() - t_start),
    }


def run_gate_a5_lagged_recovery(n_mc: int = 15, n: int = 110, seed: int = 505) -> dict[str, Any]:
    """Gate A5: Lagged causal transit-time recovery (mu_tau=45 d, shape k=2, gamma=1.0)."""
    rng = np.random.default_rng(seed)
    p_true = fg2.PairwiseCovParams(
        beta_c=1.2, alpha_f_c=1.3, rho_r=0.06,
        beta_vy=0.8, alpha_f_vy=1.2, rho_y=0.06,
        lambda_r=1.5, gamma=1.0, mu_tau=45.0, shape_k=2.0, n_quad=12,
    )
    cfg_lag = fg2.PairwiseParamConfig(fit_lag=True, shape_k=2.0, n_quad=12)
    t_start = time.perf_counter()
    mus, gammas = [], []
    for _ in range(n_mc):
        t_r = _make_async_grid(rng, n)
        t_y = _make_async_grid(rng, n)
        data = _sim_pairwise_data(rng, t_r, t_y, p_true, role="unforced", theta_vec=np.array([0.0]), sigma2=0.25)
        res = fg2.fit_pairwise_frequentist(data, cfg=cfg_lag, maxiter=140)
        mus.append(float(res.cov_params_h1.mu_tau))
        gammas.append(float(res.cov_params_h1.gamma))

    return {
        "gate": "A5_Lagged_Causal_Transfer_Recovery",
        "n_mc": n_mc,
        "true_mu_tau_days": 45.0,
        "true_gamma": 1.0,
        "median_mu_tau_hat": float(np.median(mus)),
        "mean_mu_tau_hat": float(np.mean(mus)),
        "mean_gamma_hat": float(np.mean(gammas)),
        "elapsed_sec": float(time.perf_counter() - t_start),
    }


def run_gate_a6_step_safety(n_mc: int = 15, n: int = 90, seed: int = 606) -> dict[str, Any]:
    """Gate A6: Step-safe Case B transfer calibration under 6-SE unknown-date step in Y."""
    rng = np.random.default_rng(seed)
    p_true = fg2.PairwiseCovParams(
        beta_c=1.0, alpha_f_c=1.2, rho_r=0.10,
        beta_vy=0.8, alpha_f_vy=1.2, rho_y=0.10,
        lambda_r=1.4, gamma=0.90,
    )
    step_amp = 3.2
    t_start = time.perf_counter()
    probs, date_errs, gamma_hats, amp_hats = [], [], [], []
    for rep in range(n_mc):
        t_r = _make_async_grid(rng, n)
        t_y = _make_async_grid(rng, n)
        t0_true = float(t_y[0] + 0.5 * (t_y[-1] - t_y[0]))
        data = _sim_pairwise_data(
            rng, t_r, t_y, p_true, role="unforced",
            theta_vec=np.array([step_amp]), sigma2=0.25, target_signal="step", t0=t0_true,
        )
        res = fg2.fit_pairwise_case_b_bayesian(data, n_is=64, seed=seed + rep, maxiter=100)
        probs.append(float(res.prob_m1))
        date_errs.append(abs(float(res.t0_map) - t0_true))
        gamma_hats.append(float(res.gamma_post_mean))
        amp_hats.append(float(res.theta_step_summary["median"]))

    return {
        "gate": "A6_Step_Safe_Case_B_Calibration",
        "n_mc": n_mc,
        "true_gamma": p_true.gamma,
        "true_step_amp": step_amp,
        "mean_prob_m1": float(np.mean(probs)),
        "median_abs_date_err_days": float(np.median(date_errs)),
        "mean_gamma_hat": float(np.mean(gamma_hats)),
        "gamma_bias": float(np.mean(gamma_hats) - p_true.gamma),
        "mean_step_amp_hat": float(np.mean(amp_hats)),
        "step_attenuation_pct": float(100.0 * (np.mean(amp_hats) - step_amp) / step_amp),
        "elapsed_sec": float(time.perf_counter() - t_start),
    }


# ---------------------------------------------------------------------------
# Stage 2.1b Real-World Evaluation Helpers (Stage 1 A16 vs Stage 2 + 70/30 CRPS)
# ---------------------------------------------------------------------------

def _stage1_raw_generalized_cov(
    t1: np.ndarray, t2: np.ndarray, beta: float, alpha_f: float, rho_norm: float, tau0: float = 1.0, same_set: bool = False
) -> np.ndarray:
    G = -fg2.normalized_boxcox_variogram(np.abs(t1[:, None] - t2[None, :]), beta=beta, alpha_f=alpha_f, tau0=tau0)
    if same_set:
        G = G + rho_norm * np.eye(t1.size, dtype=np.float64)
    return G


def _pairwise_raw_generalized_cov(
    t_r: np.ndarray,
    t_y1: np.ndarray,
    t_y2: np.ndarray,
    p: fg2.PairwiseCovParams,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build exact unprojected IRF-0 generalized covariance blocks (G_oo, G_ot, G_tt) for 70/30 holdout kriging.

    Observed vector is [R_all; Y_train]; target holdout vector is Y_test.
    """
    rule = fg2.causal_quadrature_rule(p.mu_tau, shape_k=p.shape_k, n_nodes=p.n_quad)
    n_r, n_tr, n_te = t_r.size, t_y1.size, t_y2.size
    t_y_all = np.concatenate([t_y1, t_y2])

    G_uu = -fg2.normalized_boxcox_variogram(
        np.abs(t_r[:, None] - t_r[None, :]), beta=p.beta_c, alpha_f=p.alpha_f_c, tau0=p.tau0, delta_ref=p.delta_ref
    )
    G_rr = p.lambda_r * (G_uu + p.rho_r * np.eye(n_r, dtype=np.float64))

    G_hu_u_all = -fg2.filtered_cross_variogram(
        t_y_all, t_r, beta=p.beta_c, alpha_f=p.alpha_f_c, rule=rule, tau0=p.tau0, delta_ref=p.delta_ref
    )
    G_yr_all = p.gamma * p.lambda_r * G_hu_u_all
    if abs(p.r_epsilon) > 0.0 and p.rho_r > 0.0 and p.rho_y > 0.0:
        coinc = (np.abs(t_y_all[:, None] - t_r[None, :]) <= 1e-9).astype(np.float64)
        G_yr_all = G_yr_all + (p.r_epsilon * np.sqrt(p.lambda_r * p.rho_r * p.rho_y)) * coinc

    G_hu_hu_all = -fg2.filtered_auto_variogram(
        t_y_all, beta=p.beta_c, alpha_f=p.alpha_f_c, rule=rule, tau0=p.tau0, delta_ref=p.delta_ref
    )
    G_vv_all = -fg2.normalized_boxcox_variogram(
        np.abs(t_y_all[:, None] - t_y_all[None, :]), beta=p.beta_vy, alpha_f=p.alpha_f_vy, tau0=p.tau0, delta_ref=p.delta_ref
    )
    G_yy_all = (p.gamma ** 2) * p.lambda_r * G_hu_hu_all + G_vv_all + p.rho_y * np.eye(n_tr + n_te, dtype=np.float64)

    # Assemble [R_all; Y_tr] vs Y_te
    G_oo = np.empty((n_r + n_tr, n_r + n_tr), dtype=np.float64)
    G_oo[:n_r, :n_r] = G_rr
    G_oo[:n_r, n_r:] = G_yr_all[:n_tr, :].T
    G_oo[n_r:, :n_r] = G_yr_all[:n_tr, :]
    G_oo[n_r:, n_r:] = G_yy_all[:n_tr, :n_tr]

    G_ot = np.vstack([G_yr_all[n_tr:, :].T, G_yy_all[:n_tr, n_tr:]])
    G_tt = G_yy_all[n_tr:, n_tr:]
    return 0.5 * (G_oo + G_oo.T), G_ot, 0.5 * (G_tt + G_tt.T)


def evaluate_real_pairwise_target(
    t_y: np.ndarray,
    y: np.ndarray,
    cov_y: np.ndarray | None,
    t_r: np.ndarray,
    r: np.ndarray,
    cov_r: np.ndarray | None,
    role: str = "unforced",
    fit_lag: bool = False,
    fit_same_bottle_nugget: bool = True,
    tau0: float = 1.0,
    run_bayesian: bool = True,
    n_is: int = 256,
    holdout_frac: float = 0.30,
    pair_name: str = "pair",
    harmonics: int = 2,
    maxiter: int = 200,
    run_ref_step_guard: bool = True,
) -> dict[str, Any]:
    """Run complete Stage 1 A16 vs Stage 2 Pairwise evaluation + leakage-free 70/30 holdout CRPS."""
    t0_wall = time.perf_counter()
    ty = np.asarray(t_y, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    tr = np.asarray(t_r, dtype=np.float64)
    rv = np.asarray(r, dtype=np.float64)
    t_origin = float(ty[0])
    span = max(float(ty[-1] - ty[0]), 1.0)
    s_y_full = (ty - t_origin) / span

    # 1. Stage 1 A16 baseline on target Y (Mode B + Mode A)
    X0_y = fg1.build_nuisance_design(ty, harmonics=harmonics, covariates=cov_y)
    cs_y = fg1.build_contrast_space(X0_y)
    z0_y = cs_y.Q.T @ yv
    s0_y = cs_y.Q.T @ s_y_full
    lc_y = fg1.build_lag_cache(ty)
    s1_mle = fg1.fit_joint_z0_mle(lc_y, cs_y, z0_y, s0_y, tau0=tau0, audit_cond=False)
    s1_st = s1_mle["stats"]
    s1_bayes = fg1.fit_case_a_bayesian(
        ty, yv, signal=s_y_full, harmonics=harmonics, covariates=cov_y, tau0=tau0, integrator="rotated_is", n_is_samples=256
    )

    # 2. Pre-flight Stage 1 reference trend & step guard on R
    s_r_full = (tr - t_origin) / span
    s1_ref_bayes = fg1.fit_case_a_bayesian(
        tr, rv, signal=s_r_full, harmonics=harmonics, covariates=cov_r, tau0=tau0, integrator="rotated_is", n_is_samples=192
    )
    ref_step_prob = None
    if run_ref_step_guard:
        try:
            s1_ref_cb = fg1.fit_case_b_gprior_bayesian(
                tr, rv, harmonics=harmonics, covariates=cov_r, tau0=tau0, integrator="rotated_is", n_is_samples=128
            )
            ref_step_prob = float(s1_ref_cb["p_m1"])
        except Exception:
            ref_step_prob = None

    # 3. Stage 2 Pairwise full-record fit (Mode B + optional Mode A)
    data_full = fg2.build_joint_data(
        ty, yv,
        [{"times": tr, "values": rv, "name": "ref", "role": role, "covariates": cov_r, "harmonics": harmonics}],
        y_covariates=cov_y, y_harmonics=harmonics, t_origin=t_origin, span=span,
    )
    cfg = fg2.PairwiseParamConfig(
        tau0=tau0, fit_lag=fit_lag, fit_same_bottle_nugget=fit_same_bottle_nugget, n_quad=12,
    )
    s2_freq = fg2.fit_pairwise_frequentist(
        data_full, cfg=cfg, maxiter=maxiter,
        ref_trend_p=float(s1_ref_bayes.p_tail), ref_step_prob=ref_step_prob,
    )
    s2_bayes = (
        fg2.fit_pairwise_bayesian(
            data_full, cfg=cfg, n_is=n_is, seed=42, maxiter=min(maxiter, 160),
            ref_trend_p=float(s1_ref_bayes.p_tail), ref_step_prob=ref_step_prob,
        )
        if run_bayesian
        else None
    )

    # 4. Leakage-Free 70/30 Withheld-Period Holdout Validation (CRPS + RMSE + Trend Stability)
    t_split = float(ty[0] + (1.0 - holdout_frac) * (ty[-1] - ty[0]))
    tr_mask_y = ty <= t_split
    te_mask_y = ty > t_split
    tr_mask_r = tr <= t_split
    holdout_metrics: dict[str, Any] = {}
    if int(np.sum(tr_mask_y)) >= 50 and int(np.sum(te_mask_y)) >= 20 and int(np.sum(tr_mask_r)) >= 40:
        ty_tr, y_tr = ty[tr_mask_y], yv[tr_mask_y]
        ty_te, y_te = ty[te_mask_y], yv[te_mask_y]
        cov_y_tr = None if cov_y is None else cov_y[tr_mask_y]
        cov_y_te = None if cov_y is None else cov_y[te_mask_y]
        tr_tr, r_tr = tr[tr_mask_r], rv[tr_mask_r]
        cov_r_tr = None if cov_r is None else cov_r[tr_mask_r]

        # Stage 1 A16 trained strictly on first 70%
        X0_y_tr = fg1.build_nuisance_design(ty_tr, harmonics=harmonics, covariates=cov_y_tr)
        X0_y_te = fg1.build_nuisance_design(ty_te, harmonics=harmonics, covariates=cov_y_te)
        s_y_tr = (ty_tr - t_origin) / span
        s_y_te = (ty_te - t_origin) / span
        cs_y_tr = fg1.build_contrast_space(X0_y_tr)
        z0_y_tr = cs_y_tr.Q.T @ y_tr
        s0_y_tr = cs_y_tr.Q.T @ s_y_tr
        lc_y_tr = fg1.build_lag_cache(ty_tr)
        s1_tr_mle = fg1.fit_joint_z0_mle(lc_y_tr, cs_y_tr, z0_y_tr, s0_y_tr, tau0=tau0, audit_cond=False)
        s1_tr_st = s1_tr_mle["stats"]
        g_ref_tr = float(fg1.boxcox_variogram(30.0, beta=s1_tr_mle["beta"], alpha_f=s1_tr_mle["alpha_f"], tau0=tau0))
        sig2_s1_tr = (float(s1_tr_st["rss1"]) * g_ref_tr) / float(cs_y_tr.m - 1)
        rho_s1_tr = float(np.exp(s1_tr_mle["zeta"]))

        X_s1_obs = np.column_stack([X0_y_tr, s_y_tr])
        X_s1_te = np.column_stack([X0_y_te, s_y_te])
        G1_oo = _stage1_raw_generalized_cov(ty_tr, ty_tr, s1_tr_mle["beta"], s1_tr_mle["alpha_f"], rho_s1_tr, tau0=tau0, same_set=True)
        G1_ot = _stage1_raw_generalized_cov(ty_tr, ty_te, s1_tr_mle["beta"], s1_tr_mle["alpha_f"], rho_s1_tr, tau0=tau0, same_set=False)
        G1_tt = _stage1_raw_generalized_cov(ty_te, ty_te, s1_tr_mle["beta"], s1_tr_mle["alpha_f"], rho_s1_tr, tau0=tau0, same_set=True)
        pred_s1, var_s1 = fg2.universal_kriging_predict(G1_oo, G1_ot, G1_tt, X_s1_obs, X_s1_te, y_tr, sig2_s1_tr)
        crps_s1 = float(np.mean(fg2.gaussian_crps(y_te, pred_s1, np.sqrt(var_s1))))
        rmse_s1 = float(np.sqrt(np.mean((y_te - pred_s1) ** 2)))
        cov95_s1 = float(np.mean(np.abs(y_te - pred_s1) <= 1.959964 * np.sqrt(var_s1)))

        # Stage 2 trained strictly on first 70% (target + ref up to t_split)
        d_tr = fg2.build_joint_data(
            ty_tr, y_tr,
            [{"times": tr_tr, "values": r_tr, "name": "ref", "role": role, "covariates": cov_r_tr, "harmonics": harmonics}],
            y_covariates=cov_y_tr, y_harmonics=harmonics, t_origin=t_origin, span=span,
        )
        s2_tr = fg2.fit_pairwise_frequentist(d_tr, cfg=cfg, maxiter=min(maxiter, 160))
        p_tr = s2_tr.cov_params_h1

        # Build joint Universal Kriging design for [R_all; Y_tr] -> Y_te using ONLY training-estimated parameters!
        X0_r_all = fg1.build_nuisance_design(tr, harmonics=harmonics, covariates=cov_r)
        n_r_all, n_y_tr, n_y_te = tr.size, ty_tr.size, ty_te.size
        p_r, p_y = X0_r_all.shape[1], X0_y_tr.shape[1]

        # Block nuisance design [X0_r, 0; 0, X0_y] + signal columns matching role
        n_sig_cols = 1 if role == "unforced" else 2
        X2_obs = np.zeros((n_r_all + n_y_tr, p_r + p_y + n_sig_cols), dtype=np.float64)
        X2_te = np.zeros((n_y_te, p_r + p_y + n_sig_cols), dtype=np.float64)
        X2_obs[:n_r_all, :p_r] = X0_r_all
        X2_obs[n_r_all:, p_r : p_r + p_y] = X0_y_tr
        X2_te[:, p_r : p_r + p_y] = X0_y_te
        # Target direct ramp column
        X2_obs[n_r_all:, p_r + p_y] = s_y_tr
        X2_te[:, p_r + p_y] = s_y_te
        if role != "unforced":
            X2_obs[:n_r_all, p_r + p_y + 1] = s_r_full
            if role == "shared_forced":
                X2_obs[n_r_all:, p_r + p_y + 1] = p_tr.gamma * fg2.apply_transfer_ramp(
                    ty_tr, t_origin, span, p_tr.mu_tau, p_tr.shape_k
                )
                X2_te[:, p_r + p_y + 1] = p_tr.gamma * fg2.apply_transfer_ramp(
                    ty_te, t_origin, span, p_tr.mu_tau, p_tr.shape_k
                )

        G2_oo, G2_ot, G2_tt = _pairwise_raw_generalized_cov(tr, ty_tr, ty_te, p_tr)
        y2_obs = np.concatenate([rv, y_tr])
        pred_s2, var_s2 = fg2.universal_kriging_predict(G2_oo, G2_ot, G2_tt, X2_obs, X2_te, y2_obs, s2_tr.sigma2_reml)
        crps_s2 = float(np.mean(fg2.gaussian_crps(y_te, pred_s2, np.sqrt(var_s2))))
        rmse_s2 = float(np.sqrt(np.mean((y_te - pred_s2) ** 2)))
        cov95_s2 = float(np.mean(np.abs(y_te - pred_s2) <= 1.959964 * np.sqrt(var_s2)))

        holdout_metrics = {
            "n_train_y": int(n_y_tr),
            "n_test_y": int(n_y_te),
            "crps_stage1": crps_s1,
            "crps_stage2": crps_s2,
            "crps_improvement_pct": float(100.0 * (crps_s1 - crps_s2) / max(crps_s1, 1e-12)),
            "rmse_stage1": rmse_s1,
            "rmse_stage2": rmse_s2,
            "rmse_improvement_pct": float(100.0 * (rmse_s1 - rmse_s2) / max(rmse_s1, 1e-12)),
            "cov95_stage1": cov95_s1,
            "cov95_stage2": cov95_s2,
            "theta_70_stage1": float(s1_tr_st["theta_hat"]),
            "theta_70_stage2": float(s2_tr.theta_hat[0]),
            "trend_drift_stage1": abs(float(s1_tr_st["theta_hat"]) - float(s1_st["theta_hat"])),
            "trend_drift_stage2": abs(float(s2_tr.theta_hat[0]) - float(s2_freq.theta_hat[0])),
        }

    return {
        "pair_name": pair_name,
        "role": role,
        "n_y": int(ty.size),
        "n_r": int(tr.size),
        "span_yr": float(span / 365.25),
        "stage1_mle_theta": float(s1_st["theta_hat"]),
        "stage1_mle_se": float(s1_st["se_cond"]),
        "stage1_bayes_median": float(s1_bayes.theta_median),
        "stage1_bayes_sd": float(s1_bayes.theta_sd),
        "stage1_bayes_p_tail": float(s1_bayes.p_tail),
        "stage1_beta_y": float(s1_bayes.beta_mean),
        "ref_stage1_p_tail": float(s1_ref_bayes.p_tail),
        "ref_stage1_step_prob_m1": ref_step_prob,
        "stage2_freq_theta": float(s2_freq.theta_hat[0]),
        "stage2_freq_se_full": float(s2_freq.se_full_fisher[0]),
        "stage2_freq_se_fixed": float(s2_freq.se_fixed_nu[0]),
        "stage2_freq_lr": float(s2_freq.lr_stat),
        "stage2_freq_p_lr": float(s2_freq.p_value_lr),
        "stage2_gamma_hat": float(s2_freq.cov_params_h1.gamma),
        "stage2_mu_tau_hat": float(s2_freq.cov_params_h1.mu_tau),
        "stage2_r_eps_hat": float(s2_freq.cov_params_h1.r_epsilon),
        "stage2_beta_c_hat": float(s2_freq.cov_params_h1.beta_c),
        "stage2_beta_vy_hat": float(s2_freq.cov_params_h1.beta_vy),
        "stage2_bayes_median": None if s2_bayes is None else float(s2_bayes.theta_summary["median"]),
        "stage2_bayes_sd": None if s2_bayes is None else float(s2_bayes.theta_summary["sd"]),
        "stage2_bayes_p_tail": None if s2_bayes is None else float(s2_bayes.theta_summary["p_tail"]),
        "stage2_psis_khat": None if s2_bayes is None else float(s2_bayes.psis_khat),
        "se_ratio_freq": float(s2_freq.se_full_fisher[0] / max(float(s1_st["se_cond"]), 1e-12)),
        "schur_se_ratio": float(s2_freq.attribution.se_ratio_vs_stage1),
        "se_ratio_bayes": (
            None if s2_bayes is None else float(s2_bayes.theta_summary["sd"] / max(float(s1_bayes.theta_sd), 1e-12))
        ),
        "r_eff_squared": float(s2_freq.attribution.r_eff_squared),
        "implied_dt_change_pct": float(s2_freq.attribution.implied_dt_change_pct),
        "cond_pocon": float(s2_freq.cond_pocon),
        "differential_status": s2_freq.attribution.differential_status,
        "common_mode_status": s2_freq.attribution.common_mode_status,
        "reference_guard": s2_freq.attribution.reference_guard,
        "holdout": holdout_metrics,
        "elapsed_sec": float(time.perf_counter() - t0_wall),
    }


def evaluate_real_mimo_target(
    t_y: np.ndarray,
    y: np.ndarray,
    cov_y: np.ndarray | None,
    refs: list[dict[str, Any]],
    tau0: float = 1.0,
    target_name: str = "mimo_target",
) -> dict[str, Any]:
    """Run Stage 1 A16 vs Stage 2 Mixed-Status MIMO Factor Model (`S2-MIMO-FM`, K=1)."""
    t0_wall = time.perf_counter()
    ty = np.asarray(t_y, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    t_origin = float(ty[0])
    span = max(float(ty[-1] - ty[0]), 1.0)
    s_y_full = (ty - t_origin) / span

    # Stage 1 baseline
    X0_y = fg1.build_nuisance_design(ty, harmonics=2, covariates=cov_y)
    cs_y = fg1.build_contrast_space(X0_y)
    z0_y = cs_y.Q.T @ yv
    s0_y = cs_y.Q.T @ s_y_full
    lc_y = fg1.build_lag_cache(ty)
    s1_mle = fg1.fit_joint_z0_mle(lc_y, cs_y, z0_y, s0_y, tau0=tau0, audit_cond=False)
    s1_st = s1_mle["stats"]

    data = fg2.build_joint_data(
        ty, yv, refs, y_name=target_name, y_covariates=cov_y, t_origin=t_origin, span=span
    )
    cfg = fg2.MimoParamConfig(n_refs=len(refs), tau0=tau0, fit_lag=False, fit_same_bottle_nugget=True)
    res = fg2.fit_mimo_frequentist(data, cfg=cfg, maxiter=200, compute_fisher=True)

    return {
        "target_name": target_name,
        "ref_names": [r["name"] for r in refs],
        "ref_roles": [r.get("role", "unforced") for r in refs],
        "n_y": int(ty.size),
        "stage1_mle_theta": float(s1_st["theta_hat"]),
        "stage1_mle_se": float(s1_st["se_cond"]),
        "stage2_mimo_theta": float(res.theta_hat[0]),
        "stage2_mimo_se_full": float(res.se_full_fisher[0]),
        "stage2_mimo_p_lr": float(res.p_value_lr),
        "se_ratio_vs_stage1": float(res.se_full_fisher[0] / max(float(s1_st["se_cond"]), 1e-12)),
        "schur_se_ratio": float(res.attribution.se_ratio_vs_stage1),
        "r_eff_squared": float(res.attribution.r_eff_squared),
        "implied_dt_change_pct": float(res.attribution.implied_dt_change_pct),
        "implied_elasticities": [float(x) for x in res.implied_elasticities],
        "beta_c_hat": float(res.cov_params_h1.beta_c),
        "beta_vy_hat": float(res.cov_params_h1.beta_vy),
        "cond_pocon": float(res.cond_pocon),
        "differential_status": res.attribution.differential_status,
        "common_mode_status": res.attribution.common_mode_status,
        "reference_guard": res.attribution.reference_guard,
        "elapsed_sec": float(time.perf_counter() - t0_wall),
    }
