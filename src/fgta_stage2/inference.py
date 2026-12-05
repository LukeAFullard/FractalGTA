"""Stage 2 inference engines: unconstrained parameterization, warm starts from Stage 1,
Mode B frequentist joint-likelihood PLR + full joint Fisher information, Mode A Bayesian
Hessian-aligned rotated Student-t importance sampling (A13) with PSIS-k audit, Case B
common-z0 batched step scanning, and mandatory attribution reporting.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal
import numpy as np
from scipy import linalg, optimize, special, stats
from scipy.stats import qmc

from fgta_stage1.matched_filter import (
    fit_case_b_gprior_bayesian,
    student_t_mixture_summary,
    time_uniform_date_prior,
    trim_candidate_dates_by_time,
)
from fgta_stage1.quadrature import estimate_psis_khat
from fgta_stage1.reml import fit_joint_z0_mle
from fgta_stage1.variograms import (
    DEFAULT_A_F,
    DEFAULT_B_F,
    DEFAULT_EPS_ALPHA,
    DEFAULT_MIN_ALPHA,
    alpha_f_from_eta,
    eta_from_alpha_f,
)

from .covariance import (
    MimoFactorCovParams,
    PairwiseCovParams,
    build_mimo_factor_cov,
    build_pairwise_cov,
    factorize_joint_cov,
    normalized_boxcox_variogram,
)
from .diagnostics import effective_trend_coherence
from .models import (
    JointContrastData,
    SignalType,
    build_joint_signal_matrix,
    compute_joint_fisher_information,
    eval_batched_step_scan,
    eval_joint_gls_stats,
)


def _log_sigmoid(x: float) -> float:
    return float(-np.logaddexp(0.0, -x))


def _log_sigmoid_deriv(x: float) -> float:
    return float(-np.logaddexp(0.0, -x) - np.logaddexp(0.0, x))


def _log_beta_zeta_prior(zeta: float, a_f: float = DEFAULT_A_F, b_f: float = DEFAULT_B_F) -> float:
    """Exact Beta(a_f, b_f) prior on f = expit(zeta) in unconstrained zeta coordinates."""
    return float(
        a_f * _log_sigmoid(zeta)
        + b_f * _log_sigmoid(-zeta)
        - special.betaln(a_f, b_f)
    )


@dataclass(frozen=True)
class PairwiseParamConfig:
    """Configuration for Pairwise `S2-P` unconstrained parameterization & priors."""

    beta_bounds: tuple[float, float] = (0.02, 2.90)
    min_alpha: float = DEFAULT_MIN_ALPHA
    eps_alpha: float = DEFAULT_EPS_ALPHA
    tau0: float = 1.0
    delta_ref: float = 30.0
    fit_lag: bool = False
    mu_tau_max: float = 365.0
    mu_tau_prior_mean: float = 60.0
    shape_k: float = 2.0
    n_quad: int = 16
    fit_same_bottle_nugget: bool = False
    r_eps_max: float = 0.80
    mode_b_r_eps_penalty_sd: float | None = 1.0
    a_f: float = DEFAULT_A_F
    b_f: float = DEFAULT_B_F
    prior_log_lambda_sd: float | None = 5.0
    prior_gamma_sd: float | None = 5.0

    @property
    def dim(self) -> int:
        return 8 + int(self.fit_lag) + int(self.fit_same_bottle_nugget)

    @property
    def names(self) -> tuple[str, ...]:
        base = [
            "u_beta_c", "u_eta_c", "u_zeta_r",
            "u_beta_vy", "u_eta_vy", "u_zeta_y",
            "u_log_lambda_r", "gamma",
        ]
        if self.fit_lag:
            base.append("u_lag")
        if self.fit_same_bottle_nugget:
            base.append("u_r_eps")
        return tuple(base)


def unpack_pairwise_params(
    u: np.ndarray,
    cfg: PairwiseParamConfig,
) -> tuple[PairwiseCovParams, float]:
    """Map unconstrained u in R^d to `PairwiseCovParams` + exact log_prior_plus_jacobian."""
    u_arr = np.asarray(u, dtype=np.float64)
    if u_arr.size != cfg.dim:
        raise ValueError(f"Expected u of length {cfg.dim}, got {u_arr.size}")

    b_lo, b_hi = cfg.beta_bounds
    b_span = b_hi - b_lo

    # Shared mode U: beta_c, alpha_f_c, rho_r
    u_bc, u_ec, u_zr = float(u_arr[0]), float(u_arr[1]), float(u_arr[2])
    beta_c = b_lo + b_span * float(special.expit(u_bc))
    alpha_c = alpha_f_from_eta(u_ec, beta_c, min_alpha=cfg.min_alpha, eps=cfg.eps_alpha)
    rho_r = float(np.exp(np.clip(u_zr, -25.0, 25.0)))

    # Target idiosyncratic V_Y: beta_vy, alpha_f_vy, rho_y
    u_bvy, u_evy, u_zy = float(u_arr[3]), float(u_arr[4]), float(u_arr[5])
    beta_vy = b_lo + b_span * float(special.expit(u_bvy))
    alpha_vy = alpha_f_from_eta(u_evy, beta_vy, min_alpha=cfg.min_alpha, eps=cfg.eps_alpha)
    rho_y = float(np.exp(np.clip(u_zy, -25.0, 25.0)))

    # Scale ratio lambda_r and transfer gain gamma
    u_ll, gamma = float(u_arr[6]), float(u_arr[7])
    lambda_r = float(np.exp(np.clip(u_ll, -25.0, 25.0)))

    # Uniform prior on beta in (b_lo, b_hi) cancels b_span; Uniform(alpha_lo, 2) cancels (2 - alpha_lo)
    log_pj = (
        _log_sigmoid_deriv(u_bc)
        + _log_sigmoid_deriv(u_ec)
        + _log_beta_zeta_prior(u_zr, cfg.a_f, cfg.b_f)
        + _log_sigmoid_deriv(u_bvy)
        + _log_sigmoid_deriv(u_evy)
        + _log_beta_zeta_prior(u_zy, cfg.a_f, cfg.b_f)
    )
    if cfg.prior_log_lambda_sd is not None:
        s = float(cfg.prior_log_lambda_sd)
        log_pj += -0.5 * (u_ll / s) ** 2 - np.log(s * np.sqrt(2.0 * np.pi))
    if cfg.prior_gamma_sd is not None:
        sg = float(cfg.prior_gamma_sd)
        log_pj += -0.5 * (gamma / sg) ** 2 - np.log(sg * np.sqrt(2.0 * np.pi))

    idx = 8
    mu_tau = 0.0
    if cfg.fit_lag:
        u_lag = float(u_arr[idx])
        idx += 1
        mu_tau = cfg.mu_tau_max * float(special.expit(u_lag))
        # Exponential(mean=mu_tau_prior_mean) on mu_tau + Jacobian d(mu_tau)/d(u_lag)
        rate = 1.0 / max(cfg.mu_tau_prior_mean, 1e-6)
        log_pj += np.log(rate) - rate * mu_tau + np.log(cfg.mu_tau_max) + _log_sigmoid_deriv(u_lag)

    r_eps = 0.0
    if cfg.fit_same_bottle_nugget:
        u_re = float(u_arr[idx])
        idx += 1
        r_eps = cfg.r_eps_max * float(np.tanh(u_re))
        # Weak Gaussian prior in unconstrained atanh space
        log_pj += -0.5 * (u_re / 1.5) ** 2 - np.log(1.5 * np.sqrt(2.0 * np.pi))

    params = PairwiseCovParams(
        beta_c=beta_c,
        alpha_f_c=alpha_c,
        rho_r=rho_r,
        beta_vy=beta_vy,
        alpha_f_vy=alpha_vy,
        rho_y=rho_y,
        lambda_r=lambda_r,
        gamma=gamma,
        mu_tau=mu_tau,
        shape_k=cfg.shape_k,
        r_epsilon=r_eps,
        tau0=cfg.tau0,
        delta_ref=cfg.delta_ref,
        n_quad=cfg.n_quad,
    )
    return params, float(log_pj)


def pack_pairwise_params(params: PairwiseCovParams, cfg: PairwiseParamConfig) -> np.ndarray:
    """Inverse map `PairwiseCovParams` -> unconstrained vector u in R^d."""
    b_lo, b_hi = cfg.beta_bounds
    b_span = b_hi - b_lo

    def _beta_to_u(b: float) -> float:
        p = float(np.clip((b - b_lo) / b_span, 1e-6, 1.0 - 1e-6))
        return float(special.logit(p))

    vals = [
        _beta_to_u(params.beta_c),
        eta_from_alpha_f(params.alpha_f_c, params.beta_c, min_alpha=cfg.min_alpha, eps=cfg.eps_alpha),
        float(np.log(max(params.rho_r, 1e-10))),
        _beta_to_u(params.beta_vy),
        eta_from_alpha_f(params.alpha_f_vy, params.beta_vy, min_alpha=cfg.min_alpha, eps=cfg.eps_alpha),
        float(np.log(max(params.rho_y, 1e-10))),
        float(np.log(max(params.lambda_r, 1e-10))),
        float(params.gamma),
    ]
    if cfg.fit_lag:
        p_lag = float(np.clip(params.mu_tau / cfg.mu_tau_max, 1e-6, 1.0 - 1e-6))
        vals.append(float(special.logit(p_lag)))
    if cfg.fit_same_bottle_nugget:
        r_clip = float(np.clip(params.r_epsilon / cfg.r_eps_max, -1.0 + 1e-6, 1.0 - 1e-6))
        vals.append(float(np.arctanh(r_clip)))
    return np.asarray(vals, dtype=np.float64)


def _warm_start_pairwise(
    data: JointContrastData,
    cfg: PairwiseParamConfig,
    target_signal: SignalType = "ramp",
    t0: float | None = None,
) -> np.ndarray:
    """Build fast Stage-1-informed warm start for pairwise S2-P optimization."""
    rs = data.refs[0]
    ty, tr = data.target.times, rs.times
    s_y = (ty - data.t_origin) / data.span if target_signal == "ramp" else (ty >= float(t0)).astype(np.float64)
    s0_y = data.target.cs.Q.T @ s_y
    s_r = (tr - data.t_origin) / data.span if target_signal == "ramp" else (tr >= float(t0)).astype(np.float64)
    s0_r = rs.cs.Q.T @ s_r

    try:
        mle_y = fit_joint_z0_mle(
            data.target.lag_cache, data.target.cs, data.target.z0, s0_y,
            tau0=cfg.tau0, delta_ref=cfg.delta_ref, beta_bounds=cfg.beta_bounds,
            audit_cond=False,
        )
        b_y = float(np.clip(mle_y["beta"], cfg.beta_bounds[0] + 0.05, cfg.beta_bounds[1] - 0.05))
        a_y = float(mle_y["alpha_f"])
        z_y = float(np.clip(mle_y["zeta"], -6.0, 2.0))
        st_y = mle_y["stats"]
        rss_y = float(st_y.get("rss1", st_y["rss0"]))
        var_y = max(rss_y / max(data.m_y, 1), 1e-8)
    except Exception:
        b_y, a_y, z_y, var_y = 0.8, 1.2, -1.5, float(np.var(data.target.z0) + 1e-8)

    try:
        mle_r = fit_joint_z0_mle(
            rs.lag_cache, rs.cs, rs.z0, (s0_r if rs.role != "unforced" else None),
            tau0=cfg.tau0, delta_ref=cfg.delta_ref, beta_bounds=cfg.beta_bounds,
            audit_cond=False,
        )
        b_r = float(np.clip(mle_r["beta"], cfg.beta_bounds[0] + 0.05, cfg.beta_bounds[1] - 0.05))
        a_r = float(mle_r["alpha_f"])
        z_r = float(np.clip(mle_r["zeta"], -6.0, 2.0))
        st_r = mle_r["stats"]
        rss_r = float(st_r.get("rss1", st_r["rss0"]))
        var_r = max(rss_r / max(rs.cs.m, 1), 1e-8)
    except Exception:
        b_r, a_r, z_r, var_r = 0.8, 1.2, -1.5, float(np.var(rs.z0) + 1e-8)

    # Guard against univariate f_R -> 1 boundary collapse (like delaware_trenton Ca/Mg):
    if z_r > 1.5 and b_r < 0.2:
        b_r = max(0.5, b_y)
        z_r = 0.5
        a_r = alpha_f_from_eta(0.0, b_r, min_alpha=cfg.min_alpha, eps=cfg.eps_alpha)

    lam_init = float(np.clip(var_r / max(var_y, 1e-12), 1e-3, 1e3))
    p_init = PairwiseCovParams(
        beta_c=b_r,
        alpha_f_c=a_r,
        rho_r=float(np.exp(z_r)),
        beta_vy=b_y,
        alpha_f_vy=a_y,
        rho_y=float(np.exp(z_y)),
        lambda_r=lam_init,
        gamma=0.0,
        mu_tau=15.0 if cfg.fit_lag else 0.0,
        shape_k=cfg.shape_k,
        r_epsilon=0.0,
        tau0=cfg.tau0,
        delta_ref=cfg.delta_ref,
        n_quad=cfg.n_quad,
    )
    return pack_pairwise_params(p_init, cfg)


@dataclass(frozen=True)
class InterferometerAttributionReport:
    """Mandatory §3.3 structured attribution report separating statistics from causal claims."""

    differential_status: str
    common_mode_status: str
    reference_guard: str
    se_ratio_vs_stage1: float
    r_eff_squared: float
    implied_dt_change_pct: float
    psis_khat: float | None
    cond_pocon: float
    ref_trend_p_values: tuple[float | None, ...]
    ref_step_probs: tuple[float | None, ...]
    notes: tuple[str, ...]


def build_attribution_report(
    data: JointContrastData,
    target_p_tail: float,
    theta_hat: np.ndarray,
    se_target: float,
    Sigma0: np.ndarray,
    cond_pocon: float,
    beta_y: float = 1.0,
    psis_khat: float | None = None,
    ref_trend_p_values: tuple[float | None, ...] | None = None,
    ref_step_probs: tuple[float | None, ...] | None = None,
    alpha_detect: float = 0.05,
    alpha_ref_guard: float = 0.10,
    target_signal: SignalType = "ramp",
    t0: float | None = None,
) -> InterferometerAttributionReport:
    """Build mandatory §3.3 attribution report with hard guardrails against silent misattribution."""
    has_shared = any(rs.role == "shared_forced" for rs in data.refs)
    has_unforced = any(rs.role == "unforced" for rs in data.refs)

    if has_shared:
        diff_status = (
            "DIFFERENTIAL_DETECTED" if target_p_tail < alpha_detect else "DIFFERENTIAL_NOT_DETECTED"
        )
    else:
        diff_status = (
            "TARGET_TREND_DETECTED" if target_p_tail < alpha_detect else "TARGET_TREND_NOT_DETECTED"
        )

    # Effective trend coherence against Stage 1 marginal covariance
    ty = data.target.times
    s_y = (ty - data.t_origin) / data.span if target_signal == "ramp" else (ty >= float(t0)).astype(np.float64)
    s0_y = data.target.cs.Q.T @ s_y
    eff = effective_trend_coherence(Sigma0, s0_y, m_r=data.m_r_tot, beta_y=beta_y)

    ref_ps = ref_trend_p_values if ref_trend_p_values is not None else tuple(None for _ in data.refs)
    ref_steps = ref_step_probs if ref_step_probs is not None else tuple(None for _ in data.refs)

    any_ref_trending = any(p is not None and p < alpha_ref_guard for p in ref_ps)
    any_ref_step = any(ps is not None and ps > 0.5 for ps in ref_steps)
    unforced_ref_trending = any(
        rs.role == "unforced" and p is not None and p < alpha_ref_guard
        for rs, p in zip(data.refs, ref_ps)
    )

    notes: list[str] = []
    if any_ref_step:
        ref_guard = "REFERENCE_STEP_DETECTED"
        notes.append(
            "Stage 1 Case B detected a step (P(M1) > 0.5) in at least one reference; "
            "absorb documented instrument shifts as nuisance columns or model jointly."
        )
    elif unforced_ref_trending:
        ref_guard = "REFERENCE_TREND_DETECTED_USE_1B"
        notes.append(
            "A reference tagged 'unforced' (Model 1A) shows a detectable trend (p < 0.10); "
            "switch to Model 1B-Shared (if physical pathway) or Model 1B-Decoupled (if contaminated)."
        )
    else:
        ref_guard = "UNFORCED_CONFIRMED" if has_unforced else "FORCED_REFERENCE_MODELED_1B"

    if any_ref_trending or (theta_hat.size > 1 and np.any(np.abs(theta_hat[1:]) > 1e-12)):
        common_status = "COMMON_MODE_PRESENT_CAUSE_UNATTRIBUTED"
        if has_shared:
            notes.append(
                "Common-mode reference trend is non-null; statistical cancellation isolates "
                "differential trend theta_extra without proving the physical cause of theta_R."
            )
    else:
        common_status = "COMMON_MODE_ABSENT"

    if psis_khat is not None and psis_khat > 0.5:
        notes.append(
            f"PSIS-khat = {psis_khat:.3f} > 0.50: rotated-IS proposal tail mismatch detected; "
            "increase n_is or fall back to adaptive MCMC."
        )

    return InterferometerAttributionReport(
        differential_status=diff_status,
        common_mode_status=common_status,
        reference_guard=ref_guard,
        se_ratio_vs_stage1=eff["se_ratio"],
        r_eff_squared=eff["r_eff_squared"],
        implied_dt_change_pct=eff["implied_dt_change_pct"],
        psis_khat=psis_khat,
        cond_pocon=cond_pocon,
        ref_trend_p_values=tuple(ref_ps),
        ref_step_probs=tuple(ref_steps),
        notes=tuple(notes),
    )


@dataclass(frozen=True)
class PairwiseFrequentistResult:
    """Mode B frequentist joint-likelihood result for Pairwise S2-P."""

    param_names: tuple[str, ...]
    theta_hat: np.ndarray
    se_fixed_nu: np.ndarray
    se_full_fisher: np.ndarray
    cov_full_fisher: np.ndarray
    fisher_info: np.ndarray
    cov_params_h1: PairwiseCovParams
    cov_params_h0: PairwiseCovParams
    u_opt_h1: np.ndarray
    u_opt_h0: np.ndarray
    sigma2_mle: float
    sigma2_reml: float
    loglik_h1: float
    loglik_h0: float
    lr_stat: float
    p_value_lr: float
    p_value_boot: float | None
    cond_pocon: float
    attribution: InterferometerAttributionReport


def fit_pairwise_frequentist(
    data: JointContrastData,
    cfg: PairwiseParamConfig | None = None,
    target_signal: SignalType = "ramp",
    t0: float | None = None,
    ref_signal: SignalType | None = None,
    t0_ref: float | None = None,
    maxiter: int = 250,
    ref_trend_p: float | None = None,
    ref_step_prob: float | None = None,
    n_boot: int = 0,
    boot_seed: int = 12345,
) -> PairwiseFrequentistResult:
    """Fit Pairwise S2-P interferometer via joint profile MLE (Mode B) with full joint Fisher info.

    Strictly re-optimizes ALL parameters (theta_R, gamma, mu_tau, covariance) under both H1 and H0
    (never fixing gamma_hat under H0!). Applies gentle r_epsilon regularization when
    `fit_same_bottle_nugget=True` to prevent singular-nugget boundary exploits, uses REML scale
    in the full Fisher SE, and supports optional conditional parametric bootstrap (`n_boot > 0`).
    """
    if data.n_refs != 1:
        raise ValueError(f"fit_pairwise_frequentist requires 1 reference, got {data.n_refs}")
    c = cfg if cfg is not None else PairwiseParamConfig()
    rs = data.refs[0]

    def _r_eps_penalty(u: np.ndarray) -> float:
        if not c.fit_same_bottle_nugget or c.mode_b_r_eps_penalty_sd is None:
            return 0.0
        u_re = float(u[-1])
        s = float(c.mode_b_r_eps_penalty_sd)
        return -0.5 * (u_re / s) ** 2

    def _eval_u(
        u: np.ndarray, h0: bool = False, z0_override: np.ndarray | None = None, reml: bool = False
    ) -> tuple[float, PairwiseCovParams, object, object, np.ndarray]:
        params, _ = unpack_pairwise_params(u, c)
        Sigma0 = build_pairwise_cov(
            rs.times, data.target.times, rs.cs, data.target.cs, params,
            coinc_ry=data.coinc_ry_list[0], lag_cache_r=rs.lag_cache, lag_cache_y=data.target.lag_cache,
        )
        cho = factorize_joint_cov(Sigma0, min_scale_hint=min(params.rho_r * params.lambda_r, params.rho_y), audit_cond=False)
        S0, _ = build_joint_signal_matrix(
            data, target_signal=target_signal, t0=t0,
            gamma_shared=(params.gamma,), mu_tau=params.mu_tau, shape_k=params.shape_k,
            ref_signal=ref_signal, t0_ref=t0_ref,
        )
        z_use = data.z0 if z0_override is None else z0_override
        stats_gls = eval_joint_gls_stats(cho, z_use, S0)
        if reml:
            ll = stats_gls.loglik_marg_flat + _r_eps_penalty(u)
        else:
            ll = (stats_gls.loglik_prof_h0_target if h0 else stats_gls.loglik_prof) + _r_eps_penalty(u)
        return ll, params, cho, stats_gls, S0

    u0 = _warm_start_pairwise(data, c, target_signal=target_signal, t0=t0)

    bounds = [(-8.0, 8.0)] * c.dim
    bounds[6] = (-12.0, 12.0)  # log_lambda_r
    bounds[7] = (-15.0, 15.0)  # gamma
    if c.fit_lag:
        bounds[8] = (-12.0, 8.0)  # u_lag: allows mu_tau down to ~0.002 d (sub-hourly / zero lag)
    if c.fit_same_bottle_nugget:
        bounds[-1] = (-3.0, 3.0)

    # Joint (gamma, mu_tau) seed search to prevent (gamma=0, mu_tau=15d) saddle traps on high-freq data
    dt_y = np.diff(np.unique(data.target.times))
    dt_med = float(np.median(dt_y)) if dt_y.size > 0 else 30.0
    if c.fit_lag:
        raw_lags = (
            min(0.05, 0.25 * dt_med),
            min(0.5, max(dt_med, 0.2)),
            5.0,
            25.0,
        )
        lag_seeds = sorted({float(np.clip(x, 1e-3, 0.8 * c.mu_tau_max)) for x in raw_lags})
        u_lag_seeds = [float(special.logit(np.clip(m / c.mu_tau_max, 1e-6, 1.0 - 1e-6))) for m in lag_seeds]
    else:
        u_lag_seeds = [None]

    seed_results: list[tuple[float, np.ndarray]] = []
    for u_l in u_lag_seeds:
        for g_try in (-0.8, 0.0, 0.5, 0.9):
            u_try = u0.copy()
            u_try[7] = g_try
            if u_l is not None:
                u_try[8] = u_l
            try:
                ll_try, _, _, _, _ = _eval_u(u_try, h0=False)
                if np.isfinite(ll_try):
                    seed_results.append((float(ll_try), u_try))
            except Exception:
                continue

    seed_results.sort(key=lambda pair: pair[0], reverse=True)
    best_u = seed_results[0][1] if seed_results else u0.copy()

    def _neg_ll_h1(u: np.ndarray) -> float:
        try:
            ll, _, _, _, _ = _eval_u(u, h0=False)
            return -ll if np.isfinite(ll) else 1e12
        except Exception:
            return 1e12

    res1 = optimize.minimize(
        _neg_ll_h1, best_u, method="L-BFGS-B", bounds=bounds, options={"maxiter": maxiter}
    )
    u1 = res1.x.astype(np.float64)
    ll1, p1, _, gls1, S0_1 = _eval_u(u1, h0=False)

    # Guard against lag local-minima: if fit_lag=True and optimizer stopped near gamma=0 or long lag,
    # try a second polish from the best short-lag non-zero-gamma seed.
    if c.fit_lag and (abs(p1.gamma) < 0.15 or p1.mu_tau > 5.0):
        short_cands = [
            (ll_s, us) for (ll_s, us) in seed_results
            if abs(us[7]) >= 0.4 and us[8] <= u_lag_seeds[0] + 0.5
        ]
        if short_cands:
            res_alt = optimize.minimize(
                _neg_ll_h1, short_cands[0][1], method="L-BFGS-B", bounds=bounds, options={"maxiter": maxiter}
            )
            u_alt = res_alt.x.astype(np.float64)
            ll_alt, p_alt, _, gls_alt, S0_alt = _eval_u(u_alt, h0=False)
            if np.isfinite(ll_alt) and ll_alt > ll1:
                u1, ll1, p1, gls1, S0_1 = u_alt, ll_alt, p_alt, gls_alt, S0_alt

    Sigma0_1 = build_pairwise_cov(
        rs.times, data.target.times, rs.cs, data.target.cs, p1,
        coinc_ry=data.coinc_ry_list[0], lag_cache_r=rs.lag_cache, lag_cache_y=data.target.lag_cache,
    )
    cho1 = factorize_joint_cov(Sigma0_1, min_scale_hint=min(p1.rho_r * p1.lambda_r, p1.rho_y), audit_cond=True)
    _, pnames = build_joint_signal_matrix(
        data, target_signal=target_signal, t0=t0,
        gamma_shared=(p1.gamma,), mu_tau=p1.mu_tau, shape_k=p1.shape_k,
        ref_signal=ref_signal, t0_ref=t0_ref,
    )

    def _neg_ll_h0(u: np.ndarray) -> float:
        try:
            ll, _, _, _, _ = _eval_u(u, h0=True)
            return -ll if np.isfinite(ll) else 1e12
        except Exception:
            return 1e12

    res0 = optimize.minimize(
        _neg_ll_h0, u1, method="L-BFGS-B", bounds=bounds, options={"maxiter": maxiter}
    )
    u0_opt = res0.x.astype(np.float64)
    ll0, p0, cho0_h0, gls0, S0_0 = _eval_u(u0_opt, h0=True)
    lr_stat = float(2.0 * (ll1 - ll0))
    p_val_lr = float(stats.chi2.sf(max(lr_stat, 0.0), df=1))

    # Optional conditional parametric bootstrap under H0 (Stage 1 A4 convention)
    p_val_boot: float | None = None
    if int(n_boot) > 0:
        rng_b = np.random.default_rng(boot_seed)
        if S0_0.shape[1] > 1:
            L0 = cho0_h0.L
            wz0 = linalg.solve_triangular(L0, data.z0, lower=True, check_finite=False)
            WS0 = linalg.solve_triangular(L0, S0_0[:, 1:], lower=True, check_finite=False)
            th_r0 = linalg.lstsq(WS0, wz0)[0]
            mu_h0 = S0_0[:, 1:] @ th_r0
        else:
            mu_h0 = np.zeros(data.m_tot, dtype=np.float64)
        sig_h0 = float(np.sqrt(gls0.rss_h0_target / max(data.m_tot - (S0_0.shape[1] - 1), 1)))
        L_h0 = cho0_h0.L
        boot_lrs = []
        for _ in range(int(n_boot)):
            zb = mu_h0 + sig_h0 * (L_h0 @ rng_b.standard_normal(data.m_tot))
            r1b = optimize.minimize(
                lambda u: -_eval_u(u, h0=False, z0_override=zb)[0],
                u0_opt, method="L-BFGS-B", bounds=bounds, options={"maxiter": 60},
            )
            r0b = optimize.minimize(
                lambda u: -_eval_u(u, h0=True, z0_override=zb)[0],
                u0_opt, method="L-BFGS-B", bounds=bounds, options={"maxiter": 60},
            )
            boot_lrs.append(float(2.0 * (-r1b.fun - (-r0b.fun))))
        p_val_boot = float((1 + np.sum(np.asarray(boot_lrs) >= lr_stat)) / (int(n_boot) + 1))

    # Full joint Fisher information over (theta, u_nu, log_sigma2) at profile MLE u1 with REML df scale
    def _build_for_fisher(u_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pp, _ = unpack_pairwise_params(u_vec, c)
        Sig = build_pairwise_cov(
            rs.times, data.target.times, rs.cs, data.target.cs, pp,
            coinc_ry=data.coinc_ry_list[0], lag_cache_r=rs.lag_cache, lag_cache_y=data.target.lag_cache,
        )
        Sm, _ = build_joint_signal_matrix(
            data, target_signal=target_signal, t0=t0,
            gamma_shared=(pp.gamma,), mu_tau=pp.mu_tau, shape_k=pp.shape_k,
            ref_signal=ref_signal, t0_ref=t0_ref,
        )
        return Sig, Sm

    I_full, cov_full = compute_joint_fisher_information(
        gls1.theta_hat, u1, gls1.sigma2_reml, _build_for_fisher
    )
    q = gls1.theta_hat.size
    se_full = np.sqrt(np.maximum(np.diag(cov_full)[:q], 0.0))

    p_rep = p_val_boot if p_val_boot is not None else p_val_lr
    attr = build_attribution_report(
        data, target_p_tail=p_rep, theta_hat=gls1.theta_hat, se_target=float(se_full[0]),
        Sigma0=Sigma0_1, cond_pocon=cho1.cond_pocon, beta_y=p1.beta_vy, psis_khat=None,
        ref_trend_p_values=(ref_trend_p,), ref_step_probs=(ref_step_prob,),
        target_signal=target_signal, t0=t0,
    )

    return PairwiseFrequentistResult(
        param_names=pnames,
        theta_hat=gls1.theta_hat,
        se_fixed_nu=gls1.se_theta,
        se_full_fisher=se_full,
        cov_full_fisher=cov_full,
        fisher_info=I_full,
        cov_params_h1=p1,
        cov_params_h0=p0,
        u_opt_h1=u1,
        u_opt_h0=u0_opt,
        sigma2_mle=gls1.sigma2_mle,
        sigma2_reml=gls1.sigma2_reml,
        loglik_h1=ll1,
        loglik_h0=ll0,
        lr_stat=lr_stat,
        p_value_lr=p_val_lr,
        p_value_boot=p_val_boot,
        cond_pocon=cho1.cond_pocon,
        attribution=attr,
    )


def _numerical_neg_hessian(
    f_logpost: callable,
    u_map: np.ndarray,
    eps: float = 2e-3,
) -> np.ndarray:
    """Compute symmetric finite-difference negative Hessian of log posterior at u_map."""
    d = u_map.size
    f0 = float(f_logpost(u_map))
    H = np.zeros((d, d), dtype=np.float64)
    fp = np.zeros(d, dtype=np.float64)
    fm = np.zeros(d, dtype=np.float64)
    h = np.array([eps * max(abs(float(u_map[i])), 1.0) for i in range(d)], dtype=np.float64)

    for i in range(d):
        up = u_map.copy()
        um = u_map.copy()
        up[i] += h[i]
        um[i] -= h[i]
        fp[i] = float(f_logpost(up))
        fm[i] = float(f_logpost(um))
        H[i, i] = -(fp[i] - 2.0 * f0 + fm[i]) / (h[i] * h[i])

    for i in range(d):
        for j in range(i + 1, d):
            upp = u_map.copy()
            upm = u_map.copy()
            ump = u_map.copy()
            umm = u_map.copy()
            upp[i] += h[i]; upp[j] += h[j]
            upm[i] += h[i]; upm[j] -= h[j]
            ump[i] -= h[i]; ump[j] += h[j]
            umm[i] -= h[i]; umm[j] -= h[j]
            val = -(
                float(f_logpost(upp)) - float(f_logpost(upm))
                - float(f_logpost(ump)) + float(f_logpost(umm))
            ) / (4.0 * h[i] * h[j])
            H[i, j] = val
            H[j, i] = val
    return 0.5 * (H + H.T)


def _sample_defensive_mvt_qmc(
    u_map: np.ndarray,
    neg_H: np.ndarray,
    n_draws: int = 256,
    nu_q: float = 3.0,
    inflate: float = 2.0,
    base_scale: float = 1.15,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate Sobol QMC draws and exact log-densities from a 2-component defensive Student-t mixture."""
    d = u_map.size
    evals, evecs = linalg.eigh(neg_H)
    evals_safe = np.clip(evals, 0.08, 1e4) / (base_scale * base_scale)
    # Proposal covariance Sigma_q = V diag(1 / evals_safe) V^T
    inv_sqrt = 1.0 / np.sqrt(evals_safe)
    L_prop = evecs * inv_sqrt[None, :]  # Sigma_q = L_prop @ L_prop.T
    logdet_Sigma = -float(np.sum(np.log(evals_safe)))

    # Sobol sequence in (d + 1) dims: first d for standard normal, last 1 for chi2_nu radial scale
    n_half = max(n_draws // 2, 16)
    n_pow = int(2 ** np.ceil(np.log2(max(2 * n_half, 32))))
    sampler = qmc.Sobol(d=d + 1, scramble=True, seed=seed)
    U_qmc = np.clip(sampler.random(n_pow)[: 2 * n_half], 1e-7, 1.0 - 1e-7)

    Z = stats.norm.ppf(U_qmc[:, :d])
    chi2_draws = stats.chi2.ppf(U_qmc[:, d], df=nu_q)
    radial = np.sqrt(nu_q / chi2_draws)[:, None]

    # Half draws at scale 1.0, half at scale `inflate`
    scales = np.ones((2 * n_half, 1), dtype=np.float64)
    scales[n_half:] = float(inflate)
    draws = u_map[None, :] + (scales * radial) * (Z @ L_prop.T)

    # Exact log density of 0.5 * t_nu(u_map, Sigma_q) + 0.5 * t_nu(u_map, inflate^2 * Sigma_q)
    diff = draws - u_map[None, :]
    # Mahalanobis squared: ||Sigma_q^{-1/2} diff||^2 = ||diag(sqrt(evals_safe)) V^T diff||^2
    proj = (diff @ evecs) * np.sqrt(evals_safe)[None, :]
    maha2 = np.sum(proj * proj, axis=1)

    c_t = (
        special.gammaln(0.5 * (nu_q + d))
        - special.gammaln(0.5 * nu_q)
        - 0.5 * d * np.log(nu_q * np.pi)
    )
    lp1 = c_t - 0.5 * logdet_Sigma - 0.5 * (nu_q + d) * np.log1p(maha2 / nu_q)
    lp2 = (
        c_t
        - 0.5 * (logdet_Sigma + 2.0 * d * np.log(inflate))
        - 0.5 * (nu_q + d) * np.log1p(maha2 / (nu_q * inflate * inflate))
    )
    log_q = np.logaddexp(lp1, lp2) - np.log(2.0)
    return draws, log_q


@dataclass(frozen=True)
class PairwiseBayesianResult:
    """Mode A Bayesian rotated-IS result for Pairwise S2-P."""

    param_names: tuple[str, ...]
    theta_summary: dict[str, float]  # median, mean, sd, ci_lo, ci_hi, p_tail for target estimand
    theta_map: np.ndarray
    gamma_post_mean: float
    gamma_post_sd: float
    mu_tau_post_mean: float
    beta_c_post_mean: float
    beta_vy_post_mean: float
    u_map: np.ndarray
    cov_params_map: PairwiseCovParams
    log_evidence: float
    psis_khat: float
    ess: float
    cond_pocon: float
    attribution: InterferometerAttributionReport


def fit_pairwise_bayesian(
    data: JointContrastData,
    cfg: PairwiseParamConfig | None = None,
    target_signal: SignalType = "ramp",
    t0: float | None = None,
    ref_signal: SignalType | None = None,
    t0_ref: float | None = None,
    n_is: int = 256,
    seed: int = 42,
    maxiter: int = 200,
    ref_trend_p: float | None = None,
    ref_step_prob: float | None = None,
) -> PairwiseBayesianResult:
    """Fit Pairwise S2-P interferometer via Mode A Hessian-aligned Rotated-IS (Stage 1 A13)."""
    if data.n_refs != 1:
        raise ValueError(f"fit_pairwise_bayesian requires 1 reference, got {data.n_refs}")
    c = cfg if cfg is not None else PairwiseParamConfig()
    rs = data.refs[0]

    def _eval_node(u: np.ndarray) -> tuple[float, PairwiseCovParams, object]:
        params, log_pj = unpack_pairwise_params(u, c)
        Sigma0 = build_pairwise_cov(
            rs.times, data.target.times, rs.cs, data.target.cs, params,
            coinc_ry=data.coinc_ry_list[0], lag_cache_r=rs.lag_cache, lag_cache_y=data.target.lag_cache,
        )
        cho = factorize_joint_cov(Sigma0, min_scale_hint=min(params.rho_r * params.lambda_r, params.rho_y), audit_cond=False)
        S0, _ = build_joint_signal_matrix(
            data, target_signal=target_signal, t0=t0,
            gamma_shared=(params.gamma,), mu_tau=params.mu_tau, shape_k=params.shape_k,
            ref_signal=ref_signal, t0_ref=t0_ref,
        )
        gls = eval_joint_gls_stats(cho, data.z0, S0)
        return gls.loglik_marg_flat + log_pj, params, gls

    def _logpost(u: np.ndarray) -> float:
        try:
            lp, _, _ = _eval_node(u)
            return lp if np.isfinite(lp) else -1e12
        except Exception:
            return -1e12

    u0 = _warm_start_pairwise(data, c, target_signal=target_signal, t0=t0)
    bounds = [(-8.0, 8.0)] * c.dim
    bounds[6] = (-12.0, 12.0)
    bounds[7] = (-15.0, 15.0)
    if c.fit_lag:
        bounds[8] = (-12.0, 8.0)
    if c.fit_same_bottle_nugget:
        bounds[-1] = (-3.0, 3.0)

    dt_y = np.diff(np.unique(data.target.times))
    dt_med = float(np.median(dt_y)) if dt_y.size > 0 else 30.0
    if c.fit_lag:
        raw_lags = (min(0.05, 0.25 * dt_med), min(0.5, max(dt_med, 0.2)), 5.0, 25.0)
        lag_seeds = sorted({float(np.clip(x, 1e-3, 0.8 * c.mu_tau_max)) for x in raw_lags})
        u_lag_seeds = [float(special.logit(np.clip(m / c.mu_tau_max, 1e-6, 1.0 - 1e-6))) for m in lag_seeds]
    else:
        u_lag_seeds = [None]

    best_u, best_lp = u0.copy(), -np.inf
    for u_l in u_lag_seeds:
        for g_try in (-0.8, 0.0, 0.5, 0.9):
            u_try = u0.copy()
            u_try[7] = g_try
            if u_l is not None:
                u_try[8] = u_l
            lp_try = _logpost(u_try)
            if lp_try > best_lp:
                best_lp, best_u = lp_try, u_try

    res = optimize.minimize(
        lambda u: -_logpost(u), best_u, method="L-BFGS-B", bounds=bounds, options={"maxiter": maxiter}
    )
    u_map = res.x.astype(np.float64)
    _, p_map, gls_map = _eval_node(u_map)
    Sigma0_map = build_pairwise_cov(
        rs.times, data.target.times, rs.cs, data.target.cs, p_map,
        coinc_ry=data.coinc_ry_list[0], lag_cache_r=rs.lag_cache, lag_cache_y=data.target.lag_cache,
    )
    cho_map = factorize_joint_cov(Sigma0_map, min_scale_hint=min(p_map.rho_r * p_map.lambda_r, p_map.rho_y), audit_cond=True)
    _, pnames = build_joint_signal_matrix(
        data, target_signal=target_signal, t0=t0,
        gamma_shared=(p_map.gamma,), mu_tau=p_map.mu_tau, shape_k=p_map.shape_k,
        ref_signal=ref_signal, t0_ref=t0_ref,
    )

    neg_H = _numerical_neg_hessian(_logpost, u_map)
    draws, log_q = _sample_defensive_mvt_qmc(u_map, neg_H, n_draws=n_is, seed=seed)

    n_d = draws.shape[0]
    log_p = np.full(n_d, -np.inf, dtype=np.float64)
    locs = np.zeros(n_d, dtype=np.float64)
    scales = np.ones(n_d, dtype=np.float64)
    gammas = np.zeros(n_d, dtype=np.float64)
    mus = np.zeros(n_d, dtype=np.float64)
    bcs = np.zeros(n_d, dtype=np.float64)
    bvys = np.zeros(n_d, dtype=np.float64)

    for s in range(n_d):
        try:
            lp_s, ps, gls_s = _eval_node(draws[s])
            if np.isfinite(lp_s):
                log_p[s] = lp_s
                locs[s] = float(gls_s.theta_hat[0])
                scales[s] = float(gls_s.se_theta[0])
                gammas[s] = ps.gamma
                mus[s] = ps.mu_tau
                bcs[s] = ps.beta_c
                bvys[s] = ps.beta_vy
        except Exception:
            continue

    log_w = log_p - log_q
    finite = np.isfinite(log_w)
    if not np.any(finite):
        raise RuntimeError("All rotated-IS draws failed in fit_pairwise_bayesian")

    lw_f = log_w[finite]
    log_ev = float(special.logsumexp(lw_f) - np.log(n_d))
    khat, ess = estimate_psis_khat(lw_f)
    w_norm = np.exp(lw_f - special.logsumexp(lw_f))

    th_sum = student_t_mixture_summary(w_norm, locs[finite], scales[finite], df=gls_map.df)
    g_mean = float(np.sum(w_norm * gammas[finite]))
    g_sd = float(np.sqrt(max(np.sum(w_norm * (gammas[finite] - g_mean) ** 2), 0.0)))
    mu_mean = float(np.sum(w_norm * mus[finite]))
    bc_mean = float(np.sum(w_norm * bcs[finite]))
    bvy_mean = float(np.sum(w_norm * bvys[finite]))

    attr = build_attribution_report(
        data, target_p_tail=float(th_sum["p_tail"]), theta_hat=gls_map.theta_hat,
        se_target=float(th_sum["sd"]), Sigma0=Sigma0_map, cond_pocon=cho_map.cond_pocon,
        beta_y=bvy_mean, psis_khat=float(khat),
        ref_trend_p_values=(ref_trend_p,), ref_step_probs=(ref_step_prob,),
        target_signal=target_signal, t0=t0,
    )

    return PairwiseBayesianResult(
        param_names=pnames,
        theta_summary=th_sum,
        theta_map=gls_map.theta_hat,
        gamma_post_mean=g_mean,
        gamma_post_sd=g_sd,
        mu_tau_post_mean=mu_mean,
        beta_c_post_mean=bc_mean,
        beta_vy_post_mean=bvy_mean,
        u_map=u_map,
        cov_params_map=p_map,
        log_evidence=log_ev,
        psis_khat=float(khat),
        ess=float(ess),
        cond_pocon=cho_map.cond_pocon,
        attribution=attr,
    )


@dataclass(frozen=True)
class PairwiseCaseBResult:
    """Case B unknown-date Bayesian interferometric step scan (common-z0 nested)."""

    candidate_dates: np.ndarray
    posterior_date_probs: np.ndarray
    t0_map: float
    t0_median: float
    t0_cri95: tuple[float, float]
    log_bf10: float
    prob_m1: float
    theta_step_summary: dict[str, float]
    gamma_post_mean: float
    psis_khat: float
    ess: float


def fit_pairwise_case_b_bayesian(
    data: JointContrastData,
    cfg: PairwiseParamConfig | None = None,
    trim_frac: float = 0.15,
    c_theta: float = 2.0,
    prior_prob_m1: float = 0.5,
    n_is: int = 128,
    seed: int = 42,
    maxiter: int = 150,
) -> PairwiseCaseBResult:
    """Unknown-date differential/target step scan via common-z0 batched triangular solves.

    Protects transfer calibration (gamma, mu_tau) from unknown-date steps by jointly
    marginalizing (t0, theta_step) with covariance/transfer parameters in common-z0 space.
    """
    if data.n_refs != 1:
        raise ValueError(f"fit_pairwise_case_b_bayesian requires 1 reference, got {data.n_refs}")
    c = cfg if cfg is not None else PairwiseParamConfig()
    rs = data.refs[0]
    ty = data.target.times

    cand_dates, trim_window = trim_candidate_dates_by_time(
        ty, p0=data.target.cs.rank, trim_frac=trim_frac
    )
    if cand_dates.size < 2:
        raise ValueError("Insufficient candidate dates after time trimming")
    prior_w = time_uniform_date_prior(cand_dates, trim_window, times=ty)
    log_prior_w = np.log(np.maximum(prior_w, 1e-300))

    # Precompute all G candidate target step contrast columns once: shape (m_tot, G)
    G = cand_dates.size
    S_cand = np.zeros((data.m_tot, G), dtype=np.float64)
    step_raw = (ty[:, None] >= cand_dates[None, :]).astype(np.float64)
    S_cand[data.m_r_tot :, :] = data.target.cs.Q.T @ step_raw

    def _s0_base_for_params(params: PairwiseCovParams) -> np.ndarray | None:
        if rs.role == "unforced":
            return None
        S_full, _ = build_joint_signal_matrix(
            data, target_signal="ramp", gamma_shared=(params.gamma,),
            mu_tau=params.mu_tau, shape_k=params.shape_k, ref_signal="ramp",
        )
        return S_full[:, 1:]

    def _eval_node(u: np.ndarray) -> tuple[float, float, PairwiseCovParams, object]:
        params, log_pj = unpack_pairwise_params(u, c)
        Sigma0 = build_pairwise_cov(
            rs.times, ty, rs.cs, data.target.cs, params,
            coinc_ry=data.coinc_ry_list[0], lag_cache_r=rs.lag_cache, lag_cache_y=data.target.lag_cache,
        )
        cho = factorize_joint_cov(Sigma0, min_scale_hint=min(params.rho_r * params.lambda_r, params.rho_y), audit_cond=False)
        S_base = _s0_base_for_params(params)
        # Physically anchored half-span reference scale (Stage 1 A9/CR10):
        s_ref_sq = float(
            normalized_boxcox_variogram(
                0.5 * data.span, beta=params.beta_vy, alpha_f=params.alpha_f_vy,
                tau0=params.tau0, delta_ref=params.delta_ref,
            )
            + params.rho_y
        )
        scan = eval_batched_step_scan(cho, data.z0, S_cand, S0_base=S_base, c_theta=c_theta, s_ref_sq=s_ref_sq)
        # Marginal log BF10 across time-uniform date prior at this nu node
        log_bf_node = float(special.logsumexp(log_prior_w + scan.log_bf10))
        # Mixture target log-posterior over M0 and M1 (proportional to prior_m0 + prior_m1 * BF10)
        lp_m0 = scan.loglik_h0_marg + log_pj
        lp_m1 = lp_m0 + log_bf_node
        lp_mix = float(
            np.logaddexp(np.log(1.0 - prior_prob_m1) + lp_m0, np.log(prior_prob_m1) + lp_m1)
        )
        return lp_mix, lp_m0, params, scan

    u0 = _warm_start_pairwise(data, c, target_signal="ramp")
    bounds = [(-8.0, 8.0)] * c.dim
    bounds[6] = (-12.0, 12.0)
    bounds[7] = (-15.0, 15.0)

    def _neg_lp_mix(u: np.ndarray) -> float:
        try:
            lp, _, _, _ = _eval_node(u)
            return -lp if np.isfinite(lp) else 1e12
        except Exception:
            return 1e12

    res = optimize.minimize(_neg_lp_mix, u0, method="L-BFGS-B", bounds=bounds, options={"maxiter": maxiter})
    u_map = res.x.astype(np.float64)
    neg_H = _numerical_neg_hessian(lambda u: -_neg_lp_mix(u), u_map)
    draws, log_q = _sample_defensive_mvt_qmc(u_map, neg_H, n_draws=n_is, seed=seed)

    n_d = draws.shape[0]
    log_w_m0 = np.full(n_d, -np.inf, dtype=np.float64)
    log_w_m1 = np.full(n_d, -np.inf, dtype=np.float64)
    log_w_mix = np.full(n_d, -np.inf, dtype=np.float64)
    gammas = np.zeros(n_d, dtype=np.float64)
    scans = []
    df_ref = data.m_tot

    for s in range(n_d):
        try:
            lp_mix, lp_m0, ps, sc = _eval_node(draws[s])
            log_bf_n = float(special.logsumexp(log_prior_w + sc.log_bf10))
            log_w_m0[s] = lp_m0 - log_q[s]
            log_w_m1[s] = (lp_m0 + log_bf_n) - log_q[s]
            log_w_mix[s] = lp_mix - log_q[s]
            gammas[s] = ps.gamma
            df_ref = sc.df
            scans.append((s, sc))
        except Exception:
            continue

    valid = np.isfinite(log_w_mix)
    khat, ess = estimate_psis_khat(log_w_mix[valid])
    log_ev_m0 = float(special.logsumexp(log_w_m0[valid]) - np.log(n_d))
    log_ev_m1 = float(special.logsumexp(log_w_m1[valid]) - np.log(n_d))
    log_bf10 = log_ev_m1 - log_ev_m0
    log_odds = np.log(prior_prob_m1 / (1.0 - prior_prob_m1)) + log_bf10
    prob_m1 = float(special.expit(log_odds))

    # Posterior date probabilities & amplitude summary conditional on M1
    date_log_acc = np.full(G, -np.inf, dtype=np.float64)
    amp_w_list: list[np.ndarray] = []
    amp_loc_list: list[np.ndarray] = []
    amp_sc_list: list[np.ndarray] = []
    max_lw_cell = -np.inf

    for s, sc in scans:
        lw_g = log_w_m0[s] + log_prior_w + sc.log_bf10
        date_log_acc = np.logaddexp(date_log_acc, lw_g)
        m_g = float(np.max(lw_g))
        if m_g > max_lw_cell:
            max_lw_cell = m_g

    date_probs = np.exp(date_log_acc - special.logsumexp(date_log_acc))
    t0_map = float(cand_dates[int(np.argmax(date_probs))])
    cdf = np.cumsum(date_probs)
    t0_med = float(np.interp(0.5, cdf, cand_dates))
    t0_lo = float(np.interp(0.025, cdf, cand_dates))
    t0_hi = float(np.interp(0.975, cdf, cand_dates))

    # Prune tiny mixture components (< exp(-40) of max, per Stage 1 CR5) for amplitude summary
    for s, sc in scans:
        lw_g = log_w_m0[s] + log_prior_w + sc.log_bf10
        keep = lw_g > max_lw_cell - 40.0
        if np.any(keep):
            amp_w_list.append(lw_g[keep])
            amp_loc_list.append(sc.theta_hat[keep])
            amp_sc_list.append(sc.scale_post[keep])

    lw_all = np.concatenate(amp_w_list)
    w_all = np.exp(lw_all - special.logsumexp(lw_all))
    th_sum = student_t_mixture_summary(
        w_all, np.concatenate(amp_loc_list), np.concatenate(amp_sc_list), df=df_ref
    )
    w_m1 = np.exp(log_w_m1[valid] - special.logsumexp(log_w_m1[valid]))
    g_mean = float(np.sum(w_m1 * gammas[valid]))

    return PairwiseCaseBResult(
        candidate_dates=cand_dates,
        posterior_date_probs=date_probs,
        t0_map=t0_map,
        t0_median=t0_med,
        t0_cri95=(t0_lo, t0_hi),
        log_bf10=log_bf10,
        prob_m1=prob_m1,
        theta_step_summary=th_sum,
        gamma_post_mean=g_mean,
        psis_khat=float(khat),
        ess=float(ess),
    )


# ---------------------------------------------------------------------------
# MIMO Shared-Storage Factor Model (S2-MIMO-FM, P >= 2, K = 1)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MimoParamConfig:
    """Configuration for MIMO Shared-Storage Factor Model (`S2-MIMO-FM`, K=1)."""

    n_refs: int
    beta_bounds: tuple[float, float] = (0.02, 2.90)
    min_alpha: float = DEFAULT_MIN_ALPHA
    eps_alpha: float = DEFAULT_EPS_ALPHA
    tau0: float = 1.0
    delta_ref: float = 30.0
    fit_lag: bool = False
    mu_tau_max: float = 365.0
    mu_tau_prior_mean: float = 60.0
    shape_k: float = 2.0
    n_quad: int = 16
    fit_same_bottle_nugget: bool = False
    r_eps_max: float = 0.80
    mode_b_r_eps_penalty_sd: float | None = 1.0
    a_f: float = DEFAULT_A_F
    b_f: float = DEFAULT_B_F

    @property
    def dim(self) -> int:
        # 2 (beta_c, eta_c) + P (log ell_0, ell_1..P-1) + 1 (gamma_u)
        # + 4*P (beta_vp, eta_vp, zeta_p, log_lambda_vp) + 3 (beta_vy, eta_vy, zeta_y)
        # + fit_lag + P*fit_same_bottle_nugget
        P = self.n_refs
        return 2 + P + 1 + 4 * P + 3 + int(self.fit_lag) + (P if self.fit_same_bottle_nugget else 0)


def unpack_mimo_params(u: np.ndarray, cfg: MimoParamConfig) -> MimoFactorCovParams:
    """Map unconstrained vector u to `MimoFactorCovParams` (strictly PD everywhere)."""
    u_arr = np.asarray(u, dtype=np.float64)
    P = cfg.n_refs
    if u_arr.size != cfg.dim:
        raise ValueError(f"Expected MIMO u of length {cfg.dim}, got {u_arr.size}")

    b_lo, b_hi = cfg.beta_bounds
    b_span = b_hi - b_lo

    idx = 0
    beta_c = b_lo + b_span * float(special.expit(u_arr[idx])); idx += 1
    alpha_c = alpha_f_from_eta(float(u_arr[idx]), beta_c, min_alpha=cfg.min_alpha, eps=cfg.eps_alpha); idx += 1

    # Loadings onto U: ell_0 > 0 fixes sign of shared mode U
    ell_0 = float(np.exp(np.clip(u_arr[idx], -12.0, 12.0))); idx += 1
    ells = [ell_0]
    for _ in range(1, P):
        ells.append(float(u_arr[idx])); idx += 1
    gamma_u = float(u_arr[idx]); idx += 1

    beta_vs, alpha_vs, rhos, lams = [], [], [], []
    for _ in range(P):
        bv = b_lo + b_span * float(special.expit(u_arr[idx])); idx += 1
        av = alpha_f_from_eta(float(u_arr[idx]), bv, min_alpha=cfg.min_alpha, eps=cfg.eps_alpha); idx += 1
        rh = float(np.exp(np.clip(u_arr[idx], -25.0, 25.0))); idx += 1
        lv = float(np.exp(np.clip(u_arr[idx], -25.0, 25.0))); idx += 1
        beta_vs.append(bv); alpha_vs.append(av); rhos.append(rh); lams.append(lv)

    beta_vy = b_lo + b_span * float(special.expit(u_arr[idx])); idx += 1
    alpha_vy = alpha_f_from_eta(float(u_arr[idx]), beta_vy, min_alpha=cfg.min_alpha, eps=cfg.eps_alpha); idx += 1
    rho_y = float(np.exp(np.clip(u_arr[idx], -25.0, 25.0))); idx += 1

    mu_tau = 0.0
    if cfg.fit_lag:
        mu_tau = cfg.mu_tau_max * float(special.expit(u_arr[idx])); idx += 1

    r_eps_yr: tuple[float, ...] | None = None
    if cfg.fit_same_bottle_nugget:
        v = u_arr[idx : idx + P]; idx += P
        norm_v = float(np.linalg.norm(v))
        if norm_v > 1e-12:
            r_vec = (cfg.r_eps_max * np.tanh(norm_v) / norm_v) * v
        else:
            r_vec = np.zeros(P, dtype=np.float64)
        r_eps_yr = tuple(float(x) for x in r_vec)

    return MimoFactorCovParams(
        beta_c=beta_c,
        alpha_f_c=alpha_c,
        ell_refs=tuple(ells),
        gamma_u=gamma_u,
        beta_v_refs=tuple(beta_vs),
        alpha_f_v_refs=tuple(alpha_vs),
        lambda_v_refs=tuple(lams),
        rho_refs=tuple(rhos),
        beta_vy=beta_vy,
        alpha_f_vy=alpha_vy,
        rho_y=rho_y,
        mu_tau=mu_tau,
        shape_k=cfg.shape_k,
        r_eps_yr=r_eps_yr,
        tau0=cfg.tau0,
        delta_ref=cfg.delta_ref,
        n_quad=cfg.n_quad,
    )


@dataclass(frozen=True)
class MimoFrequentistResult:
    """Mode B frequentist joint-likelihood result for Mixed-Status MIMO Factor Model."""

    param_names: tuple[str, ...]
    theta_hat: np.ndarray
    se_fixed_nu: np.ndarray
    se_full_fisher: np.ndarray
    cov_params_h1: MimoFactorCovParams
    u_opt_h1: np.ndarray
    sigma2_mle: float
    loglik_h1: float
    loglik_h0: float
    lr_stat: float
    p_value_lr: float
    cond_pocon: float
    implied_elasticities: tuple[float, ...]  # gamma_u / ell_p for each reference p
    attribution: InterferometerAttributionReport


def fit_mimo_frequentist(
    data: JointContrastData,
    cfg: MimoParamConfig | None = None,
    target_signal: SignalType = "ramp",
    t0: float | None = None,
    ref_signal: SignalType | None = None,
    t0_ref: float | None = None,
    u_init: np.ndarray | None = None,
    maxiter: int = 250,
    compute_fisher: bool = True,
) -> MimoFrequentistResult:
    """Fit Mixed-Status MIMO Shared-Storage Factor Model (`S2-MIMO-FM`, K=1) via Mode B profile MLE."""
    P = data.n_refs
    c = cfg if cfg is not None else MimoParamConfig(n_refs=P)
    if c.n_refs != P:
        raise ValueError(f"MimoParamConfig.n_refs ({c.n_refs}) != data.n_refs ({P})")

    t_refs = [rs.times for rs in data.refs]
    cs_refs = [rs.cs for rs in data.refs]
    lc_refs = [rs.lag_cache for rs in data.refs]

    def _shared_gains(pp: MimoFactorCovParams) -> tuple[float, ...]:
        # Elasticity from ref p's latent U to Y is gamma_u / ell_p (guarded near 0)
        return tuple(
            pp.gamma_u / (ell if abs(ell) > 1e-6 else np.copysign(1e-6, ell if ell != 0 else 1.0))
            for ell in pp.ell_refs
        )

    def _mimo_penalty(u: np.ndarray, pp: MimoFactorCovParams) -> float:
        pen = 0.0
        if c.fit_same_bottle_nugget and c.mode_b_r_eps_penalty_sd is not None:
            v = u[-P:]
            s = float(c.mode_b_r_eps_penalty_sd)
            pen += -0.5 * float(np.sum((v / s) ** 2))
        # Prevent 1/ell_p pole when a reference is shared_forced
        for p_idx, rs_p in enumerate(data.refs):
            if rs_p.role == "shared_forced":
                ell_p = abs(pp.ell_refs[p_idx])
                if ell_p < 0.25:
                    pen += -2.0 * ((0.25 - ell_p) / 0.10) ** 2
        return pen

    def _eval_u(u: np.ndarray, h0: bool = False):
        pp = unpack_mimo_params(u, c)
        Sigma0 = build_mimo_factor_cov(
            t_refs, data.target.times, cs_refs, data.target.cs, pp,
            coinc_ry_list=list(data.coinc_ry_list), lag_caches_refs=lc_refs, lag_cache_y=data.target.lag_cache,
        )
        min_nug = min([pp.rho_y] + [pp.lambda_v_refs[p] * pp.rho_refs[p] for p in range(P)])
        cho = factorize_joint_cov(Sigma0, min_scale_hint=max(min_nug, 1e-8), audit_cond=False)
        S0, pnames = build_joint_signal_matrix(
            data, target_signal=target_signal, t0=t0,
            gamma_shared=_shared_gains(pp), mu_tau=pp.mu_tau, shape_k=pp.shape_k,
            ref_signal=ref_signal, t0_ref=t0_ref,
        )
        gls = eval_joint_gls_stats(cho, data.z0, S0)
        ll = (gls.loglik_prof_h0_target if h0 else gls.loglik_prof) + _mimo_penalty(u, pp)
        return ll, pp, Sigma0, gls, pnames

    if u_init is None:
        u0 = np.zeros(c.dim, dtype=np.float64)
        b_lo, b_hi = c.beta_bounds
        b_span = b_hi - b_lo

        def _b_to_u(b: float) -> float:
            return float(special.logit(np.clip((b - b_lo) / b_span, 0.05, 0.95)))

        # Stage-1 warm start for target and each reference
        ty = data.target.times
        s_y = (ty - data.t_origin) / data.span
        try:
            my = fit_joint_z0_mle(data.target.lag_cache, data.target.cs, data.target.z0, data.target.cs.Q.T @ s_y, tau0=c.tau0, audit_cond=False)
            by_init, zy_init = float(my["beta"]), float(np.clip(my["zeta"], -5.0, 1.5))
        except Exception:
            by_init, zy_init = 0.8, -1.5

        ref_betas = []
        idx_v = 3 + P
        for p, rs_p in enumerate(data.refs):
            s_r = (rs_p.times - data.t_origin) / data.span
            try:
                mr = fit_joint_z0_mle(
                    rs_p.lag_cache, rs_p.cs, rs_p.z0,
                    (rs_p.cs.Q.T @ s_r if rs_p.role != "unforced" else None),
                    tau0=c.tau0, audit_cond=False,
                )
                br_i = float(mr["beta"])
                zr_i = float(np.clip(mr["zeta"], -5.0, 1.5))
                if zr_i > 1.2 and br_i < 0.2:
                    br_i, zr_i = max(0.5, by_init), 0.2
            except Exception:
                br_i, zr_i = 0.8, -1.5
            ref_betas.append(br_i)
            u0[idx_v + 4 * p + 0] = _b_to_u(br_i)
            u0[idx_v + 4 * p + 2] = zr_i
            u0[idx_v + 4 * p + 3] = -0.3  # log_lambda_vp

        bc_init = float(np.clip(np.median([by_init] + ref_betas), 0.35, 2.0))
        u0[0] = _b_to_u(bc_init)
        u0[2] = 0.0  # ell_0 = 1.0
        for p in range(1, P):
            u0[2 + p] = 0.7
        u0[2 + P] = 0.7  # gamma_u
        idx_y = idx_v + 4 * P
        u0[idx_y + 0] = _b_to_u(by_init)
        u0[idx_y + 2] = zy_init
    else:
        u0 = np.asarray(u_init, dtype=np.float64).copy()

    def _neg_ll(u: np.ndarray, h0: bool) -> float:
        try:
            ll, _, _, _, _ = _eval_u(u, h0=h0)
            return -ll if np.isfinite(ll) else 1e12
        except Exception:
            return 1e12

    bounds = [(-8.0, 8.0)] * c.dim
    bounds[2] = (-2.0, 4.0)  # log ell_0 >= exp(-2) = 0.135 prevents vanishing anchor
    for p in range(1, P):
        bounds[2 + p] = (-10.0, 10.0)
    bounds[2 + P] = (-10.0, 10.0)  # gamma_u
    idx_v = 3 + P
    for p in range(P):
        bounds[idx_v + 4 * p + 3] = (-8.0, 8.0)  # log_lambda_vp
    if c.fit_same_bottle_nugget:
        for p in range(P):
            bounds[c.dim - P + p] = (-3.0, 3.0)

    res1 = optimize.minimize(
        lambda u: _neg_ll(u, False), u0, method="L-BFGS-B", bounds=bounds, options={"maxiter": maxiter}
    )
    u1 = res1.x.astype(np.float64)
    ll1, p1, Sigma0_1, gls1, pnames = _eval_u(u1, h0=False)
    min_nug1 = min([p1.rho_y] + [p1.lambda_v_refs[p] * p1.rho_refs[p] for p in range(P)])
    cho1 = factorize_joint_cov(Sigma0_1, min_scale_hint=max(min_nug1, 1e-8), audit_cond=True)

    res0 = optimize.minimize(
        lambda u: _neg_ll(u, True), u1, method="L-BFGS-B", bounds=bounds, options={"maxiter": maxiter}
    )
    ll0, _, _, _, _ = _eval_u(res0.x.astype(np.float64), h0=True)
    lr_stat = float(2.0 * (ll1 - ll0))
    p_val_lr = float(stats.chi2.sf(max(lr_stat, 0.0), df=1))

    if compute_fisher:
        def _build_for_fisher(u_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            pp = unpack_mimo_params(u_vec, c)
            Sig = build_mimo_factor_cov(
                t_refs, data.target.times, cs_refs, data.target.cs, pp,
                coinc_ry_list=list(data.coinc_ry_list), lag_caches_refs=lc_refs, lag_cache_y=data.target.lag_cache,
            )
            Sm, _ = build_joint_signal_matrix(
                data, target_signal=target_signal, t0=t0,
                gamma_shared=_shared_gains(pp), mu_tau=pp.mu_tau, shape_k=pp.shape_k,
                ref_signal=ref_signal, t0_ref=t0_ref,
            )
            return Sig, Sm

        _, cov_full = compute_joint_fisher_information(gls1.theta_hat, u1, gls1.sigma2_reml, _build_for_fisher)
        se_full = np.sqrt(np.maximum(np.diag(cov_full)[: gls1.theta_hat.size], 0.0))
    else:
        se_full = gls1.se_theta.copy()

    attr = build_attribution_report(
        data, target_p_tail=p_val_lr, theta_hat=gls1.theta_hat, se_target=float(se_full[0]),
        Sigma0=Sigma0_1, cond_pocon=cho1.cond_pocon, beta_y=p1.beta_vy, psis_khat=None,
        target_signal=target_signal, t0=t0,
    )

    return MimoFrequentistResult(
        param_names=pnames,
        theta_hat=gls1.theta_hat,
        se_fixed_nu=gls1.se_theta,
        se_full_fisher=se_full,
        cov_params_h1=p1,
        u_opt_h1=u1,
        sigma2_mle=gls1.sigma2_mle,
        loglik_h1=ll1,
        loglik_h0=ll0,
        lr_stat=lr_stat,
        p_value_lr=p_val_lr,
        cond_pocon=cho1.cond_pocon,
        implied_elasticities=_shared_gains(p1),
        attribution=attr,
    )
