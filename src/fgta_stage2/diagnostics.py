"""Stage 2 interferometer diagnostics: Schur-complement effective trend coherence,
SUR variance ratio audit, profile-likelihood ridge slicer, and proper scoring rules (CRPS).
"""

from __future__ import annotations

from typing import Callable
import numpy as np
from scipy import linalg, optimize, stats


def effective_trend_coherence(
    Sigma0: np.ndarray,
    s0_y: np.ndarray,
    m_r: int,
    beta_y: float = 1.0,
) -> dict[str, float]:
    """Compute exact Model 1A Schur-complement effective trend coherence r_eff^2 and SE ratio.

    Given joint dimensionless covariance Sigma0 = [[Sigma_RR, Sigma_RY], [Sigma_YR, Sigma_YY]]
    and target contrast signal vector s0_y of length m_y = Sigma0.shape[0] - m_r:
        Prec_Stage1 = s0_y^T Sigma_YY^{-1} s0_y
        Prec_Stage2 = s0_y^T (Sigma_YY - Sigma_YR Sigma_RR^{-1} Sigma_RY)^{-1} s0_y
        r_eff^2     = 1 - Prec_Stage1 / Prec_Stage2
        se_ratio    = sqrt(1 - r_eff^2).
    """
    S = 0.5 * (Sigma0 + Sigma0.T)
    sy = np.asarray(s0_y, dtype=np.float64)
    S_rr = S[:m_r, :m_r]
    S_yr = S[m_r:, :m_r]
    S_yy = S[m_r:, m_r:]

    # Stage 1 marginal precision
    cho_yy = linalg.cho_factor(S_yy, lower=True, check_finite=False)
    prec_s1 = float(sy @ linalg.cho_solve(cho_yy, sy, check_finite=False))

    # Stage 2 conditional Schur-complement precision
    cho_rr = linalg.cho_factor(S_rr, lower=True, check_finite=False)
    X_ry = linalg.cho_solve(cho_rr, S_yr.T, check_finite=False)
    S_cond = S_yy - S_yr @ X_ry
    S_cond = 0.5 * (S_cond + S_cond.T)
    cho_cond = linalg.cho_factor(S_cond, lower=True, check_finite=False)
    prec_s2 = float(sy @ linalg.cho_solve(cho_cond, sy, check_finite=False))

    ratio_var = np.clip(prec_s1 / max(prec_s2, 1e-300), 0.0, 1.0)
    r_eff_sq = float(1.0 - ratio_var)
    se_ratio = float(np.sqrt(ratio_var))
    denom = max(3.0 - float(beta_y), 0.1)
    dt_change_pct = float(100.0 * (ratio_var ** (1.0 / denom) - 1.0))

    return {
        "prec_stage1": prec_s1,
        "prec_stage2": prec_s2,
        "var_ratio": float(ratio_var),
        "se_ratio": se_ratio,
        "r_eff_squared": r_eff_sq,
        "r_eff": float(np.sqrt(r_eff_sq)),
        "implied_dt_change_pct": dt_change_pct,
    }


def joint_gls_variance_ratio(
    Sigma0: np.ndarray,
    S0: np.ndarray,
    m_r: int,
    target_col_idx: int = 0,
) -> dict[str, float]:
    """Compare exact joint GLS variance of theta[target_col_idx] against Stage 1 marginal variance.

    Works for Model 1A, Model 1B-Shared, Model 1B-Decoupled (SUR), and Mixed-Status MIMO.
    Note: for Model 1B-Shared, this reflects fixed-nu (fixed-gamma) conditional variance;
    full-Fisher variance including theta_R^2 * Var(gamma_hat) comes from `compute_joint_fisher_information`.
    """
    S = 0.5 * (Sigma0 + Sigma0.T)
    S_yy = S[m_r:, m_r:]
    sy = S0[m_r:, target_col_idx]

    cho_yy = linalg.cho_factor(S_yy, lower=True, check_finite=False)
    var_s1 = 1.0 / float(sy @ linalg.cho_solve(cho_yy, sy, check_finite=False))

    cho_all = linalg.cho_factor(S, lower=True, check_finite=False)
    H = S0.T @ linalg.cho_solve(cho_all, S0, check_finite=False)
    H = 0.5 * (H + H.T)
    H_inv = linalg.inv(H)
    var_s2 = float(H_inv[target_col_idx, target_col_idx])

    var_ratio = var_s2 / max(var_s1, 1e-300)
    return {
        "var_stage1": var_s1,
        "var_stage2": var_s2,
        "var_ratio": float(var_ratio),
        "se_ratio": float(np.sqrt(max(var_ratio, 0.0))),
    }


def gaussian_crps(
    y_true: np.ndarray | float,
    mu: np.ndarray | float,
    sigma: np.ndarray | float,
) -> np.ndarray:
    """Exact closed-form Continuous Ranked Probability Score (CRPS) for Gaussian forecast N(mu, sigma^2)."""
    y = np.asarray(y_true, dtype=np.float64)
    m = np.asarray(mu, dtype=np.float64)
    s = np.maximum(np.asarray(sigma, dtype=np.float64), 1e-15)
    z = (y - m) / s
    phi = stats.norm.pdf(z)
    Phi = stats.norm.cdf(z)
    return s * (z * (2.0 * Phi - 1.0) + 2.0 * phi - 1.0 / np.sqrt(np.pi))


def profile_likelihood_slice(
    neg_loglik: Callable[[np.ndarray], float],
    u_opt: np.ndarray,
    idx1: int,
    grid1: np.ndarray,
    idx2: int | None = None,
    grid2: np.ndarray | None = None,
    profile_nuisance: bool = False,
    maxiter: int = 80,
) -> dict[str, np.ndarray]:
    """Evaluate 1D or 2D conditional or profiled negative log-likelihood slice for ridge audits.

    Returns delta_nll = nll - min(nll) across the requested grid so identifiability ridges
    (e.g., (gamma, beta_c), (gamma, r_epsilon), (mu_tau, gamma)) can be inspected directly.
    """
    u0 = np.asarray(u_opt, dtype=np.float64)
    d = u0.size
    g1 = np.asarray(grid1, dtype=np.float64)

    def _eval_fixed(fixed_map: dict[int, float]) -> float:
        if not profile_nuisance:
            u = u0.copy()
            for k, v in fixed_map.items():
                u[k] = v
            return float(neg_loglik(u))
        free_idx = [i for i in range(d) if i not in fixed_map]
        if not free_idx:
            u = u0.copy()
            for k, v in fixed_map.items():
                u[k] = v
            return float(neg_loglik(u))

        def obj(u_free: np.ndarray) -> float:
            u = u0.copy()
            for k, v in fixed_map.items():
                u[k] = v
            u[free_idx] = u_free
            return float(neg_loglik(u))

        res = optimize.minimize(obj, u0[free_idx], method="L-BFGS-B", options={"maxiter": maxiter})
        return float(res.fun)

    if idx2 is None or grid2 is None:
        vals = np.array([_eval_fixed({idx1: float(v1)}) for v1 in g1], dtype=np.float64)
        return {"grid1": g1, "nll": vals, "delta_nll": vals - float(np.min(vals))}

    g2 = np.asarray(grid2, dtype=np.float64)
    vals2 = np.empty((g1.size, g2.size), dtype=np.float64)
    for i, v1 in enumerate(g1):
        for j, v2 in enumerate(g2):
            vals2[i, j] = _eval_fixed({idx1: float(v1), idx2: float(v2)})
    return {
        "grid1": g1,
        "grid2": g2,
        "nll": vals2,
        "delta_nll": vals2 - float(np.min(vals2)),
    }


def universal_kriging_predict(
    G_oo: np.ndarray,
    G_ot: np.ndarray,
    G_tt: np.ndarray,
    X_obs: np.ndarray,
    X_te: np.ndarray,
    y_obs: np.ndarray,
    sigma2: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact IRF-0 Universal Kriging predictive mean and marginal variances (zero C_0 tuning).

    Solves the exact Matheron/Kitanidis saddle-point system:
        [[G_oo, X_obs], [X_obs^T, 0]] [W; Lambda] = [G_ot; X_te^T],
    giving exact unbiased prediction y_hat = W^T y_obs and exact predictive covariance
        V_{te|obs} = sigma^2 * (G_tt - G_ot^T W - X_te Lambda),
    which is strictly invariant to adding any constant C_0 * 11^T to each latent IRF-0 variogram
    and valid across the entire Stage 1/2 domain beta in (0, 3).
    """
    n_obs = G_oo.shape[0]
    p = X_obs.shape[1]
    K_sys = np.zeros((n_obs + p, n_obs + p), dtype=np.float64)
    K_sys[:n_obs, :n_obs] = 0.5 * (G_oo + G_oo.T)
    K_sys[:n_obs, n_obs:] = X_obs
    K_sys[n_obs:, :n_obs] = X_obs.T

    rhs = np.vstack([G_ot, X_te.T])
    try:
        sol = linalg.solve(K_sys, rhs, assume_a="sym", check_finite=False)
    except linalg.LinAlgError:
        sol = linalg.lstsq(K_sys, rhs)[0]

    W = sol[:n_obs, :]
    Lam = sol[n_obs:, :]
    y_pred = W.T @ y_obs
    V_pred = float(sigma2) * (G_tt - G_ot.T @ W - X_te @ Lam)
    V_pred = 0.5 * (V_pred + V_pred.T)
    var_pred = np.maximum(np.diag(V_pred), 1e-15)
    return y_pred, var_pred

