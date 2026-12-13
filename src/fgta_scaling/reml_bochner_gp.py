"""REML-Bochner Gaussian Process estimator for single, convex, and concave bilinear PSDs."""

from __future__ import annotations

from dataclasses import dataclass
import time
import numpy as np
from scipy import linalg, optimize, special

from .psd_models import (
    DEFAULT_CONVEX_KAPPA,
    F_REF_DAY,
    BochnerQuadratureGrid,
    build_bochner_grid,
    build_cancellation_free_fourier_basis,
    eval_psd_and_grads,
)
from .types import (
    DAYS_PER_YEAR,
    BilinearScalingResult,
    build_contrast_basis,
    build_design_matrix,
    compute_kozlowski_metrics,
    prepare_series,
)

BETA_MIN = 0.05
BETA_MAX = 2.90
CONCAVE_BETA2_MIN = 0.20
DEFAULT_MIN_JUMP = 0.30
F_NUG_MIN = 1.0e-4
F_NUG_MAX = 0.98

# Beta priors on unconstrained-mapped unit coordinates (exact normalized densities)
PRIOR_BETA_A = 1.1
PRIOR_BETA_B = 1.1
PRIOR_TRI_S1_A = 1.1
PRIOR_TRI_S1_B = 2.1
PRIOR_NUG_A = 1.2
PRIOR_NUG_B = 3.0


def _log_beta_pdf_logit(u: float, a: float, b: float) -> tuple[float, float]:
    """Log density in logit u = logit(s) space including Jacobian ds/du = s(1-s), and d/du."""
    log_s = -float(np.logaddexp(0.0, -u))
    log_1ms = -float(np.logaddexp(0.0, u))
    s = float(special.expit(u))
    log_p = a * log_s + b * log_1ms - float(special.betaln(a, b))
    d_log_p = a * (1.0 - s) - b * s
    return log_p, d_log_p


def _unpack_params_and_prior(
    u: np.ndarray,
    model: str,
    f_break_day: float | None,
    min_jump: float,
) -> tuple[float, float | None, float, float, np.ndarray, np.ndarray]:
    """Map unconstrained u -> (beta1, beta2, f_nug, log_prior, d_log_prior_du, jac_theta_to_u).

    jac_theta_to_u has shape (n_theta_psd_plus_nug, len(u)) so chain rule is exact.
    """
    if model == "single":
        u_b1, u_nug = float(u[0]), float(u[1])
        s1 = float(special.expit(u_b1))
        w1 = BETA_MAX - BETA_MIN
        b1 = BETA_MIN + w1 * s1
        db1_du1 = w1 * s1 * (1.0 - s1)

        sn = float(special.expit(u_nug))
        wn = F_NUG_MAX - F_NUG_MIN
        f_nug = F_NUG_MIN + wn * sn
        df_du_nug = wn * sn * (1.0 - sn)

        lp1, dlp1 = _log_beta_pdf_logit(u_b1, PRIOR_BETA_A, PRIOR_BETA_B)
        lpn, dlpn = _log_beta_pdf_logit(u_nug, PRIOR_NUG_A, PRIOR_NUG_B)
        log_pr = lp1 + lpn
        d_log_pr = np.array([dlp1, dlpn], dtype=np.float64)
        # theta_inner = [beta1, f_nug]
        jac = np.array([[db1_du1, 0.0], [0.0, df_du_nug]], dtype=np.float64)
        return b1, None, f_nug, log_pr, d_log_pr, jac

    u_s1, u_s2, u_nug = float(u[0]), float(u[1]), float(u[2])
    s1 = float(special.expit(u_s1))
    s2 = float(special.expit(u_s2))
    ds1 = s1 * (1.0 - s1)
    ds2 = s2 * (1.0 - s2)

    sn = float(special.expit(u_nug))
    wn = F_NUG_MAX - F_NUG_MIN
    f_nug = F_NUG_MIN + wn * sn
    df_du_nug = wn * sn * (1.0 - sn)

    lp1, dlp1 = _log_beta_pdf_logit(u_s1, PRIOR_TRI_S1_A, PRIOR_TRI_S1_B)
    lp2, dlp2 = _log_beta_pdf_logit(u_s2, PRIOR_BETA_A, PRIOR_BETA_B)
    lpn, dlpn = _log_beta_pdf_logit(u_nug, PRIOR_NUG_A, PRIOR_NUG_B)
    log_pr = lp1 + lp2 + lpn
    d_log_pr = np.array([dlp1, dlp2, dlpn], dtype=np.float64)

    if model == "convex":
        span_w = BETA_MAX - BETA_MIN - min_jump
        b1 = BETA_MIN + span_w * s1
        b2 = b1 + min_jump + span_w * (1.0 - s1) * s2
        db1_du1 = span_w * ds1
        db2_du1 = span_w * (1.0 - s2) * ds1
        db2_du2 = span_w * (1.0 - s1) * ds2
        # theta_inner = [beta1, beta2, f_nug]
        jac = np.array(
            [
                [db1_du1, 0.0, 0.0],
                [db2_du1, db2_du2, 0.0],
                [0.0, 0.0, df_du_nug],
            ],
            dtype=np.float64,
        )
        return b1, b2, f_nug, log_pr, d_log_pr, jac

    if model == "concave":
        span_w = BETA_MAX - CONCAVE_BETA2_MIN - min_jump
        b2 = CONCAVE_BETA2_MIN + span_w * s1
        b1 = b2 + min_jump + span_w * (1.0 - s1) * s2
        db2_du1 = span_w * ds1
        db1_du1 = span_w * (1.0 - s2) * ds1
        db1_du2 = span_w * (1.0 - s1) * ds2
        jac = np.array(
            [
                [db1_du1, db1_du2, 0.0],
                [db2_du1, 0.0, 0.0],
                [0.0, 0.0, df_du_nug],
            ],
            dtype=np.float64,
        )
        return b1, b2, f_nug, log_pr, d_log_pr, jac

    raise ValueError(f"Unsupported model {model!r}")


def _pack_params(
    beta1: float,
    beta2: float | None,
    f_nug: float,
    model: str,
    min_jump: float,
) -> np.ndarray:
    wn = F_NUG_MAX - F_NUG_MIN
    sn = float(np.clip((f_nug - F_NUG_MIN) / wn, 1e-4, 1.0 - 1e-4))
    u_nug = float(special.logit(sn))

    if model == "single":
        s1 = float(np.clip((beta1 - BETA_MIN) / (BETA_MAX - BETA_MIN), 1e-4, 1.0 - 1e-4))
        return np.array([float(special.logit(s1)), u_nug], dtype=np.float64)

    if model == "convex":
        assert beta2 is not None
        span_w = BETA_MAX - BETA_MIN - min_jump
        s1 = float(np.clip((beta1 - BETA_MIN) / span_w, 1e-4, 1.0 - 1e-4))
        rem = max(span_w * (1.0 - s1), 1e-6)
        s2 = float(np.clip((beta2 - (BETA_MIN + span_w * s1 + min_jump)) / rem, 1e-4, 1.0 - 1e-4))
        return np.array([float(special.logit(s1)), float(special.logit(s2)), u_nug], dtype=np.float64)

    if model == "concave":
        assert beta2 is not None
        span_w = BETA_MAX - CONCAVE_BETA2_MIN - min_jump
        s1 = float(np.clip((beta2 - CONCAVE_BETA2_MIN) / span_w, 1e-4, 1.0 - 1e-4))
        rem = max(span_w * (1.0 - s1), 1e-6)
        s2 = float(
            np.clip((beta1 - (CONCAVE_BETA2_MIN + span_w * s1 + min_jump)) / rem, 1e-4, 1.0 - 1e-4)
        )
        return np.array([float(special.logit(s1)), float(special.logit(s2)), u_nug], dtype=np.float64)

    raise ValueError(f"Unsupported model {model!r}")


@dataclass
class _REMLWorkspace:
    """Precomputed contrast projections and Bochner basis for fast repeated evaluations."""

    t: np.ndarray
    y: np.ndarray
    X: np.ndarray
    Q: np.ndarray
    z: np.ndarray
    m: int
    grid: BochnerQuadratureGrid
    U: np.ndarray  # shape (m, 2K)
    u_col_norm2: np.ndarray  # shape (2K,)
    eye_m: np.ndarray
    W_nug: np.ndarray | None = None
    jitter_count: int = 0
    max_cond_pocon: float = 1.0


def _build_workspace(
    times: np.ndarray,
    y: np.ndarray,
    harmonics: int,
    period: float,
    include_trend: bool,
    covariates: np.ndarray | None,
    f_cut_day: float,
    max_resolved_modes: int,
) -> _REMLWorkspace:
    X = build_design_matrix(
        times, harmonics=harmonics, period=period, include_trend=include_trend, covariates=covariates
    )
    Q, _ = build_contrast_basis(X)
    z = Q.T @ y
    m = Q.shape[1]
    grid = build_bochner_grid(times, f_cut_day=f_cut_day, max_resolved_modes=max_resolved_modes)
    F = build_cancellation_free_fourier_basis(times, grid.freqs)
    U = Q.T @ F
    u_col_norm2 = np.sum(U * U, axis=0)
    return _REMLWorkspace(
        t=times,
        y=y,
        X=X,
        Q=Q,
        z=z,
        m=m,
        grid=grid,
        U=U,
        u_col_norm2=u_col_norm2,
        eye_m=np.eye(m, dtype=np.float64),
        W_nug=None,
    )


def _eval_reml_loglik_and_grad(
    ws: _REMLWorkspace,
    model: str,
    beta1: float,
    beta2: float | None,
    f_break_day: float | None,
    f_nug: float,
    kappa: float = DEFAULT_CONVEX_KAPPA,
    compute_grad: bool = True,
    audit_cond: bool = False,
) -> tuple[float, dict[str, float], dict[str, float]]:
    """Evaluate trace-normalized Bochner REML log-likelihood and exact derivatives wrt theta."""
    s_res, ds_res = eval_psd_and_grads(
        ws.grid.freqs,
        model=model,
        beta1=beta1,
        beta2=beta2,
        f_break_day=f_break_day,
        kappa=kappa,
        f_ref_day=F_REF_DAY,
    )
    d = np.concatenate([ws.grid.weights * s_res, ws.grid.weights * s_res])

    if ws.grid.tail_freqs.size > 0:
        s_tail, ds_tail = eval_psd_and_grads(
            ws.grid.tail_freqs,
            model=model,
            beta1=beta1,
            beta2=beta2,
            f_break_day=f_break_day,
            kappa=kappa,
            f_ref_day=F_REF_DAY,
        )
        alias_var = float(np.sum(ws.grid.tail_weights * s_tail))
    else:
        ds_tail = {}
        alias_var = 0.0

    s_ref = max(float(ws.u_col_norm2 @ d) / ws.m + alias_var, 1e-30)

    # Lower triangle of V_sig = U @ diag(d) @ U.T via BLAS dsyrk
    U_scaled = np.asfortranarray(ws.U * np.sqrt(d)[None, :])
    one_minus_f = 1.0 - f_nug
    scale_sig = one_minus_f / s_ref
    V_tilde = linalg.blas.dsyrk(alpha=scale_sig, a=U_scaled, lower=1)
    diag_add = scale_sig * alias_var
    if ws.W_nug is None:
        V_tilde[np.diag_indices(ws.m)] += diag_add + f_nug
    else:
        V_tilde += f_nug * ws.W_nug
        V_tilde[np.diag_indices(ws.m)] += diag_add

    if audit_cond:
        V_sym = np.tril(V_tilde) + np.tril(V_tilde, -1).T
        anorm = float(linalg.norm(V_sym, ord=1))
    else:
        anorm = 0.0

    jitter_used = 0.0
    cho_res: tuple[np.ndarray, bool] | None = None
    try:
        cho_res = linalg.cho_factor(V_tilde, lower=True, overwrite_a=True, check_finite=False)
    except linalg.LinAlgError:
        V_base = linalg.blas.dsyrk(alpha=scale_sig, a=U_scaled, lower=1)
        if ws.W_nug is None:
            V_base[np.diag_indices(ws.m)] += diag_add + f_nug
        else:
            V_base += f_nug * ws.W_nug
            V_base[np.diag_indices(ws.m)] += diag_add
        for jit in (1e-10, 1e-8, 1e-6):
            V_try = V_base.copy()
            V_try[np.diag_indices(ws.m)] += jit
            try:
                cho_res = linalg.cho_factor(V_try, lower=True, overwrite_a=True, check_finite=False)
                jitter_used = jit
                ws.jitter_count += 1
                break
            except linalg.LinAlgError:
                continue

    if cho_res is None:
        raise linalg.LinAlgError("Cholesky factorization failed across jitter ladder")

    L_mat, _ = cho_res
    if audit_cond:
        rcond_val, info = linalg.lapack.dpocon(L_mat, anorm, uplo="L")
        if info == 0 and rcond_val > 0.0:
            ws.max_cond_pocon = max(ws.max_cond_pocon, float(1.0 / rcond_val))
        else:
            ws.max_cond_pocon = float(np.inf)

    logdet = 2.0 * float(np.sum(np.log(np.diag(L_mat))))
    alpha = linalg.cho_solve(cho_res, ws.z, check_finite=False)
    rss = max(float(ws.z @ alpha), 1e-30)
    rss_mean = rss / ws.m
    loglik = -0.5 * logdet - 0.5 * ws.m * np.log(rss_mean) - 0.5 * ws.m * (1.0 + np.log(2.0 * np.pi))

    info_dict = {
        "rss_mean": rss_mean,
        "logdet": logdet,
        "s_ref": s_ref,
        "alias_var": alias_var,
        "jitter_used": jitter_used,
    }
    if not compute_grad:
        return float(loglik), {}, info_dict

    # Exact gradients using W = L^{-1} U, L_inv = L^{-1}, and b_U = U^T alpha
    W = linalg.solve_triangular(L_mat, ws.U, lower=True, check_finite=False)
    c_U = np.sum(W * W, axis=0)
    b_U = ws.U.T @ alpha
    b_U2 = b_U * b_U

    L_inv = linalg.solve_triangular(L_mat, ws.eye_m, lower=True, check_finite=False)
    tr_Vinv = float(np.sum(L_inv * L_inv))
    norm_alpha2 = float(alpha @ alpha)

    if ws.W_nug is None:
        tr_Vinv_Wnug = tr_Vinv
        alpha_Wnug_alpha = norm_alpha2
    else:
        V_inv = L_inv.T @ L_inv
        tr_Vinv_Wnug = float(np.sum(V_inv * ws.W_nug))
        alpha_Wnug_alpha = float(alpha @ ws.W_nug @ alpha)

    t_A = (float(c_U @ d) + alias_var * tr_Vinv) / s_ref
    q_A = (float(b_U2 @ d) + alias_var * norm_alpha2) / s_ref

    grads: dict[str, float] = {}
    shape_keys = ["beta1"] if model == "single" else ["beta1", "beta2"]
    for key in shape_keys:
        g_res = np.concatenate([ws.grid.weights * ds_res[key], ws.grid.weights * ds_res[key]])
        g_al = float(np.sum(ws.grid.tail_weights * ds_tail[key])) if key in ds_tail else 0.0
        g_ref = float(ws.u_col_norm2 @ g_res) / ws.m + g_al

        tr_term = (one_minus_f / s_ref) * (float(c_U @ g_res) + g_al * tr_Vinv - g_ref * t_A)
        quad_term = (one_minus_f / s_ref) * (float(b_U2 @ g_res) + g_al * norm_alpha2 - g_ref * q_A)
        grads[key] = 0.5 * (quad_term / rss_mean - tr_term)

    # Derivative wrt f_nug: dV/df_nug = W_nug - A
    tr_nug = tr_Vinv_Wnug - t_A
    quad_nug = alpha_Wnug_alpha - q_A
    grads["f_nug"] = 0.5 * (quad_nug / rss_mean - tr_nug)

    return float(loglik), grads, info_dict


def _optimize_and_laplace(
    ws: _REMLWorkspace,
    model: str,
    f_break_day: float | None,
    starts_u: list[np.ndarray],
    min_jump: float,
    kappa: float,
) -> dict:
    """Optimize log-posterior over unconstrained u via L-BFGS-B and compute Laplace evidence."""
    bounds = [(-8.0, 8.0)] * len(starts_u[0])

    def neg_logpost_and_grad(u: np.ndarray) -> tuple[float, np.ndarray]:
        u_clip = np.clip(u, -8.5, 8.5)
        b1, b2, f_nug, log_pr, d_log_pr, jac = _unpack_params_and_prior(
            u_clip, model=model, f_break_day=f_break_day, min_jump=min_jump
        )
        ll, grads, _ = _eval_reml_loglik_and_grad(
            ws, model=model, beta1=b1, beta2=b2, f_break_day=f_break_day, f_nug=f_nug, kappa=kappa, compute_grad=True
        )
        if model == "single":
            g_theta = np.array([grads["beta1"], grads["f_nug"]], dtype=np.float64)
        else:
            g_theta = np.array([grads["beta1"], grads["beta2"], grads["f_nug"]], dtype=np.float64)
        g_u = jac.T @ g_theta + d_log_pr
        return float(-(ll + log_pr)), -g_u

    best_res: optimize.OptimizeResult | None = None
    for u0 in starts_u:
        res = optimize.minimize(
            neg_logpost_and_grad,
            np.clip(u0, -6.0, 6.0),
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"ftol": 1e-7, "gtol": 1e-4, "maxiter": 25},
        )
        if best_res is None or res.fun < best_res.fun:
            best_res = res

    assert best_res is not None
    u_map = np.asarray(best_res.x, dtype=np.float64)
    d_dim = u_map.size

    # Forward finite difference of exact gradient (reusing g_map) gives Hessian in d evals
    eps = 1e-5
    _, g_map = neg_logpost_and_grad(u_map)
    H = np.zeros((d_dim, d_dim), dtype=np.float64)
    for j in range(d_dim):
        du = np.zeros(d_dim, dtype=np.float64)
        du[j] = eps
        _, g_plus = neg_logpost_and_grad(u_map + du)
        H[:, j] = (g_plus - g_map) / eps
    H = 0.5 * (H + H.T)
    eigvals = np.maximum(linalg.eigvalsh(H), 1.0e-3)
    logdet_H = float(np.sum(np.log(eigvals)))

    log_post_map = -float(best_res.fun)
    log_z = log_post_map + 0.5 * d_dim * np.log(2.0 * np.pi) - 0.5 * logdet_H

    b1, b2, f_nug, _, _, _ = _unpack_params_and_prior(
        u_map, model=model, f_break_day=f_break_day, min_jump=min_jump
    )
    return {
        "u_map": u_map,
        "beta1": float(b1),
        "beta2": None if b2 is None else float(b2),
        "f_nug": float(f_nug),
        "log_post_map": log_post_map,
        "log_z": float(log_z),
    }


def _fit_workspace_once(
    ws: _REMLWorkspace,
    n_fb_grid: int,
    min_jump: float,
    kappa: float,
    log_bf_threshold: float,
    period: float,
) -> dict:
    # 1. Fit M0 (single power law) with 2 diverse starts
    starts_m0 = [
        _pack_params(0.7, None, 0.12, "single", min_jump),
        _pack_params(1.6, None, 0.08, "single", min_jump),
    ]
    res_m0 = _optimize_and_laplace(ws, "single", None, starts_m0, min_jump=min_jump, kappa=kappa)
    b0_hat = res_m0["beta1"]
    nug0_hat = res_m0["f_nug"]

    # Audit conditioning at M0 MAP
    _eval_reml_loglik_and_grad(
        ws, "single", b0_hat, None, None, nug0_hat, kappa=kappa, compute_grad=False, audit_cond=True
    )

    # 2. Break frequency search grid [max(2.5 / T, 1 / 15 yr), 0.40 * f_nyq_med]
    span = ws.grid.span_days
    dt_med = ws.grid.dt_med_days
    f_nyq_day = 0.5 / max(dt_med, 1e-6)
    f_b_min = max(2.5 / span, 1.0 / (15.0 * period))
    f_b_max = 0.40 * f_nyq_day
    if f_b_max <= f_b_min * 1.05:
        f_b_min = 1.5 / span
        f_b_max = max(f_b_min * 1.5, 0.45 * f_nyq_day)

    log_fb_grid = np.linspace(np.log(f_b_min), np.log(f_b_max), n_fb_grid)
    fb_grid = np.exp(log_fb_grid)
    # Composite trapezoid weights normalized by interval length (Uniform prior on log f_b)
    trap_w = np.zeros(n_fb_grid, dtype=np.float64)
    if n_fb_grid == 1:
        trap_w[0] = 1.0
    else:
        dl = float(log_fb_grid[-1] - log_fb_grid[0])
        h = dl / (n_fb_grid - 1)
        trap_w[:] = h / dl
        trap_w[0] *= 0.5
        trap_w[-1] *= 0.5

    mid = n_fb_grid // 2
    order = [mid]
    for off in range(1, n_fb_grid):
        if mid - off >= 0:
            order.append(mid - off)
        if mid + off < n_fb_grid:
            order.append(mid + off)

    def sweep_bilinear(model: str) -> dict:
        node_map: dict[int, dict] = {}
        for step_idx, idx in enumerate(order):
            fb = float(fb_grid[idx])
            if step_idx == 0:
                starts: list[np.ndarray] = []
                if model == "convex":
                    b1_init = float(np.clip(b0_hat - 0.55, BETA_MIN + 0.05, BETA_MAX - min_jump - 0.15))
                    b2_init = float(np.clip(b0_hat + 0.55, b1_init + min_jump + 0.10, BETA_MAX - 0.05))
                    starts.append(_pack_params(b1_init, b2_init, nug0_hat, "convex", min_jump))
                    starts.append(_pack_params(0.45, 1.75, 0.10, "convex", min_jump))
                else:
                    b2_init = float(
                        np.clip(b0_hat - 0.55, CONCAVE_BETA2_MIN + 0.05, BETA_MAX - min_jump - 0.15)
                    )
                    b1_init = float(np.clip(b0_hat + 0.55, b2_init + min_jump + 0.10, BETA_MAX - 0.05))
                    starts.append(_pack_params(b1_init, b2_init, nug0_hat, "concave", min_jump))
                    starts.append(_pack_params(1.75, 0.55, 0.10, "concave", min_jump))
            else:
                adj_idx = idx + 1 if idx < mid else idx - 1
                starts = [node_map[adj_idx]["u_map"]]

            node_res = _optimize_and_laplace(
                ws, model, fb, starts, min_jump=min_jump, kappa=kappa
            )
            node_res["f_break_day"] = fb
            node_map[idx] = node_res

        nodes = [node_map[i] for i in range(n_fb_grid)]
        log_zs = np.array([n["log_z"] for n in nodes], dtype=np.float64)
        log_weights = log_zs + np.log(trap_w)
        log_z_tot = float(special.logsumexp(log_weights))
        post_w = np.exp(log_weights - log_z_tot)

        # Posterior-averaged break parameters across log f_b (respecting exact mode weights)
        b1_post = float(np.sum(post_w * np.array([n["beta1"] for n in nodes])))
        b2_post = float(np.sum(post_w * np.array([n["beta2"] for n in nodes])))
        nug_post = float(np.sum(post_w * np.array([n["f_nug"] for n in nodes])))
        log_fb_post = float(np.sum(post_w * log_fb_grid))
        fb_post = float(np.exp(log_fb_post))

        best_idx = int(np.argmax(log_zs))
        best_node = nodes[best_idx]
        # Audit conditioning at best node
        _eval_reml_loglik_and_grad(
            ws,
            model,
            best_node["beta1"],
            best_node["beta2"],
            best_node["f_break_day"],
            best_node["f_nug"],
            kappa=kappa,
            compute_grad=False,
            audit_cond=True,
        )
        return {
            "model": model,
            "log_z": log_z_tot,
            "beta1": b1_post,
            "beta2": b2_post,
            "f_nug": nug_post,
            "f_break_day": fb_post,
            "fb_map_day": best_node["f_break_day"],
            "post_weights": post_w,
            "fb_grid_yr": fb_grid * period,
            "node_log_zs": log_zs,
            "best_node": best_node,
        }

    res_conv = sweep_bilinear("convex")
    res_conc = sweep_bilinear("concave")

    log_bf_conv = res_conv["log_z"] - res_m0["log_z"]
    log_bf_conc = res_conc["log_z"] - res_m0["log_z"]
    if log_bf_conv >= log_bf_conc:
        best_bi = res_conv
        best_log_bf = log_bf_conv
    else:
        best_bi = res_conc
        best_log_bf = log_bf_conc

    if best_log_bf > log_bf_threshold:
        selected = best_bi["model"]
        b_low = best_bi["beta1"]
        b_high = best_bi["beta2"]
        f_b_yr = best_bi["f_break_day"] * period
        f_nug_sel = best_bi["f_nug"]
        sel_params = (selected, b_low, b_high, best_bi["f_break_day"], f_nug_sel)
    else:
        selected = "single"
        b_low = b0_hat
        b_high = b0_hat
        f_b_yr = None
        f_nug_sel = nug0_hat
        sel_params = ("single", b0_hat, None, None, nug0_hat)

    return {
        "selected_model": selected,
        "beta_single": b0_hat,
        "beta_low": b_low,
        "beta_high": b_high,
        "f_break_yr": f_b_yr,
        "nugget_fraction": f_nug_sel,
        "delta_evidence": float(best_log_bf),
        "sel_params": sel_params,
        "m0": res_m0,
        "convex": res_conv,
        "concave": res_conc,
        "log_bf_conv": float(log_bf_conv),
        "log_bf_conc": float(log_bf_conc),
    }


def _compute_loo_student_t_weights(
    ws: _REMLWorkspace,
    sel_params: tuple[str, float, float | None, float | None, float],
    df: float,
) -> np.ndarray:
    """Compute exact intrinsic REML leave-one-out Student-t weights w_i in [0.02, 1.0]."""
    model, b1, b2, fb_day, f_nug = sel_params
    s_res, _ = eval_psd_and_grads(
        ws.grid.freqs, model=model, beta1=b1, beta2=b2, f_break_day=fb_day, f_ref_day=F_REF_DAY
    )
    d = np.concatenate([ws.grid.weights * s_res, ws.grid.weights * s_res])
    if ws.grid.tail_freqs.size > 0:
        s_tail, _ = eval_psd_and_grads(
            ws.grid.tail_freqs,
            model=model,
            beta1=b1,
            beta2=b2,
            f_break_day=fb_day,
            f_ref_day=F_REF_DAY,
        )
        alias_var = float(np.sum(ws.grid.tail_weights * s_tail))
    else:
        alias_var = 0.0

    s_ref = max(float(ws.u_col_norm2 @ d) / ws.m + alias_var, 1e-30)
    V_sig = (ws.U * d[None, :]) @ ws.U.T
    A = V_sig / s_ref
    if alias_var > 0.0:
        A[np.diag_indices(ws.m)] += alias_var / s_ref
    if ws.W_nug is None:
        V_tilde = (1.0 - f_nug) * A
        V_tilde[np.diag_indices(ws.m)] += f_nug
    else:
        V_tilde = (1.0 - f_nug) * A + f_nug * ws.W_nug
    V_tilde = 0.5 * (V_tilde + V_tilde.T) + 1e-10 * ws.eye_m

    cho = linalg.cho_factor(V_tilde, lower=True, check_finite=False)
    L_mat, _ = cho
    alpha = linalg.cho_solve(cho, ws.z, check_finite=False)
    sigma2_hat = max(float(ws.z @ alpha) / ws.m, 1e-30)

    # Restricted precision action r_prec = Q * alpha = Sigma^{-1} e_GLS;
    # LOO variance denominator P_ii = (Q V_tilde^{-1} Q^T)_ii = sum((L^{-1} Q^T)^2, axis=0)
    r_prec = ws.Q @ alpha
    LQ = linalg.solve_triangular(L_mat, ws.Q.T, lower=True, check_finite=False)
    p_diag = np.maximum(np.sum(LQ * LQ, axis=0), 1e-15)
    t2 = (r_prec * r_prec) / (sigma2_hat * p_diag)
    t_abs = np.sqrt(np.maximum(t2, 0.0))
    t_exc = np.maximum(0.0, t_abs - 2.8)
    w = 1.0 / (1.0 + (df + 1.0) * (t_exc * t_exc))
    return np.clip(w, 0.01, 1.0)


def estimate_reml_bochner_gp(
    times: np.ndarray,
    y: np.ndarray,
    harmonics: int = 2,
    period: float = DAYS_PER_YEAR,
    include_trend: bool = True,
    covariates: np.ndarray | None = None,
    f_cut_day: float = 0.5,
    max_resolved_modes: int = 520,
    n_fb_grid: int = 7,
    min_jump: float = DEFAULT_MIN_JUMP,
    kappa: float = DEFAULT_CONVEX_KAPPA,
    log_bf_threshold: float = 2.0,
    robust_t_df: float | None = None,
    irls_iters: int = 2,
) -> BilinearScalingResult:
    """Estimate single or bilinear power-law PSD via exact REML-Bochner Gaussian Process.

    Projects observations onto the orthonormal nuisance-free contrast subspace
    (``Q^T X = 0``), constructs a cancellation-free multi-panel Bochner quadrature
    covariance with an explicit high-frequency aliasing and nugget term, optimizes
    MAP parameters using analytical REML gradients, and computes marginal Bayes
    factors via Laplace + 1D composite-trapezoid integration over break frequency.

    Parameters
    ----------
    times : array_like of float, shape (N,)
        Observation timestamps in days (need not be sorted; same-day replicates allowed).
    y : array_like of float, shape (N,)
        Observed response values (typically log-transformed concentrations or flows).
    harmonics : int, default=2
        Number of cosine/sine Fourier nuisance pairs at period ``period / k``.
    period : float, default=365.25
        Fundamental seasonal period in days (same units as ``times``).
    include_trend : bool, default=True
        If ``True``, include a linear time trend in the nuisance design matrix ``X``.
    covariates : array_like of float, shape (N,) or (N, q), optional
        Additional nuisance regressors (e.g., from ``fgta_stage1.flow_covariates``)
        projected out analytically inside REML contrasts.
    f_cut_day : float, default=0.5
        Upper frequency cutoff in ``day^-1`` for Bochner aliasing integration.
    max_resolved_modes : int, default=520
        Maximum resolved quadrature nodes before switching remaining energy into the
        scalar aliasing tail panel.
    n_fb_grid : int, default=7
        Number of log-spaced candidate break-frequency nodes swept center-outward.
    min_jump : float, default=0.30
        Minimum slope jump ``|beta_high - beta_low|`` enforced in bilinear models.
    kappa : float, default=4.0
        Smoothness parameter controlling the softplus convex transition sharpness.
    log_bf_threshold : float, default=2.0
        Minimum Laplace log Bayes factor ``ln B_10`` required to select a bilinear
        topology over the single-slope model.
    robust_t_df : float or None, default=None
        If positive (e.g., ``4.0``), runs tail-thresholded leave-one-out Student-t
        IRLS reweighting to down-weight extreme residuals above ``2.8 * sigma_loo``.
    irls_iters : int, default=2
        Maximum IRLS refinement iterations when ``robust_t_df`` is enabled.

    Returns
    -------
    BilinearScalingResult
        Scaling estimate with ``diagnostics`` keys: ``log_z_m0``, ``log_z_conv``,
        ``log_z_conc``, ``log_bf_conv``, ``log_bf_conc``, ``n_bochner_nodes``,
        ``f_split_yr``, ``max_cond_pocon``, ``jitter_count``, ``obs_weights_min``,
        ``fb_grid_yr``, ``conv_post_weights``, and ``conc_post_weights``.

    Raises
    ------
    ValueError
        If fewer than 12 observations are supplied, non-finite values exist, or
        ``times`` has zero span.
    """
    t_start = time.perf_counter()
    t, vals, cov = prepare_series(times, y, covariates)
    ws = _build_workspace(
        t,
        vals,
        harmonics=harmonics,
        period=period,
        include_trend=include_trend,
        covariates=cov,
        f_cut_day=f_cut_day,
        max_resolved_modes=max_resolved_modes,
    )

    fit = _fit_workspace_once(
        ws,
        n_fb_grid=n_fb_grid,
        min_jump=min_jump,
        kappa=kappa,
        log_bf_threshold=log_bf_threshold,
        period=period,
    )

    obs_weights: np.ndarray | None = None
    if robust_t_df is not None and robust_t_df > 0.0:
        prev_weights: np.ndarray | None = None
        for irls_step in range(max(1, irls_iters)):
            obs_weights = _compute_loo_student_t_weights(ws, fit["sel_params"], df=float(robust_t_df))
            if irls_step == 0 and float(np.min(obs_weights)) >= 0.99:
                break
            if prev_weights is not None and float(np.max(np.abs(obs_weights - prev_weights))) < 0.05:
                break
            prev_weights = obs_weights
            inv_w = 1.0 / obs_weights
            # Build Q^T diag(1/w_i) Q so normal points (w_i=1) preserve identity scale
            ws.W_nug = (ws.Q.T * inv_w[None, :]) @ ws.Q
            ws.W_nug = 0.5 * (ws.W_nug + ws.W_nug.T)
            fit = _fit_workspace_once(
                ws,
                n_fb_grid=n_fb_grid,
                min_jump=min_jump,
                kappa=kappa,
                log_bf_threshold=log_bf_threshold,
                period=period,
            )

    p_b_yr, koz_ratio, resolvable = compute_kozlowski_metrics(
        ws.grid.span_days, ws.grid.dt_med_days, fit["f_break_yr"], period=period
    )
    runtime = time.perf_counter() - t_start
    method_name = "reml_bochner_gp_t" if robust_t_df is not None else "reml_bochner_gp"
    return BilinearScalingResult(
        method=method_name,
        selected_model=fit["selected_model"],
        beta_single=fit["beta_single"],
        beta_low=fit["beta_low"],
        beta_high=fit["beta_high"],
        f_break_yr=fit["f_break_yr"],
        period_break_yr=p_b_yr,
        kozlowski_ratio=koz_ratio,
        break_resolvable=resolvable,
        nugget_fraction=fit["nugget_fraction"],
        delta_evidence=fit["delta_evidence"],
        runtime_sec=float(runtime),
        diagnostics={
            "log_z_m0": fit["m0"]["log_z"],
            "log_z_conv": fit["convex"]["log_z"],
            "log_z_conc": fit["concave"]["log_z"],
            "log_bf_conv": fit["log_bf_conv"],
            "log_bf_conc": fit["log_bf_conc"],
            "n_bochner_nodes": int(ws.grid.freqs.size),
            "f_split_yr": float(ws.grid.f_split * period),
            "max_cond_pocon": float(ws.max_cond_pocon),
            "jitter_count": int(ws.jitter_count),
            "obs_weights_min": None if obs_weights is None else float(np.min(obs_weights)),
            "fb_grid_yr": fit["convex"]["fb_grid_yr"],
            "conv_post_weights": fit["convex"]["post_weights"],
            "conc_post_weights": fit["concave"]["post_weights"],
        },
    )
