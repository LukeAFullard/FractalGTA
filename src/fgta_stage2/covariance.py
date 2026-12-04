"""Exact CND-preserving block-intrinsic cross-variograms, Householder WY cross-projections,
and pairwise / MIMO factor-model covariance builders (Tier 1 exact engine).

Reuses frozen Stage 1 primitives (`boxcox_variogram`, `ContrastSpace`, `project_intrinsic_variogram`,
`extract_cholesky_lower`) so Stage 2 shares Stage 1's exact decoupled intrinsic family and tau0/alpha_f
conventions with zero spectral-mixture approximation error.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy import linalg

from fgta_stage1.reml import ContrastSpace, extract_cholesky_lower, project_intrinsic_variogram
from fgta_stage1.variograms import LagCache, boxcox_variogram

from .transfer import CausalQuadratureRule, causal_quadrature_rule


def normalized_boxcox_variogram(
    delta: np.ndarray | float | LagCache,
    beta: float,
    alpha_f: float,
    tau0: float = 1.0,
    delta_ref: float = 30.0,
) -> np.ndarray | float:
    """Evaluate Stage 1's decoupled Box-Cox variogram normalized to 1.0 at lag `delta_ref`."""
    g_ref = float(boxcox_variogram(delta_ref, beta=beta, alpha_f=alpha_f, tau0=tau0))
    if g_ref <= 0.0 or not np.isfinite(g_ref):
        raise ValueError(f"Non-positive reference variogram at delta_ref={delta_ref}: {g_ref}")
    g = boxcox_variogram(delta, beta=beta, alpha_f=alpha_f, tau0=tau0)
    return g / g_ref


def filtered_cross_variogram(
    t_y: np.ndarray,
    t_r: np.ndarray,
    beta: float,
    alpha_f: float,
    rule: CausalQuadratureRule,
    tau0: float = 1.0,
    delta_ref: float = 30.0,
) -> np.ndarray:
    """Evaluate causal cross-variogram Gamma_{HU, U}(t_Y, t_R) in O(L) variogram evaluations.

    Returns (N_Y, N_R) matrix:
        [Gamma_{HU, U}]_{ij} = sum_{l=1}^L w_l * bar_gamma(|t_{Y,i} - tau_l - t_{R,j}|).
    """
    ty = np.asarray(t_y, dtype=np.float64)
    tr = np.asarray(t_r, dtype=np.float64)
    diff0 = ty[:, None] - tr[None, :]
    g_ref = float(boxcox_variogram(delta_ref, beta=beta, alpha_f=alpha_f, tau0=tau0))
    if rule.is_zero_lag:
        return boxcox_variogram(np.abs(diff0), beta=beta, alpha_f=alpha_f, tau0=tau0) / g_ref

    acc = np.zeros_like(diff0, dtype=np.float64)
    for lag_l, w_l in zip(rule.lags, rule.weights):
        acc += float(w_l) * boxcox_variogram(
            np.abs(diff0 - float(lag_l)), beta=beta, alpha_f=alpha_f, tau0=tau0
        )
    acc /= g_ref
    return acc


def filtered_auto_variogram(
    t_y: np.ndarray,
    beta: float,
    alpha_f: float,
    rule: CausalQuadratureRule,
    tau0: float = 1.0,
    delta_ref: float = 30.0,
    lag_cache: LagCache | None = None,
) -> np.ndarray:
    """Evaluate filtered target auto-variogram Gamma_{HU, HU}(t_Y, t_Y) in O(L) evaluations.

    Uses Theorem 2.1 exact discrete autocorrelation identity for uniform midpoint nodes:
        [Gamma_{HU,HU}]_{ij} = a_0 * bar_gamma(|Delta_{ij}|)
            + sum_{d=1}^{L-1} a_d * [bar_gamma(|Delta_{ij} - d*dt|) + bar_gamma(|Delta_{ij} + d*dt|)]
    including the exact non-zero diagonal 2 * sum_{d=1}^{L-1} a_d * bar_gamma(d * dt) required
    for exact machine-precision equivalence to W^T (-Gamma_U(t_aug, t_aug)) W.
    """
    g_ref = float(boxcox_variogram(delta_ref, beta=beta, alpha_f=alpha_f, tau0=tau0))
    if rule.is_zero_lag:
        if lag_cache is not None:
            return boxcox_variogram(lag_cache, beta=beta, alpha_f=alpha_f, tau0=tau0) / g_ref
        ty = np.asarray(t_y, dtype=np.float64)
        return boxcox_variogram(
            np.abs(ty[:, None] - ty[None, :]), beta=beta, alpha_f=alpha_f, tau0=tau0
        ) / g_ref

    ty = np.asarray(t_y, dtype=np.float64)
    n = ty.size
    tri_i, tri_j = np.triu_indices(n, k=1)
    abs_lags = np.abs(ty[tri_i] - ty[tri_j])

    ac = rule.autocorr_weights
    dt = rule.delta_tau
    L = ac.size

    # Off-diagonal upper triangle (even function of signed lag Delta_ij)
    upper = float(ac[0]) * boxcox_variogram(abs_lags, beta=beta, alpha_f=alpha_f, tau0=tau0)
    diag_val = 0.0
    for d in range(1, L):
        a_d = float(ac[d])
        if a_d == 0.0:
            continue
        shift = float(d) * dt
        g_minus = boxcox_variogram(np.abs(abs_lags - shift), beta=beta, alpha_f=alpha_f, tau0=tau0)
        g_plus = boxcox_variogram(abs_lags + shift, beta=beta, alpha_f=alpha_f, tau0=tau0)
        upper += a_d * (g_minus + g_plus)
        diag_val += 2.0 * a_d * float(boxcox_variogram(shift, beta=beta, alpha_f=alpha_f, tau0=tau0))

    G = np.zeros((n, n), dtype=np.float64)
    G[tri_i, tri_j] = upper / g_ref
    G[tri_j, tri_i] = G[tri_i, tri_j]
    np.fill_diagonal(G, diag_val / g_ref)
    return G


def project_cross_matrix(
    A: np.ndarray,
    cs_left: ContrastSpace,
    cs_right: ContrastSpace,
    negate: bool = False,
) -> np.ndarray:
    """Compute (+/-) Q_left^T A Q_right using exact compact Householder WY in O((r_L + r_R) N_L N_R)."""
    if (
        cs_left.wy_Y is not None
        and cs_left.wy_T is not None
        and cs_left.wy_Y2 is not None
        and cs_right.wy_Y is not None
        and cs_right.wy_T is not None
        and cs_right.wy_Y2 is not None
    ):
        rL = cs_left.rank
        YL, TL, Y2L = cs_left.wy_Y, cs_left.wy_T, cs_left.wy_Y2
        rR = cs_right.rank
        YR, TR, Y2R = cs_right.wy_Y, cs_right.wy_T, cs_right.wy_Y2

        # Left multiply: B = Q_left^T A = A[rL:, :] - Y2L @ (TL^T @ (YL^T @ A))
        B = A[rL:, :] - Y2L @ (TL.T @ (YL.T @ A))
        # Right multiply: C = B Q_right = B[:, rR:] - ((B @ YR) @ TR) @ Y2R^T
        C = B[:, rR:] - ((B @ YR) @ TR) @ Y2R.T
        return -C if negate else C

    C = cs_left.Q.T @ (A @ cs_right.Q)
    return -C if negate else C


def coincidence_projection(
    t_left: np.ndarray,
    t_right: np.ndarray,
    cs_left: ContrastSpace,
    cs_right: ContrastSpace,
    tol: float = 1e-9,
) -> np.ndarray:
    """Precompute exact same-timestamp coincidence projection Q_left^T I_{LR} Q_right.

    Used for the same-bottle white-noise correlation guard r_epsilon on exact coincident samples
    |t_{left,i} - t_{right,j}| <= tol.
    """
    tl = np.asarray(t_left, dtype=np.float64)
    tr = np.asarray(t_right, dtype=np.float64)
    # Sparse match via searchsorted (each sorted or arbitrary order)
    I_lr = (np.abs(tl[:, None] - tr[None, :]) <= float(tol)).astype(np.float64)
    if not np.any(I_lr):
        return np.zeros((cs_left.m, cs_right.m), dtype=np.float64)
    return project_cross_matrix(I_lr, cs_left, cs_right, negate=False)


@dataclass(frozen=True)
class JointCholeskyResult:
    """dpocon-audited Cholesky factorization of joint contrast covariance Sigma_0."""

    cho_factor: tuple[np.ndarray, bool]
    L: np.ndarray
    logdet: float
    jitter_used: float
    jitter_flagged: bool
    cond_pocon: float
    rcond: float
    ill_conditioned: bool


def factorize_joint_cov(
    Sigma0: np.ndarray,
    min_scale_hint: float | None = None,
    cond_limit: float = 1e10,
    audit_cond: bool = True,
) -> JointCholeskyResult:
    """Factorize symmetric positive-definite joint contrast covariance with LAPACK dpocon audit.

    Follows Stage 1 CR1/CR2/CR7 strictly:
    - Exact symmetry enforced via 0.5 * (S + S^T).
    - Fallback jitter scaled to min(min_scale_hint, min(diag)), never trace.
    - Lower Cholesky extracted cleanly with `extract_cholesky_lower`.
    - Condition number audited via LAPACK `dpocon` (uplo='L').
    """
    V = 0.5 * (Sigma0 + Sigma0.T)
    m = V.shape[0]
    min_diag = float(np.min(np.diag(V)))
    jitter_base = max(min(min_scale_hint if min_scale_hint is not None else min_diag, min_diag), 1e-12)

    jitter = 0.0
    jitter_flagged = False
    cho: tuple[np.ndarray, bool] | None = None
    for attempt in range(7):
        try:
            V_try = V if jitter == 0.0 else (V + jitter * np.eye(m, dtype=np.float64))
            cho = linalg.cho_factor(V_try, lower=True, check_finite=False)
            break
        except linalg.LinAlgError:
            jitter = jitter_base * (10.0 ** (attempt - 10))
            jitter_flagged = True

    if cho is None:
        raise linalg.LinAlgError("Joint contrast covariance factorization failed after jitter retries")

    L = extract_cholesky_lower(cho)
    logdet = 2.0 * float(np.sum(np.log(np.diag(L))))

    if audit_cond:
        anorm = float(linalg.norm(V if jitter == 0.0 else V + jitter * np.eye(m), ord=1))
        rcond, info = linalg.lapack.dpocon(L, anorm, uplo="L")
        rcond = float(rcond) if info == 0 else 0.0
        cond_pocon = (1.0 / rcond) if rcond > 0.0 else float("inf")
    else:
        rcond = float("nan")
        cond_pocon = float("nan")

    return JointCholeskyResult(
        cho_factor=cho,
        L=L,
        logdet=logdet,
        jitter_used=float(jitter),
        jitter_flagged=jitter_flagged,
        cond_pocon=cond_pocon,
        rcond=rcond,
        ill_conditioned=bool(np.isfinite(cond_pocon) and cond_pocon > cond_limit),
    )


@dataclass(frozen=True)
class PairwiseCovParams:
    """Dimensionless covariance and transfer parameters for Pairwise `S2-P` (overall scale sigma_VY^2 factored out)."""

    beta_c: float
    alpha_f_c: float
    rho_r: float
    beta_vy: float
    alpha_f_vy: float
    rho_y: float
    lambda_r: float  # sigma_R^2 / sigma_VY^2 > 0
    gamma: float
    mu_tau: float = 0.0
    shape_k: float = 2.0
    r_epsilon: float = 0.0
    tau0: float = 1.0
    delta_ref: float = 30.0
    n_quad: int = 16


def build_pairwise_cov(
    t_r: np.ndarray,
    t_y: np.ndarray,
    cs_r: ContrastSpace,
    cs_y: ContrastSpace,
    params: PairwiseCovParams,
    coinc_ry: np.ndarray | None = None,
    lag_cache_r: LagCache | None = None,
    lag_cache_y: LagCache | None = None,
) -> np.ndarray:
    """Build exact dimensionless joint contrast covariance Sigma_0 / sigma_VY^2 for Pairwise S2-P.

    Ordering: [z_{0,R}; z_{0,Y}] of shape (m_R + m_Y, m_R + m_Y).
    Guaranteed strictly positive definite for lambda_r > 0, rho_r > 0, rho_y > 0, |r_epsilon| < 1,
    and (beta_c, alpha_f_c), (beta_vy, alpha_f_vy) in D_CND.
    """
    if params.lambda_r <= 0.0:
        raise ValueError(f"lambda_r must be positive, got {params.lambda_r}")
    if params.rho_r < 0.0 or params.rho_y < 0.0:
        raise ValueError(f"Nuggets must be non-negative, got rho_r={params.rho_r}, rho_y={params.rho_y}")
    if not (-1.0 < params.r_epsilon < 1.0):
        raise ValueError(f"r_epsilon must lie in (-1, 1), got {params.r_epsilon}")

    rule = causal_quadrature_rule(params.mu_tau, shape_k=params.shape_k, n_nodes=params.n_quad)

    # Shared latent mode U blocks (normalized at delta_ref)
    G_uu = normalized_boxcox_variogram(
        lag_cache_r if lag_cache_r is not None else np.abs(t_r[:, None] - t_r[None, :]),
        beta=params.beta_c,
        alpha_f=params.alpha_f_c,
        tau0=params.tau0,
        delta_ref=params.delta_ref,
    )
    K_uu = project_intrinsic_variogram(G_uu, cs_r)

    G_hu_u = filtered_cross_variogram(
        t_y, t_r, beta=params.beta_c, alpha_f=params.alpha_f_c, rule=rule,
        tau0=params.tau0, delta_ref=params.delta_ref,
    )
    K_hu_u = project_cross_matrix(G_hu_u, cs_y, cs_r, negate=True)

    G_hu_hu = filtered_auto_variogram(
        t_y, beta=params.beta_c, alpha_f=params.alpha_f_c, rule=rule,
        tau0=params.tau0, delta_ref=params.delta_ref, lag_cache=lag_cache_y,
    )
    K_hu_hu = project_intrinsic_variogram(G_hu_hu, cs_y)

    # Target idiosyncratic mode V_Y
    G_vv = normalized_boxcox_variogram(
        lag_cache_y if lag_cache_y is not None else np.abs(t_y[:, None] - t_y[None, :]),
        beta=params.beta_vy,
        alpha_f=params.alpha_f_vy,
        tau0=params.tau0,
        delta_ref=params.delta_ref,
    )
    K_vv = project_intrinsic_variogram(G_vv, cs_y)

    m_r, m_y = cs_r.m, cs_y.m
    Sigma_rr = params.lambda_r * (K_uu + params.rho_r * np.eye(m_r, dtype=np.float64))
    Sigma_yy = (
        (params.gamma ** 2) * params.lambda_r * K_hu_hu
        + K_vv
        + params.rho_y * np.eye(m_y, dtype=np.float64)
    )
    Sigma_yr = params.gamma * params.lambda_r * K_hu_u

    if abs(params.r_epsilon) > 0.0 and params.rho_r > 0.0 and params.rho_y > 0.0:
        if coinc_ry is None:
            coinc_ry = coincidence_projection(t_r, t_y, cs_r, cs_y)
        nug_scale = params.r_epsilon * np.sqrt(params.lambda_r * params.rho_r * params.rho_y)
        Sigma_yr = Sigma_yr + nug_scale * coinc_ry.T

    Sigma0 = np.empty((m_r + m_y, m_r + m_y), dtype=np.float64)
    Sigma0[:m_r, :m_r] = Sigma_rr
    Sigma0[m_r:, m_r:] = Sigma_yy
    Sigma0[m_r:, :m_r] = Sigma_yr
    Sigma0[:m_r, m_r:] = Sigma_yr.T
    return 0.5 * (Sigma0 + Sigma0.T)


@dataclass(frozen=True)
class MimoFactorCovParams:
    """Dimensionless covariance & transfer parameters for MIMO K=1 Shared-Storage Factor Model (`S2-MIMO-FM`).

    Overall scale sigma_VY^2 is factored out. Each reference p in 0..P-1 has:
        e_{R_p}(t) / sigma_VY = ell_p * U(t) + sqrt(lambda_vp) * (V_{R_p}(t) + sqrt(rho_{R_p}) eps_{R_p}(t))
    and target Y has:
        e_Y(t) / sigma_VY = gamma_u * (H_bar U)(t) + V_Y(t) + sqrt(rho_Y) eps_Y(t),
    with optional same-bottle nugget correlation vector r_eps_yr between Y and each reference p
    (checked for positive-definiteness of the joint (P+1)x(P+1) nugget correlation matrix).
    """

    beta_c: float
    alpha_f_c: float
    ell_refs: tuple[float, ...]  # (P,) loadings onto shared mode U (ell_refs[0] > 0 fixes sign)
    gamma_u: float  # target loading onto H_bar U
    beta_v_refs: tuple[float, ...]  # (P,) idiosyncratic exponents
    alpha_f_v_refs: tuple[float, ...]  # (P,) idiosyncratic roughness
    lambda_v_refs: tuple[float, ...]  # (P,) idiosyncratic variance ratios sigma_{Vp}^2 / sigma_VY^2
    rho_refs: tuple[float, ...]  # (P,) reference nuggets
    beta_vy: float
    alpha_f_vy: float
    rho_y: float
    mu_tau: float = 0.0
    shape_k: float = 2.0
    r_eps_yr: tuple[float, ...] | None = None  # optional (P,) same-bottle nugget corr with Y
    tau0: float = 1.0
    delta_ref: float = 30.0
    n_quad: int = 16


def build_mimo_factor_cov(
    t_refs: list[np.ndarray],
    t_y: np.ndarray,
    cs_refs: list[ContrastSpace],
    cs_y: ContrastSpace,
    params: MimoFactorCovParams,
    coinc_ry_list: list[np.ndarray] | None = None,
    lag_caches_refs: list[LagCache | None] | None = None,
    lag_cache_y: LagCache | None = None,
) -> np.ndarray:
    """Build exact dimensionless joint contrast covariance Sigma_0 / sigma_VY^2 for S2-MIMO-FM.

    Block ordering: [z_{0,R_1}; ...; z_{0,R_P}; z_{0,Y}].
    Guaranteed strictly positive definite whenever lambda_v_refs > 0, rho_refs > 0, rho_y > 0,
    and sum_p r_eps_yr[p]^2 < 1 (Schur condition for star-graph nugget correlation matrix).
    """
    P = len(t_refs)
    if P < 1 or len(cs_refs) != P or len(params.ell_refs) != P:
        raise ValueError(f"MIMO reference count mismatch: P={P}")
    if any(lv <= 0.0 for lv in params.lambda_v_refs):
        raise ValueError("All lambda_v_refs must be positive")
    if any(r < 0.0 for r in params.rho_refs) or params.rho_y < 0.0:
        raise ValueError("All nuggets must be non-negative")
    if params.r_eps_yr is not None:
        if len(params.r_eps_yr) != P:
            raise ValueError("r_eps_yr length must match P")
        if sum(r * r for r in params.r_eps_yr) >= 1.0 - 1e-12:
            raise ValueError(
                f"Joint nugget correlation matrix not PD: sum(r_eps_yr^2)={sum(r*r for r in params.r_eps_yr):.4f} >= 1"
            )

    rule = causal_quadrature_rule(params.mu_tau, shape_k=params.shape_k, n_nodes=params.n_quad)
    offsets = [0]
    for cs in cs_refs:
        offsets.append(offsets[-1] + cs.m)
    m_r_tot = offsets[-1]
    m_y = cs_y.m
    m_tot = m_r_tot + m_y
    Sigma0 = np.zeros((m_tot, m_tot), dtype=np.float64)

    # 1. Reference-reference blocks (shared U + diagonal idiosyncratic V_{Rp} + nugget)
    for p in range(P):
        sl_p = slice(offsets[p], offsets[p + 1])
        lc_p = None if lag_caches_refs is None else lag_caches_refs[p]
        G_uu_pp = normalized_boxcox_variogram(
            lc_p if lc_p is not None else np.abs(t_refs[p][:, None] - t_refs[p][None, :]),
            beta=params.beta_c, alpha_f=params.alpha_f_c,
            tau0=params.tau0, delta_ref=params.delta_ref,
        )
        K_uu_pp = project_intrinsic_variogram(G_uu_pp, cs_refs[p])

        G_vv_pp = normalized_boxcox_variogram(
            lc_p if lc_p is not None else np.abs(t_refs[p][:, None] - t_refs[p][None, :]),
            beta=params.beta_v_refs[p], alpha_f=params.alpha_f_v_refs[p],
            tau0=params.tau0, delta_ref=params.delta_ref,
        )
        K_vv_pp = project_intrinsic_variogram(G_vv_pp, cs_refs[p])

        Sigma0[sl_p, sl_p] = (
            (params.ell_refs[p] ** 2) * K_uu_pp
            + params.lambda_v_refs[p] * (K_vv_pp + params.rho_refs[p] * np.eye(cs_refs[p].m, dtype=np.float64))
        )

        # Off-diagonal reference-reference shared U cross-blocks
        for q in range(p + 1, P):
            sl_q = slice(offsets[q], offsets[q + 1])
            G_uu_pq = normalized_boxcox_variogram(
                np.abs(t_refs[p][:, None] - t_refs[q][None, :]),
                beta=params.beta_c, alpha_f=params.alpha_f_c,
                tau0=params.tau0, delta_ref=params.delta_ref,
            )
            K_uu_pq = project_cross_matrix(G_uu_pq, cs_refs[p], cs_refs[q], negate=True)
            block = (params.ell_refs[p] * params.ell_refs[q]) * K_uu_pq
            Sigma0[sl_p, sl_q] = block
            Sigma0[sl_q, sl_p] = block.T

    # 2. Target-reference blocks (shared H_bar U + optional same-bottle nugget correlation)
    sl_y = slice(m_r_tot, m_tot)
    for p in range(P):
        sl_p = slice(offsets[p], offsets[p + 1])
        G_hu_up = filtered_cross_variogram(
            t_y, t_refs[p], beta=params.beta_c, alpha_f=params.alpha_f_c, rule=rule,
            tau0=params.tau0, delta_ref=params.delta_ref,
        )
        K_hu_up = project_cross_matrix(G_hu_up, cs_y, cs_refs[p], negate=True)
        block_yp = (params.gamma_u * params.ell_refs[p]) * K_hu_up
        if params.r_eps_yr is not None and abs(params.r_eps_yr[p]) > 0.0 and params.rho_refs[p] > 0.0 and params.rho_y > 0.0:
            coinc_py = (
                coincidence_projection(t_refs[p], t_y, cs_refs[p], cs_y)
                if coinc_ry_list is None
                else coinc_ry_list[p]
            )
            nug_s = params.r_eps_yr[p] * np.sqrt(params.lambda_v_refs[p] * params.rho_refs[p] * params.rho_y)
            block_yp = block_yp + nug_s * coinc_py.T
        Sigma0[sl_y, sl_p] = block_yp
        Sigma0[sl_p, sl_y] = block_yp.T

    # 3. Target-target block
    G_hu_hu = filtered_auto_variogram(
        t_y, beta=params.beta_c, alpha_f=params.alpha_f_c, rule=rule,
        tau0=params.tau0, delta_ref=params.delta_ref, lag_cache=lag_cache_y,
    )
    K_hu_hu = project_intrinsic_variogram(G_hu_hu, cs_y)
    G_vv_y = normalized_boxcox_variogram(
        lag_cache_y if lag_cache_y is not None else np.abs(t_y[:, None] - t_y[None, :]),
        beta=params.beta_vy, alpha_f=params.alpha_f_vy,
        tau0=params.tau0, delta_ref=params.delta_ref,
    )
    K_vv_y = project_intrinsic_variogram(G_vv_y, cs_y)
    Sigma0[sl_y, sl_y] = (
        (params.gamma_u ** 2) * K_hu_hu
        + K_vv_y
        + params.rho_y * np.eye(m_y, dtype=np.float64)
    )

    return 0.5 * (Sigma0 + Sigma0.T)
