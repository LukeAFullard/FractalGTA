"""Space-consistent joint contrast models (Model 1A, 1B-Shared, 1B-Decoupled, Mixed-Status MIMO),
exact scale-marginalized GLS / Student-t likelihood, single-factorization Case B batched step scanning,
and exact Slepian-Bangs full joint Fisher information.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal
import numpy as np
from scipy import linalg, special

from fgta_stage1.reml import ContrastSpace, build_contrast_space, build_nuisance_design
from fgta_stage1.variograms import LagCache, build_lag_cache

from .covariance import JointCholeskyResult, coincidence_projection
from .transfer import apply_transfer_ramp, apply_transfer_step

RefRole = Literal["unforced", "shared_forced", "idiosyncratic_forced"]
SignalType = Literal["ramp", "step"]


@dataclass(frozen=True)
class SeriesSpec:
    """Single time series (target or reference) with its own nuisance contrast space."""

    name: str
    times: np.ndarray
    values: np.ndarray
    cs: ContrastSpace
    z0: np.ndarray  # Q_0^T y, shape (m,)
    lag_cache: LagCache
    role: Literal["target", "unforced", "shared_forced", "idiosyncratic_forced"]


@dataclass(frozen=True)
class JointContrastData:
    """Precomputed multi-series contrast bundle for Tier 1 Stage 2 inference.

    Stacking order is always [R_1, ..., R_P, Y] matching `covariance.py`.
    """

    target: SeriesSpec
    refs: tuple[SeriesSpec, ...]
    z0: np.ndarray  # stacked [z_{0,R_1}; ...; z_{0,R_P}; z_{0,Y}]
    ref_offsets: tuple[int, ...]  # length P + 1, ref_offsets[-1] == m_r_tot
    m_r_tot: int
    m_y: int
    m_tot: int
    coinc_ry_list: tuple[np.ndarray, ...]  # Q_{0,Rp}^T I_{Rp,Y} Q_{0,Y} for each ref p
    t_origin: float
    span: float

    @property
    def n_refs(self) -> int:
        return len(self.refs)


def build_joint_data(
    t_y: np.ndarray,
    y: np.ndarray,
    refs: list[dict],
    y_name: str = "target",
    y_harmonics: int = 2,
    y_period: float = 365.25,
    y_covariates: np.ndarray | None = None,
    y_seasonality: str = "stationary",
    coinc_tol: float = 1e-9,
    t_origin: float | None = None,
    span: float | None = None,
) -> JointContrastData:
    """Construct `JointContrastData` with independent per-series Stage 1 nuisance spaces.

    Parameters
    ----------
    t_y, y : (N_Y,) arrays
        Target timestamps (days) and observations (e.g., log concentration).
    refs : list of dict
        Each dict must contain:
            - "times": (N_Rp,) array
            - "values": (N_Rp,) array
        and may contain:
            - "name": str (default f"ref_{p}")
            - "role": {"unforced", "shared_forced", "idiosyncratic_forced"} (default "unforced")
            - "harmonics": int (default y_harmonics)
            - "period": float (default y_period)
            - "covariates": optional (N_Rp, q) array
            - "seasonality": str (default y_seasonality)
    """
    if len(refs) < 1:
        raise ValueError("At least one reference series is required for Stage 2")

    ty = np.asarray(t_y, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    if ty.ndim != 1 or yv.ndim != 1 or ty.size != yv.size:
        raise ValueError("t_y and y must be 1D arrays of equal length")

    X0_y = build_nuisance_design(
        ty, harmonics=y_harmonics, period=y_period,
        covariates=y_covariates, seasonality=y_seasonality,
    )
    cs_y = build_contrast_space(X0_y)
    z0_y = cs_y.Q.T @ yv
    target_spec = SeriesSpec(
        name=str(y_name),
        times=ty,
        values=yv,
        cs=cs_y,
        z0=z0_y,
        lag_cache=build_lag_cache(ty),
        role="target",
    )

    ref_specs: list[SeriesSpec] = []
    coinc_list: list[np.ndarray] = []
    offsets = [0]
    for p, rd in enumerate(refs):
        tr = np.asarray(rd["times"], dtype=np.float64)
        rv = np.asarray(rd["values"], dtype=np.float64)
        if tr.ndim != 1 or rv.ndim != 1 or tr.size != rv.size:
            raise ValueError(f"Reference {p} times and values must be 1D of equal length")
        role = rd.get("role", "unforced")
        if role not in ("unforced", "shared_forced", "idiosyncratic_forced"):
            raise ValueError(f"Invalid reference role {role!r}")
        X0_r = build_nuisance_design(
            tr,
            harmonics=int(rd.get("harmonics", y_harmonics)),
            period=float(rd.get("period", y_period)),
            covariates=rd.get("covariates", None),
            seasonality=str(rd.get("seasonality", y_seasonality)),
        )
        cs_r = build_contrast_space(X0_r)
        z0_r = cs_r.Q.T @ rv
        ref_specs.append(
            SeriesSpec(
                name=str(rd.get("name", f"ref_{p}")),
                times=tr,
                values=rv,
                cs=cs_r,
                z0=z0_r,
                lag_cache=build_lag_cache(tr),
                role=role,
            )
        )
        coinc_list.append(coincidence_projection(tr, ty, cs_r, cs_y, tol=coinc_tol))
        offsets.append(offsets[-1] + cs_r.m)

    z0_all = np.concatenate([rs.z0 for rs in ref_specs] + [target_spec.z0]).astype(np.float64)
    m_r_tot = offsets[-1]
    m_y = cs_y.m

    t_min_y = float(np.min(ty))
    t_max_y = float(np.max(ty))
    origin = float(t_origin) if t_origin is not None else t_min_y
    sp = float(span) if span is not None else max(t_max_y - t_min_y, 1.0)

    return JointContrastData(
        target=target_spec,
        refs=tuple(ref_specs),
        z0=z0_all,
        ref_offsets=tuple(offsets),
        m_r_tot=m_r_tot,
        m_y=m_y,
        m_tot=m_r_tot + m_y,
        coinc_ry_list=tuple(coinc_list),
        t_origin=origin,
        span=sp,
    )


def build_joint_signal_matrix(
    data: JointContrastData,
    target_signal: SignalType = "ramp",
    t0: float | None = None,
    gamma_shared: tuple[float, ...] | list[float] | None = None,
    mu_tau: float = 0.0,
    shape_k: float = 2.0,
    ref_signal: SignalType | None = None,
    t0_ref: float | None = None,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Build space-consistent stacked contrast signal matrix S_0(psi) of shape (m_tot, q_theta).

    Column 0 is ALWAYS the primary target estimand:
      - `theta_y` when no reference has role == "shared_forced" (Model 1A or Model 1B-Decoupled),
      - `theta_extra` when at least one reference has role == "shared_forced" (Model 1B-Shared).

    Columns 1..q_theta-1 correspond to forced references (role in {"shared_forced", "idiosyncratic_forced"}):
      - For "idiosyncratic_forced": reference block has Q_{0,Rp}^T s_{Rp}, target block has 0.
      - For "shared_forced": reference block has Q_{0,Rp}^T s_{Rp}, target block has
        gamma_p * Q_{0,Y}^T [H_bar(mu_tau, k) s_{Rp}](t_Y).
    """
    r_sig = target_signal if ref_signal is None else ref_signal
    t0_r = t0 if t0_ref is None else t0_ref

    if target_signal == "step" and t0 is None:
        raise ValueError("t0 must be provided when target_signal == 'step'")

    has_shared = any(rs.role == "shared_forced" for rs in data.refs)
    if has_shared and gamma_shared is None:
        raise ValueError("gamma_shared gains must be supplied when any reference is 'shared_forced'")

    # Column 0: target direct signal
    ty = data.target.times
    if target_signal == "ramp":
        s_y_raw = (ty - data.t_origin) / data.span
    else:
        s_y_raw = (ty >= float(t0)).astype(np.float64)
    col0 = np.zeros(data.m_tot, dtype=np.float64)
    col0[data.m_r_tot :] = data.target.cs.Q.T @ s_y_raw
    cols = [col0]
    names = ["theta_extra" if has_shared else "theta_y"]

    # Forced reference columns
    for p, rs in enumerate(data.refs):
        if rs.role == "unforced":
            continue
        col = np.zeros(data.m_tot, dtype=np.float64)
        sl_p = slice(data.ref_offsets[p], data.ref_offsets[p + 1])
        if r_sig == "ramp":
            s_r_raw = (rs.times - data.t_origin) / data.span
        else:
            if t0_r is None:
                raise ValueError("t0_ref (or t0) must be provided when ref_signal == 'step'")
            s_r_raw = (rs.times >= float(t0_r)).astype(np.float64)
        col[sl_p] = rs.cs.Q.T @ s_r_raw

        if rs.role == "shared_forced":
            assert gamma_shared is not None
            g_p = float(gamma_shared[p])
            if r_sig == "ramp":
                h_sr = apply_transfer_ramp(
                    ty, t_ref=data.t_origin, span=data.span, mu_tau=mu_tau, shape_k=shape_k
                )
            else:
                assert t0_r is not None
                h_sr = apply_transfer_step(ty, t0=float(t0_r), mu_tau=mu_tau, shape_k=shape_k)
            col[data.m_r_tot :] = g_p * (data.target.cs.Q.T @ h_sr)

        cols.append(col)
        names.append(f"theta_{rs.name}")

    S0 = np.column_stack(cols)
    return S0, tuple(names)


@dataclass(frozen=True)
class JointGLSStats:
    """Exact conditional GLS, profile likelihood, and scale-marginalized Student-t summary at fixed nu."""

    theta_hat: np.ndarray  # (q_theta,)
    cov_theta: np.ndarray  # (q_theta, q_theta), scale matrix s^2 * H^{-1}
    se_theta: np.ndarray  # (q_theta,)
    df: int  # m_tot - q_theta
    rss: float
    rss_h0_target: float  # residual sum of squares under H0: theta[0] == 0
    sigma2_mle: float  # rss / m_tot
    sigma2_reml: float  # rss / (m_tot - q_theta)
    logdet_H: float
    loglik_prof: float  # profile Gaussian log-likelihood (sigma^2 profiled at MLE)
    loglik_prof_h0_target: float  # profile log-likelihood under H0: theta[0] == 0
    loglik_marg_flat: float  # exact flat-prior + Jeffreys sigma^2 marginal log-likelihood of nu


def eval_joint_gls_stats(
    cho_res: JointCholeskyResult,
    z0: np.ndarray,
    S0: np.ndarray,
) -> JointGLSStats:
    """Evaluate exact GLS, profile log-likelihood, and flat+Jeffreys marginal log-likelihood.

    Column 0 of `S0` is the primary target estimand (theta_y or theta_extra).
    """
    L = cho_res.L
    m_tot = int(z0.size)
    if S0.ndim == 1:
        S0 = S0[:, None]
    q_theta = int(S0.shape[1])
    if q_theta >= m_tot:
        raise ValueError(f"q_theta ({q_theta}) >= m_tot ({m_tot})")

    # Single triangular solve against [z0, S0]
    RHS = np.column_stack([z0, S0])
    W = linalg.solve_triangular(L, RHS, lower=True, check_finite=False)
    wz = W[:, 0]
    WS = W[:, 1:]

    Q0 = float(wz @ wz)
    H = WS.T @ WS
    H = 0.5 * (H + H.T)
    b = WS.T @ wz

    # Solve H theta_hat = b via Cholesky (with tiny fallback ridge if degenerate)
    try:
        cho_H = linalg.cho_factor(H, lower=True, check_finite=False)
        L_H = np.tril(cho_H[0])
        logdet_H = 2.0 * float(np.sum(np.log(np.diag(L_H))))
        theta_hat = linalg.cho_solve(cho_H, b, check_finite=False)
        H_inv = linalg.cho_solve(cho_H, np.eye(q_theta, dtype=np.float64), check_finite=False)
    except linalg.LinAlgError:
        evals, evecs = linalg.eigh(H)
        evals_safe = np.maximum(evals, 1e-14 * max(float(np.max(evals)), 1.0))
        logdet_H = float(np.sum(np.log(evals_safe)))
        H_inv = (evecs / evals_safe) @ evecs.T
        theta_hat = H_inv @ b

    rss = max(Q0 - float(b @ theta_hat), 1e-300)
    df = m_tot - q_theta
    sigma2_mle = rss / float(m_tot)
    sigma2_reml = rss / float(df)
    cov_theta = sigma2_reml * (0.5 * (H_inv + H_inv.T))
    se_theta = np.sqrt(np.maximum(np.diag(cov_theta), 0.0))

    # H0: theta[0] == 0 (retain columns 1..q_theta-1 if any)
    if q_theta == 1:
        rss_h0 = max(Q0, 1e-300)
    else:
        WS0 = WS[:, 1:]
        H0 = 0.5 * (WS0.T @ WS0 + (WS0.T @ WS0).T)
        b0 = WS0.T @ wz
        try:
            th0 = linalg.solve(H0, b0, assume_a="pos", check_finite=False)
        except linalg.LinAlgError:
            th0 = linalg.lstsq(WS0, wz)[0]
        rss_h0 = max(Q0 - float(b0 @ th0), 1e-300)

    const_prof = -0.5 * m_tot * (1.0 + np.log(2.0 * np.pi))
    loglik_prof = -0.5 * cho_res.logdet - 0.5 * m_tot * np.log(rss / float(m_tot)) + const_prof
    loglik_prof_h0 = -0.5 * cho_res.logdet - 0.5 * m_tot * np.log(rss_h0 / float(m_tot)) + const_prof

    # Exact marginal log-likelihood integrating out theta (flat) & sigma^2 (1/sigma^2):
    # p(z0 | nu) = (2 pi)^(-(m-q)/2) * Gamma((m-q)/2) * 2^((m-q)/2 - 1) * |Sigma_0|^(-1/2) * |H|^(-1/2) * RSS^(-(m-q)/2)
    log_const_marg = (
        special.gammaln(0.5 * df)
        - 0.5 * df * np.log(np.pi)
        - np.log(2.0)
    )
    loglik_marg_flat = (
        log_const_marg
        - 0.5 * cho_res.logdet
        - 0.5 * logdet_H
        - 0.5 * df * np.log(rss)
    )

    return JointGLSStats(
        theta_hat=theta_hat,
        cov_theta=cov_theta,
        se_theta=se_theta,
        df=df,
        rss=rss,
        rss_h0_target=rss_h0,
        sigma2_mle=sigma2_mle,
        sigma2_reml=sigma2_reml,
        logdet_H=logdet_H,
        loglik_prof=loglik_prof,
        loglik_prof_h0_target=loglik_prof_h0,
        loglik_marg_flat=loglik_marg_flat,
    )


@dataclass(frozen=True)
class BatchedStepScanStats:
    """Single-factorization Case B batched step scan across G candidate dates t0 at fixed nu."""

    theta_hat: np.ndarray  # (G,) conditional posterior mean under g-prior (or GLS)
    theta_gls: np.ndarray  # (G,) unshrunk GLS step amplitude
    scale_post: np.ndarray  # (G,) conditional Student-t scale for theta_step
    df: int  # m_tot - q_base
    log_bf10: np.ndarray  # (G,) exact conditional g-prior log BF10(t0 | nu)
    lr_stat: np.ndarray  # (G,) profile LR statistic 2*(ell(t0) - ell_0) at fixed nu
    loglik_h0_marg: float  # exact marginal log-likelihood under M0 (integrating base & sigma^2)


def eval_batched_step_scan(
    cho_res: JointCholeskyResult,
    z0: np.ndarray,
    S0_step_candidates: np.ndarray,
    S0_base: np.ndarray | None = None,
    c_theta: float = 2.0,
    s_ref_sq: float = 1.0,
) -> BatchedStepScanStats:
    """Evaluate all G candidate target step dates in ONE batched triangular solve at fixed nu.

    Generalizes Stage 1 CR5 + Amendment A9 physically anchored g-prior:
        g_eff(t0, nu) = c_theta^2 * s_ref_sq * D_perp(t0, nu),
    where D_perp is the whitened precision of the candidate step orthogonalized against any
    forced-reference baseline columns `S0_base`. Preserves exact common-z0 nesting.
    """
    L = cho_res.L
    m_tot = int(z0.size)
    S_cand = np.asarray(S0_step_candidates, dtype=np.float64)
    if S_cand.ndim == 1:
        S_cand = S_cand[:, None]
    G = int(S_cand.shape[1])

    # Single batched solve for z0, S0_base (if any), and all G candidate steps
    if S0_base is not None and S0_base.size > 0:
        Sb = S0_base[:, None] if S0_base.ndim == 1 else S0_base
        q_base = int(Sb.shape[1])
        RHS = np.column_stack([z0, Sb, S_cand])
        W = linalg.solve_triangular(L, RHS, lower=True, check_finite=False)
        wz = W[:, 0]
        Wb = W[:, 1 : 1 + q_base]
        Wc = W[:, 1 + q_base :]

        # Orthonormalize Wb via thin QR so projection is exact and numerically stable
        Qb, Rb = linalg.qr(Wb, mode="economic", check_finite=False)
        logdet_Hb = 2.0 * float(np.sum(np.log(np.abs(np.diag(Rb)))))
        wz_perp = wz - Qb @ (Qb.T @ wz)
        Wc_perp = Wc - Qb @ (Qb.T @ Wc)
    else:
        q_base = 0
        logdet_Hb = 0.0
        RHS = np.column_stack([z0, S_cand])
        W = linalg.solve_triangular(L, RHS, lower=True, check_finite=False)
        wz_perp = W[:, 0]
        Wc_perp = W[:, 1:]

    df0 = m_tot - q_base
    Q0 = max(float(wz_perp @ wz_perp), 1e-300)

    # Vectorized over all G candidate dates
    D = np.maximum(np.sum(Wc_perp * Wc_perp, axis=0), 1e-300)  # (G,)
    B = wz_perp @ Wc_perp  # (G,)
    theta_gls = B / D
    R2 = np.clip((B * B) / (D * Q0), 0.0, 1.0 - 1e-15)

    # Physically anchored g-prior: theta_step | sigma^2 ~ N(0, g_eff * sigma^2 / D)
    # where g_eff = c_theta^2 * s_ref_sq * D  => prior variance is c_theta^2 * s_ref_sq * sigma^2
    g_eff = np.maximum((float(c_theta) ** 2) * float(s_ref_sq) * D, 1e-12)
    shrink = g_eff / (1.0 + g_eff)

    # Exact Zellner g-prior Bayes factor under Jeffreys sigma^2 prior (and flat base):
    # BF10 = (1 + g)^(-1/2) * (1 - shrink * R2)^(-df0 / 2)
    log_bf10 = -0.5 * np.log1p(g_eff) - 0.5 * df0 * np.log(np.maximum(1.0 - shrink * R2, 1e-300))

    theta_hat = shrink * theta_gls
    rss_g = Q0 * np.maximum(1.0 - shrink * R2, 1e-300)
    scale_post = np.sqrt((rss_g / float(df0)) * (shrink / D))

    # Exact conditional profile LR at fixed nu
    lr_stat = -float(m_tot) * np.log(np.maximum(1.0 - R2, 1e-300))

    log_const_h0 = special.gammaln(0.5 * df0) - 0.5 * df0 * np.log(np.pi) - np.log(2.0)
    loglik_h0_marg = log_const_h0 - 0.5 * cho_res.logdet - 0.5 * logdet_Hb - 0.5 * df0 * np.log(Q0)

    return BatchedStepScanStats(
        theta_hat=theta_hat,
        theta_gls=theta_gls,
        scale_post=scale_post,
        df=df0,
        log_bf10=log_bf10,
        lr_stat=lr_stat,
        loglik_h0_marg=loglik_h0_marg,
    )


def compute_joint_fisher_information(
    theta: np.ndarray,
    nu_vec: np.ndarray,
    sigma2: float,
    build_cov_and_signal: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
    rel_step: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact Slepian-Bangs full joint Fisher information over phi = (theta, nu, log sigma^2).

    Explicitly captures the non-zero mean-covariance cross-block I_{theta, nu} whenever
    nu components (such as transfer gain gamma or lag mu_tau) enter the mean matrix S_0(nu).

    Parameters
    ----------
    theta : (q_theta,) array
        Mean parameter vector at which to evaluate I_full.
    nu_vec : (d_nu,) array
        Covariance and transfer parameter vector (unconstrained or natural).
    sigma2 : float
        Overall scale sigma_VY^2 > 0.
    build_cov_and_signal : callable(nu_vec) -> (Sigma0_dimless, S0)
        Returns dimensionless joint covariance Sigma0_tilde and signal matrix S0(nu).
    rel_step : float
        Central finite-difference step for dSigma0/dnu_j and dS0/dnu_j.

    Returns
    -------
    I_full : (q_theta + d_nu + 1, q_theta + d_nu + 1) ndarray
        Exact symmetric positive semi-definite Fisher information matrix in ordering
        [theta (q_theta), nu (d_nu), log_sigma2 (1)].
    cov_asymp : ndarray
        Pseudo-inverse / inverse of I_full (asymptotic covariance matrix).
    """
    th = np.asarray(theta, dtype=np.float64)
    nu = np.asarray(nu_vec, dtype=np.float64)
    s2 = float(sigma2)
    q = th.size
    d = nu.size

    Sigma0, S0 = build_cov_and_signal(nu)
    m = Sigma0.shape[0]
    Sigma0 = 0.5 * (Sigma0 + Sigma0.T)
    cho = linalg.cho_factor(Sigma0, lower=True, check_finite=False)
    L = np.tril(cho[0])

    # Whitened signal columns: WS = L^{-1} S0
    WS = linalg.solve_triangular(L, S0, lower=True, check_finite=False)

    # Central-difference derivatives of Sigma0 and mu0 = S0 @ theta w.r.t. each nu_j
    dmu_w = np.zeros((m, d), dtype=np.float64)  # L^{-1} (dmu/dnu_j)
    A_list: list[np.ndarray] = []  # L^{-1} (dSigma0/dnu_j) L^{-T} (symmetric)
    tr_A = np.zeros(d, dtype=np.float64)

    for j in range(d):
        h = rel_step * max(abs(float(nu[j])), 1.0)
        nu_p = nu.copy()
        nu_m = nu.copy()
        nu_p[j] += h
        nu_m[j] -= h
        Sig_p, S_p = build_cov_and_signal(nu_p)
        Sig_m, S_m = build_cov_and_signal(nu_m)

        dSig = (Sig_p - Sig_m) / (2.0 * h)
        dSig = 0.5 * (dSig + dSig.T)
        dmu = ((S_p - S_m) / (2.0 * h)) @ th

        dmu_w[:, j] = linalg.solve_triangular(L, dmu, lower=True, check_finite=False)
        # Compute A_j = L^{-1} dSig L^{-T}
        tmp = linalg.solve_triangular(L, dSig, lower=True, check_finite=False)
        A_j = linalg.solve_triangular(L, tmp.T, lower=True, check_finite=False).T
        A_j = 0.5 * (A_j + A_j.T)
        A_list.append(A_j)
        tr_A[j] = float(np.trace(A_j))

    p_tot = q + d + 1
    I_full = np.zeros((p_tot, p_tot), dtype=np.float64)

    # Block (theta, theta)
    I_full[:q, :q] = (WS.T @ WS) / s2

    # Cross-block (theta, nu) -- NON-ZERO when gamma / mu_tau enters S0!
    I_th_nu = (WS.T @ dmu_w) / s2
    I_full[:q, q : q + d] = I_th_nu
    I_full[q : q + d, :q] = I_th_nu.T

    # Block (nu, nu)
    I_nu_mean = (dmu_w.T @ dmu_w) / s2
    I_nu_cov = np.zeros((d, d), dtype=np.float64)
    for j in range(d):
        Aj = A_list[j]
        I_nu_cov[j, j] = 0.5 * float(np.sum(Aj * Aj))
        for k in range(j + 1, d):
            val = 0.5 * float(np.sum(Aj * A_list[k]))
            I_nu_cov[j, k] = val
            I_nu_cov[k, j] = val
    I_full[q : q + d, q : q + d] = I_nu_mean + I_nu_cov

    # log(sigma^2) row/col: d(sigma^2 Sigma0)/d(log sigma^2) = sigma^2 Sigma0 => A_s = I_m
    I_full[q + d, q + d] = 0.5 * float(m)
    I_full[q : q + d, q + d] = 0.5 * tr_A
    I_full[q + d, q : q + d] = 0.5 * tr_A

    I_full = 0.5 * (I_full + I_full.T)
    evals, evecs = linalg.eigh(I_full)
    thresh = 1e-10 * max(float(np.max(evals)), 1.0)
    inv_evals = np.where(evals > thresh, 1.0 / np.maximum(evals, thresh), 0.0)
    cov_asymp = (evecs * inv_evals[None, :]) @ evecs.T
    cov_asymp = 0.5 * (cov_asymp + cov_asymp.T)
    return I_full, cov_asymp
