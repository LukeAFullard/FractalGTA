"""Intrinsic REML contrast projections, compact WY Householder projection, dpocon-audited Cholesky solver, and joint optimization."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy import linalg, optimize

from .variograms import (
    DEFAULT_EPS_ALPHA,
    DEFAULT_MIN_ALPHA,
    alpha_f_from_eta,
    alpha_f_lower_bound,
    boxcox_variogram,
    log_prior_zeta_beta,
    nugget_rho_from_zeta,
)


@dataclass(frozen=True)
class ContrastSpace:
    """Orthonormal contrast space Q orthogonal to design matrix X (Q^T X = 0).

    Also stores the exact compact Householder WY representation Q_full = I - Y T Y^T
    (with Q = Q_full[:, rank:]) so V_tilde = -Q^T Gamma Q is computed in O(rank * N^2)
    pure BLAS-3 flops (~10-15x faster than dense Q^T Gamma Q at N ~ 1400; Amendment A13).
    """

    X: np.ndarray
    Q: np.ndarray
    rank: int
    m: int  # N - rank
    wy_Y: np.ndarray | None = None
    wy_T: np.ndarray | None = None
    wy_Y2: np.ndarray | None = None


@dataclass(frozen=True)
class CholeskySolveResult:
    """Result of factorizing projected intrinsic covariance V_tilde = Q^T (-Gamma + rho I) Q."""

    cho_factor: tuple[np.ndarray, bool]
    logdet: float
    jitter_used: float
    jitter_flagged: bool
    cond_pocon: float
    rcond: float
    ill_conditioned: bool


def extract_cholesky_lower(cho_factor: tuple[np.ndarray, bool]) -> np.ndarray:
    """Safely extract the lower-triangular Cholesky factor L (zeroing unspecified upper triangle)."""
    mat, is_lower = cho_factor
    if is_lower:
        return np.tril(mat)
    return np.tril(mat.T)


def build_nuisance_design(
    times: np.ndarray,
    harmonics: int = 2,
    period: float = 365.25,
    covariates: np.ndarray | None = None,
    seasonality: str = "stationary",
) -> np.ndarray:
    """Build nuisance design X_0 = [1, harmonics, modulated harmonics (optional), covariates].

    Parameters
    ----------
    seasonality : {"none", "stationary", "modulated"}
        - "none": intercept only (ignores `harmonics`).
        - "stationary" (default): adds cos/sin(2 pi k t / P) for k = 1..harmonics.
        - "modulated" (Amendment A16): also adds linearly drifting amplitudes/phases
          t_c * cos(2 pi k t / P) and t_c * sin(2 pi k t / P), where t_c = (t - mean(t)) / span.
    covariates : (N,) or (N, q) array, optional
        Known regressors evaluated at the sample times (Amendments A6/A16, e.g. `flow_covariates`).
    """
    if seasonality not in ("none", "stationary", "modulated"):
        raise ValueError(
            f"seasonality must be 'none', 'stationary', or 'modulated', got {seasonality!r}"
        )
    t = np.asarray(times, dtype=np.float64)
    cols = [np.ones_like(t)]
    eff_harmonics = 0 if seasonality == "none" else int(harmonics)
    if eff_harmonics > 0:
        for k in range(1, eff_harmonics + 1):
            ang = 2.0 * np.pi * k * t / period
            cols.append(np.cos(ang))
            cols.append(np.sin(ang))
        if seasonality == "modulated":
            t_span = max(float(np.max(t) - np.min(t)), 1.0)
            t_c = (t - float(np.mean(t))) / t_span
            for k in range(1, eff_harmonics + 1):
                ang = 2.0 * np.pi * k * t / period
                cols.append(t_c * np.cos(ang))
                cols.append(t_c * np.sin(ang))
    X = np.column_stack(cols)
    if covariates is not None:
        C = np.asarray(covariates, dtype=np.float64)
        if C.ndim == 1:
            C = C[:, None]
        if C.ndim != 2 or C.shape[0] != t.shape[0]:
            raise ValueError(
                f"covariates must have shape (N,) or (N, q) with N={t.shape[0]}; got {C.shape}"
            )
        if not np.all(np.isfinite(C)):
            raise ValueError("covariates contain non-finite values (log of zero flow?)")
        X = np.column_stack([X, C])
    return X


def build_contrast_space(X: np.ndarray, rcond: float = 1e-12) -> ContrastSpace:
    """Construct orthonormal null-space basis Q of X^T via pivoted QR plus compact WY factors.

    Stores exact Householder compact WY representation Q_full = I - Y T Y^T (Amendment A13) so
    Q^T Gamma Q is computed in O(rank * N^2) flops instead of O(N^3).
    """
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim == 1:
        X_arr = X_arr[:, None]
    n, _ = X_arr.shape
    svals = linalg.svdvals(X_arr)
    rank = int(np.sum(svals > rcond * svals[0])) if svals.size > 0 else 0
    if rank >= n:
        raise ValueError(f"Design matrix rank ({rank}) >= sample size ({n})")

    (qr_h, tau), _, _ = linalg.qr(X_arr, mode="raw", pivoting=True)
    # Build compact WY representation Q_full = I - Y T Y^T using the first `rank` reflectors
    Y = np.tril(qr_h[:, :rank], k=-1).astype(np.float64, copy=True)
    Y[np.arange(rank), np.arange(rank)] = 1.0
    T = np.zeros((rank, rank), dtype=np.float64)
    for j in range(rank):
        T[j, j] = float(tau[j])
        if j > 0:
            T[:j, j] = -float(tau[j]) * (T[:j, :j] @ (Y[:, :j].T @ Y[:, j]))
    Y_c = np.ascontiguousarray(Y)
    T_c = np.ascontiguousarray(T)
    Y2_c = np.ascontiguousarray(Y_c[rank:, :])

    # Explicit Q = Q_full[:, rank:] = [0; I_m] - Y @ (T @ Y2^T) in O(rank * N * m)
    Q = -(Y_c @ (T_c @ Y2_c.T))
    Q[rank + np.arange(n - rank), np.arange(n - rank)] += 1.0
    return ContrastSpace(X=X_arr, Q=Q, rank=rank, m=n - rank, wy_Y=Y_c, wy_T=T_c, wy_Y2=Y2_c)


def project_intrinsic_variogram(
    Gamma: np.ndarray,
    Q_or_cs: np.ndarray | ContrastSpace,
) -> np.ndarray:
    """Compute symmetric V = -Q^T Gamma Q using O(rank * N^2) compact Householder WY when available."""
    if isinstance(Q_or_cs, ContrastSpace) and Q_or_cs.wy_Y is not None:
        r = Q_or_cs.rank
        Y = Q_or_cs.wy_Y
        T = Q_or_cs.wy_T
        Y2 = Q_or_cs.wy_Y2
        assert T is not None and Y2 is not None
        # Exact identity for Q_full = I - Y T Y^T:
        #   -Q^T Gamma Q = S + S^T - Gamma[r:, r:],  S = U Y2^T,  U = (Gamma Y)[r:] T - 0.5 Y2 (T^T Y^T Gamma Y T)
        W = Gamma @ Y
        M = Y.T @ W
        A2 = W[r:, :] @ T
        C = T.T @ (M @ T)
        U = A2 - 0.5 * (Y2 @ C)
        S = U @ Y2.T
        V = S + S.T
        V -= Gamma[r:, r:]
        return V

    Q = Q_or_cs.Q if isinstance(Q_or_cs, ContrastSpace) else Q_or_cs
    V = -(Q.T @ (Gamma @ Q))
    return 0.5 * (V + V.T)


def factorize_intrinsic_cov(
    lag_matrix: np.ndarray,
    Q: np.ndarray | ContrastSpace,
    beta: float,
    alpha_f: float,
    zeta: float,
    tau0: float = 1.0,
    delta_ref: float = 30.0,
    cond_limit: float = 1e10,
    jitter_ladder: tuple[float, ...] = (0.0, 1e-10, 1e-8, 1e-6),
    audit_cond: bool = True,
) -> CholeskySolveResult:
    """Build V_tilde = Q^T (-Gamma + rho I) Q, factorize, and optionally audit via LAPACK dpocon.

    Pass a `ContrastSpace` for `Q` to use the exact O(rank * N^2) compact Householder WY projection
    (Amendment A13 / CR14). Passing a raw ndarray `Q` remains supported for backward compatibility.

    Fallback jitter is scaled to min(rho, min_diag(V)) rather than trace(V)/m so jitter never
    dominates the nugget rho. Any nonzero jitter is explicitly flagged in the returned result.
    """
    Gamma = boxcox_variogram(lag_matrix, beta=beta, alpha_f=alpha_f, tau0=tau0)
    rho = nugget_rho_from_zeta(zeta, beta=beta, alpha_f=alpha_f, tau0=tau0, delta_ref=delta_ref)
    V = project_intrinsic_variogram(Gamma, Q)
    m = V.shape[0]
    V[np.diag_indices(m)] += rho

    min_diag = float(np.min(np.diag(V)))
    if rho > 0.0 and min_diag > 0.0:
        jitter_base = max(min(rho, min_diag), 1e-15)
    elif rho > 0.0:
        jitter_base = max(rho, 1e-15)
    else:
        jitter_base = max(abs(min_diag), 1e-15)

    for mult in jitter_ladder:
        jitter = mult * jitter_base
        if jitter > 0.0:
            V_try = V.copy()
            V_try[np.diag_indices(m)] += jitter
        else:
            # Avoid extra full-matrix copy when jitter == 0 and no dpocon norm needed afterwards
            V_try = V.copy() if audit_cond else V
        try:
            c_and_lower = linalg.cho_factor(V_try, lower=True, check_finite=False, overwrite_a=not audit_cond)
            L_mat = c_and_lower[0]
            diag_L = np.diag(L_mat)
            logdet = 2.0 * float(np.sum(np.log(diag_L)))

            if audit_cond:
                anorm = float(linalg.norm(V_try, ord=1))
                # SciPy's LAPACK wrapper signature is dpocon(a, anorm, [uplo]); there is no `lower` kwarg.
                rcond_val, info = linalg.lapack.dpocon(L_mat, anorm, uplo="L")
                rcond_f = float(rcond_val) if info == 0 else 0.0
                cond_pocon = (1.0 / rcond_f) if (info == 0 and rcond_f > 0.0) else float(np.inf)
                ill_cond = bool((not np.isfinite(cond_pocon)) or (cond_pocon > cond_limit))
            else:
                rcond_f = float(np.nan)
                cond_pocon = float(np.nan)
                ill_cond = False

            return CholeskySolveResult(
                cho_factor=c_and_lower,
                logdet=logdet,
                jitter_used=float(jitter),
                jitter_flagged=bool(jitter > 0.0),
                cond_pocon=cond_pocon,
                rcond=rcond_f,
                ill_conditioned=ill_cond,
            )
        except linalg.LinAlgError:
            if not audit_cond and jitter == 0.0:
                # V was overwritten in-place on failed factor; rebuild once before jitter retry
                V = project_intrinsic_variogram(Gamma, Q)
                V[np.diag_indices(m)] += rho
            continue

    raise linalg.LinAlgError(
        f"Cholesky failed across jitter ladder at beta={beta:.3f}, alpha_f={alpha_f:.3f}, zeta={zeta:.3f}"
    )


def eval_signal_given_factorization(
    chol: CholeskySolveResult,
    V0_inv_z0: np.ndarray,
    rss0: float,
    m0: int,
    s0_tilde: np.ndarray,
) -> dict[str, float]:
    """Evaluate exact signal statistics reusing an already-factored V0 Cholesky decomposition."""
    s_norm2 = float(s0_tilde @ s0_tilde)
    if s_norm2 <= 1e-24:
        raise ValueError("Signal vector s lies inside the nuisance column space X_0")
    V0_inv_s0 = linalg.cho_solve(chol.cho_factor, s0_tilde, check_finite=False)
    D = float(s0_tilde @ V0_inv_s0)
    theta_hat = float((s0_tilde @ V0_inv_z0) / D)
    rss1 = max(rss0 - (theta_hat * theta_hat) * D, 1e-30 * rss0)
    r2 = float(np.clip(((theta_hat * theta_hat) * D) / rss0, 0.0, 1.0 - 1e-15))

    m1 = m0 - 1
    logdet1 = chol.logdet + np.log(D) - np.log(s_norm2)
    loglik_reml_m1 = -0.5 * logdet1 - 0.5 * m1 * np.log(rss1)
    loglik_z0_m1 = -0.5 * chol.logdet - 0.5 * m0 * np.log(rss1 / m0)

    return {
        "D": D,
        "theta_hat": theta_hat,
        "rss1": rss1,
        "r2": r2,
        "se_cond": float(np.sqrt(rss1 / (m1 * D))),
        "logdet1": float(logdet1),
        "loglik_reml_m1": float(loglik_reml_m1),
        "loglik_z0_m1": float(loglik_z0_m1),
    }


def eval_common_z0_stats(
    lag_matrix: np.ndarray,
    Q0: np.ndarray | ContrastSpace,
    z0: np.ndarray,
    s0_tilde: np.ndarray | None,
    beta: float,
    alpha_f: float,
    zeta: float,
    tau0: float = 1.0,
    delta_ref: float = 30.0,
    cond_limit: float = 1e10,
    audit_cond: bool = True,
) -> dict[str, float]:
    """Evaluate exact quadratic forms and log-likelihoods on the common contrast vector z0.

    Uses the exact determinant identity:
        log|V_1| = log|V_0| + log(s0^T V_0^-1 s0) - log(||s0||_2^2)
    so only ONE Cholesky factorization on V_0 is required per (beta, alpha_f, zeta).
    """
    m0 = z0.shape[0]
    chol = factorize_intrinsic_cov(
        lag_matrix,
        Q0,
        beta=beta,
        alpha_f=alpha_f,
        zeta=zeta,
        tau0=tau0,
        delta_ref=delta_ref,
        cond_limit=cond_limit,
        audit_cond=audit_cond,
    )
    V0_inv_z0 = linalg.cho_solve(chol.cho_factor, z0, check_finite=False)
    rss0 = float(z0 @ V0_inv_z0)
    if rss0 <= 0.0:
        raise ValueError("Non-positive RSS0 encountered")

    loglik_z0_m0 = -0.5 * chol.logdet - 0.5 * m0 * np.log(rss0 / m0)

    out: dict[str, float] = {
        "logdet0": chol.logdet,
        "rss0": rss0,
        "loglik_z0_m0": float(loglik_z0_m0),
        "jitter": chol.jitter_used,
        "jitter_flagged": float(chol.jitter_flagged),
        "cond_pocon": chol.cond_pocon,
        "rcond": chol.rcond,
        "ill_conditioned": float(chol.ill_conditioned),
    }

    if s0_tilde is not None:
        out.update(eval_signal_given_factorization(chol, V0_inv_z0, rss0, m0, s0_tilde))
    return out


def profile_alpha_f(
    lag_matrix: np.ndarray,
    Q0: np.ndarray | ContrastSpace,
    z0: np.ndarray,
    s0_tilde: np.ndarray | None,
    beta: float,
    zeta: float,
    objective: str | None = None,
    tau0: float = 1.0,
    delta_ref: float = 30.0,
    fixed_alpha_f: float | None = None,
    min_alpha: float = DEFAULT_MIN_ALPHA,
    eps_alpha: float = DEFAULT_EPS_ALPHA,
    audit_cond: bool = True,
) -> tuple[float, dict[str, float]]:
    """Profile short-scale roughness alpha_f over [alpha_lo(beta), 2.0].

    Note: Mode A Bayesian routines integrate alpha_f jointly/via GL rather than calling this.
    This utility is retained for diagnostics and sensitivity benchmarks.
    """
    if objective is None:
        objective = "z0_m0" if s0_tilde is None else "reml_m1"
    if s0_tilde is None and objective != "z0_m0":
        raise ValueError(f"objective='{objective}' requires a non-None s0_tilde")

    key_map = {
        "reml_m1": "loglik_reml_m1",
        "z0_m0": "loglik_z0_m0",
        "z0_m1": "loglik_z0_m1",
    }
    if objective not in key_map:
        raise ValueError(f"Unknown objective '{objective}'; expected one of {tuple(key_map)}")
    key = key_map[objective]

    lo = alpha_f_lower_bound(beta, min_alpha=min_alpha, eps=eps_alpha)
    hi = 2.0
    if fixed_alpha_f is not None:
        af = float(np.clip(fixed_alpha_f, lo, hi))
        return af, eval_common_z0_stats(
            lag_matrix, Q0, z0, s0_tilde, beta, af, zeta, tau0=tau0, delta_ref=delta_ref, audit_cond=audit_cond
        )

    if hi - lo < 1e-3:
        af = 0.5 * (lo + hi)
        return af, eval_common_z0_stats(
            lag_matrix, Q0, z0, s0_tilde, beta, af, zeta, tau0=tau0, delta_ref=delta_ref, audit_cond=audit_cond
        )

    def neg_obj(af: float) -> float:
        st = eval_common_z0_stats(
            lag_matrix, Q0, z0, s0_tilde, beta, af, zeta, tau0=tau0, delta_ref=delta_ref, audit_cond=False
        )
        return -st[key]

    res = optimize.minimize_scalar(neg_obj, bounds=(lo, hi), method="bounded", options={"xatol": 1e-2})
    af_opt = float(res.x)
    st_opt = eval_common_z0_stats(
        lag_matrix, Q0, z0, s0_tilde, beta, af_opt, zeta, tau0=tau0, delta_ref=delta_ref, audit_cond=audit_cond
    )
    return af_opt, st_opt


def fit_joint_z0_mle(
    lag_matrix: np.ndarray,
    Q0: np.ndarray | ContrastSpace,
    z0: np.ndarray,
    s0_tilde: np.ndarray | None,
    objective: str | None = None,
    tau0: float = 1.0,
    delta_ref: float = 30.0,
    beta_bounds: tuple[float, float] = (0.02, 2.90),
    zeta_bounds: tuple[float, float] = (-11.5, 11.5),
    eta_bounds: tuple[float, float] = (-8.0, 8.0),
    fixed_alpha_f: float | None = None,
    starts: list[tuple[float, float, float]] | None = None,
    add_zeta_prior: tuple[float, float] | None = None,
    min_alpha: float = DEFAULT_MIN_ALPHA,
    eps_alpha: float = DEFAULT_EPS_ALPHA,
    audit_cond: bool = True,
) -> dict[str, object]:
    """Joint multi-start optimization over (beta, zeta, eta) without nested Brent calls.

    Maps eta in R -> alpha_f = alpha_lo(beta) + (2 - alpha_lo(beta)) * expit(eta).
    Audits conditioning via dpocon at each converged candidate optimum (not every line-search step).
    """
    if objective is None:
        objective = "z0_m0" if s0_tilde is None else "z0_m1"
    if s0_tilde is None and objective != "z0_m0":
        raise ValueError(f"objective='{objective}' requires a non-None s0_tilde")

    key_map = {
        "reml_m1": "loglik_reml_m1",
        "z0_m0": "loglik_z0_m0",
        "z0_m1": "loglik_z0_m1",
    }
    if objective not in key_map:
        raise ValueError(f"Unknown objective '{objective}'")
    key = key_map[objective]

    if starts is None:
        starts = [
            (0.6, -2.5, 0.0),
            (1.2, -2.5, 0.0),
            (1.9, -4.0, 0.0),
        ]

    n_jittered = 0
    n_ill_cond = 0

    def eval_point(
        b: float, zt: float, et: float, do_audit: bool = False
    ) -> tuple[float, float, dict[str, float]]:
        nonlocal n_jittered, n_ill_cond
        lo = alpha_f_lower_bound(b, min_alpha=min_alpha, eps=eps_alpha)
        if fixed_alpha_f is not None:
            af = float(np.clip(fixed_alpha_f, lo, 2.0))
        else:
            af = alpha_f_from_eta(et, b, min_alpha=min_alpha, eps=eps_alpha)
        st = eval_common_z0_stats(
            lag_matrix,
            Q0,
            z0,
            s0_tilde,
            b,
            af,
            zt,
            tau0=tau0,
            delta_ref=delta_ref,
            audit_cond=do_audit,
        )
        if st["jitter_flagged"] > 0.5:
            n_jittered += 1
        if do_audit and st["ill_conditioned"] > 0.5:
            n_ill_cond += 1
        val = float(st[key])
        if add_zeta_prior is not None:
            val += log_prior_zeta_beta(zt, a_f=add_zeta_prior[0], b_f=add_zeta_prior[1])
        return val, af, st

    best_val = -np.inf
    best_params: tuple[float, float, float] = starts[0]
    best_af = 1.0
    best_stats: dict[str, float] = {}
    any_success = False

    if fixed_alpha_f is not None:
        bounds2 = [beta_bounds, zeta_bounds]

        def neg_obj2(p: np.ndarray) -> float:
            val, _, _ = eval_point(float(p[0]), float(p[1]), 0.0, do_audit=False)
            return -val

        for b0, z0_init, _ in starts:
            x0 = np.array(
                [np.clip(b0, *beta_bounds), np.clip(z0_init, *zeta_bounds)], dtype=np.float64
            )
            res = optimize.minimize(neg_obj2, x0=x0, method="L-BFGS-B", bounds=bounds2)
            val, af, st = eval_point(float(res.x[0]), float(res.x[1]), 0.0, do_audit=audit_cond)
            any_success = any_success or bool(res.success)
            if val > best_val:
                best_val = val
                best_params = (float(res.x[0]), float(res.x[1]), 0.0)
                best_af = af
                best_stats = st
    else:
        bounds3 = [beta_bounds, zeta_bounds, eta_bounds]

        def neg_obj3(p: np.ndarray) -> float:
            val, _, _ = eval_point(float(p[0]), float(p[1]), float(p[2]), do_audit=False)
            return -val

        for b0, z0_init, e0 in starts:
            x0 = np.array(
                [
                    np.clip(b0, *beta_bounds),
                    np.clip(z0_init, *zeta_bounds),
                    np.clip(e0, *eta_bounds),
                ],
                dtype=np.float64,
            )
            res = optimize.minimize(neg_obj3, x0=x0, method="L-BFGS-B", bounds=bounds3)
            val, af, st = eval_point(
                float(res.x[0]), float(res.x[1]), float(res.x[2]), do_audit=audit_cond
            )
            any_success = any_success or bool(res.success)
            if val > best_val:
                best_val = val
                best_params = (float(res.x[0]), float(res.x[1]), float(res.x[2]))
                best_af = af
                best_stats = st

    return {
        "beta": best_params[0],
        "zeta": best_params[1],
        "eta": best_params[2],
        "alpha_f": best_af,
        "loglik": float(best_val),
        "stats": best_stats,
        "success": any_success,
        "n_jittered": n_jittered,
        "n_ill_conditioned": n_ill_cond,
    }
