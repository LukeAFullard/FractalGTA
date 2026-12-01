"""Adaptive 3D integration utilities for FGTA Stage 1 (v5.3: A13 rotated-IS + Simpson/GL reference).

Provides:
- Non-overlapping composite Simpson panels (gold-standard reference integrator).
- Exact logit/expit domain bijections with Jacobians onto (beta, zeta, alpha_f) in D_CND.
- 3D finite-difference Hessian + defensive multivariate Student-t (nu=4) Sobol QMC mixture
  importance sampler (`rotated_is`) with Pareto-k (Zhang & Stephens 2009 / Vehtari et al. 2024)
  and ESS diagnostics.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy import linalg, special, stats
from scipy.stats import qmc

from .variograms import (
    DEFAULT_EPS_ALPHA,
    DEFAULT_MIN_ALPHA,
    alpha_f_from_eta,
    alpha_f_lower_bound,
    eta_from_alpha_f,
)


def composite_simpson_1d(panels: list[tuple[float, float, int]]) -> tuple[np.ndarray, np.ndarray]:
    """Build non-overlapping composite Simpson nodes and weights.

    Each panel is (a, b, n_subintervals) with n_subintervals even (odd node count).
    Shared panel boundary weights are summed cleanly with zero double counting.
    """
    nodes_list: list[float] = []
    weights_list: list[float] = []
    for idx, (a, b, n_sub) in enumerate(panels):
        if b <= a:
            continue
        if n_sub < 2 or n_sub % 2 != 0:
            raise ValueError(f"Panel subinterval count must be even >= 2, got {n_sub}")
        x = np.linspace(a, b, n_sub + 1)
        h = (b - a) / n_sub
        w = np.full(n_sub + 1, 2.0, dtype=np.float64)
        w[0] = 1.0
        w[-1] = 1.0
        w[1:-1:2] = 4.0
        w *= h / 3.0
        if idx > 0 and nodes_list and np.isclose(nodes_list[-1], x[0], rtol=0.0, atol=1e-12):
            weights_list[-1] += float(w[0])
            nodes_list.extend(x[1:].tolist())
            weights_list.extend(w[1:].tolist())
        else:
            nodes_list.extend(x.tolist())
            weights_list.extend(w.tolist())
    return np.asarray(nodes_list, dtype=np.float64), np.asarray(weights_list, dtype=np.float64)


def make_adaptive_panels(
    lo: float,
    hi: float,
    mode: float,
    half_width: float,
    n_coarse_side: int = 6,
    n_dense: int = 12,
    required_breaks: tuple[float, ...] = (),
    extra_modes: tuple[tuple[float, float], ...] = (),
) -> list[tuple[float, float, int]]:
    """Construct non-overlapping composite Simpson panels with forced breaks and multi-mode support.

    Supports one-sided panels when `mode` sits near `lo` or `hi`, mandatory interior corner breaks
    (e.g., beta = 1.70), and secondary modes via `extra_modes = ((mode2, hw2), ...)`.
    """
    span = hi - lo
    if span <= 0.0:
        raise ValueError(f"Invalid panel bounds ({lo}, {hi})")
    tol = 1e-3 * span

    dense_intervals: list[tuple[float, float]] = [
        (max(lo, mode - half_width), min(hi, mode + half_width))
    ]
    for m2, hw2 in extra_modes:
        dense_intervals.append((max(lo, m2 - hw2), min(hi, m2 + hw2)))

    raw_breaks: list[float] = [lo, hi]
    for a, b in dense_intervals:
        raw_breaks.extend([a, b])
    for rb in required_breaks:
        if lo + tol < rb < hi - tol:
            raw_breaks.append(float(rb))

    raw_breaks.sort()
    breaks: list[float] = [raw_breaks[0]]
    for pt in raw_breaks[1:]:
        if pt - breaks[-1] > tol:
            breaks.append(pt)
    if breaks[-1] < hi:
        if hi - breaks[-1] <= tol and len(breaks) > 1:
            breaks[-1] = hi
        else:
            breaks.append(hi)

    panels: list[tuple[float, float, int]] = []
    for a, b in zip(breaks[:-1], breaks[1:]):
        mid = 0.5 * (a + b)
        in_dense = any(da - 1e-12 <= mid <= db + 1e-12 for da, db in dense_intervals)
        n_sub = n_dense if in_dense else n_coarse_side
        n_sub = max(2, int(n_sub))
        if n_sub % 2 != 0:
            n_sub += 1
        panels.append((float(a), float(b), n_sub))
    return panels


def _log_sigmoid_deriv(u: float) -> float:
    """Log derivative of expit(u): log(expit(u) * (1 - expit(u)))."""
    return float(-np.logaddexp(0.0, -u) - np.logaddexp(0.0, u))


def u_to_params(
    u: np.ndarray,
    beta_bounds: tuple[float, float],
    zeta_bounds: tuple[float, float],
    fixed_alpha_f: float | None = None,
    min_alpha: float = DEFAULT_MIN_ALPHA,
    eps_alpha: float = DEFAULT_EPS_ALPHA,
) -> tuple[float, float, float, float]:
    """Map unconstrained u -> (beta, zeta, alpha_f, log_prior_plus_jacobian_excl_zeta_prior).

    Because beta ~ Uniform(beta_lo, beta_hi) and alpha_f | beta ~ Uniform(alpha_lo(beta), 2),
    their uniform prior densities cancel the box-width Jacobian factors identically.
    The returned `log_jac` includes:
      - log(d beta / d u_beta) - log(beta_hi - beta_lo)  [= log_sigmoid_deriv(u_beta)]
      - log(d zeta / d u_zeta)                            [= log(zeta_hi - zeta_lo) + log_sigmoid_deriv(u_zeta)]
      - log(d alpha_f / d eta) - log(2 - alpha_lo(beta)) [= log_sigmoid_deriv(eta)] (if free alpha_f)
    So adding `loglik + log_prior_zeta_beta(zeta, a_f, b_f) + log_jac` gives the exact
    unnormalized target log-density in u-space (up to a parameter-independent constant).
    """
    u_b = float(np.clip(u[0], -16.0, 16.0))
    u_z = float(np.clip(u[1], -16.0, 16.0))
    b_lo, b_hi = beta_bounds
    z_lo, z_hi = zeta_bounds
    beta = float(b_lo + (b_hi - b_lo) * special.expit(u_b))
    zeta = float(z_lo + (z_hi - z_lo) * special.expit(u_z))

    log_jac = _log_sigmoid_deriv(u_b) + float(np.log(z_hi - z_lo)) + _log_sigmoid_deriv(u_z)
    if fixed_alpha_f is not None:
        lo_af = alpha_f_lower_bound(beta, min_alpha=min_alpha, eps=eps_alpha)
        af = float(np.clip(fixed_alpha_f, lo_af, 2.0))
    else:
        eta = float(np.clip(u[2], -16.0, 16.0))
        af = alpha_f_from_eta(eta, beta, min_alpha=min_alpha, eps=eps_alpha)
        log_jac += _log_sigmoid_deriv(eta)
    return beta, zeta, af, log_jac


def params_to_u(
    beta: float,
    zeta: float,
    alpha_f: float | None,
    beta_bounds: tuple[float, float],
    zeta_bounds: tuple[float, float],
    fixed_alpha_f: float | None = None,
    min_alpha: float = DEFAULT_MIN_ALPHA,
    eps_alpha: float = DEFAULT_EPS_ALPHA,
) -> np.ndarray:
    """Inverse map (beta, zeta, alpha_f) -> unconstrained u (clipped safely from boundaries)."""
    b_lo, b_hi = beta_bounds
    z_lo, z_hi = zeta_bounds
    pb = float(np.clip((beta - b_lo) / (b_hi - b_lo), 1e-5, 1.0 - 1e-5))
    pz = float(np.clip((zeta - z_lo) / (z_hi - z_lo), 1e-5, 1.0 - 1e-5))
    u_b = float(special.logit(pb))
    u_z = float(special.logit(pz))
    if fixed_alpha_f is not None:
        return np.array([u_b, u_z], dtype=np.float64)
    af_val = float(alpha_f) if alpha_f is not None else 0.5 * (
        alpha_f_lower_bound(beta, min_alpha=min_alpha, eps=eps_alpha) + 2.0
    )
    eta = eta_from_alpha_f(af_val, beta, min_alpha=min_alpha, eps=eps_alpha)
    return np.array([u_b, u_z, eta], dtype=np.float64)


def finite_diff_neg_hessian(
    log_target_fn,
    u0: np.ndarray,
    step: float = 0.08,
) -> np.ndarray:
    """Compute symmetric d x d negative Hessian -grad^2 log_target(u0) via central differences."""
    d = u0.size
    H = np.zeros((d, d), dtype=np.float64)
    f0 = float(log_target_fn(u0))

    # Diagonal second derivatives
    for i in range(d):
        ei = np.zeros(d, dtype=np.float64)
        ei[i] = step
        fp = float(log_target_fn(u0 + ei))
        fm = float(log_target_fn(u0 - ei))
        H[i, i] = -(fp - 2.0 * f0 + fm) / (step * step)

    # Off-diagonal mixed partials
    for i in range(d):
        for j in range(i + 1, d):
            ei = np.zeros(d, dtype=np.float64)
            ej = np.zeros(d, dtype=np.float64)
            ei[i] = step
            ej[j] = step
            fpp = float(log_target_fn(u0 + ei + ej))
            fpm = float(log_target_fn(u0 + ei - ej))
            fmp = float(log_target_fn(u0 - ei + ej))
            fmm = float(log_target_fn(u0 - ei - ej))
            hij = -(fpp - fpm - fmp + fmm) / (4.0 * step * step)
            H[i, j] = hij
            H[j, i] = hij
    return H


def regularized_cov_from_neg_hessian(
    neg_H: np.ndarray,
    inflate: float = 1.25,
    min_eig: float = 0.15,
    max_eig: float = 2500.0,
) -> np.ndarray:
    """Convert negative Hessian into a well-conditioned SPD proposal covariance matrix."""
    H_sym = 0.5 * (neg_H + neg_H.T)
    eigvals, eigvecs = linalg.eigh(H_sym)
    clamped = np.clip(eigvals, min_eig, max_eig)
    cov = (inflate * inflate) * (eigvecs @ np.diag(1.0 / clamped) @ eigvecs.T)
    return 0.5 * (cov + cov.T)


@dataclass(frozen=True)
class StudentTMixtureProposal:
    """Defensive multivariate Student-t (nu=4) mixture proposal in unconstrained u-space."""

    means: tuple[np.ndarray, ...]
    chol_covs: tuple[np.ndarray, ...]
    logdets: tuple[float, ...]
    weights: np.ndarray
    df: float = 4.0

    def log_pdf(self, u_pts: np.ndarray) -> np.ndarray:
        """Evaluate exact log mixture density at shape (M, d) array `u_pts`."""
        M, d = u_pts.shape
        nu = self.df
        c0 = (
            float(special.gammaln(0.5 * (nu + d)))
            - float(special.gammaln(0.5 * nu))
            - 0.5 * d * float(np.log(nu * np.pi))
        )
        log_comp = np.empty((len(self.means), M), dtype=np.float64)
        for idx, (mu, L, ld, w) in enumerate(
            zip(self.means, self.chol_covs, self.logdets, self.weights)
        ):
            diff = (u_pts - mu[None, :]).T  # (d, M)
            sol = linalg.solve_triangular(L, diff, lower=True, check_finite=False)
            quad = np.einsum("ij,ij->j", sol, sol)
            log_comp[idx] = np.log(w) + c0 - 0.5 * ld - 0.5 * (nu + d) * np.log1p(quad / nu)
        return special.logsumexp(log_comp, axis=0)


def build_defensive_t_mixture(
    mode_us: list[np.ndarray],
    mode_covs: list[np.ndarray],
    df: float = 4.0,
    defensive_weight: float = 0.12,
    defensive_sd: float = 2.6,
) -> StudentTMixtureProposal:
    """Build a defensive multivariate Student-t mixture covering all modes plus broad tails."""
    d = mode_us[0].size
    means: list[np.ndarray] = []
    chols: list[np.ndarray] = []
    logdets: list[float] = []

    # Deduplicate modes that are very close in u-space
    kept_u: list[np.ndarray] = []
    kept_cov: list[np.ndarray] = []
    for u_m, cov_m in zip(mode_us, mode_covs):
        if not any(float(np.linalg.norm(u_m - prev)) < 0.25 for prev in kept_u):
            kept_u.append(u_m)
            kept_cov.append(cov_m)

    # Broad defensive component centered at 0 covering the whole logit domain
    def_mu = np.zeros(d, dtype=np.float64)
    def_cov = np.eye(d, dtype=np.float64) * (defensive_sd**2)
    all_mus = kept_u + [def_mu]
    all_covs = kept_cov + [def_cov]

    n_modes = len(kept_u)
    w_modes = np.full(n_modes, (1.0 - defensive_weight) / n_modes, dtype=np.float64)
    weights = np.concatenate([w_modes, np.array([defensive_weight], dtype=np.float64)])
    weights /= float(np.sum(weights))

    for mu, cov in zip(all_mus, all_covs):
        L = linalg.cholesky(cov, lower=True, check_finite=False)
        ld = 2.0 * float(np.sum(np.log(np.diag(L))))
        means.append(mu)
        chols.append(L)
        logdets.append(ld)

    return StudentTMixtureProposal(
        means=tuple(means),
        chol_covs=tuple(chols),
        logdets=tuple(logdets),
        weights=weights,
        df=df,
    )


def _nearest_pow2(n: int, min_pow2: int = 16) -> int:
    """Round positive integer to nearest power of 2 >= min_pow2 for optimal Sobol balance."""
    n_clamped = max(int(n), min_pow2)
    m = int(round(np.log2(n_clamped)))
    return max(min_pow2, 1 << m)


def adapt_defensive_t_mixture(
    u_pilot: np.ndarray,
    log_w_pilot: np.ndarray,
    mode_us: list[np.ndarray],
    mode_covs: list[np.ndarray],
    inflate: float = 1.25,
    df: float = 4.0,
    defensive_weight: float = 0.08,
    log_w_tilt: np.ndarray | None = None,
) -> StudentTMixtureProposal:
    """Stage-2 AMIS moment-matched mixture covering curved (beta, zeta) ridges (Cornuet et al. 2012).

    Computes the importance-weighted global mean and covariance from pilot draws (capturing
    banana-shaped ridges and zero-nugget tails missed by a single local Hessian). If `log_w_tilt`
    is provided (e.g. `log_w_pilot + log(se_cond)` for ramp 95% CrI tails), adds a dedicated
    variance-tilted component covering the high-beta tail (Owen-Zhou optimal IS).
    """
    d = u_pilot.shape[1]

    def _fit_moment(lw_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        lw = np.asarray(lw_arr, dtype=np.float64)
        w = np.exp(lw - float(special.logsumexp(lw)))
        mu_e = w @ u_pilot
        diff = u_pilot - mu_e[None, :]
        cov_e = (diff.T * w) @ diff
        cov_e = 0.5 * (cov_e + cov_e.T)
        eigvals, eigvecs = linalg.eigh(cov_e)
        eigvals = np.clip(eigvals, 0.04, 16.0)
        cov_e = (inflate * inflate) * (eigvecs @ np.diag(eigvals) @ eigvecs.T)
        return mu_e, 0.5 * (cov_e + cov_e.T)

    mu_emp, cov_emp = _fit_moment(log_w_pilot)
    kept_u: list[np.ndarray] = [mu_emp]
    kept_cov: list[np.ndarray] = [cov_emp]

    if log_w_tilt is not None:
        mu_t, cov_t = _fit_moment(log_w_tilt)
        if float(np.linalg.norm(mu_t - mu_emp)) >= 0.08:
            kept_u.append(mu_t)
            kept_cov.append(cov_t)

    for u_m, cov_m in zip(mode_us, mode_covs):
        if not any(float(np.linalg.norm(u_m - prev)) < 0.25 for prev in kept_u):
            kept_u.append(u_m)
            kept_cov.append(cov_m)

    def_mu = np.zeros(d, dtype=np.float64)
    def_cov = np.eye(d, dtype=np.float64) * (2.6**2)
    final_mus = kept_u + [def_mu]
    final_covs = kept_cov + [def_cov]

    n_extra = len(kept_u) - 1
    if n_extra == 0:
        weights = np.array([1.0 - defensive_weight, defensive_weight], dtype=np.float64)
    else:
        w_global = 0.50 * (1.0 - defensive_weight)
        w_rest = (0.50 * (1.0 - defensive_weight)) / n_extra
        weights = np.concatenate(
            [
                np.array([w_global], dtype=np.float64),
                np.full(n_extra, w_rest, dtype=np.float64),
                np.array([defensive_weight], dtype=np.float64),
            ]
        )
    weights /= float(np.sum(weights))

    means: list[np.ndarray] = []
    chols: list[np.ndarray] = []
    logdets: list[float] = []
    for mu, cov in zip(final_mus, final_covs):
        L = linalg.cholesky(cov, lower=True, check_finite=False)
        ld = 2.0 * float(np.sum(np.log(np.diag(L))))
        means.append(mu)
        chols.append(L)
        logdets.append(ld)

    return StudentTMixtureProposal(
        means=tuple(means),
        chol_covs=tuple(chols),
        logdets=tuple(logdets),
        weights=weights,
        df=df,
    )


def sample_sobol_t_mixture(
    proposal: StudentTMixtureProposal,
    n_samples: int,
    seed: int = 2026053,
    n_replicates: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Draw `n_replicates` independent balanced power-of-2 scrambled Sobol nets from `proposal`.

    Using independent randomized QMC (RQMC) replicates preserves full Sobol balance within each
    replicate and gives an exact, unbiased QMC standard-error diagnostic (Owen 1995), unlike
    even/odd index slicing which breaks Gray-code Sobol balance.

    Returns `(u_pts, log_q, rep_ids)` with exact realized mixture weights `n_c / total_per_rep`.
    """
    d = proposal.means[0].size
    n_rep = max(1, int(n_replicates))
    per_rep = max(32, int(round(n_samples / n_rep)))
    min_c = 16 if per_rep >= 128 else 8
    counts = np.array(
        [_nearest_pow2(int(round(w * per_rep)), min_pow2=min_c) for w in proposal.weights],
        dtype=int,
    )
    total_per_rep = int(np.sum(counts))

    realized_weights = counts.astype(np.float64) / float(total_per_rep)
    exact_prop = StudentTMixtureProposal(
        means=proposal.means,
        chol_covs=proposal.chol_covs,
        logdets=proposal.logdets,
        weights=realized_weights,
        df=proposal.df,
    )

    chunks: list[np.ndarray] = []
    rep_chunks: list[np.ndarray] = []
    eps_u = 1e-7
    for rep in range(n_rep):
        for idx, (mu, L, cnt) in enumerate(zip(proposal.means, proposal.chol_covs, counts)):
            m_pow = int(round(np.log2(int(cnt))))
            eng = qmc.Sobol(d=d + 1, scramble=True, seed=seed + 1009 * rep + 97 * idx)
            v = np.clip(eng.random_base2(m=m_pow), eps_u, 1.0 - eps_u)
            z = stats.norm.ppf(v[:, :d])
            chi2_draw = stats.chi2.ppf(v[:, d], df=proposal.df)
            scale = np.sqrt(proposal.df / chi2_draw)[:, None]
            pts = mu[None, :] + (z @ L.T) * scale
            chunks.append(pts)
            rep_chunks.append(np.full(int(cnt), rep, dtype=int))

    u_all = np.vstack(chunks)
    rep_ids = np.concatenate(rep_chunks)
    log_q = exact_prop.log_pdf(u_all)
    return u_all, log_q, rep_ids


def estimate_psis_khat(log_weights: np.ndarray) -> tuple[float, float]:
    """Estimate Pareto-k tail diagnostic (Zhang & Stephens 2009 / Vehtari et al. 2024) and ESS.

    Returns `(khat, ess)` where `khat <= 0.5` indicates finite-variance importance weights and
    reliable integration; `khat > 0.7` indicates unreliable importance sampling.
    """
    lw = np.asarray(log_weights, dtype=np.float64)
    lw = lw[np.isfinite(lw)]
    n = lw.size
    if n < 10:
        return float(np.inf), 0.0

    lw_shift = lw - float(np.max(lw))
    w = np.exp(lw_shift)
    w_sum = float(np.sum(w))
    ess = float((w_sum * w_sum) / max(float(np.sum(w * w)), 1e-300))

    # Number of tail order statistics per Vehtari et al. (2024)
    m_tail = min(n // 5, int(np.floor(3.0 * np.sqrt(n))))
    if m_tail < 5:
        return float(np.inf), ess

    w_sorted = np.sort(w)
    cutoff = float(w_sorted[n - m_tail - 1])
    x = w_sorted[n - m_tail :] - cutoff
    x = x[x > 0.0]
    n_x = x.size
    if n_x < 5:
        return 0.0, ess

    # Zhang & Stephens (2009) empirical Bayes profile likelihood for GPD shape k
    x_max = float(x[-1])
    x_q25 = float(x[int(np.floor(0.25 * n_x + 0.5)) - 1])
    if x_q25 <= 0.0:
        x_q25 = float(np.mean(x))
    m_grid = 20 + int(np.floor(np.sqrt(n_x)))
    # Grid over theta = k / sigma in (-inf, 1 / x_max)
    jj = np.arange(1, m_grid + 1, dtype=np.float64)
    theta_grid = (1.0 / x_max) + (1.0 - np.sqrt(m_grid / (jj - 0.5))) / (3.0 * x_q25)

    # Profile log-likelihood l(theta) with theta = -k / sigma:
    #   k(theta) = +mean(log(1 - theta * x)),  sigma = -k / theta > 0
    prod = theta_grid[:, None] * x[None, :]
    valid = np.all(prod < 1.0, axis=1)
    if not np.any(valid):
        return float(np.inf), ess
    theta_grid = theta_grid[valid]
    prod = prod[valid]
    k_grid = np.mean(np.log1p(-prod), axis=1)
    # Profile log-likelihood: n_x * (log(-theta / k) - k - 1)
    ratio = np.where(np.abs(k_grid) > 1e-12, -theta_grid / k_grid, 1.0 / np.mean(x))
    ok = ratio > 0.0
    if not np.any(ok):
        return float(np.inf), ess
    theta_grid = theta_grid[ok]
    k_grid = k_grid[ok]
    ratio = ratio[ok]
    log_lik = n_x * (np.log(ratio) - k_grid - 1.0)
    weights_g = np.exp(log_lik - float(special.logsumexp(log_lik)))
    theta_hat = float(np.sum(weights_g * theta_grid))
    k_raw = float(np.mean(np.log1p(-theta_hat * x)))
    # Weakly informative shrinkage toward 0.5 for small tail sample sizes (Vehtari et al. 2024)
    k_hat = float((n_x * k_raw + 5.0 * 0.5) / (n_x + 5.0))
    return k_hat, ess


@dataclass(frozen=True)
class RosenblattTruncatedTMixture:
    """Bijective rotated truncated Student-t + Uniform box mixture on physical box coordinates.

    Maps the unit Sobol cube [0,1]^d (d=3 for (beta, zeta, eta) or d=2 when alpha_f is fixed)
    bijectively onto the compact physical box via the exact sequential multivariate Student-t
    Rosenblatt inverse-CDF transform:
      x_j | x_{<j} ~ truncated-t(df + j, mu_j + sum_{k<j} L_{jk} z_k, L_{jj} sqrt((df + sum_{k<j} z_k^2)/(df + j)))
    Mixed with an explicit Uniform box defensive component, this captures arbitrarily sharp
    (beta, zeta, alpha_f) ridges (including N~1,400 burst masks), avoids any out-of-box
    rejections, preserves full Sobol Gray-code balance, and guarantees bounded weights everywhere.
    """

    means: tuple[np.ndarray, ...]
    chols: tuple[np.ndarray, ...]
    weights: np.ndarray  # length len(means) + 1 (last weight is Uniform box defensive component)
    bounds_lo: np.ndarray  # shape (d,)
    bounds_hi: np.ndarray  # shape (d,)
    df: float = 4.0

    def _sample_component(self, idx: int, v: np.ndarray) -> np.ndarray:
        mu = self.means[idx]
        L = self.chols[idx]
        d = mu.size
        n = v.shape[0]
        x = np.empty((n, d), dtype=np.float64)
        z = np.empty((n, d), dtype=np.float64)
        q2 = np.zeros(n, dtype=np.float64)
        df = self.df

        for j in range(d):
            df_j = df + float(j)
            mu_j = np.full(n, float(mu[j]), dtype=np.float64)
            for k in range(j):
                mu_j += float(L[j, k]) * z[:, k]
            s_j = float(L[j, j]) * np.sqrt((df + q2) / df_j)
            lo_j = float(self.bounds_lo[j])
            hi_j = float(self.bounds_hi[j])
            f_lo = stats.t.cdf((lo_j - mu_j) / s_j, df=df_j)
            f_hi = stats.t.cdf((hi_j - mu_j) / s_j, df=df_j)
            u_j = np.clip(f_lo + v[:, j] * (f_hi - f_lo), 1e-12, 1.0 - 1e-12)
            x_j = np.clip(mu_j + s_j * stats.t.ppf(u_j, df=df_j), lo_j, hi_j)
            x[:, j] = x_j
            z_j = (x_j - mu_j) / float(L[j, j])
            z[:, j] = z_j
            q2 += z_j * z_j
        return x

    def _logpdf_component(self, idx: int, x: np.ndarray) -> np.ndarray:
        mu = self.means[idx]
        L = self.chols[idx]
        d = mu.size
        n = x.shape[0]
        z = np.empty((n, d), dtype=np.float64)
        q2 = np.zeros(n, dtype=np.float64)
        lp = np.zeros(n, dtype=np.float64)
        df = self.df

        for j in range(d):
            df_j = df + float(j)
            mu_j = np.full(n, float(mu[j]), dtype=np.float64)
            for k in range(j):
                mu_j += float(L[j, k]) * z[:, k]
            s_j = float(L[j, j]) * np.sqrt((df + q2) / df_j)
            lo_j = float(self.bounds_lo[j])
            hi_j = float(self.bounds_hi[j])
            f_lo = stats.t.cdf((lo_j - mu_j) / s_j, df=df_j)
            f_hi = stats.t.cdf((hi_j - mu_j) / s_j, df=df_j)
            lp += (
                stats.t.logpdf((x[:, j] - mu_j) / s_j, df=df_j)
                - np.log(s_j)
                - np.log(np.maximum(f_hi - f_lo, 1e-300))
            )
            z_j = (x[:, j] - mu_j) / float(L[j, j])
            z[:, j] = z_j
            q2 += z_j * z_j
        return lp

    def log_pdf(self, x_pts: np.ndarray) -> np.ndarray:
        """Evaluate exact mixture log-density at physical box coordinates `x_pts`."""
        box_vol = float(np.prod(self.bounds_hi - self.bounds_lo))
        n_comp = len(self.means)
        log_terms = np.empty((n_comp + 1, x_pts.shape[0]), dtype=np.float64)
        for idx in range(n_comp):
            log_terms[idx] = np.log(self.weights[idx]) + self._logpdf_component(idx, x_pts)
        log_terms[n_comp] = np.log(self.weights[n_comp]) - np.log(box_vol)
        return special.logsumexp(log_terms, axis=0)


def build_rosenblatt_t_mixture(
    means: list[np.ndarray],
    covs: list[np.ndarray],
    bounds_lo: np.ndarray,
    bounds_hi: np.ndarray,
    defensive_weight: float = 0.15,
    df: float = 4.0,
) -> RosenblattTruncatedTMixture:
    """Build a `RosenblattTruncatedTMixture` from explicit physical-box means and SPD covariances."""
    chols = [linalg.cholesky(0.5 * (c + c.T), lower=True, check_finite=False) for c in covs]
    n_c = len(means)
    if n_c == 1:
        w_comp = np.array([1.0 - defensive_weight, defensive_weight], dtype=np.float64)
    elif n_c == 2:
        rem = 1.0 - defensive_weight
        w_comp = np.array([0.55 * rem, 0.45 * rem, defensive_weight], dtype=np.float64)
    else:
        rem = 1.0 - defensive_weight
        w_comp = np.concatenate(
            [
                np.array([0.50 * rem], dtype=np.float64),
                np.full(n_c - 1, (0.50 * rem) / (n_c - 1), dtype=np.float64),
                np.array([defensive_weight], dtype=np.float64),
            ]
        )
    w_comp /= float(np.sum(w_comp))
    return RosenblattTruncatedTMixture(
        means=tuple(np.asarray(m, dtype=np.float64) for m in means),
        chols=tuple(chols),
        weights=w_comp,
        bounds_lo=np.asarray(bounds_lo, dtype=np.float64),
        bounds_hi=np.asarray(bounds_hi, dtype=np.float64),
        df=df,
    )


def fit_rosenblatt_t_mixture(
    x_pilot: np.ndarray,
    log_w_list: list[np.ndarray],
    bounds_lo: np.ndarray,
    bounds_hi: np.ndarray,
    inflations: tuple[float, ...] | None = None,
    defensive_weight: float = 0.15,
    df: float = 4.0,
) -> RosenblattTruncatedTMixture:
    """Fit full d-dimensional rotated Student-t components from importance-weighted pilot draws."""
    lo = np.asarray(bounds_lo, dtype=np.float64)
    hi = np.asarray(bounds_hi, dtype=np.float64)
    spans = hi - lo
    floor_diag = (0.003 * spans) ** 2

    means: list[np.ndarray] = []
    covs: list[np.ndarray] = []
    if inflations is None:
        inflations = tuple([1.25] + [1.35] * (len(log_w_list) - 1))

    for lw_arr, infl in zip(log_w_list, inflations):
        lw = np.asarray(lw_arr, dtype=np.float64)
        # Winsorize top 1% extreme pilot outlier only (prevents 1-point collapse; Stage-2 IS weights remain exact).
        cap = float(np.quantile(lw, 0.99))
        lw_stab = np.minimum(lw, cap)
        w = np.exp(lw_stab - float(special.logsumexp(lw_stab)))
        mu = w @ x_pilot
        dx = x_pilot - mu[None, :]
        cov = (dx.T * w) @ dx
        cov = 0.5 * (cov + cov.T) + np.diag(floor_diag)
        # If a coordinate is nearly flat across its box (Uniform(a,b) has std = 0.289 * span),
        # keep it flat in the truncated-t proposal rather than pinching it into a bell curve
        # that starves the boundaries; narrow ridges (e.g. alpha_f on N~1,400 bursts) stay full 3D.
        for j in range(lo.size):
            if np.sqrt(float(cov[j, j])) >= 0.22 * float(spans[j]):
                cov[j, :] = 0.0
                cov[:, j] = 0.0
                cov[j, j] = (2.0 * float(spans[j])) ** 2
        cov *= float(infl) ** 2
        means.append(mu)
        covs.append(cov)

    return build_rosenblatt_t_mixture(
        means, covs, bounds_lo=lo, bounds_hi=hi, defensive_weight=defensive_weight, df=df
    )


def sample_rosenblatt_t_mixture(
    proposal: RosenblattTruncatedTMixture,
    n_samples: int,
    seed: int = 2026053,
    n_replicates: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Draw `n_replicates` balanced pure d-dimensional Sobol nets from `RosenblattTruncatedTMixture`."""
    d_sobol = int(proposal.bounds_lo.size)
    n_rep = max(1, int(n_replicates))
    per_rep = max(64, int(round(n_samples / n_rep)))
    min_c = 32 if per_rep >= 192 else 16
    counts = np.array(
        [_nearest_pow2(int(round(w * per_rep)), min_pow2=min_c) for w in proposal.weights],
        dtype=int,
    )
    tot_per_rep = int(np.sum(counts))
    realized_w = counts.astype(np.float64) / float(tot_per_rep)
    exact_prop = RosenblattTruncatedTMixture(
        means=proposal.means,
        chols=proposal.chols,
        weights=realized_w,
        bounds_lo=proposal.bounds_lo,
        bounds_hi=proposal.bounds_hi,
        df=proposal.df,
    )

    lo = proposal.bounds_lo
    spans = proposal.bounds_hi - lo
    n_t_comp = len(proposal.means)
    chunks: list[np.ndarray] = []
    rep_chunks: list[np.ndarray] = []

    for rep in range(n_rep):
        for idx in range(n_t_comp):
            cnt = int(counts[idx])
            m_pow = int(round(np.log2(cnt)))
            eng = qmc.Sobol(d=d_sobol, scramble=True, seed=seed + 1009 * rep + 97 * idx)
            v = eng.random_base2(m=m_pow)
            chunks.append(exact_prop._sample_component(idx, v))
            rep_chunks.append(np.full(cnt, rep, dtype=int))
        # Uniform box defensive component (pure Sobol!)
        cnt_u = int(counts[n_t_comp])
        m_pow_u = int(round(np.log2(cnt_u)))
        eng_u = qmc.Sobol(d=d_sobol, scramble=True, seed=seed + 1009 * rep + 97 * n_t_comp)
        vu = eng_u.random_base2(m=m_pow_u)
        pts_u = lo[None, :] + vu * spans[None, :]
        chunks.append(pts_u)
        rep_chunks.append(np.full(cnt_u, rep, dtype=int))

    x_all = np.vstack(chunks)
    rep_ids = np.concatenate(rep_chunks)
    log_q = exact_prop.log_pdf(x_all)
    return x_all, log_q, rep_ids


class NestedRosenblattSobolSampler:
    """Stateful nested digital-net Sobol sampler for zero-waste power-of-2 RQMC doubling.

    Holds `n_replicates` independent scrambled Sobol engines per mixture component so that:
      - Call 0 draws 2^{m_c} points per component per replicate (exact digital net).
      - Call 1 draws the next 2^{m_c} points from the SAME engines -> combined 2^{m_c + 1} net!
      - Call k draws 2^{m_c + k - 1} points -> combined 2^{m_c + k} exact nested Sobol net!
    Every doubling preserves full Sobol Gray-code balance and identical realized mixture weights
    with zero wasted evaluations.
    """

    def __init__(
        self,
        proposal: RosenblattTruncatedTMixture,
        initial_samples: int,
        seed: int = 2026053,
        n_replicates: int = 4,
    ) -> None:
        self.d_sobol = int(proposal.bounds_lo.size)
        self.n_replicates = max(2, int(n_replicates))
        per_rep = max(32, int(round(initial_samples / self.n_replicates)))
        min_c = 8
        counts = np.array(
            [_nearest_pow2(int(round(w * per_rep)), min_pow2=min_c) for w in proposal.weights],
            dtype=int,
        )
        self.base_m = [int(round(np.log2(int(c)))) for c in counts]
        realized_w = counts.astype(np.float64) / float(np.sum(counts))
        self.proposal = RosenblattTruncatedTMixture(
            means=proposal.means,
            chols=proposal.chols,
            weights=realized_w,
            bounds_lo=proposal.bounds_lo,
            bounds_hi=proposal.bounds_hi,
            df=proposal.df,
        )
        self.n_t_comp = len(proposal.means)
        self.engines = [
            [
                qmc.Sobol(d=self.d_sobol, scramble=True, seed=seed + 1009 * r + 97 * c)
                for c in range(self.n_t_comp + 1)
            ]
            for r in range(self.n_replicates)
        ]
        self._stage = 0

    def next_batch(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Draw the next nested digital-net complement batch `(x_pts, log_q, rep_ids)`."""
        m_shift = 0 if self._stage <= 1 else (self._stage - 1)
        lo = self.proposal.bounds_lo
        spans = self.proposal.bounds_hi - lo
        chunks: list[np.ndarray] = []
        rep_chunks: list[np.ndarray] = []

        for rep in range(self.n_replicates):
            for c in range(self.n_t_comp):
                v = self.engines[rep][c].random_base2(m=self.base_m[c] + m_shift)
                chunks.append(self.proposal._sample_component(c, v))
                rep_chunks.append(np.full(v.shape[0], rep, dtype=int))
            vu = self.engines[rep][self.n_t_comp].random_base2(
                m=self.base_m[self.n_t_comp] + m_shift
            )
            chunks.append(lo[None, :] + vu * spans[None, :])
            rep_chunks.append(np.full(vu.shape[0], rep, dtype=int))

        self._stage += 1
        x_batch = np.vstack(chunks)
        rep_ids = np.concatenate(rep_chunks)
        log_q = self.proposal.log_pdf(x_batch)
        return x_batch, log_q, rep_ids



