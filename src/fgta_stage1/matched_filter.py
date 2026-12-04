"""Stage 1 FGTA Matched-Filter Inference (v5.3): Case A, Case A-g & Case B (Mode A + Mode B)."""

from __future__ import annotations

from dataclasses import dataclass
import warnings
import numpy as np
from scipy import integrate, linalg, optimize, special
from scipy.stats import qmc

from .quadrature import (
    NestedRosenblattSobolSampler,
    adapt_defensive_t_mixture,
    build_defensive_t_mixture,
    build_rosenblatt_t_mixture,
    composite_simpson_1d,
    estimate_psis_khat,
    finite_diff_neg_hessian,
    fit_rosenblatt_t_mixture,
    make_adaptive_panels,
    params_to_u,
    regularized_cov_from_neg_hessian,
    sample_rosenblatt_t_mixture,
    sample_sobol_t_mixture,
    u_to_params,
)
from .reml import (
    ContrastSpace,
    build_contrast_space,
    build_nuisance_design,
    eval_common_z0_stats,
    eval_signal_given_factorization,
    extract_cholesky_lower,
    factorize_intrinsic_cov,
    fit_joint_z0_mle,
)
from .variograms import (
    ALPHA_F_CORNER_BETA,
    DEFAULT_A_F,
    DEFAULT_B_F,
    DEFAULT_EPS_ALPHA,
    DEFAULT_MIN_ALPHA,
    alpha_f_lower_bound,
    build_lag_cache,
    default_tau0,
    default_tau0_grid,
    gl_alpha_f_rule,
    log_physical_ref_scale_sq,
    log_prior_zeta_beta,
    warn_if_delta_ref_extrapolated,
)


def _resolve_tau0(times: np.ndarray, tau0: float | None) -> float:
    """Resolve optional tau0 via Amendment A18 geometry-aware default min(1.0, 0.25 * delta_q05)."""
    val = default_tau0(times) if tau0 is None else float(tau0)
    if not np.isfinite(val) or val <= 0.0:
        raise ValueError(f"tau0 must be a positive finite float, got {tau0!r}")
    return val


def _resolve_tau0_grid(times: np.ndarray, tau0: float | tuple[float, ...] | None) -> tuple[float, ...]:
    """Resolve optional tau0 to a single float or log-uniform burst marginalization grid (A18)."""
    if tau0 is None:
        return default_tau0_grid(times)
    if isinstance(tau0, (tuple, list, np.ndarray)):
        vals = tuple(float(v) for v in tau0)
        if not vals or any((not np.isfinite(v)) or v <= 0.0 for v in vals):
            raise ValueError(f"tau0 grid entries must be positive finite floats, got {tau0!r}")
        return tuple(sorted(vals))
    val = float(tau0)
    if not np.isfinite(val) or val <= 0.0:
        raise ValueError(f"tau0 must be a positive finite float, got {tau0!r}")
    return (val,)


def _warn_if_signal_weakly_identified(
    s_arr: np.ndarray, s0: np.ndarray, threshold: float = 0.05
) -> float:
    """Warn when nuisance terms (seasonality, flow covariates) absorb most of a fixed signal.

    Returns the retained fraction ||Q0^T s||^2 / ||s - mean(s)||^2. A small value means, for
    example, that a flow covariate with its own trend is nearly collinear with a linear ramp, so
    the flow-adjusted trend is weakly identified (Amendment A6).
    """
    centred = s_arr - float(np.mean(s_arr))
    denom = float(centred @ centred)
    if denom <= 0.0:
        return 0.0
    frac = float(s0 @ s0) / denom
    if frac < threshold:
        warnings.warn(
            f"Only {100.0 * frac:.1f}% of the signal's variation survives projection onto the "
            "nuisance null space (seasonality/covariates). The covariate-adjusted effect is "
            "weakly identified; check for collinearity (e.g. a trending flow covariate vs a ramp).",
            RuntimeWarning,
            stacklevel=3,
        )
    return frac


def _cauchy_jzs_tau2_rule(n_pos_nodes: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Exact Gauss-Hermite quadrature for tau^2 ~ InvGamma(1/2, 1/2) (JZS Cauchy scale mixture).

    Uses Z ~ N(0, 1) => tau^2 = 1 / Z^2 ~ InvGamma(1/2, 1/2). An even Gauss-Hermite rule
    of order 2*n_pos_nodes has strictly positive half-nodes x_q > 0, giving tau^2_q = 1 / (2 x_q^2)
    with normalized weights summing to 1.0 (zero extra Cholesky factorizations; Amendment A9).
    """
    x_gh, w_gh = np.polynomial.hermite.hermgauss(2 * n_pos_nodes)
    pos = x_gh > 0.0
    x_pos = x_gh[pos]
    w_pos = (2.0 * w_gh[pos]) / np.sqrt(np.pi)
    w_pos /= float(np.sum(w_pos))
    tau2 = 1.0 / (2.0 * x_pos * x_pos)
    return tau2.astype(np.float64), w_pos.astype(np.float64)


def _select_time_separated_peaks(
    candidates: np.ndarray,
    scores: np.ndarray,
    top_k: int,
    min_sep: float,
) -> np.ndarray:
    """Select up to `top_k` candidate indices via time-separated non-maximum suppression (A12).

    Prevents adjacent high-frequency burst timestamps from consuming all top-k optimization slots.
    """
    n_cand = candidates.size
    k_target = min(int(top_k), n_cand)
    order = np.argsort(scores)[::-1]
    chosen: list[int] = []

    for idx in order:
        i = int(idx)
        t_i = float(candidates[i])
        if all(abs(t_i - float(candidates[c])) >= min_sep for c in chosen):
            chosen.append(i)
            if len(chosen) >= k_target:
                break

    if len(chosen) < k_target:
        chosen_set = set(chosen)
        for idx in order:
            i = int(idx)
            if i not in chosen_set:
                chosen.append(i)
                chosen_set.add(i)
                if len(chosen) >= k_target:
                    break

    return np.asarray(chosen, dtype=int)


def student_t_mixture_summary(
    weights: np.ndarray,
    locs: np.ndarray,
    scales: np.ndarray,
    df: int,
) -> dict[str, float]:
    """Compute exact median, 95% CrI, and two-sided tail probability of a Student-t mixture."""
    w = np.asarray(weights, dtype=np.float64)
    w = w / np.sum(w)
    locs = np.asarray(locs, dtype=np.float64)
    scales = np.asarray(scales, dtype=np.float64)
    # Keep the highest-weight components carrying all but `tail_mass` = 1e-6 of the total weight.
    tail_mass = 1e-6
    if w.size > 1:
        order = np.argsort(w)[::-1]
        csum = np.cumsum(w[order])
        n_keep = int(np.searchsorted(csum, 1.0 - tail_mass) + 1)
        sel = order[: min(n_keep, w.size)]
        w, locs, scales = w[sel], locs[sel], scales[sel]
        w = w / np.sum(w)

    def mix_cdf(x: float) -> float:
        return float(np.sum(w * special.stdtr(df, (x - locs) / scales)))

    p_le_0 = mix_cdf(0.0)
    p_tail = 2.0 * min(p_le_0, 1.0 - p_le_0)

    mean = float(np.sum(w * locs))
    var = float(
        np.sum(w * ((df / max(df - 2, 1)) * (scales**2) + (locs - mean) ** 2))
    )
    sd_mix = float(np.sqrt(max(var, 0.0)))
    half = 8.0 * max(sd_mix, 1e-12)
    x_lo, x_hi = mean - half, mean + half
    xtol = 1e-4 * max(sd_mix, 1e-12)

    def quantile(q: float) -> float:
        lo_b, hi_b = x_lo, x_hi
        while mix_cdf(lo_b) > q:
            lo_b -= hi_b - lo_b
        while mix_cdf(hi_b) < q:
            hi_b += hi_b - lo_b
        return float(optimize.brentq(lambda x: mix_cdf(x) - q, lo_b, hi_b, xtol=xtol))

    med = quantile(0.50)
    q025 = quantile(0.025)
    q975 = quantile(0.975)
    return {
        "median": med,
        "mean": mean,
        "sd": sd_mix,
        "cri_95_low": q025,
        "cri_95_high": q975,
        "p_tail": float(p_tail),
    }


def _weighted_1d_summary(values: np.ndarray, weights: np.ndarray) -> dict[str, float]:
    """Weighted mean, SD, and quantiles from importance-sampling particles."""
    v = np.asarray(values, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    w = w / float(np.sum(w))
    mean = float(np.sum(w * v))
    sd = float(np.sqrt(max(float(np.sum(w * (v - mean) ** 2)), 0.0)))
    order = np.argsort(v)
    vs = v[order]
    ws = w[order]
    cdf = np.cumsum(ws) - 0.5 * ws
    cdf = np.clip(cdf, 0.0, 1.0)
    q025 = float(np.interp(0.025, cdf, vs))
    q50 = float(np.interp(0.50, cdf, vs))
    q975 = float(np.interp(0.975, cdf, vs))
    return {"mean": mean, "sd": sd, "q025": q025, "median": q50, "q975": q975}


def smooth_1d_marginal_summary(
    nodes: np.ndarray,
    simpson_weights: np.ndarray,
    log_density: np.ndarray,
) -> dict[str, float]:
    """Compute smooth 1D marginal mean, SD, and quantiles without jagged Simpson nodal CDF steps."""
    log_w_simp = log_density + np.log(simpson_weights)
    w_simp = np.exp(log_w_simp - float(special.logsumexp(log_w_simp)))
    mean = float(np.sum(w_simp * nodes))
    sd = float(np.sqrt(max(float(np.sum(w_simp * (nodes - mean) ** 2)), 0.0)))

    dens = np.exp(log_density - float(np.max(log_density)))
    cdf = integrate.cumulative_trapezoid(dens, nodes, initial=0.0)
    total = float(cdf[-1])
    if total <= 0.0:
        q025 = float(nodes[0])
        q50 = mean
        q975 = float(nodes[-1])
    else:
        cdf /= total
        q025 = float(np.interp(0.025, cdf, nodes))
        q50 = float(np.interp(0.50, cdf, nodes))
        q975 = float(np.interp(0.975, cdf, nodes))

    return {"mean": mean, "sd": sd, "q025": q025, "median": q50, "q975": q975}


def trim_candidate_dates_by_time(
    times: np.ndarray,
    p0: int,
    trim_frac: float = 0.12,
    min_side: int | None = None,
) -> tuple[np.ndarray, tuple[float, float]]:
    """Trim unknown-step candidate dates by elapsed TIME span (burst-safe), plus per-side count guard."""
    t = np.sort(np.asarray(times, dtype=np.float64))
    t_span = float(t[-1] - t[0])
    t_lo = float(t[0] + trim_frac * t_span)
    t_hi = float(t[-1] - trim_frac * t_span)
    guard = max(10, p0 + 2) if min_side is None else min_side

    uniq = np.unique(t)
    candidates = []
    for t0 in uniq:
        if t_lo <= t0 <= t_hi:
            n_left = int(np.sum(t < t0))
            n_right = int(np.sum(t >= t0))
            if n_left >= guard and n_right >= guard:
                candidates.append(float(t0))
    return np.asarray(candidates, dtype=np.float64), (t_lo, t_hi)


def time_uniform_date_prior(
    candidates: np.ndarray,
    trim_window: tuple[float, float],
    times: np.ndarray | None = None,
) -> np.ndarray:
    """Compute time-uniform prior weights over irregular candidate dates (Amendment A1)."""
    c = np.sort(np.asarray(candidates, dtype=np.float64))
    if c.size == 0:
        raise ValueError("candidates must be non-empty")
    if c.size == 1:
        return np.array([1.0], dtype=np.float64)

    t_lo, t_hi = float(trim_window[0]), float(trim_window[1])
    if times is not None:
        obs = np.unique(np.asarray(times, dtype=np.float64))
        idx = np.searchsorted(obs, c, side="left")  # obs[idx-1] < c <= obs[idx]
        prev = np.where(idx > 0, obs[np.maximum(idx - 1, 0)], -np.inf)
        widths = c - np.maximum(prev, t_lo)
        widths = np.maximum(widths, 0.0)
        total = float(np.sum(widths))
        if total <= 0.0:
            return np.full(c.size, 1.0 / c.size, dtype=np.float64)
        return widths / total

    t_lo = min(t_lo, float(c[0]))
    t_hi = max(t_hi, float(c[-1]))
    mids = 0.5 * (c[:-1] + c[1:])
    edges = np.concatenate([[t_lo], mids, [t_hi]])
    edges = np.clip(edges, t_lo, t_hi)
    widths = np.maximum(np.diff(edges), 0.0)
    total = float(np.sum(widths))
    if total <= 0.0:
        return np.full(c.size, 1.0 / c.size, dtype=np.float64)
    return widths / total


def _coarse_scan_and_map_widths(
    lag: np.ndarray,
    cs0: ContrastSpace,
    z0: np.ndarray,
    s0: np.ndarray | None,
    objective: str,
    tau0: float,
    delta_ref: float,
    beta_bounds: tuple[float, float],
    zeta_bounds: tuple[float, float],
    a_f: float,
    b_f: float,
    fixed_alpha_f: float | None,
    min_alpha: float = DEFAULT_MIN_ALPHA,
    eps_alpha: float = DEFAULT_EPS_ALPHA,
) -> dict[str, object]:
    """Coarse global scan for multimodality + multi-start MAP + Hessian-based +-5 SD panel widths."""
    b_scan = np.linspace(beta_bounds[0], beta_bounds[1], 7)
    z_scan = np.linspace(zeta_bounds[0], zeta_bounds[1], 5)
    grid_lp = np.empty((b_scan.size, z_scan.size), dtype=np.float64)
    key = {"reml_m1": "loglik_reml_m1", "z0_m0": "loglik_z0_m0", "z0_m1": "loglik_z0_m1"}[objective]

    for ib, b in enumerate(b_scan):
        lo_af = alpha_f_lower_bound(float(b), min_alpha=min_alpha, eps=eps_alpha)
        af_mid = (
            float(np.clip(fixed_alpha_f, lo_af, 2.0))
            if fixed_alpha_f is not None
            else 0.5 * (lo_af + 2.0)
        )
        for iz, zt in enumerate(z_scan):
            st = eval_common_z0_stats(
                lag, cs0, z0, s0, float(b), af_mid, float(zt), tau0=tau0, delta_ref=delta_ref, audit_cond=False
            )
            grid_lp[ib, iz] = float(st[key]) + log_prior_zeta_beta(float(zt), a_f=a_f, b_f=b_f)

    flat_order = np.argsort(grid_lp.ravel())[::-1]
    starts: list[tuple[float, float, float]] = []
    for idx in flat_order[:3]:
        ib, iz = np.unravel_index(int(idx), grid_lp.shape)
        starts.append((float(b_scan[ib]), float(z_scan[iz]), 0.0))

    fit = fit_joint_z0_mle(
        lag,
        cs0,
        z0,
        s0,
        objective=objective,
        tau0=tau0,
        delta_ref=delta_ref,
        beta_bounds=beta_bounds,
        zeta_bounds=zeta_bounds,
        fixed_alpha_f=fixed_alpha_f,
        starts=starts,
        add_zeta_prior=(a_f, b_f),
        min_alpha=min_alpha,
        eps_alpha=eps_alpha,
        audit_cond=True,
    )
    b_map = float(fit["beta"])
    z_map = float(fit["zeta"])
    af_map = float(fit["alpha_f"])

    def lp_at(b: float, zt: float) -> float:
        lo_af = alpha_f_lower_bound(b, min_alpha=min_alpha, eps=eps_alpha)
        af_use = float(np.clip(af_map, lo_af, 2.0))
        st = eval_common_z0_stats(
            lag, cs0, z0, s0, b, af_use, zt, tau0=tau0, delta_ref=delta_ref, audit_cond=False
        )
        return float(st[key]) + log_prior_zeta_beta(zt, a_f=a_f, b_f=b_f)

    lp0 = lp_at(b_map, z_map)
    hb = 0.03
    if beta_bounds[0] + hb < b_map < beta_bounds[1] - hb:
        curv_b = -(lp_at(b_map + hb, z_map) - 2.0 * lp0 + lp_at(b_map - hb, z_map)) / (hb * hb)
        sd_b = float(1.0 / np.sqrt(curv_b)) if curv_b > 1e-4 else 0.35
    else:
        sd_b = 0.35

    hz = 0.25
    if zeta_bounds[0] + hz < z_map < zeta_bounds[1] - hz:
        curv_z = -(lp_at(b_map, z_map + hz) - 2.0 * lp0 + lp_at(b_map, z_map - hz)) / (hz * hz)
        sd_z = float(1.0 / np.sqrt(curv_z)) if curv_z > 1e-4 else 2.0
    else:
        sd_z = 2.0

    hw_b = float(np.clip(5.0 * sd_b, 0.12, 0.85))
    hw_z = float(np.clip(5.0 * sd_z, 1.0, 5.5))

    peak_lp = float(np.max(grid_lp))
    extra_b: list[tuple[float, float]] = []
    extra_z: list[tuple[float, float]] = []
    secondary_modes: list[tuple[float, float, float]] = []
    for ib in range(b_scan.size):
        for iz in range(z_scan.size):
            if grid_lp[ib, iz] >= peak_lp - 6.0:
                bf = float(b_scan[ib])
                zf = float(z_scan[iz])
                if abs(bf - b_map) > hw_b:
                    extra_b.append((bf, 0.30))
                if abs(zf - z_map) > hw_z:
                    extra_z.append((zf, 2.0))
                if abs(bf - b_map) > 0.6 * hw_b or abs(zf - z_map) > 0.6 * hw_z:
                    lo_af = alpha_f_lower_bound(bf, min_alpha=min_alpha, eps=eps_alpha)
                    af_s = (
                        float(np.clip(fixed_alpha_f, lo_af, 2.0))
                        if fixed_alpha_f is not None
                        else 0.5 * (lo_af + 2.0)
                    )
                    secondary_modes.append((bf, zf, af_s))

    return {
        "b_map": b_map,
        "z_map": z_map,
        "af_map": af_map,
        "hw_b": hw_b,
        "hw_z": hw_z,
        "extra_b": tuple(extra_b),
        "extra_z": tuple(extra_z),
        "secondary_modes": secondary_modes[:2],
        "map_cond_pocon": float(fit["stats"].get("cond_pocon", np.nan)),  # type: ignore[union-attr]
        "map_ill_cond": int(fit["n_ill_conditioned"]),
    }


def _refine_u_mode_and_cov(
    log_target_u,
    u_init: np.ndarray,
    inflate: float = 1.25,
) -> tuple[np.ndarray, np.ndarray]:
    """Refine a posterior mode in unconstrained u-space and compute regularized proposal covariance."""
    d = u_init.size
    bounds = [(-12.0, 12.0)] * d
    res = optimize.minimize(
        lambda u: -float(log_target_u(u)),
        x0=np.clip(u_init, -10.0, 10.0),
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": 40},
    )
    u_mode = np.asarray(res.x, dtype=np.float64)
    neg_H = finite_diff_neg_hessian(log_target_u, u_mode, step=0.08)
    cov = regularized_cov_from_neg_hessian(neg_H, inflate=inflate)
    return u_mode, cov


@dataclass
class CaseAResult:
    """Bayesian Mode A result for a fixed signal (linear ramp or known-date step)."""

    theta_median: float
    theta_sd: float
    cri_95: tuple[float, float]
    p_tail: float
    beta_mean: float
    beta_sd: float
    beta_cri_95: tuple[float, float]
    beta_contraction: float
    f_mean: float
    quad_converged: bool
    quad_rel_diff_theta: float
    quad_abs_diff_ptail: float
    n_jittered_nodes: int
    n_ill_conditioned_nodes: int
    max_cond_pocon: float
    integrator: str = "rotated_is"
    psis_khat: float | None = None
    ess: float | None = None


def fit_case_a_bayesian(
    times: np.ndarray,
    y: np.ndarray,
    signal: np.ndarray,
    harmonics: int = 2,
    period: float = 365.25,
    covariates: np.ndarray | None = None,
    seasonality: str = "stationary",
    tau0: float | tuple[float, ...] | None = None,
    delta_ref: float = 30.0,
    beta_bounds: tuple[float, float] = (0.02, 2.90),
    zeta_bounds: tuple[float, float] = (-11.5, 11.5),
    a_f: float = DEFAULT_A_F,
    b_f: float = DEFAULT_B_F,
    n_gl_coarse: int = 7,
    n_gl_fine: int = 13,
    fixed_alpha_f: float | None = None,
    auto_refine: bool = True,
    integrator: str = "rotated_is",
    n_is_samples: int = 512,
    is_seed: int = 2026053,
    audit_cond: bool | None = None,
) -> CaseAResult:
    """Signal-consistent Case A Bayesian matched filter (v5.4: A10, A13, A14, A16, A18).

    Parameters
    ----------
    tau0 : float | tuple[float, ...] | None
        Short-scale crossover (days). When None (default, Amendment A18), uses
        `default_tau0_grid(times)`: single fixed `1.0` day on monthly/weekly records
        (delta_q05 >= 4d), and log-uniform marginalization over `[min(0.05, 0.25*delta_q05), 2.0]` d
        on daily/sub-daily bursts where the burst resolves tau0 directly.
    integrator : {"rotated_is", "simpson_gl"}
        - "rotated_is" (default, Amendment A13): Hessian-aligned defensive multivariate Student-t
          Sobol QMC importance integrator (~256-512 factorizations), gated by PSIS-khat <= 0.5,
          ESS >= 200, and split-half tolerances, with automatic fallback to "simpson_gl".
        - "simpson_gl": gold-standard non-overlapping composite Simpson + inner GL reference.
    """
    if integrator not in ("rotated_is", "simpson_gl"):
        raise ValueError(f"integrator must be 'rotated_is' or 'simpson_gl', got {integrator!r}")

    t = np.asarray(times, dtype=np.float64)
    tau0_grid = _resolve_tau0_grid(t, tau0)
    marg_tau0 = len(tau0_grid) > 1
    tau0_mid = float(np.sqrt(tau0_grid[0] * tau0_grid[-1])) if marg_tau0 else float(tau0_grid[0])
    y_arr = np.asarray(y, dtype=np.float64)
    s_arr = np.asarray(signal, dtype=np.float64)
    warn_if_delta_ref_extrapolated(t, delta_ref)
    lag = build_lag_cache(t)

    X0 = build_nuisance_design(
        t, harmonics=harmonics, period=period, covariates=covariates, seasonality=seasonality
    )
    cs0 = build_contrast_space(X0)
    z0 = cs0.Q.T @ y_arr
    s0 = cs0.Q.T @ s_arr
    _warn_if_signal_weakly_identified(s_arr, s0)
    m1 = cs0.m - 1
    prior_b_sd = (beta_bounds[1] - beta_bounds[0]) / np.sqrt(12.0)

    def _case_a_diffs(new: dict[str, object], old: dict[str, object]) -> tuple[float, float, float]:
        sd = max(float(new["sd"]), 1e-12)
        d_med = abs(float(new["median"]) - float(old["median"])) / sd
        d_cri = max(
            abs(float(new["cri_95_low"]) - float(old["cri_95_low"])),
            abs(float(new["cri_95_high"]) - float(old["cri_95_high"])),
        ) / sd
        d_pt = abs(float(new["p_tail"]) - float(old["p_tail"]))
        return d_med, d_cri, d_pt

    def _run_rotated_is() -> CaseAResult | None:
        do_audit_nodes = False if audit_cond is None else bool(audit_cond)
        b_lo, b_hi = beta_bounds
        z_lo, z_hi = zeta_bounds
        lo_list = [b_lo, z_lo]
        hi_list = [b_hi, z_hi]
        has_eta = fixed_alpha_f is None
        if has_eta:
            lo_list.append(0.0)
            hi_list.append(1.0)
        if marg_tau0:
            lo_list.append(float(np.log(tau0_grid[0])))
            hi_list.append(float(np.log(tau0_grid[-1])))
        bounds_lo = np.array(lo_list, dtype=np.float64)
        bounds_hi = np.array(hi_list, dtype=np.float64)
        d_sobol = bounds_lo.size
        spans = bounds_hi - bounds_lo

        def _alpha_from_row(row: np.ndarray) -> float:
            b_val = float(row[0])
            lo_af = alpha_f_lower_bound(b_val)
            if not has_eta:
                return float(np.clip(fixed_alpha_f, lo_af, 2.0))  # type: ignore[arg-type]
            return float(lo_af + float(row[2]) * (2.0 - lo_af))

        def _tau0_from_row(row: np.ndarray) -> float:
            if not marg_tau0:
                return tau0_mid
            return float(np.exp(float(row[-1])))

        def _log_post_x(row: np.ndarray) -> float:
            b_val = float(row[0])
            zt_val = float(row[1])
            af_val = _alpha_from_row(row)
            t0_val = _tau0_from_row(row)
            st_v = eval_common_z0_stats(
                lag, cs0, z0, s0, b_val, af_val, zt_val, tau0=t0_val, delta_ref=delta_ref, audit_cond=False
            )
            return float(st_v["loglik_reml_m1"]) + log_prior_zeta_beta(zt_val, a_f=a_f, b_f=b_f)

        # Stage-1a: 32-pt global pure Sobol scan + bounded L-BFGS-B polish + Hessian (~70 evals)
        # Locks onto arbitrarily sharp (beta, zeta, alpha_f[, log_tau0]) ridges (including N~1,400 bursts).
        v_scan = qmc.Sobol(d=d_sobol, scramble=True, seed=is_seed + 197).random_base2(m=5)
        x_scan = bounds_lo[None, :] + v_scan * spans[None, :]
        lp_scan = np.array([_log_post_x(x_scan[i]) for i in range(x_scan.shape[0])], dtype=np.float64)
        w0 = np.clip((x_scan[int(np.argmax(lp_scan))] - bounds_lo) / spans, 0.01, 0.99)

        def _neg_lp_unit(w_vec: np.ndarray) -> float:
            return -_log_post_x(bounds_lo + np.clip(w_vec, 0.0, 1.0) * spans)

        opt_res = optimize.minimize(
            _neg_lp_unit,
            w0,
            method="L-BFGS-B",
            bounds=[(0.0, 1.0)] * d_sobol,
            options={"maxiter": 14, "maxfun": 56, "ftol": 1e-6, "eps": 1e-4},
        )
        w_map = np.clip(np.asarray(opt_res.x, dtype=np.float64), 0.0, 1.0)
        x_map = bounds_lo + w_map * spans

        # Single dpocon condition-number audit at refined MAP node (CR2 / A13)
        st_best = eval_common_z0_stats(
            lag,
            cs0,
            z0,
            s0,
            float(x_map[0]),
            _alpha_from_row(x_map),
            float(x_map[1]),
            tau0=_tau0_from_row(x_map),
            delta_ref=delta_ref,
            audit_cond=True,
        )
        n_jit = int(st_best["jitter_flagged"] > 0.5)
        n_ill = int(st_best["ill_conditioned"] > 0.5)
        max_c = float(st_best["cond_pocon"]) if np.isfinite(st_best["cond_pocon"]) else 0.0

        # Finite-difference Hessian in normalized unit box coordinates (stays strictly inside [0,1]^d)
        w_fd = np.clip(w_map, 0.01, 0.99)
        neg_H_w = finite_diff_neg_hessian(lambda wv: -_neg_lp_unit(wv), w_fd, step=0.005)
        cov_w = regularized_cov_from_neg_hessian(neg_H_w, inflate=1.35, min_eig=4.0, max_eig=1e5)
        cov_hess = (spans[:, None] * cov_w) * spans[None, :]

        # Stage-1b: 80-pt Hessian + Uniform box AMIS pilot covers both razor-sharp
        # N~1,400 burst peaks (via cov_hess) and wide monthly high-beta tails (via Uniform box).
        pilot_prop = build_rosenblatt_t_mixture(
            [x_map], [cov_hess], bounds_lo=bounds_lo, bounds_hi=bounds_hi, defensive_weight=0.25, df=3.0
        )
        x_p, lq_p, _ = sample_rosenblatt_t_mixture(pilot_prop, 96, seed=is_seed + 313, n_replicates=1)
        lw_p = np.empty(x_p.shape[0], dtype=np.float64)
        se_p = np.empty(x_p.shape[0], dtype=np.float64)
        for i in range(x_p.shape[0]):
            b_i = float(x_p[i, 0])
            zt_i = float(x_p[i, 1])
            af_i = _alpha_from_row(x_p[i])
            t0_i = _tau0_from_row(x_p[i])
            st_i = eval_common_z0_stats(
                lag, cs0, z0, s0, b_i, af_i, zt_i, tau0=t0_i, delta_ref=delta_ref, audit_cond=False
            )
            if st_i["jitter_flagged"] > 0.5:
                n_jit += 1
            lp_i = float(st_i["loglik_reml_m1"]) + log_prior_zeta_beta(zt_i, a_f=a_f, b_f=b_f)
            lw_p[i] = lp_i - float(lq_p[i])
            se_p[i] = max(float(st_i["se_cond"]), 1e-12)

        # Stage-2 bijective Rosenblatt rotated truncated Student-t + Uniform box mixture
        proposal = fit_rosenblatt_t_mixture(
            x_p,
            [lw_p, lw_p + 2.5 * np.log(se_p)],
            bounds_lo=bounds_lo,
            bounds_hi=bounds_hi,
            inflations=(1.20, 1.35),
            defensive_weight=0.06,
            df=4.0,
        )

        sampler = NestedRosenblattSobolSampler(
            proposal, initial_samples=n_is_samples, seed=is_seed, n_replicates=4
        )
        log_w_chunks: list[np.ndarray] = []
        locs_chunks: list[np.ndarray] = []
        scales_chunks: list[np.ndarray] = []
        betas_chunks: list[np.ndarray] = []
        fs_chunks: list[np.ndarray] = []
        rep_id_chunks: list[np.ndarray] = []
        total_evals = 0

        def _append_rqmc_batch() -> dict[str, object]:
            nonlocal n_jit, n_ill, max_c, total_evals
            x_pts, log_q, rep_ids = sampler.next_batch()
            m_pts = x_pts.shape[0]
            lw_b = np.empty(m_pts, dtype=np.float64)
            loc_b = np.empty(m_pts, dtype=np.float64)
            sc_b = np.empty(m_pts, dtype=np.float64)
            bt_b = np.empty(m_pts, dtype=np.float64)
            f_b = np.empty(m_pts, dtype=np.float64)

            for idx in range(m_pts):
                b = float(x_pts[idx, 0])
                zt = float(x_pts[idx, 1])
                af = _alpha_from_row(x_pts[idx])
                t0_v = _tau0_from_row(x_pts[idx])
                st = eval_common_z0_stats(
                    lag,
                    cs0,
                    z0,
                    s0,
                    b,
                    af,
                    zt,
                    tau0=t0_v,
                    delta_ref=delta_ref,
                    audit_cond=do_audit_nodes,
                )
                if st["jitter_flagged"] > 0.5:
                    n_jit += 1
                if do_audit_nodes and st["ill_conditioned"] > 0.5:
                    n_ill += 1
                if np.isfinite(st["cond_pocon"]):
                    max_c = max(max_c, float(st["cond_pocon"]))

                lp = float(st["loglik_reml_m1"]) + log_prior_zeta_beta(zt, a_f=a_f, b_f=b_f)
                lw_b[idx] = lp - float(log_q[idx])
                loc_b[idx] = float(st["theta_hat"])
                sc_b[idx] = float(st["se_cond"])
                bt_b[idx] = b
                f_b[idx] = float(special.expit(zt))

            log_w_chunks.append(lw_b)
            locs_chunks.append(loc_b)
            scales_chunks.append(sc_b)
            betas_chunks.append(bt_b)
            fs_chunks.append(f_b)
            rep_id_chunks.append(rep_ids)
            total_evals += m_pts

            lw_all = np.concatenate(log_w_chunks)
            loc_all = np.concatenate(locs_chunks)
            sc_all = np.concatenate(scales_chunks)
            bt_all = np.concatenate(betas_chunks)
            f_all = np.concatenate(fs_chunks)
            rid_all = np.concatenate(rep_id_chunks)

            khat, ess = estimate_psis_khat(lw_all)
            w_all = np.exp(lw_all - float(special.logsumexp(lw_all)))
            summ = student_t_mixture_summary(w_all, loc_all, sc_all, df=m1)

            # Exact leave-one-replicate-out Tukey jackknife SE across the 4 nested Sobol nets
            n_reps = sampler.n_replicates
            loo_summs: list[dict[str, float]] = []
            for r in range(n_reps):
                keep_r = rid_all != r
                w_r = np.exp(lw_all[keep_r] - float(special.logsumexp(lw_all[keep_r])))
                loo_summs.append(
                    student_t_mixture_summary(w_r, loc_all[keep_r], sc_all[keep_r], df=m1)
                )

            sd_ref = max(float(summ["sd"]), 1e-12)
            jack_fac = np.sqrt((n_reps - 1.0) / n_reps)

            def _jack_se(key: str) -> float:
                vals = np.array([s_r[key] for s_r in loo_summs], dtype=np.float64)
                return float(jack_fac * np.sqrt(np.sum((vals - float(np.mean(vals))) ** 2)))

            d_med = _jack_se("median") / sd_ref
            d_cri = max(_jack_se("cri_95_low"), _jack_se("cri_95_high")) / sd_ref
            d_pt = _jack_se("p_tail")

            b_summ = _weighted_1d_summary(bt_all, w_all)
            contraction = 1.0 - (b_summ["sd"] / prior_b_sd) ** 2
            return {
                "summ": summ,
                "b_summ": b_summ,
                "contraction": float(contraction),
                "f_mean": float(np.sum(w_all * f_all)),
                "khat": khat,
                "ess": ess,
                "d_med": d_med,
                "d_cri": d_cri,
                "d_pt": d_pt,
                "n_jit": n_jit,
                "n_ill": n_ill,
                "max_c": max_c,
            }

        def _is_ok(r: dict[str, object], min_ess: float) -> bool:
            return (
                float(r["khat"]) <= 0.5
                and float(r["ess"]) >= min_ess
                and float(r["d_med"]) <= 0.01
                and float(r["d_cri"]) <= 0.01
                and float(r["d_pt"]) <= 1e-3
            )

        res_is = _append_rqmc_batch()
        ok = _is_ok(res_is, min_ess=min(200.0, 0.50 * n_is_samples))
        if (not ok) and auto_refine:
            # Nested digital-net doubling (448 -> 896 -> 1792 -> 3584) with zero wasted work
            max_is_evals = max(6 * n_is_samples, 3072)
            while (not ok) and (total_evals < max_is_evals) and (float(res_is["khat"]) <= 0.65):
                res_is = _append_rqmc_batch()
                ok = _is_ok(res_is, min_ess=200.0)
            if not ok:
                # Automatic fallback to gold-standard Simpson+GL (A13/CR14)
                return None

        summ = res_is["summ"]  # type: ignore[assignment]
        b_summ = res_is["b_summ"]  # type: ignore[assignment]
        if int(res_is["n_jit"]) > 0:
            warnings.warn(
                f"Case A rotated_is triggered fallback jitter on {int(res_is['n_jit'])} nodes.",
                RuntimeWarning,
                stacklevel=3,
            )
        if not ok:
            warnings.warn(
                f"Case A rotated_is did not meet convergence criteria "
                f"(khat={float(res_is['khat']):.3f}, ess={float(res_is['ess']):.1f}, "
                f"d_med={float(res_is['d_med']):.4f}, d_cri={float(res_is['d_cri']):.4f}, "
                f"d_pt={float(res_is['d_pt']):.4f}).",
                RuntimeWarning,
                stacklevel=3,
            )
        return CaseAResult(
            theta_median=float(summ["median"]),  # type: ignore[index]
            theta_sd=float(summ["sd"]),  # type: ignore[index]
            cri_95=(float(summ["cri_95_low"]), float(summ["cri_95_high"])),  # type: ignore[index]
            p_tail=float(summ["p_tail"]),  # type: ignore[index]
            beta_mean=float(b_summ["mean"]),  # type: ignore[index]
            beta_sd=float(b_summ["sd"]),  # type: ignore[index]
            beta_cri_95=(float(b_summ["q025"]), float(b_summ["q975"])),  # type: ignore[index]
            beta_contraction=float(res_is["contraction"]),
            f_mean=float(res_is["f_mean"]),
            quad_converged=ok,
            quad_rel_diff_theta=float(res_is["d_med"]),
            quad_abs_diff_ptail=float(res_is["d_pt"]),
            n_jittered_nodes=int(res_is["n_jit"]),
            n_ill_conditioned_nodes=int(res_is["n_ill"]),
            max_cond_pocon=float(res_is["max_c"]),
            integrator="rotated_is",
            psis_khat=float(res_is["khat"]),
            ess=float(res_is["ess"]),
        )

    if integrator == "rotated_is":
        fast_res = _run_rotated_is()
        if fast_res is not None:
            return fast_res

    # Gold-standard reference (or fallback): non-overlapping composite Simpson + inner GL
    map_info = _coarse_scan_and_map_widths(
        lag,
        cs0,
        z0,
        s0,
        objective="reml_m1",
        tau0=tau0_mid,
        delta_ref=delta_ref,
        beta_bounds=beta_bounds,
        zeta_bounds=zeta_bounds,
        a_f=a_f,
        b_f=b_f,
        fixed_alpha_f=fixed_alpha_f,
    )
    b_map = float(map_info["b_map"])
    z_map = float(map_info["z_map"])
    af_map = float(map_info["af_map"])
    hw_b = float(map_info["hw_b"])
    hw_z = float(map_info["hw_z"])
    extra_b = tuple(map_info["extra_b"])  # type: ignore[arg-type]
    extra_z = tuple(map_info["extra_z"])  # type: ignore[arg-type]
    do_audit_simpson = True if audit_cond is None else bool(audit_cond)

    def evaluate_grid(scale_factor: int, n_gl: int, split_alpha: bool = False) -> dict[str, object]:
        b_panels = make_adaptive_panels(
            beta_bounds[0],
            beta_bounds[1],
            b_map,
            half_width=hw_b,
            n_coarse_side=4 * scale_factor,
            n_dense=8 * scale_factor,
            required_breaks=(ALPHA_F_CORNER_BETA,),
            extra_modes=extra_b,
        )
        z_panels = make_adaptive_panels(
            zeta_bounds[0],
            zeta_bounds[1],
            z_map,
            half_width=hw_z,
            n_coarse_side=4 * scale_factor,
            n_dense=8 * scale_factor,
            extra_modes=extra_z,
        )
        b_nodes, b_w = composite_simpson_1d(b_panels)
        z_nodes, z_w = composite_simpson_1d(z_panels)

        log_w_all: list[float] = []
        locs_all: list[float] = []
        scales_all: list[float] = []
        fs_all: list[float] = []
        log_dens_bz = np.empty((b_nodes.size, z_nodes.size), dtype=np.float64)
        log_tau0_w = -float(np.log(len(tau0_grid)))

        n_jittered = 0
        n_ill_cond = 0
        max_cond = 0.0

        for ib, b in enumerate(b_nodes):
            b_fval = float(b)
            if fixed_alpha_f is not None:
                lo_af = alpha_f_lower_bound(b_fval)
                af_nodes = np.array([float(np.clip(fixed_alpha_f, lo_af, 2.0))], dtype=np.float64)
                af_weights = np.array([1.0], dtype=np.float64)
            else:
                af_nodes, af_weights = gl_alpha_f_rule(
                    b_fval,
                    n_nodes=n_gl,
                    mode=(af_map if split_alpha else None),
                    half_width=(0.20 if split_alpha else None),
                )

            for iz, zt in enumerate(z_nodes):
                zt_fval = float(zt)
                lp_z = log_prior_zeta_beta(zt_fval, a_f=a_f, b_f=b_f)
                log_quad_bz = float(np.log(b_w[ib] * z_w[iz]))
                node_log_terms = np.empty(af_nodes.size * len(tau0_grid), dtype=np.float64)
                nt_idx = 0

                for t0_val in tau0_grid:
                    for af, waf in zip(af_nodes, af_weights):
                        st = eval_common_z0_stats(
                            lag,
                            cs0,
                            z0,
                            s0,
                            b_fval,
                            float(af),
                            zt_fval,
                            tau0=t0_val,
                            delta_ref=delta_ref,
                            audit_cond=do_audit_simpson,
                        )
                        if st["jitter_flagged"] > 0.5:
                            n_jittered += 1
                        if st["ill_conditioned"] > 0.5:
                            n_ill_cond += 1
                        if np.isfinite(st["cond_pocon"]):
                            max_cond = max(max_cond, float(st["cond_pocon"]))

                        lp_node = float(st["loglik_reml_m1"]) + lp_z + float(np.log(waf)) + log_tau0_w
                        node_log_terms[nt_idx] = lp_node
                        nt_idx += 1
                        log_w_all.append(lp_node + log_quad_bz)
                        locs_all.append(float(st["theta_hat"]))
                        scales_all.append(float(st["se_cond"]))
                        fs_all.append(float(special.expit(zt_fval)))

                log_dens_bz[ib, iz] = float(special.logsumexp(node_log_terms))

        log_w_arr = np.asarray(log_w_all, dtype=np.float64)
        log_Z = float(special.logsumexp(log_w_arr))
        w = np.exp(log_w_arr - log_Z)
        summ = student_t_mixture_summary(
            w, np.asarray(locs_all, dtype=np.float64), np.asarray(scales_all, dtype=np.float64), df=m1
        )

        log_marg_b = special.logsumexp(log_dens_bz + np.log(z_w)[None, :], axis=1)
        b_summ = smooth_1d_marginal_summary(b_nodes, b_w, log_marg_b)
        contraction = 1.0 - (b_summ["sd"] / prior_b_sd) ** 2

        return {
            "median": summ["median"],
            "sd": summ["sd"],
            "cri_95_low": summ["cri_95_low"],
            "cri_95_high": summ["cri_95_high"],
            "p_tail": summ["p_tail"],
            "beta_mean": b_summ["mean"],
            "beta_sd": b_summ["sd"],
            "beta_q025": b_summ["q025"],
            "beta_q975": b_summ["q975"],
            "beta_contraction": float(contraction),
            "f_mean": float(np.sum(w * np.asarray(fs_all, dtype=np.float64))),
            "n_jittered": n_jittered,
            "n_ill_cond": n_ill_cond,
            "max_cond": max_cond,
        }

    coarse = evaluate_grid(scale_factor=1, n_gl=n_gl_coarse, split_alpha=False)
    fine = evaluate_grid(scale_factor=2, n_gl=n_gl_fine, split_alpha=False)
    rel_diff_theta, rel_diff_cri, abs_diff_ptail = _case_a_diffs(fine, coarse)
    converged = (rel_diff_theta <= 0.01) and (rel_diff_cri <= 0.01) and (abs_diff_ptail <= 1e-3)

    if (not converged) and auto_refine:
        finer = evaluate_grid(scale_factor=3, n_gl=max(5, (n_gl_fine + 1) // 2), split_alpha=True)
        rel_diff_theta, rel_diff_cri, abs_diff_ptail = _case_a_diffs(finer, fine)
        converged = (rel_diff_theta <= 0.01) and (rel_diff_cri <= 0.01) and (abs_diff_ptail <= 1e-3)
        fine = finer

    if not converged:
        warnings.warn(
            f"Case A quadrature did not meet convergence criteria "
            f"(rel_diff_theta={rel_diff_theta:.4f}, rel_diff_cri={rel_diff_cri:.4f}, "
            f"abs_diff_ptail={abs_diff_ptail:.4f}).",
            RuntimeWarning,
            stacklevel=2,
        )
    if int(fine["n_jittered"]) > 0:
        warnings.warn(
            f"Case A quadrature triggered fallback jitter on {int(fine['n_jittered'])} nodes.",
            RuntimeWarning,
            stacklevel=2,
        )

    return CaseAResult(
        theta_median=float(fine["median"]),
        theta_sd=float(fine["sd"]),
        cri_95=(float(fine["cri_95_low"]), float(fine["cri_95_high"])),
        p_tail=float(fine["p_tail"]),
        beta_mean=float(fine["beta_mean"]),
        beta_sd=float(fine["beta_sd"]),
        beta_cri_95=(float(fine["beta_q025"]), float(fine["beta_q975"])),
        beta_contraction=float(fine["beta_contraction"]),
        f_mean=float(fine["f_mean"]),
        quad_converged=converged,
        quad_rel_diff_theta=rel_diff_theta,
        quad_abs_diff_ptail=abs_diff_ptail,
        n_jittered_nodes=int(fine["n_jittered"]),
        n_ill_conditioned_nodes=int(fine["n_ill_cond"]),
        max_cond_pocon=float(fine["max_cond"]),
        integrator="simpson_gl",
        psis_khat=None,
        ess=None,
    )


def fit_case_a_gprior_bayesian(
    times: np.ndarray,
    y: np.ndarray,
    signal: np.ndarray,
    harmonics: int = 2,
    period: float = 365.25,
    covariates: np.ndarray | None = None,
    seasonality: str = "stationary",
    tau0: float | None = None,
    delta_ref: float = 30.0,
    c_theta: float = 2.0,
    prior_type: str = "normal",
    prior_m1: float = 0.5,
    beta_bounds: tuple[float, float] = (0.02, 2.90),
    zeta_bounds: tuple[float, float] = (-11.5, 11.5),
    a_f: float = DEFAULT_A_F,
    b_f: float = DEFAULT_B_F,
    fixed_alpha_f: float | None = None,
    n_is_samples: int = 512,
    is_seed: int = 2026053,
    auto_refine: bool = True,
) -> dict[str, object]:
    """Case A-g: fixed-signal Bayes factor with physically anchored scale-invariant prior (A9).

    Standardizes the signal by its total excursion Delta_s = max(s) - min(s) so the prior acts
    on total change `theta * Delta_s` across the record (strictly unit-invariant).
    """
    if prior_type not in ("normal", "cauchy_jzs"):
        raise ValueError(f"prior_type must be 'normal' or 'cauchy_jzs', got {prior_type!r}")
    t = np.asarray(times, dtype=np.float64)
    tau0 = _resolve_tau0(t, tau0)
    y_arr = np.asarray(y, dtype=np.float64)
    s_arr = np.asarray(signal, dtype=np.float64)
    warn_if_delta_ref_extrapolated(t, delta_ref)
    delta_s = float(np.max(s_arr) - np.min(s_arr))
    if delta_s <= 0.0:
        raise ValueError("signal must have positive range max(s) - min(s) > 0")
    c_eff = float(c_theta) / delta_s
    lag = build_lag_cache(t)

    X0 = build_nuisance_design(
        t, harmonics=harmonics, period=period, covariates=covariates, seasonality=seasonality
    )
    cs0 = build_contrast_space(X0)
    z0 = cs0.Q.T @ y_arr
    s0 = cs0.Q.T @ s_arr
    _warn_if_signal_weakly_identified(s_arr, s0)
    m0 = cs0.m

    tau2_nodes, tau2_w = (
        (np.array([1.0], dtype=np.float64), np.array([1.0], dtype=np.float64))
        if prior_type == "normal"
        else _cauchy_jzs_tau2_rule(8)
    )
    log_tau2_w = np.log(tau2_w)

    # Locate both M0 and M1 modes in u-space for defensive Student-t mixture proposal
    m0_info = _coarse_scan_and_map_widths(
        lag, cs0, z0, None, "z0_m0", tau0, delta_ref, beta_bounds, zeta_bounds, a_f, b_f, fixed_alpha_f
    )
    m1_info = _coarse_scan_and_map_widths(
        lag, cs0, z0, s0, "z0_m1", tau0, delta_ref, beta_bounds, zeta_bounds, a_f, b_f, fixed_alpha_f
    )

    def make_log_target(is_m1: bool):
        def _fn(u: np.ndarray) -> float:
            b, zt, af, ljac = u_to_params(u, beta_bounds, zeta_bounds, fixed_alpha_f=fixed_alpha_f)
            st = eval_common_z0_stats(
                lag, cs0, z0, s0 if is_m1 else None, b, af, zt, tau0=tau0, delta_ref=delta_ref, audit_cond=False
            )
            ll = float(st["loglik_z0_m1" if is_m1 else "loglik_z0_m0"])
            return ll + log_prior_zeta_beta(zt, a_f=a_f, b_f=b_f) + ljac
        return _fn

    u_m0 = params_to_u(
        float(m0_info["b_map"]), float(m0_info["z_map"]), float(m0_info["af_map"]),
        beta_bounds, zeta_bounds, fixed_alpha_f=fixed_alpha_f,
    )
    u_m1 = params_to_u(
        float(m1_info["b_map"]), float(m1_info["z_map"]), float(m1_info["af_map"]),
        beta_bounds, zeta_bounds, fixed_alpha_f=fixed_alpha_f,
    )
    um0, cov0 = _refine_u_mode_and_cov(make_log_target(False), u_m0, inflate=1.8)
    um1, cov1 = _refine_u_mode_and_cov(make_log_target(True), u_m1, inflate=1.8)
    pilot_prop = build_defensive_t_mixture([um0, um1], [cov0, cov1], df=3.0, defensive_weight=0.25)
    u_p, lq_p, _ = sample_sobol_t_mixture(pilot_prop, 128, seed=is_seed + 313, n_replicates=1)
    lt0 = make_log_target(False)
    lt1 = make_log_target(True)
    lw_p0 = np.array([lt0(u_p[i]) - float(lq_p[i]) for i in range(u_p.shape[0])], dtype=np.float64)
    lw_p1 = np.array([lt1(u_p[i]) - float(lq_p[i]) for i in range(u_p.shape[0])], dtype=np.float64)
    lw_mix = np.logaddexp(
        lw_p0 - float(special.logsumexp(lw_p0)),
        lw_p1 - float(special.logsumexp(lw_p1)),
    )
    proposal = adapt_defensive_t_mixture(
        u_p, lw_mix, [um0, um1], [cov0, cov1], inflate=1.20, df=4.0, defensive_weight=0.08
    )

    def eval_is(n_pts: int, seed: int) -> dict[str, object]:
        u_pts, log_q, rep_ids = sample_sobol_t_mixture(proposal, n_pts, seed=seed, n_replicates=2)
        m_pts = u_pts.shape[0]
        log_m0 = np.empty(m_pts, dtype=np.float64)
        log_m1_node = np.empty(m_pts, dtype=np.float64)
        comp_lw: list[np.ndarray] = []
        comp_loc: list[np.ndarray] = []
        comp_scale: list[np.ndarray] = []
        n_jit = 0

        for idx in range(m_pts):
            b, zt, af, ljac = u_to_params(
                u_pts[idx], beta_bounds, zeta_bounds, fixed_alpha_f=fixed_alpha_f
            )
            st = eval_common_z0_stats(
                lag, cs0, z0, s0, b, af, zt, tau0=tau0, delta_ref=delta_ref, audit_cond=False
            )
            if st["jitter_flagged"] > 0.5:
                n_jit += 1
            rss0 = float(st["rss0"])
            D = float(st["D"])
            r2 = float(st["r2"])
            th = float(st["theta_hat"])
            log_p_z0_m0 = -0.5 * float(st["logdet0"]) - 0.5 * m0 * float(np.log(rss0))
            base = log_p_z0_m0 + log_prior_zeta_beta(zt, a_f=a_f, b_f=b_f) + ljac - float(log_q[idx])
            log_m0[idx] = base

            log_s_ref_sq = log_physical_ref_scale_sq(zt, b, af, tau0=tau0, delta_ref=delta_ref)
            g_eff_vec = np.exp(2.0 * np.log(c_eff) + log_s_ref_sq + np.log(D)) * tau2_nodes
            g_sh = g_eff_vec / (1.0 + g_eff_vec)
            log_bf_q = -0.5 * np.log1p(g_eff_vec) - 0.5 * m0 * np.log1p(-g_sh * r2)
            lw_q = base + log_tau2_w + log_bf_q
            log_m1_node[idx] = float(special.logsumexp(lw_q))

            scale2_q = g_sh * rss0 * (1.0 - g_sh * r2) / (m0 * D)
            comp_lw.append(lw_q)
            comp_loc.append(g_sh * th)
            comp_scale.append(np.sqrt(np.maximum(scale2_q, 1e-30)))

        log_Z0 = float(special.logsumexp(log_m0)) - np.log(m_pts)
        log_Z1 = float(special.logsumexp(log_m1_node)) - np.log(m_pts)
        log_bf10 = log_Z1 - log_Z0
        bf10 = float(np.exp(np.clip(log_bf10, -700.0, 700.0)))
        post_m1 = float(special.expit(np.log(prior_m1 / (1.0 - prior_m1)) + log_bf10))

        khat0, ess0 = estimate_psis_khat(log_m0)
        khat1, ess1 = estimate_psis_khat(log_m1_node)
        khat = max(khat0, khat1)
        ess = min(ess0, ess1)

        lw_all = np.concatenate(comp_lw)
        loc_all = np.concatenate(comp_loc)
        scale_all = np.concatenate(comp_scale)
        w_m1 = np.exp(lw_all - float(special.logsumexp(lw_all)))
        amp = student_t_mixture_summary(w_m1, loc_all, scale_all, df=m0)

        # Independent RQMC replicate check on p_m1 (rep 0 vs rep 1)
        even = np.flatnonzero(rep_ids == 0)
        odd = np.flatnonzero(rep_ids == 1)
        p_e = float(special.expit(np.log(prior_m1 / (1.0 - prior_m1)) + float(special.logsumexp(log_m1_node[even]) - special.logsumexp(log_m0[even]))))
        p_o = float(special.expit(np.log(prior_m1 / (1.0 - prior_m1)) + float(special.logsumexp(log_m1_node[odd]) - special.logsumexp(log_m0[odd]))))
        d_pm1 = 0.5 * abs(p_e - p_o)
        return {
            "bf10": bf10,
            "log_bf10": log_bf10,
            "p_m1": post_m1,
            "theta_cond_m1": amp,
            "c_theta": c_theta,
            "prior_type": prior_type,
            "delta_s": delta_s,
            "psis_khat": khat,
            "ess": ess,
            "abs_diff_p_m1": d_pm1,
            "n_jittered_nodes": n_jit,
            "quad_converged": bool(khat <= 0.5 and ess >= min(200.0, 0.35 * n_pts) and d_pm1 <= 1e-3),
        }

    out = eval_is(n_is_samples, seed=is_seed)
    if (not bool(out["quad_converged"])) and auto_refine:
        out = eval_is(max(2 * n_is_samples, 1024), seed=is_seed + 17)
    return out


def _invert_profile_lr_ci(
    lag: np.ndarray,
    cs0: ContrastSpace,
    z0: np.ndarray,
    s0: np.ndarray,
    ll1_max: float,
    theta_hat: float,
    se_init: float,
    c_crit: float,
    warm_psi: tuple[float, float, float],
    tau0: float,
    delta_ref: float,
    beta_bounds: tuple[float, float],
    zeta_bounds: tuple[float, float],
    fixed_alpha_f: float | None,
) -> tuple[float, float]:
    """Invert T_LR(theta_0) <= c_crit via 1D bracketing + brentq (Amendments A11 & A12).

    Evaluates:
        T_LR(theta_0) = 2 * [ll1_max - sup_psi ell_{z0 - theta_0 s0}(psi | M0)]
    """
    cache_warm: list[tuple[float, float, float]] = [warm_psi]

    def lr_minus_c(theta_0: float) -> float:
        z_shift = z0 - theta_0 * s0
        f0 = fit_joint_z0_mle(
            lag,
            cs0,
            z_shift,
            None,
            objective="z0_m0",
            tau0=tau0,
            delta_ref=delta_ref,
            beta_bounds=beta_bounds,
            zeta_bounds=zeta_bounds,
            fixed_alpha_f=fixed_alpha_f,
            starts=[cache_warm[0], (0.8, -2.5, 0.0)],
            audit_cond=False,
        )
        cache_warm[0] = (float(f0["beta"]), float(f0["zeta"]), float(f0["eta"]))
        lr_val = max(2.0 * (ll1_max - float(f0["loglik"])), 0.0)
        return lr_val - c_crit

    step0 = max(se_init, 1e-6)
    xtol = 1e-3 * step0

    def find_bound(direction: float) -> float:
        cache_warm[0] = warm_psi
        lo_t = theta_hat
        hi_t = theta_hat + direction * 2.0 * step0
        val_hi = lr_minus_c(hi_t)
        n_exp = 0
        while val_hi < 0.0 and n_exp < 14:
            lo_t = hi_t
            hi_t = theta_hat + direction * (2.0 ** (n_exp + 2)) * step0
            val_hi = lr_minus_c(hi_t)
            n_exp += 1
        if val_hi < 0.0:
            return float(hi_t)
        a, b = (lo_t, hi_t) if lo_t < hi_t else (hi_t, lo_t)
        return float(optimize.brentq(lr_minus_c, a, b, xtol=xtol, maxiter=40))

    ci_lo = find_bound(-1.0)
    ci_hi = find_bound(+1.0)
    return (min(ci_lo, ci_hi), max(ci_lo, ci_hi))


def _exact_bootstrap_critical_value(boot_stats: np.ndarray, alpha: float = 0.05) -> float:
    """Finite-sample bootstrap critical value matching p_boot = (1 + #{T* >= T}) / (1 + B).

    Rejects (p_boot <= alpha) iff T > c_crit, ensuring exact 0 in CI <=> p_boot > alpha duality.
    """
    b_arr = np.sort(np.asarray(boot_stats, dtype=np.float64))[::-1]
    n_b = b_arr.size
    k = int(np.floor(alpha * (n_b + 1)))
    if k >= 1:
        return float(b_arr[k - 1])
    return float(b_arr[0])


@dataclass
class CaseAFrequentistResult:
    """Frequentist Mode B result for Case A (Amendments A4 & A11)."""

    theta_hat: float
    lr_stat: float
    p_value_boot: float | None
    ci_95_boot: tuple[float, float] | None
    beta_hat_m0: float
    alpha_f_hat_m0: float
    zeta_hat_m0: float
    beta_hat_m1: float
    alpha_f_hat_m1: float
    zeta_hat_m1: float
    n_boot: int
    n_jittered: int
    n_ill_conditioned: int
    ci_method: str = "profile_lr_inversion_reml"
    beta_hat_reml_m1: float | None = None
    alpha_f_hat_reml_m1: float | None = None
    zeta_hat_reml_m1: float | None = None


def fit_case_a_frequentist(
    times: np.ndarray,
    y: np.ndarray,
    signal: np.ndarray,
    harmonics: int = 2,
    period: float = 365.25,
    covariates: np.ndarray | None = None,
    seasonality: str = "stationary",
    tau0: float | None = None,
    delta_ref: float = 30.0,
    beta_bounds: tuple[float, float] = (0.02, 2.90),
    zeta_bounds: tuple[float, float] = (-11.5, 11.5),
    fixed_alpha_f: float | None = None,
    n_boot: int = 0,
    rng: np.random.Generator | None = None,
    strict_nesting: bool = False,
) -> CaseAFrequentistResult:
    """Case A frequentist profile-LR test on common z0 + REML-calibrated LR-inverted CI (A4, A11).

    - Hypothesis test (theta = 0): calibrated by parametric bootstrap from V0(psi_hat_m0).
    - 95% CI (Amendment A11): nuisance parameters estimated via REML on z1 (`reml_m1`, strictly
      invariant to theta_true and free of profile-ML downward beta bias), calibrating the profile-LR
      critical value c* under V0(psi_reml_1) and inverting T_LR(theta_0) <= c*.
    """
    t = np.asarray(times, dtype=np.float64)
    tau0 = _resolve_tau0(t, tau0)
    y_arr = np.asarray(y, dtype=np.float64)
    s_arr = np.asarray(signal, dtype=np.float64)
    warn_if_delta_ref_extrapolated(t, delta_ref)
    lag = build_lag_cache(t)

    X0 = build_nuisance_design(
        t, harmonics=harmonics, period=period, covariates=covariates, seasonality=seasonality
    )
    cs0 = build_contrast_space(X0)
    z0 = cs0.Q.T @ y_arr
    s0 = cs0.Q.T @ s_arr
    _warn_if_signal_weakly_identified(s_arr, s0)
    m0 = cs0.m

    def compute_lr(
        z_vec: np.ndarray,
        warm_m0: tuple[float, float, float] | None = None,
        do_audit: bool = True,
    ) -> dict[str, object]:
        starts0 = [warm_m0, (0.6, -2.5, 0.0), (1.3, -2.5, 0.0)] if warm_m0 is not None else None
        fit0 = fit_joint_z0_mle(
            lag, cs0, z_vec, None, objective="z0_m0", tau0=tau0, delta_ref=delta_ref,
            beta_bounds=beta_bounds, zeta_bounds=zeta_bounds, fixed_alpha_f=fixed_alpha_f,
            starts=starts0, audit_cond=do_audit,
        )
        warm1 = [(float(fit0["beta"]), float(fit0["zeta"]), float(fit0["eta"])), (1.0, -2.5, 0.0)]
        fit1 = fit_joint_z0_mle(
            lag, cs0, z_vec, s0, objective="z0_m1", tau0=tau0, delta_ref=delta_ref,
            beta_bounds=beta_bounds, zeta_bounds=zeta_bounds, fixed_alpha_f=fixed_alpha_f,
            starts=warm1, audit_cond=do_audit,
        )
        lr = 2.0 * (float(fit1["loglik"]) - float(fit0["loglik"]))
        if lr < -1e-6:
            msg = f"Nested M1 optimizer finished below M0 optimum (lr={lr:.4e})."
            if strict_nesting:
                raise RuntimeError(msg)
            warnings.warn(msg, RuntimeWarning, stacklevel=2)
        return {"fit0": fit0, "fit1": fit1, "lr": max(lr, 0.0) if lr >= -1e-6 else lr}

    obs = compute_lr(z0, do_audit=True)
    fit0 = obs["fit0"]  # type: ignore[assignment]
    fit1 = obs["fit1"]  # type: ignore[assignment]
    lr_obs = float(obs["lr"])
    st0 = fit0["stats"]  # type: ignore[index]
    st1 = fit1["stats"]  # type: ignore[index]
    theta_hat = float(st1["theta_hat"])

    # REML on z1 for unbiased CI nuisance estimation (Amendment A11)
    fit1_reml = fit_joint_z0_mle(
        lag,
        cs0,
        z0,
        s0,
        objective="reml_m1",
        tau0=tau0,
        delta_ref=delta_ref,
        beta_bounds=beta_bounds,
        zeta_bounds=zeta_bounds,
        fixed_alpha_f=fixed_alpha_f,
        starts=[(float(fit1["beta"]), float(fit1["zeta"]), float(fit1["eta"])), (1.2, -2.5, 0.0)],
        audit_cond=True,
    )

    p_val: float | None = None
    ci_95: tuple[float, float] | None = None

    if n_boot > 0:
        gen = np.random.default_rng() if rng is None else rng
        # Note: T_LR is strictly scale-invariant in sigma, so sigma0 = 1.0 gives exact null draws
        chol0 = factorize_intrinsic_cov(
            lag, cs0, float(fit0["beta"]), float(fit0["alpha_f"]), float(fit0["zeta"]),
            tau0=tau0, delta_ref=delta_ref, audit_cond=False,
        )
        L0 = extract_cholesky_lower(chol0.cho_factor)

        chol_reml = factorize_intrinsic_cov(
            lag, cs0, float(fit1_reml["beta"]), float(fit1_reml["alpha_f"]), float(fit1_reml["zeta"]),
            tau0=tau0, delta_ref=delta_ref, audit_cond=False,
        )
        L_reml = extract_cholesky_lower(chol_reml.cho_factor)

        warm0 = (float(fit0["beta"]), float(fit0["zeta"]), float(fit0["eta"]))
        warm_reml = (float(fit1_reml["beta"]), float(fit1_reml["zeta"]), float(fit1_reml["eta"]))
        lr_boot_h0 = np.empty(n_boot, dtype=np.float64)
        lr_boot_ci = np.empty(n_boot, dtype=np.float64)

        same_cov = (
            abs(float(fit0["beta"]) - float(fit1_reml["beta"])) < 1e-3
            and abs(float(fit0["zeta"]) - float(fit1_reml["zeta"])) < 1e-2
            and abs(float(fit0["alpha_f"]) - float(fit1_reml["alpha_f"])) < 1e-2
        )

        for b_idx in range(n_boot):
            u_draw = gen.normal(size=m0)
            z_null = L0 @ u_draw
            lr_b = float(compute_lr(z_null, warm_m0=warm0, do_audit=False)["lr"])
            lr_boot_h0[b_idx] = lr_b
            if same_cov:
                lr_boot_ci[b_idx] = lr_b
            else:
                z_reml = L_reml @ u_draw
                lr_boot_ci[b_idx] = float(
                    compute_lr(z_reml, warm_m0=warm_reml, do_audit=False)["lr"]
                )

        p_val = float((1 + np.sum(lr_boot_h0 >= lr_obs)) / (1 + n_boot))
        c_crit = _exact_bootstrap_critical_value(lr_boot_ci, alpha=0.05)
        se_init = float(st1["se_cond"])
        ci_95 = _invert_profile_lr_ci(
            lag=lag,
            cs0=cs0,
            z0=z0,
            s0=s0,
            ll1_max=float(fit1["loglik"]),
            theta_hat=theta_hat,
            se_init=se_init,
            c_crit=c_crit,
            warm_psi=(float(fit1["beta"]), float(fit1["zeta"]), float(fit1["eta"])),
            tau0=tau0,
            delta_ref=delta_ref,
            beta_bounds=beta_bounds,
            zeta_bounds=zeta_bounds,
            fixed_alpha_f=fixed_alpha_f,
        )

    return CaseAFrequentistResult(
        theta_hat=theta_hat,
        lr_stat=lr_obs,
        p_value_boot=p_val,
        ci_95_boot=ci_95,
        beta_hat_m0=float(fit0["beta"]),
        alpha_f_hat_m0=float(fit0["alpha_f"]),
        zeta_hat_m0=float(fit0["zeta"]),
        beta_hat_m1=float(fit1["beta"]),
        alpha_f_hat_m1=float(fit1["alpha_f"]),
        zeta_hat_m1=float(fit1["zeta"]),
        n_boot=n_boot,
        n_jittered=int(fit0["n_jittered"]) + int(fit1["n_jittered"]) + int(fit1_reml["n_jittered"]),
        n_ill_conditioned=(
            int(fit0["n_ill_conditioned"])
            + int(fit1["n_ill_conditioned"])
            + int(fit1_reml["n_ill_conditioned"])
        ),
        ci_method="profile_lr_inversion_reml",
        beta_hat_reml_m1=float(fit1_reml["beta"]),
        alpha_f_hat_reml_m1=float(fit1_reml["alpha_f"]),
        zeta_hat_reml_m1=float(fit1_reml["zeta"]),
    )


def fit_case_b_sup_lr_statistic(
    times: np.ndarray,
    y: np.ndarray,
    harmonics: int = 2,
    period: float = 365.25,
    covariates: np.ndarray | None = None,
    seasonality: str = "stationary",
    tau0: float | None = None,
    delta_ref: float = 30.0,
    trim_frac: float = 0.12,
    top_k: int = 10,
    min_peak_sep_frac: float = 0.03,
    beta_bounds: tuple[float, float] = (0.02, 2.90),
    zeta_bounds: tuple[float, float] = (-11.5, 11.5),
    fixed_alpha_f: float | None = None,
    strict_nesting: bool = False,
    audit_cond: bool = True,
) -> dict[str, object]:
    """Frequentist Mode B sup-LR statistic strictly on the COMMON contrast vector z0 (A12).

    Architecture:
      1. Multi-start joint (beta, zeta, eta) MLE under M0.
      2. Single-Cholesky scan of ALL candidates at fixed psi_0_hat.
      3. Time-separated non-maximum suppression (min_sep = min_peak_sep_frac * T) selecting top-k
         peaks across the time span (burst-safe), plus immediate neighbors of the winning peak.
      4. Explicit nesting check (warns/raises on lr < -1e-6; never hides optimizer failure).
    """
    t = np.asarray(times, dtype=np.float64)
    tau0 = _resolve_tau0(t, tau0)
    y_arr = np.asarray(y, dtype=np.float64)
    warn_if_delta_ref_extrapolated(t, delta_ref)
    lag = build_lag_cache(t)

    X0 = build_nuisance_design(
        t, harmonics=harmonics, period=period, covariates=covariates, seasonality=seasonality
    )
    cs0 = build_contrast_space(X0)
    z0 = cs0.Q.T @ y_arr
    m0 = cs0.m

    candidates, trim_window = trim_candidate_dates_by_time(t, p0=cs0.rank, trim_frac=trim_frac)
    if candidates.size == 0:
        raise ValueError("No valid candidate dates remain after time-span trimming")

    fit0 = fit_joint_z0_mle(
        lag, cs0, z0, None, objective="z0_m0", tau0=tau0, delta_ref=delta_ref,
        beta_bounds=beta_bounds, zeta_bounds=zeta_bounds, fixed_alpha_f=fixed_alpha_f,
        audit_cond=audit_cond,
    )
    ll0_max = float(fit0["loglik"])
    b0_hat = float(fit0["beta"])
    z0_hat = float(fit0["zeta"])
    af0_hat = float(fit0["alpha_f"])
    eta0_hat = float(fit0["eta"])

    chol0 = factorize_intrinsic_cov(
        lag, cs0, beta=b0_hat, alpha_f=af0_hat, zeta=z0_hat, tau0=tau0, delta_ref=delta_ref, audit_cond=False
    )
    V0_inv_z0 = linalg.cho_solve(chol0.cho_factor, z0, check_finite=False)
    rss0 = float(z0 @ V0_inv_z0)

    s0_list = [cs0.Q.T @ (t >= t0).astype(np.float64) for t0 in candidates]
    fixed_lrs = np.empty(candidates.size, dtype=np.float64)
    for k, s0_tilde in enumerate(s0_list):
        st_k = eval_signal_given_factorization(chol0, V0_inv_z0, rss0, m0, s0_tilde)
        fixed_lrs[k] = 2.0 * (float(st_k["loglik_z0_m1"]) - ll0_max)

    # Burst-safe time-separated local-maxima peak selection (Amendment A12)
    t_span = float(t.max() - t.min())
    min_sep = float(min_peak_sep_frac) * t_span
    top_indices = _select_time_separated_peaks(candidates, fixed_lrs, top_k=top_k, min_sep=min_sep)
    k_refine = int(top_indices.size)

    best_lr = -np.inf
    best_cand_idx = int(top_indices[0])
    best_t0 = float(candidates[best_cand_idx])
    best_theta = 0.0
    best_se = 1.0
    best_ll1 = ll0_max
    best_init_rank = 0
    best_psi1 = (b0_hat, af0_hat, z0_hat)
    best_eta1 = eta0_hat
    n_nesting_violations = 0
    n_jittered = int(fit0["n_jittered"])
    n_ill_cond = int(fit0["n_ill_conditioned"])

    evaluated: set[int] = set()

    def _eval_candidate(cand_idx: int, rank_idx: int) -> None:
        nonlocal best_lr, best_cand_idx, best_t0, best_theta, best_se, best_ll1
        nonlocal best_init_rank, best_psi1, best_eta1, n_nesting_violations, n_jittered, n_ill_cond
        if cand_idx in evaluated:
            return
        evaluated.add(cand_idx)
        s0_tilde = s0_list[cand_idx]
        fit1 = fit_joint_z0_mle(
            lag,
            cs0,
            z0,
            s0_tilde,
            objective="z0_m1",
            tau0=tau0,
            delta_ref=delta_ref,
            beta_bounds=beta_bounds,
            zeta_bounds=zeta_bounds,
            fixed_alpha_f=fixed_alpha_f,
            starts=[(b0_hat, z0_hat, eta0_hat)],
            audit_cond=audit_cond,
        )
        n_jittered += int(fit1["n_jittered"])
        n_ill_cond += int(fit1["n_ill_conditioned"])
        lr = 2.0 * (float(fit1["loglik"]) - ll0_max)
        if lr < -1e-6:
            n_nesting_violations += 1
            msg = (
                f"Nested M1 optimizer finished below M0 optimum at t0={candidates[cand_idx]:.2f} "
                f"(lr={lr:.4e})."
            )
            if strict_nesting:
                raise RuntimeError(msg)
            warnings.warn(msg, RuntimeWarning, stacklevel=3)

        if lr > best_lr:
            best_lr = lr
            best_cand_idx = cand_idx
            best_t0 = float(candidates[cand_idx])
            best_theta = float(fit1["stats"]["theta_hat"])  # type: ignore[index]
            best_se = float(fit1["stats"]["se_cond"])  # type: ignore[index]
            best_ll1 = float(fit1["loglik"])
            best_init_rank = rank_idx
            best_psi1 = (float(fit1["beta"]), float(fit1["alpha_f"]), float(fit1["zeta"]))
            best_eta1 = float(fit1["eta"])

    for rank_idx, cand_idx in enumerate(top_indices):
        _eval_candidate(int(cand_idx), int(rank_idx))

    # Refine immediate neighbors of winning peak (CR4 / A12)
    win_idx = best_cand_idx
    for nb in (win_idx - 1, win_idx + 1):
        if 0 <= nb < candidates.size:
            _eval_candidate(nb, best_init_rank)

    top_k_stable = (k_refine == int(candidates.size)) or (best_init_rank < max(k_refine - 2, 1))
    return {
        "sup_lr": float(best_lr if best_lr < -1e-6 else max(best_lr, 0.0)),
        "t0_hat": best_t0,
        "theta_hat_cond_t0": best_theta,
        "se_cond_t0": best_se,
        "ll1_hat": best_ll1,
        "beta_hat_m0": b0_hat,
        "alpha_f_hat_m0": af0_hat,
        "zeta_hat_m0": z0_hat,
        "psi_hat_m1": best_psi1,
        "eta_hat_m1": best_eta1,
        "n_candidates": int(candidates.size),
        "trim_window": trim_window,
        "top_k_used": k_refine,
        "winner_initial_rank": best_init_rank,
        "top_k_stable": top_k_stable,
        "n_nesting_violations": n_nesting_violations,
        "n_jittered": n_jittered,
        "n_ill_conditioned": n_ill_cond,
    }


def fit_case_b_frequentist(
    times: np.ndarray,
    y: np.ndarray,
    harmonics: int = 2,
    period: float = 365.25,
    covariates: np.ndarray | None = None,
    seasonality: str = "stationary",
    tau0: float | None = None,
    delta_ref: float = 30.0,
    trim_frac: float = 0.12,
    top_k: int = 10,
    min_peak_sep_frac: float = 0.03,
    beta_bounds: tuple[float, float] = (0.02, 2.90),
    zeta_bounds: tuple[float, float] = (-11.5, 11.5),
    fixed_alpha_f: float | None = None,
    n_boot: int = 0,
    compute_cond_ci: bool = True,
    rng: np.random.Generator | None = None,
    strict_nesting: bool = False,
) -> dict[str, object]:
    """Full-rescan parametric bootstrap calibration for Case B common-z0 sup-LR (Amendment A12).

    When `n_boot > 0`, returns:
      - `p_value_boot`: null parametric bootstrap p-value of T_sup-LR.
      - `ci_95_simultaneous_t0_hat`: simultaneous post-selection CI obtained by inverting
        T_LR(theta_0; t0_hat) <= c_crit_sup_lr (zero extra bootstrap draws; exact null coherence
        0 in CI <=> p_value_boot > 0.05; conservative post-selection coverage when localized).
      - `ci_95_cond_t0_hat`: Case A REML-calibrated profile-LR CI conditional on t0_hat (when
        `compute_cond_ci=True`; explicitly conditional on date selection).
    """
    t = np.asarray(times, dtype=np.float64)
    tau0 = _resolve_tau0(t, tau0)
    obs = fit_case_b_sup_lr_statistic(
        t,
        y,
        harmonics=harmonics,
        period=period,
        covariates=covariates,
        seasonality=seasonality,
        tau0=tau0,
        delta_ref=delta_ref,
        trim_frac=trim_frac,
        top_k=top_k,
        min_peak_sep_frac=min_peak_sep_frac,
        beta_bounds=beta_bounds,
        zeta_bounds=zeta_bounds,
        fixed_alpha_f=fixed_alpha_f,
        strict_nesting=strict_nesting,
    )
    obs["p_value_boot"] = None
    obs["ci_95_simultaneous_t0_hat"] = None
    obs["ci_95_cond_t0_hat"] = None
    obs["n_boot"] = n_boot

    if n_boot <= 0:
        return obs

    y_arr = np.asarray(y, dtype=np.float64)
    lag = build_lag_cache(t)
    X0 = build_nuisance_design(
        t, harmonics=harmonics, period=period, covariates=covariates, seasonality=seasonality
    )
    cs0 = build_contrast_space(X0)
    z0 = cs0.Q.T @ y_arr
    m0 = cs0.m

    gen = np.random.default_rng() if rng is None else rng

    b0 = float(obs["beta_hat_m0"])
    af0 = float(obs["alpha_f_hat_m0"])
    zt0 = float(obs["zeta_hat_m0"])
    chol0 = factorize_intrinsic_cov(
        lag, cs0, beta=b0, alpha_f=af0, zeta=zt0, tau0=tau0, delta_ref=delta_ref, audit_cond=False
    )
    L0 = extract_cholesky_lower(chol0.cho_factor)

    lr_boot = np.empty(n_boot, dtype=np.float64)
    for b_idx in range(n_boot):
        y_null = cs0.Q @ (L0 @ gen.normal(size=m0))
        res_null = fit_case_b_sup_lr_statistic(
            t,
            y_null,
            harmonics=harmonics,
            period=period,
            covariates=covariates,
            seasonality=seasonality,
            tau0=tau0,
            delta_ref=delta_ref,
            trim_frac=trim_frac,
            top_k=top_k,
            min_peak_sep_frac=min_peak_sep_frac,
            beta_bounds=beta_bounds,
            zeta_bounds=zeta_bounds,
            fixed_alpha_f=fixed_alpha_f,
            strict_nesting=strict_nesting,
            audit_cond=False,
        )
        lr_boot[b_idx] = float(res_null["sup_lr"])

    p_val = float((1 + np.sum(lr_boot >= float(obs["sup_lr"]))) / (1 + n_boot))
    c_sup = _exact_bootstrap_critical_value(lr_boot, alpha=0.05)

    t0_hat = float(obs["t0_hat"])
    s_hat = (t >= t0_hat).astype(np.float64)
    s0_hat = cs0.Q.T @ s_hat
    b1, _, zt1 = obs["psi_hat_m1"]  # type: ignore[misc]
    eta1 = float(obs["eta_hat_m1"])

    ci_sim = _invert_profile_lr_ci(
        lag=lag,
        cs0=cs0,
        z0=z0,
        s0=s0_hat,
        ll1_max=float(obs["ll1_hat"]),
        theta_hat=float(obs["theta_hat_cond_t0"]),
        se_init=float(obs["se_cond_t0"]),
        c_crit=c_sup,
        warm_psi=(float(b1), float(zt1), eta1),
        tau0=tau0,
        delta_ref=delta_ref,
        beta_bounds=beta_bounds,
        zeta_bounds=zeta_bounds,
        fixed_alpha_f=fixed_alpha_f,
    )

    ci_cond: tuple[float, float] | None = None
    if compute_cond_ci:
        res_cond = fit_case_a_frequentist(
            t,
            y_arr,
            s_hat,
            harmonics=harmonics,
            period=period,
            covariates=covariates,
            seasonality=seasonality,
            tau0=tau0,
            delta_ref=delta_ref,
            beta_bounds=beta_bounds,
            zeta_bounds=zeta_bounds,
            fixed_alpha_f=fixed_alpha_f,
            n_boot=n_boot,
            rng=gen,
            strict_nesting=strict_nesting,
        )
        ci_cond = res_cond.ci_95_boot

    obs["p_value_boot"] = p_val
    obs["c_crit_sup_lr"] = c_sup
    obs["ci_95_simultaneous_t0_hat"] = ci_sim
    obs["ci_95_cond_t0_hat"] = ci_cond
    obs["sup_lr_boot_draws"] = lr_boot
    return obs


def fit_case_b_gprior_bayesian(
    times: np.ndarray,
    y: np.ndarray,
    harmonics: int = 2,
    period: float = 365.25,
    covariates: np.ndarray | None = None,
    seasonality: str = "stationary",
    tau0: float | None = None,
    delta_ref: float = 30.0,
    trim_frac: float = 0.12,
    prior_m1: float = 0.5,
    c_theta: float = 2.0,
    prior_type: str = "normal",
    beta_bounds: tuple[float, float] = (0.02, 2.90),
    zeta_bounds: tuple[float, float] = (-11.5, 11.5),
    a_f: float = DEFAULT_A_F,
    b_f: float = DEFAULT_B_F,
    n_gl_coarse: int = 7,
    n_gl_fine: int = 13,
    fixed_alpha_f: float | None = None,
    auto_refine: bool = True,
    integrator: str = "rotated_is",
    n_is_samples: int = 512,
    is_seed: int = 2026053,
    n_mode_peaks: int = 3,
    min_peak_sep_frac: float = 0.03,
    audit_cond: bool | None = None,
) -> dict[str, object]:
    """Bayesian Mode A unknown-date step inference via physically anchored scale-invariant prior (v5.4).

    Implements:
      - Physically anchored step prior theta | sigma^2, psi ~ N(0, c_theta^2 sigma^2 s_ref^2(psi)),
        i.e. g_eff(t0, psi) = c_theta^2 * s_ref^2(psi) * D_t0(psi), with optional zero-Cholesky
        JZS/Cauchy scale mixture (`prior_type="cauchy_jzs"`, Amendment A9).
      - Time-uniform candidate date prior (Amendment A1).
      - Union-of-modes proposal/grid covering M0 + top 3-5 time-separated M_{t0} modes (A12/CR15).
      - Operational Hessian-aligned Sobol Student-t importance integrator (`rotated_is`) with
        PSIS-khat <= 0.5 and ESS >= 200 gate + automatic fallback to `simpson_gl` (A13/CR14).
      - Single Cholesky factorization per (beta, zeta, alpha_f) node reused across all K candidates.
    """
    if prior_type not in ("normal", "cauchy_jzs"):
        raise ValueError(f"prior_type must be 'normal' or 'cauchy_jzs', got {prior_type!r}")
    if integrator not in ("rotated_is", "simpson_gl"):
        raise ValueError(f"integrator must be 'rotated_is' or 'simpson_gl', got {integrator!r}")

    t = np.asarray(times, dtype=np.float64)
    tau0 = _resolve_tau0(t, tau0)
    y_arr = np.asarray(y, dtype=np.float64)
    warn_if_delta_ref_extrapolated(t, delta_ref)
    lag = build_lag_cache(t)

    X0 = build_nuisance_design(
        t, harmonics=harmonics, period=period, covariates=covariates, seasonality=seasonality
    )
    cs0 = build_contrast_space(X0)
    z0 = cs0.Q.T @ y_arr
    m0 = cs0.m

    candidates, trim_window = trim_candidate_dates_by_time(t, p0=cs0.rank, trim_frac=trim_frac)
    if candidates.size == 0:
        raise ValueError("No valid candidate dates remain after time-span trimming")

    date_prior = time_uniform_date_prior(candidates, trim_window, times=t)
    log_date_prior_vec = np.log(np.maximum(date_prior, 1e-300))
    s0_list = [cs0.Q.T @ (t >= t0).astype(np.float64) for t0 in candidates]

    tau2_nodes, tau2_w = (
        (np.array([1.0], dtype=np.float64), np.array([1.0], dtype=np.float64))
        if prior_type == "normal"
        else _cauchy_jzs_tau2_rule(8)
    )
    log_tau2_w = np.log(tau2_w)
    log_c2 = 2.0 * float(np.log(c_theta))

    # Locate M0 MAP and top time-separated M_{t0} MAPs (A12 / CR15)
    m0_info = _coarse_scan_and_map_widths(
        lag, cs0, z0, None, objective="z0_m0", tau0=tau0, delta_ref=delta_ref,
        beta_bounds=beta_bounds, zeta_bounds=zeta_bounds, a_f=a_f, b_f=b_f,
        fixed_alpha_f=fixed_alpha_f,
    )
    chol_m0 = factorize_intrinsic_cov(
        lag, cs0, float(m0_info["b_map"]), float(m0_info["af_map"]), float(m0_info["z_map"]),
        tau0=tau0, delta_ref=delta_ref, audit_cond=False,
    )
    V0_inv_z0_m0 = linalg.cho_solve(chol_m0.cho_factor, z0, check_finite=False)
    rss0_m0 = float(z0 @ V0_inv_z0_m0)
    r2_scan = np.array(
        [
            eval_signal_given_factorization(chol_m0, V0_inv_z0_m0, rss0_m0, m0, s0_k)["r2"]
            for s0_k in s0_list
        ],
        dtype=np.float64,
    )
    t_span = float(t.max() - t.min())
    peak_indices = _select_time_separated_peaks(
        candidates, r2_scan, top_k=max(1, int(n_mode_peaks)), min_sep=float(min_peak_sep_frac) * t_span
    )

    m1_infos: list[dict[str, object]] = []
    for p_idx in peak_indices:
        m1_infos.append(
            _coarse_scan_and_map_widths(
                lag, cs0, z0, s0_list[int(p_idx)], objective="z0_m1", tau0=tau0, delta_ref=delta_ref,
                beta_bounds=beta_bounds, zeta_bounds=zeta_bounds, a_f=a_f, b_f=b_f,
                fixed_alpha_f=fixed_alpha_f,
            )
        )

    S_mat = np.column_stack(s0_list)
    s_norm2_all = np.einsum("ij,ij->j", S_mat, S_mat)
    if np.any(s_norm2_all <= 1e-24):
        raise ValueError("A candidate step vector lies inside the nuisance column space X_0")
    n_cand = int(candidates.size)
    prune_log_gap = 40.0
    prior_odds_log = float(np.log(prior_m1 / (1.0 - prior_m1)))

    def _eval_node_candidates(
        b_fval: float,
        af_fval: float,
        zt_fval: float,
        base_weight_offset: float,
        do_audit: bool,
    ) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool, bool, float]:
        """Evaluate M0 log-term and all K candidates at one (beta, alpha_f, zeta) node."""
        chol = factorize_intrinsic_cov(
            lag, cs0, beta=b_fval, alpha_f=af_fval, zeta=zt_fval,
            tau0=tau0, delta_ref=delta_ref, audit_cond=do_audit,
        )
        L_low = chol.cho_factor[0]
        w_z = linalg.solve_triangular(L_low, z0, lower=True, check_finite=False)
        W = linalg.solve_triangular(L_low, S_mat, lower=True, check_finite=False)
        rss0 = float(w_z @ w_z)
        log_p_z0_m0 = -0.5 * chol.logdet - 0.5 * m0 * float(np.log(rss0))
        base_lw = log_p_z0_m0 + base_weight_offset

        D_vec = np.einsum("ij,ij->j", W, W)
        b_vec = W.T @ w_z
        theta_vec = b_vec / D_vec
        r2_vec = np.clip((b_vec * b_vec) / (D_vec * rss0), 0.0, 1.0 - 1e-15)

        # Physically anchored scale-invariant g_eff(t0, psi) = c_theta^2 * s_ref^2(psi) * D_t0
        log_s_ref_sq = log_physical_ref_scale_sq(zt_fval, b_fval, af_fval, tau0=tau0, delta_ref=delta_ref)
        g_eff_base = np.exp(log_c2 + log_s_ref_sq + np.log(D_vec))  # shape (K,)

        if tau2_nodes.size == 1:
            g_sh = g_eff_base / (1.0 + g_eff_base)
            log_bf_vec = -0.5 * np.log1p(g_eff_base) - 0.5 * m0 * np.log1p(-g_sh * r2_vec)
            lw_cand = base_lw + log_date_prior_vec + log_bf_vec  # (K,)
            loc_comp = g_sh * theta_vec
            scale_comp = np.sqrt(np.maximum(g_sh * rss0 * (1.0 - g_sh * r2_vec) / (m0 * D_vec), 1e-30))
            lw_comp = lw_cand
        else:
            # Broadcast over (Q, K) with zero extra Cholesky factorizations
            g_mat = tau2_nodes[:, None] * g_eff_base[None, :]
            g_sh = g_mat / (1.0 + g_mat)
            log_bf_mat = -0.5 * np.log1p(g_mat) - 0.5 * m0 * np.log1p(-g_sh * r2_vec[None, :])
            lw_mat = base_lw + log_date_prior_vec[None, :] + log_tau2_w[:, None] + log_bf_mat
            lw_cand = special.logsumexp(lw_mat, axis=0)  # (K,)
            loc_comp = (g_sh * theta_vec[None, :]).ravel()
            scale_comp = np.sqrt(
                np.maximum(g_sh * rss0 * (1.0 - g_sh * r2_vec[None, :]) / (m0 * D_vec[None, :]), 1e-30)
            ).ravel()
            lw_comp = lw_mat.ravel()

        return (
            base_lw,
            lw_cand,
            lw_comp,
            loc_comp,
            scale_comp,
            D_vec,
            chol.jitter_flagged,
            chol.ill_conditioned,
            chol.cond_pocon,
        )

    def _case_b_diffs(new: dict[str, object], old: dict[str, object]) -> dict[str, float]:
        tn = new["theta_cond_m1"]  # type: ignore[assignment]
        to = old["theta_cond_m1"]  # type: ignore[assignment]
        sd = max(float(tn["sd"]), 1e-12)  # type: ignore[index]
        return {
            "abs_diff_log_bf10": abs(float(new["log_bf10"]) - float(old["log_bf10"])),
            "abs_diff_p_m1": abs(float(new["p_m1"]) - float(old["p_m1"])),
            "abs_diff_p_tail_m1": abs(float(tn["p_tail"]) - float(to["p_tail"])),  # type: ignore[index]
            "rel_diff_theta": abs(float(tn["median"]) - float(to["median"])) / sd,  # type: ignore[index]
            "rel_diff_cri": max(
                abs(float(tn["cri_95_low"]) - float(to["cri_95_low"])),  # type: ignore[index]
                abs(float(tn["cri_95_high"]) - float(to["cri_95_high"])),  # type: ignore[index]
            ) / sd,
        }

    def _case_b_ok(d: dict[str, float]) -> bool:
        return (
            d["abs_diff_p_m1"] <= 1e-3
            and d["abs_diff_p_tail_m1"] <= 1e-3
            and d["rel_diff_theta"] <= 0.01
            and d["rel_diff_cri"] <= 0.01
        )

    def _run_rotated_is() -> dict[str, object] | None:
        do_audit_nodes = False if audit_cond is None else bool(audit_cond)

        def make_lt(s0_opt: np.ndarray | None, obj: str):
            key = "loglik_z0_m0" if s0_opt is None else "loglik_z0_m1"

            def _fn(u: np.ndarray) -> float:
                b, zt, af, ljac = u_to_params(u, beta_bounds, zeta_bounds, fixed_alpha_f=fixed_alpha_f)
                st = eval_common_z0_stats(
                    lag, cs0, z0, s0_opt, b, af, zt, tau0=tau0, delta_ref=delta_ref, audit_cond=False
                )
                return float(st[key]) + log_prior_zeta_beta(zt, a_f=a_f, b_f=b_f) + ljac

            return _fn

        mode_us: list[np.ndarray] = []
        mode_covs: list[np.ndarray] = []
        u0_init = params_to_u(
            float(m0_info["b_map"]), float(m0_info["z_map"]), float(m0_info["af_map"]),
            beta_bounds, zeta_bounds, fixed_alpha_f=fixed_alpha_f,
        )
        um0, cov0 = _refine_u_mode_and_cov(make_lt(None, "z0_m0"), u0_init, inflate=1.8)
        mode_us.append(um0)
        mode_covs.append(cov0)

        for p_idx, m1_i in zip(peak_indices, m1_infos):
            u1_init = params_to_u(
                float(m1_i["b_map"]), float(m1_i["z_map"]), float(m1_i["af_map"]),
                beta_bounds, zeta_bounds, fixed_alpha_f=fixed_alpha_f,
            )
            um1, cov1 = _refine_u_mode_and_cov(
                make_lt(s0_list[int(p_idx)], "z0_m1"), u1_init, inflate=1.8
            )
            mode_us.append(um1)
            mode_covs.append(cov1)

        # Stage-1 AMIS pilot (128 pts) adapts proposal to the full curved (M0 + M1) ridge
        pilot_prop = build_defensive_t_mixture(mode_us, mode_covs, df=3.0, defensive_weight=0.25)
        u_p, lq_p, _ = sample_sobol_t_mixture(pilot_prop, 128, seed=is_seed + 313, n_replicates=1)
        lw_p0 = np.empty(u_p.shape[0], dtype=np.float64)
        lw_p1 = np.empty(u_p.shape[0], dtype=np.float64)
        for idx in range(u_p.shape[0]):
            b, zt, af, ljac = u_to_params(
                u_p[idx], beta_bounds, zeta_bounds, fixed_alpha_f=fixed_alpha_f
            )
            offset = log_prior_zeta_beta(zt, a_f=a_f, b_f=b_f) + ljac - float(lq_p[idx])
            base_lw, lw_cand, *_ = _eval_node_candidates(b, af, zt, offset, do_audit=False)
            lw_p0[idx] = base_lw
            lw_p1[idx] = float(special.logsumexp(lw_cand))
        # Equal-weight mixture of normalized M0 and M1 posteriors so both models are well-covered
        lw_mix = np.logaddexp(
            lw_p0 - float(special.logsumexp(lw_p0)),
            lw_p1 - float(special.logsumexp(lw_p1)),
        )
        proposal = adapt_defensive_t_mixture(
            u_p, lw_mix, mode_us, mode_covs, inflate=1.20, df=4.0, defensive_weight=0.08
        )

        def eval_is(n_pts: int, seed: int) -> dict[str, object]:
            u_pts, log_q, rep_ids = sample_sobol_t_mixture(proposal, n_pts, seed=seed, n_replicates=2)
            m_pts = u_pts.shape[0]
            log_m0_arr = np.empty(m_pts, dtype=np.float64)
            log_m1_node = np.empty(m_pts, dtype=np.float64)
            t0_logacc = np.full(n_cand, -np.inf, dtype=np.float64)

            # Independent RQMC replicate accumulators (rep 0 vs rep 1)
            t0_even = np.full(n_cand, -np.inf, dtype=np.float64)
            t0_odd = np.full(n_cand, -np.inf, dtype=np.float64)
            keep_lw: list[np.ndarray] = []
            keep_loc: list[np.ndarray] = []
            keep_scale: list[np.ndarray] = []
            keep_is_even: list[np.ndarray] = []
            running_max = -np.inf
            n_jit = 0
            n_ill = int(m0_info["map_ill_cond"])
            max_c = float(m0_info["map_cond_pocon"]) if np.isfinite(float(m0_info["map_cond_pocon"])) else 0.0

            for idx in range(m_pts):
                b, zt, af, ljac = u_to_params(
                    u_pts[idx], beta_bounds, zeta_bounds, fixed_alpha_f=fixed_alpha_f
                )
                offset = log_prior_zeta_beta(zt, a_f=a_f, b_f=b_f) + ljac - float(log_q[idx])
                (
                    base_lw,
                    lw_cand,
                    lw_comp,
                    loc_comp,
                    scale_comp,
                    _,
                    jit_f,
                    ill_f,
                    c_val,
                ) = _eval_node_candidates(b, af, zt, offset, do_audit=do_audit_nodes)

                if jit_f:
                    n_jit += 1
                if do_audit_nodes and ill_f:
                    n_ill += 1
                if np.isfinite(c_val):
                    max_c = max(max_c, c_val)

                log_m0_arr[idx] = base_lw
                log_m1_node[idx] = float(special.logsumexp(lw_cand))
                t0_logacc = np.logaddexp(t0_logacc, lw_cand)
                is_rep0 = bool(rep_ids[idx] == 0)
                if is_rep0:
                    t0_even = np.logaddexp(t0_even, lw_cand)
                else:
                    t0_odd = np.logaddexp(t0_odd, lw_cand)

                running_max = max(running_max, float(np.max(lw_comp)))
                keep = lw_comp > (running_max - prune_log_gap)
                if np.any(keep):
                    keep_lw.append(lw_comp[keep])
                    keep_loc.append(loc_comp[keep])
                    keep_scale.append(scale_comp[keep])
                    keep_is_even.append(np.full(int(np.sum(keep)), is_rep0, dtype=bool))

            log_Z0 = float(special.logsumexp(log_m0_arr)) - np.log(m_pts)
            log_Z1 = float(special.logsumexp(t0_logacc)) - np.log(m_pts)
            log_bf10 = log_Z1 - log_Z0
            bf10 = float(np.exp(np.clip(log_bf10, -700.0, 700.0)))
            post_m1 = float(special.expit(prior_odds_log + log_bf10))

            khat0, ess0 = estimate_psis_khat(log_m0_arr)
            khat1, ess1 = estimate_psis_khat(log_m1_node)
            khat = max(khat0, khat1)
            ess = min(ess0, ess1)

            lw_all = np.concatenate(keep_lw)
            loc_all = np.concatenate(keep_loc)
            scale_all = np.concatenate(keep_scale)
            ev_all = np.concatenate(keep_is_even)
            final_keep = lw_all > (float(np.max(lw_all)) - prune_log_gap)
            lw_f = lw_all[final_keep]
            loc_f = loc_all[final_keep]
            sc_f = scale_all[final_keep]
            ev_f = ev_all[final_keep]

            w_m1 = np.exp(lw_f - float(special.logsumexp(lw_f)))
            amp_cond_m1 = student_t_mixture_summary(w_m1, loc_f, sc_f, df=m0)

            # Independent RQMC replicate diagnostics (rep 0 vs rep 1)
            even_idx = np.flatnonzero(rep_ids == 0)
            odd_idx = np.flatnonzero(rep_ids == 1)
            lbf_e = float(special.logsumexp(t0_even) - np.log(even_idx.size)) - float(
                special.logsumexp(log_m0_arr[even_idx]) - np.log(even_idx.size)
            )
            lbf_o = float(special.logsumexp(t0_odd) - np.log(odd_idx.size)) - float(
                special.logsumexp(log_m0_arr[odd_idx]) - np.log(odd_idx.size)
            )
            pm1_e = float(special.expit(prior_odds_log + lbf_e))
            pm1_o = float(special.expit(prior_odds_log + lbf_o))

            if np.any(ev_f) and np.any(~ev_f):
                w_e = np.exp(lw_f[ev_f] - float(special.logsumexp(lw_f[ev_f])))
                w_o = np.exp(lw_f[~ev_f] - float(special.logsumexp(lw_f[~ev_f])))
                amp_e = student_t_mixture_summary(w_e, loc_f[ev_f], sc_f[ev_f], df=m0)
                amp_o = student_t_mixture_summary(w_o, loc_f[~ev_f], sc_f[~ev_f], df=m0)
                d_raw = _case_b_diffs(
                    {"log_bf10": lbf_e, "p_m1": pm1_e, "theta_cond_m1": amp_e},
                    {"log_bf10": lbf_o, "p_m1": pm1_o, "theta_cond_m1": amp_o},
                )
                diffs = {k: 0.5 * v for k, v in d_raw.items()}
            else:
                diffs = {
                    "abs_diff_log_bf10": 0.5 * abs(lbf_e - lbf_o),
                    "abs_diff_p_m1": 0.5 * abs(pm1_e - pm1_o),
                    "abs_diff_p_tail_m1": 1.0,
                    "rel_diff_theta": 1.0,
                    "rel_diff_cri": 1.0,
                }

            t0_probs = np.exp(t0_logacc - float(special.logsumexp(t0_logacc)))
            map_idx = int(np.argmax(t0_probs))
            return {
                "bf10": bf10,
                "log_bf10": log_bf10,
                "p_m1": post_m1,
                "t0_map": float(candidates[map_idx]),
                "t0_probs": t0_probs,
                "date_prior": date_prior,
                "candidates": candidates,
                "trim_window": trim_window,
                "theta_cond_m1": amp_cond_m1,
                "c_theta": c_theta,
                "prior_type": prior_type,
                "integrator": "rotated_is",
                "psis_khat": khat,
                "ess": ess,
                "n_jittered_nodes": n_jit,
                "n_ill_conditioned_nodes": n_ill,
                "max_cond_pocon": max_c,
                "quad_diffs": diffs,
            }

        res_is = eval_is(n_is_samples, seed=is_seed)
        ok = (
            float(res_is["psis_khat"]) <= 0.5
            and float(res_is["ess"]) >= min(200.0, 0.35 * n_is_samples)
            and _case_b_ok(res_is["quad_diffs"])  # type: ignore[arg-type]
        )
        if (not ok) and auto_refine:
            for n_try, s_off in ((max(2 * n_is_samples, 1024), 17), (max(4 * n_is_samples, 2048), 53)):
                if float(res_is["psis_khat"]) > 0.65:
                    break
                res_is = eval_is(n_try, seed=is_seed + s_off)
                ok = (
                    float(res_is["psis_khat"]) <= 0.5
                    and float(res_is["ess"]) >= 200.0
                    and _case_b_ok(res_is["quad_diffs"])  # type: ignore[arg-type]
                )
                if ok:
                    break
            if not ok:
                return None

        diffs = res_is["quad_diffs"]  # type: ignore[assignment]
        res_is["quad_converged"] = ok
        res_is["quad_abs_diff_log_bf10"] = diffs["abs_diff_log_bf10"]  # type: ignore[index]
        res_is["quad_rel_diff_theta"] = diffs["rel_diff_theta"]  # type: ignore[index]
        if not ok:
            warnings.warn(
                "Case B rotated_is did not meet convergence criteria ("
                + f"khat={float(res_is['psis_khat']):.3f}, ess={float(res_is['ess']):.1f}, "
                + ", ".join(f"{k}={v:.4g}" for k, v in diffs.items())  # type: ignore[union-attr]
                + ").",
                RuntimeWarning,
                stacklevel=3,
            )
        if int(res_is["n_jittered_nodes"]) > 0:
            warnings.warn(
                f"Case B rotated_is triggered fallback jitter on {int(res_is['n_jittered_nodes'])} nodes.",
                RuntimeWarning,
                stacklevel=3,
            )
        return res_is

    if integrator == "rotated_is":
        fast_res = _run_rotated_is()
        if fast_res is not None:
            return fast_res

    # Gold-standard reference (or fallback): composite Simpson + inner GL
    do_audit_simpson = True if audit_cond is None else bool(audit_cond)
    extra_b_list = list(m0_info["extra_b"])  # type: ignore[arg-type]
    extra_z_list = list(m0_info["extra_z"])  # type: ignore[arg-type]
    for m1_i in m1_infos:
        extra_b_list.append((float(m1_i["b_map"]), float(m1_i["hw_b"])))
        extra_z_list.append((float(m1_i["z_map"]), float(m1_i["hw_z"])))
    extra_b = tuple(extra_b_list)
    extra_z = tuple(extra_z_list)
    af_map_primary = float(m1_infos[0]["af_map"])

    def evaluate_grid(scale_factor: int, n_gl: int, split_alpha: bool = False) -> dict[str, object]:
        b_panels = make_adaptive_panels(
            beta_bounds[0], beta_bounds[1], float(m0_info["b_map"]), float(m0_info["hw_b"]),
            n_coarse_side=4 * scale_factor, n_dense=6 * scale_factor,
            required_breaks=(ALPHA_F_CORNER_BETA,), extra_modes=extra_b,
        )
        z_panels = make_adaptive_panels(
            zeta_bounds[0], zeta_bounds[1], float(m0_info["z_map"]), float(m0_info["hw_z"]),
            n_coarse_side=2 * scale_factor, n_dense=6 * scale_factor,
            extra_modes=extra_z,
        )
        b_nodes, b_w = composite_simpson_1d(b_panels)
        z_nodes, z_w = composite_simpson_1d(z_panels)

        log_m0_terms: list[float] = []
        t0_logacc = np.full(n_cand, -np.inf, dtype=np.float64)
        keep_lw: list[np.ndarray] = []
        keep_loc: list[np.ndarray] = []
        keep_scale: list[np.ndarray] = []
        running_max = -np.inf
        n_jittered = 0
        n_ill_cond = 0
        max_cond = 0.0

        for ib, b in enumerate(b_nodes):
            b_fval = float(b)
            if fixed_alpha_f is not None:
                lo_af = alpha_f_lower_bound(b_fval)
                af_nodes = np.array([float(np.clip(fixed_alpha_f, lo_af, 2.0))], dtype=np.float64)
                af_weights = np.array([1.0], dtype=np.float64)
            else:
                af_nodes, af_weights = gl_alpha_f_rule(
                    b_fval,
                    n_nodes=n_gl,
                    mode=(af_map_primary if split_alpha else None),
                    half_width=(0.20 if split_alpha else None),
                )

            for iz, zt in enumerate(z_nodes):
                zt_fval = float(zt)
                log_quad_bz = float(np.log(b_w[ib] * z_w[iz]))
                log_pr_z = log_prior_zeta_beta(zt_fval, a_f=a_f, b_f=b_f)

                for af, waf in zip(af_nodes, af_weights):
                    offset = log_pr_z + log_quad_bz + float(np.log(waf))
                    (
                        base_lw,
                        lw_cand,
                        lw_comp,
                        loc_comp,
                        scale_comp,
                        _,
                        jit_f,
                        ill_f,
                        c_val,
                    ) = _eval_node_candidates(
                        b_fval, float(af), zt_fval, offset, do_audit=do_audit_simpson
                    )
                    if jit_f:
                        n_jittered += 1
                    if ill_f:
                        n_ill_cond += 1
                    if np.isfinite(c_val):
                        max_cond = max(max_cond, c_val)

                    log_m0_terms.append(base_lw)
                    t0_logacc = np.logaddexp(t0_logacc, lw_cand)

                    running_max = max(running_max, float(np.max(lw_comp)))
                    keep = lw_comp > (running_max - prune_log_gap)
                    if np.any(keep):
                        keep_lw.append(lw_comp[keep])
                        keep_loc.append(loc_comp[keep])
                        keep_scale.append(scale_comp[keep])

        log_Z0 = float(special.logsumexp(log_m0_terms))
        log_Z1 = float(special.logsumexp(t0_logacc))
        log_bf10 = log_Z1 - log_Z0
        bf10 = float(np.exp(np.clip(log_bf10, -700.0, 700.0)))
        post_m1 = float(special.expit(prior_odds_log + log_bf10))

        lw_all = np.concatenate(keep_lw)
        loc_all = np.concatenate(keep_loc)
        scale_all = np.concatenate(keep_scale)
        final_keep = lw_all > (float(np.max(lw_all)) - prune_log_gap)
        w_m1 = np.exp(lw_all[final_keep] - log_Z1)
        amp_cond_m1 = student_t_mixture_summary(
            w_m1, loc_all[final_keep], scale_all[final_keep], df=m0
        )

        t0_probs = np.exp(t0_logacc - log_Z1)
        map_idx = int(np.argmax(t0_probs))

        return {
            "bf10": bf10,
            "log_bf10": log_bf10,
            "p_m1": post_m1,
            "t0_map": float(candidates[map_idx]),
            "t0_probs": t0_probs,
            "date_prior": date_prior,
            "candidates": candidates,
            "trim_window": trim_window,
            "theta_cond_m1": amp_cond_m1,
            "c_theta": c_theta,
            "prior_type": prior_type,
            "integrator": "simpson_gl",
            "psis_khat": None,
            "ess": None,
            "n_jittered_nodes": n_jittered,
            "n_ill_conditioned_nodes": n_ill_cond,
            "max_cond_pocon": max_cond,
        }

    coarse = evaluate_grid(scale_factor=1, n_gl=n_gl_coarse, split_alpha=False)
    fine = evaluate_grid(scale_factor=2, n_gl=n_gl_fine, split_alpha=False)
    diffs = _case_b_diffs(fine, coarse)
    converged = _case_b_ok(diffs)

    if (not converged) and auto_refine:
        finer = evaluate_grid(scale_factor=3, n_gl=max(5, (n_gl_fine + 1) // 2), split_alpha=True)
        diffs = _case_b_diffs(finer, fine)
        converged = _case_b_ok(diffs)
        fine = finer

    abs_diff_lbf = diffs["abs_diff_log_bf10"]
    rel_diff_theta = diffs["rel_diff_theta"]
    if not converged:
        warnings.warn(
            "Case B Bayesian quadrature did not meet convergence criteria ("
            + ", ".join(f"{k}={v:.4g}" for k, v in diffs.items())
            + ").",
            RuntimeWarning,
            stacklevel=2,
        )
    if int(fine["n_jittered_nodes"]) > 0:
        warnings.warn(
            f"Case B Bayesian quadrature triggered fallback jitter on {int(fine['n_jittered_nodes'])} nodes.",
            RuntimeWarning,
            stacklevel=2,
        )

    fine["quad_converged"] = converged
    fine["quad_abs_diff_log_bf10"] = abs_diff_lbf
    fine["quad_rel_diff_theta"] = rel_diff_theta
    fine["quad_diffs"] = diffs
    return fine
