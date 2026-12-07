"""Stage 1 FGTA Matched-Filter Inference: Case A & Case B (Mode A Bayesian + Mode B Frequentist)."""

from __future__ import annotations

from dataclasses import dataclass
import warnings
import numpy as np
from scipy import integrate, linalg, optimize, special, stats

from .reml import (
    build_contrast_space,
    build_nuisance_design,
    eval_common_z0_stats,
    eval_common_z0_stats_zeta_grid,
    eval_signal_given_factorization,
    extract_cholesky_lower,
    factorize_intrinsic_cov,
    fit_joint_z0_mle,
)
from .variograms import (
    ALPHA_F_CORNER_BETA,
    DEFAULT_EPS_ALPHA,
    DEFAULT_MIN_ALPHA,
    alpha_f_lower_bound,
    gl_alpha_f_rule,
    log_prior_zeta_beta,
    pairwise_lags,
)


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
    (e.g., beta = 1.20), and secondary modes via `extra_modes = ((mode2, hw2), ...)`.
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
    # This bounds every CDF value (hence p_tail and quantile levels) to within 1e-6, far inside
    # the 1e-3 / 1%-SD quadrature tolerances, while cutting millions of components to thousands.
    tail_mass = 1e-6
    if w.size > 1:
        order = np.argsort(w)[::-1]
        csum = np.cumsum(w[order])
        n_keep = int(np.searchsorted(csum, 1.0 - tail_mass) + 1)
        sel = order[: min(n_keep, w.size)]
        w, locs, scales = w[sel], locs[sel], scales[sel]
        w = w / np.sum(w)

    def mix_cdf(x: float) -> float:
        # special.stdtr is the Student-t CDF, much faster than stats.t.cdf on large arrays.
        return float(np.sum(w * special.stdtr(df, (x - locs) / scales)))

    p_le_0 = mix_cdf(0.0)
    p_tail = 2.0 * min(p_le_0, 1.0 - p_le_0)

    mean = float(np.sum(w * locs))
    var = float(
        np.sum(w * ((df / max(df - 2, 1)) * (scales**2) + (locs - mean) ** 2))
    )
    sd_mix = float(np.sqrt(max(var, 0.0)))
    # Chebyshev: P(|X - mean| > 8 sd) <= 1/64 < 0.025, so [mean - 8 sd, mean + 8 sd] brackets the
    # 2.5%, 50% and 97.5% quantiles without bracket-expansion CDF calls.
    half = 8.0 * max(sd_mix, 1e-12)
    x_lo, x_hi = mean - half, mean + half
    # Root tolerance relative to the posterior SD (1e-4 SD is 100x inside the 1% SD tolerance).
    xtol = 1e-4 * max(sd_mix, 1e-12)

    def quantile(q: float) -> float:
        lo_b, hi_b = x_lo, x_hi
        while mix_cdf(lo_b) > q:  # safety net only; not reached when the bound holds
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


def smooth_1d_marginal_summary(
    nodes: np.ndarray,
    simpson_weights: np.ndarray,
    log_density: np.ndarray,
) -> dict[str, float]:
    """Compute smooth 1D marginal mean, SD, and quantiles without jagged Simpson nodal CDF steps.

    Uses Simpson weights for mean/variance and trapezoid integration of the smooth marginal density
    for monotone, non-jagged quantiles.
    """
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
    """Compute time-uniform prior weights over irregular candidate dates (Amendment A1).

    Exact rule (used when `times` is given): the step regressor 1{t >= t_{0,k}} is identical for
    every true change date in (t_prev(k), t_{0,k}], where t_prev(k) is the last observation
    strictly before t_{0,k}. Candidate k therefore receives weight
        t_{0,k} - max(t_prev(k), t_lo),
    normalized to sum to 1.

    Fallback (when `times` is None): 1D Voronoi widths (t_{k+1} - t_{k-1}) / 2 clipped to the window.
    """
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
    Q0: np.ndarray,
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

    for ib, b in enumerate(b_scan):
        lo_af = alpha_f_lower_bound(float(b), min_alpha=min_alpha, eps=eps_alpha)
        af_mid = (
            float(np.clip(fixed_alpha_f, lo_af, 2.0))
            if fixed_alpha_f is not None
            else 0.5 * (lo_af + 2.0)
        )
        for iz, zt in enumerate(z_scan):
            st = eval_common_z0_stats(
                lag, Q0, z0, s0, float(b), af_mid, float(zt), tau0=tau0, delta_ref=delta_ref
            )
            key = {"reml_m1": "loglik_reml_m1", "z0_m0": "loglik_z0_m0", "z0_m1": "loglik_z0_m1"}[
                objective
            ]
            grid_lp[ib, iz] = float(st[key]) + log_prior_zeta_beta(float(zt), a_f=a_f, b_f=b_f)

    # Identify top coarse starts and potential secondary modes
    flat_order = np.argsort(grid_lp.ravel())[::-1]
    starts: list[tuple[float, float, float]] = []
    for idx in flat_order[:3]:
        ib, iz = np.unravel_index(int(idx), grid_lp.shape)
        starts.append((float(b_scan[ib]), float(z_scan[iz]), 0.0))

    fit = fit_joint_z0_mle(
        lag,
        Q0,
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
    )
    b_map = float(fit["beta"])
    z_map = float(fit["zeta"])
    af_map = float(fit["alpha_f"])

    # Local 1D curvature at MAP (fixing alpha_f at af_map) to size +-5 SD panels safely
    key = {"reml_m1": "loglik_reml_m1", "z0_m0": "loglik_z0_m0", "z0_m1": "loglik_z0_m1"}[objective]

    def lp_at(b: float, zt: float) -> float:
        lo_af = alpha_f_lower_bound(b, min_alpha=min_alpha, eps=eps_alpha)
        af_use = float(np.clip(af_map, lo_af, 2.0))
        st = eval_common_z0_stats(lag, Q0, z0, s0, b, af_use, zt, tau0=tau0, delta_ref=delta_ref)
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

    # Secondary mode check on coarse grid
    peak_lp = float(np.max(grid_lp))
    extra_b: list[tuple[float, float]] = []
    extra_z: list[tuple[float, float]] = []
    for ib in range(b_scan.size):
        for iz in range(z_scan.size):
            if grid_lp[ib, iz] >= peak_lp - 6.0:
                if abs(float(b_scan[ib]) - b_map) > hw_b:
                    extra_b.append((float(b_scan[ib]), 0.30))
                if abs(float(z_scan[iz]) - z_map) > hw_z:
                    extra_z.append((float(z_scan[iz]), 2.0))

    return {
        "b_map": b_map,
        "z_map": z_map,
        "af_map": af_map,
        "hw_b": hw_b,
        "hw_z": hw_z,
        "extra_b": tuple(extra_b),
        "extra_z": tuple(extra_z),
    }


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


def fit_case_a_bayesian(
    times: np.ndarray,
    y: np.ndarray,
    signal: np.ndarray,
    harmonics: int = 2,
    period: float = 365.25,
    covariates: np.ndarray | None = None,
    tau0: float = 1.0,
    delta_ref: float = 30.0,
    beta_bounds: tuple[float, float] = (0.02, 2.90),
    zeta_bounds: tuple[float, float] = (-11.5, 11.5),
    a_f: float = 1.0,
    b_f: float = 1.0,
    n_gl_coarse: int = 7,
    n_gl_fine: int = 13,
    fixed_alpha_f: float | None = None,
    auto_refine: bool = True,
    fast_zeta: bool = True,
) -> CaseAResult:
    """Signal-consistent Case A Bayesian matched filter with inner GL alpha_f integration.

    fast_zeta: evaluate all zeta nodes of a (beta, alpha_f) pair from one eigendecomposition
    (`eval_common_z0_stats_zeta_grid`; same numbers to rounding, several times faster). False uses
    one Cholesky factorization per node (the original path, kept for verification).

    Integrates over (beta, zeta, alpha_f) using non-overlapping composite Simpson panels
    (with forced corner break at beta = 1.20) and inner Gauss-Legendre quadrature over
    alpha_f ~ Uniform(alpha_lo(beta), 2.0). Bayes factors are omitted under flat priors.
    """
    t = np.asarray(times, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    s_arr = np.asarray(signal, dtype=np.float64)
    lag = pairwise_lags(t)

    X0 = build_nuisance_design(t, harmonics=harmonics, period=period, covariates=covariates)
    cs0 = build_contrast_space(X0)
    z0 = cs0.Q.T @ y_arr
    s0 = cs0.Q.T @ s_arr
    _warn_if_signal_weakly_identified(s_arr, s0)
    m1 = cs0.m - 1

    map_info = _coarse_scan_and_map_widths(
        lag,
        cs0.Q,
        z0,
        s0,
        objective="reml_m1",
        tau0=tau0,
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

            if fast_zeta:
                grid_stats = [
                    eval_common_z0_stats_zeta_grid(
                        lag, cs0.Q, z0, s0, b_fval, float(af), z_nodes, tau0=tau0, delta_ref=delta_ref
                    )
                    for af in af_nodes
                ]

            for iz, zt in enumerate(z_nodes):
                zt_fval = float(zt)
                lp_z = log_prior_zeta_beta(zt_fval, a_f=a_f, b_f=b_f)
                log_quad_bz = float(np.log(b_w[ib] * z_w[iz]))
                node_log_terms = np.empty(af_nodes.size, dtype=np.float64)

                for ia, (af, waf) in enumerate(zip(af_nodes, af_weights)):
                    if fast_zeta:
                        st = grid_stats[ia][iz]
                    else:
                        st = eval_common_z0_stats(
                            lag,
                            cs0.Q,
                            z0,
                            s0,
                            b_fval,
                            float(af),
                            zt_fval,
                            tau0=tau0,
                            delta_ref=delta_ref,
                        )
                    if st["jitter_flagged"] > 0.5:
                        n_jittered += 1
                    if st["ill_conditioned"] > 0.5:
                        n_ill_cond += 1
                    if np.isfinite(st["cond_pocon"]):
                        max_cond = max(max_cond, float(st["cond_pocon"]))

                    lp_node = float(st["loglik_reml_m1"]) + lp_z + float(np.log(waf))
                    node_log_terms[ia] = lp_node
                    log_w_all.append(lp_node + log_quad_bz)
                    locs_all.append(float(st["theta_hat"]))
                    scales_all.append(float(st["se_cond"]))
                    fs_all.append(float(special.expit(zt_fval)))

                # Marginal density at (b_nodes[ib], z_nodes[iz]) after integrating out alpha_f
                log_dens_bz[ib, iz] = float(special.logsumexp(node_log_terms))

        log_w_arr = np.asarray(log_w_all, dtype=np.float64)
        log_Z = float(special.logsumexp(log_w_arr))
        w = np.exp(log_w_arr - log_Z)
        summ = student_t_mixture_summary(
            w, np.asarray(locs_all, dtype=np.float64), np.asarray(scales_all, dtype=np.float64), df=m1
        )

        # Smooth marginal beta density integrated over zeta with z_w
        log_marg_b = special.logsumexp(log_dens_bz + np.log(z_w)[None, :], axis=1)
        b_summ = smooth_1d_marginal_summary(b_nodes, b_w, log_marg_b)
        prior_b_sd = (beta_bounds[1] - beta_bounds[0]) / np.sqrt(12.0)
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

    def _case_a_diffs(new: dict[str, object], old: dict[str, object]) -> tuple[float, float, float]:
        """v5 §2.2.4: <= 1% posterior SD on theta median AND 95% CrI bounds; <= 1e-3 on P_tail."""
        sd = max(float(new["sd"]), 1e-12)
        d_med = abs(float(new["median"]) - float(old["median"])) / sd
        d_cri = max(
            abs(float(new["cri_95_low"]) - float(old["cri_95_low"])),
            abs(float(new["cri_95_high"]) - float(old["cri_95_high"])),
        ) / sd
        d_pt = abs(float(new["p_tail"]) - float(old["p_tail"]))
        return d_med, d_cri, d_pt

    rel_diff_theta, rel_diff_cri, abs_diff_ptail = _case_a_diffs(fine, coarse)
    converged = (rel_diff_theta <= 0.01) and (rel_diff_cri <= 0.01) and (abs_diff_ptail <= 1e-3)

    if (not converged) and auto_refine:
        finer = evaluate_grid(scale_factor=3, n_gl=n_gl_fine, split_alpha=True)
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
    )


@dataclass
class CaseAFrequentistResult:
    """Frequentist Mode B result for Case A (Amendment A4: common-z0 profile LR + bootstrap)."""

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
    ci_method: str = "percentile"
    lr_boot_draws: np.ndarray | None = None
    theta_boot_draws: np.ndarray | None = None
    null_params: str = "m1"
    lr_boot_draws_m1: np.ndarray | None = None
    p_value_boot_m1: float | None = None
    beta_hat_m1r: float | None = None
    lr_boot_draws_m1r: np.ndarray | None = None
    p_value_boot_m1r: float | None = None


def fit_case_a_frequentist(
    times: np.ndarray,
    y: np.ndarray,
    signal: np.ndarray,
    harmonics: int = 2,
    period: float = 365.25,
    covariates: np.ndarray | None = None,
    tau0: float = 1.0,
    delta_ref: float = 30.0,
    beta_bounds: tuple[float, float] = (0.02, 2.90),
    zeta_bounds: tuple[float, float] = (-11.5, 11.5),
    fixed_alpha_f: float | None = None,
    n_boot: int = 0,
    rng: np.random.Generator | None = None,
    strict_nesting: bool = False,
    null_params: str = "m1",
) -> CaseAFrequentistResult:
    """Case A frequentist profile-LR test on common z0 with parametric bootstrap (Amendment A4).

    null_params : covariance parameters used to simulate the null (theta = 0) for the p-value.
        "m1" (default; confirmed by notebook 05, plan A17): the unrestricted fit (signal in
        the mean), consistent under both hypotheses.
        Notebook 05 (12 null cells x 500 reps): size 1.4-8.8%, mean 5.1%; about 6-8% at
        beta 1-1.5 (900 reps), so Case A size gate 1 is still open.
        "m0": the restricted fit. Under an alternative it absorbs the trend as extra persistence
        (beta_M0 inflated), which inflates the bootstrap critical value. Notebook 05: size
        0.6-5.4%, but at beta = 0.5 beta_M0 runs to the upper bound and power stays at 1-14% for
        trends of 1-4 noise SDs (M1: 79-100%); at beta = 1, theta = 2/3: 14/24% vs 41/80%.
        "m1r" (exploratory): covariance parameters by REML on the M1 contrasts (the signal
        integrated out, objective "reml_m1"), scale rss1 / (m0 - 1). It removes the low beta bias
        of "m1" but is too conservative (0.3-5.8% size) and loses power (beta = 1, theta = 2/3:
        22/59%); plan Appendix C, A17.
        "both": draws from the M0 and M1 nulls; `p_value_boot` uses M0 and `p_value_boot_m1` M1.
        "all": as "both", plus the M1-REML null in `p_value_boot_m1r` (for calibration studies).

    Set `n_boot >= 1000` for calibrated real-data p-values and CIs, or `n_boot = 1` inside a
    Monte Carlo study to collect warp-speed bootstrap draws (Giacomini, Politis & White 2013).
    The raw draws are returned in `lr_boot_draws` (null) and `theta_boot_draws` (under M1_hat);
    `ci_95_boot` is a percentile interval (`ci_method`).
    """
    t = np.asarray(times, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    s_arr = np.asarray(signal, dtype=np.float64)
    lag = pairwise_lags(t)

    X0 = build_nuisance_design(t, harmonics=harmonics, period=period, covariates=covariates)
    cs0 = build_contrast_space(X0)
    z0 = cs0.Q.T @ y_arr
    s0 = cs0.Q.T @ s_arr
    _warn_if_signal_weakly_identified(s_arr, s0)
    m0 = cs0.m

    def compute_lr(z_vec: np.ndarray, warm_m0: tuple[float, float, float] | None = None) -> dict[str, object]:
        starts0 = [warm_m0, (0.6, -2.5, 0.0), (1.3, -2.5, 0.0)] if warm_m0 is not None else None
        fit0 = fit_joint_z0_mle(
            lag, cs0.Q, z_vec, None, objective="z0_m0", tau0=tau0, delta_ref=delta_ref,
            beta_bounds=beta_bounds, zeta_bounds=zeta_bounds, fixed_alpha_f=fixed_alpha_f,
            starts=starts0,
        )
        warm1 = [(float(fit0["beta"]), float(fit0["zeta"]), float(fit0["eta"])), (1.0, -2.5, 0.0)]
        fit1 = fit_joint_z0_mle(
            lag, cs0.Q, z_vec, s0, objective="z0_m1", tau0=tau0, delta_ref=delta_ref,
            beta_bounds=beta_bounds, zeta_bounds=zeta_bounds, fixed_alpha_f=fixed_alpha_f,
            starts=warm1,
        )
        lr = 2.0 * (float(fit1["loglik"]) - float(fit0["loglik"]))
        if lr < -1e-6:
            msg = f"Nested M1 optimizer finished below M0 optimum (lr={lr:.4e})."
            if strict_nesting:
                raise RuntimeError(msg)
            warnings.warn(msg, RuntimeWarning, stacklevel=2)
        return {"fit0": fit0, "fit1": fit1, "lr": max(lr, 0.0) if lr >= -1e-6 else lr}

    obs = compute_lr(z0)
    fit0 = obs["fit0"]  # type: ignore[assignment]
    fit1 = obs["fit1"]  # type: ignore[assignment]
    lr_obs = float(obs["lr"])
    st0 = fit0["stats"]  # type: ignore[index]
    st1 = fit1["stats"]  # type: ignore[index]
    theta_hat = float(st1["theta_hat"])

    p_val: float | None = None
    ci_95: tuple[float, float] | None = None
    lr_boot: np.ndarray | None = None
    theta_boot: np.ndarray | None = None

    if null_params not in ("m0", "m1", "m1r", "both", "all"):
        raise ValueError("null_params must be 'm0', 'm1', 'm1r', 'both' or 'all'")
    lr_boot_m1: np.ndarray | None = None
    p_val_m1: float | None = None
    lr_boot_m1r: np.ndarray | None = None
    p_val_m1r: float | None = None
    beta_m1r: float | None = None
    use_m0 = null_params in ("m0", "both", "all")
    use_m1 = null_params in ("m1", "both", "all")
    use_m1r = null_params in ("m1r", "all")

    if n_boot > 0:
        gen = np.random.default_rng() if rng is None else rng
        sigma0 = float(np.sqrt(float(st0["rss0"]) / m0))
        chol0 = factorize_intrinsic_cov(
            lag, cs0.Q, float(fit0["beta"]), float(fit0["alpha_f"]), float(fit0["zeta"]),
            tau0=tau0, delta_ref=delta_ref,
        )
        L0 = extract_cholesky_lower(chol0.cho_factor)

        sigma1 = float(np.sqrt(float(st1["rss1"]) / m0))
        chol1 = factorize_intrinsic_cov(
            lag, cs0.Q, float(fit1["beta"]), float(fit1["alpha_f"]), float(fit1["zeta"]),
            tau0=tau0, delta_ref=delta_ref,
        )
        L1 = extract_cholesky_lower(chol1.cho_factor)

        warm0 = (float(fit0["beta"]), float(fit0["zeta"]), float(fit0["eta"]))
        warm1 = (float(fit1["beta"]), float(fit1["zeta"]), float(fit1["eta"]))
        if use_m1r:
            fit1r = fit_joint_z0_mle(
                lag, cs0.Q, z0, s0, objective="reml_m1", tau0=tau0, delta_ref=delta_ref,
                beta_bounds=beta_bounds, zeta_bounds=zeta_bounds, fixed_alpha_f=fixed_alpha_f,
                starts=[warm1, warm0, (1.0, -2.5, 0.0)],
            )
            beta_m1r = float(fit1r["beta"])
            sigma1r = float(np.sqrt(float(fit1r["stats"]["rss1"]) / (m0 - 1)))  # type: ignore[index]
            chol1r = factorize_intrinsic_cov(
                lag, cs0.Q, beta_m1r, float(fit1r["alpha_f"]), float(fit1r["zeta"]),
                tau0=tau0, delta_ref=delta_ref,
            )
            L1r = extract_cholesky_lower(chol1r.cho_factor)
            warm1r = (beta_m1r, float(fit1r["zeta"]), float(fit1r["eta"]))
        lr_boot = np.empty(n_boot, dtype=np.float64)
        theta_boot = np.empty(n_boot, dtype=np.float64)
        if null_params in ("both", "all"):
            lr_boot_m1 = np.empty(n_boot, dtype=np.float64)
        if null_params == "all":
            lr_boot_m1r = np.empty(n_boot, dtype=np.float64)

        for b_idx in range(n_boot):
            # Null draws for p-value calibration; lr_boot holds the primary null's draws
            if use_m0:
                z_null = sigma0 * (L0 @ gen.normal(size=m0))
                lr_boot[b_idx] = float(compute_lr(z_null, warm_m0=warm0)["lr"])
            if use_m1:
                z_null1 = sigma1 * (L1 @ gen.normal(size=m0))
                lr1 = float(compute_lr(z_null1, warm_m0=warm1)["lr"])
                if null_params == "m1":
                    lr_boot[b_idx] = lr1
                else:
                    lr_boot_m1[b_idx] = lr1  # type: ignore[index]
            if use_m1r:
                z_null1r = sigma1r * (L1r @ gen.normal(size=m0))
                lr1r = float(compute_lr(z_null1r, warm_m0=warm1r)["lr"])
                if null_params == "m1r":
                    lr_boot[b_idx] = lr1r
                else:
                    lr_boot_m1r[b_idx] = lr1r  # type: ignore[index]

            # Alternative draw under M1_hat for bootstrap CI
            z_alt = theta_hat * s0 + sigma1 * (L1 @ gen.normal(size=m0))
            f1_b = fit_joint_z0_mle(
                lag, cs0.Q, z_alt, s0, objective="z0_m1", tau0=tau0, delta_ref=delta_ref,
                beta_bounds=beta_bounds, zeta_bounds=zeta_bounds, fixed_alpha_f=fixed_alpha_f,
                starts=[warm1],
            )
            theta_boot[b_idx] = float(f1_b["stats"]["theta_hat"])  # type: ignore[index]

        p_val = float((1 + np.sum(lr_boot >= lr_obs)) / (1 + n_boot))
        if lr_boot_m1 is not None:
            p_val_m1 = float((1 + np.sum(lr_boot_m1 >= lr_obs)) / (1 + n_boot))
        if lr_boot_m1r is not None:
            p_val_m1r = float((1 + np.sum(lr_boot_m1r >= lr_obs)) / (1 + n_boot))
        ci_95 = (float(np.quantile(theta_boot, 0.025)), float(np.quantile(theta_boot, 0.975)))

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
        n_jittered=int(fit0["n_jittered"]) + int(fit1["n_jittered"]),
        n_ill_conditioned=int(fit0["n_ill_conditioned"]) + int(fit1["n_ill_conditioned"]),
        lr_boot_draws=lr_boot,
        theta_boot_draws=theta_boot,
        null_params=null_params,
        lr_boot_draws_m1=lr_boot_m1,
        p_value_boot_m1=p_val_m1,
        beta_hat_m1r=beta_m1r,
        lr_boot_draws_m1r=lr_boot_m1r,
        p_value_boot_m1r=p_val_m1r,
    )


def fit_case_b_sup_lr_statistic(
    times: np.ndarray,
    y: np.ndarray,
    harmonics: int = 2,
    period: float = 365.25,
    covariates: np.ndarray | None = None,
    tau0: float = 1.0,
    delta_ref: float = 30.0,
    trim_frac: float = 0.12,
    top_k: int = 10,
    beta_bounds: tuple[float, float] = (0.02, 2.90),
    zeta_bounds: tuple[float, float] = (-11.5, 11.5),
    fixed_alpha_f: float | None = None,
    strict_nesting: bool = False,
) -> dict[str, object]:
    """Frequentist Mode B sup-LR statistic strictly on the COMMON contrast vector z0.

    Architecture:
      1. Multi-start joint (beta, zeta, eta) MLE under M0.
      2. Single-Cholesky scan of ALL candidates at fixed psi_0_hat.
      3. Joint (beta, zeta, eta) re-optimization on the top-k candidates (warm-started at psi_0_hat).
      4. Explicit nesting check (warns/raises on lr < -1e-6; never hides optimizer failure).
    """
    t = np.asarray(times, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    lag = pairwise_lags(t)

    X0 = build_nuisance_design(t, harmonics=harmonics, period=period, covariates=covariates)
    cs0 = build_contrast_space(X0)
    z0 = cs0.Q.T @ y_arr
    m0 = cs0.m

    candidates, trim_window = trim_candidate_dates_by_time(t, p0=cs0.rank, trim_frac=trim_frac)
    if candidates.size == 0:
        raise ValueError("No valid candidate dates remain after time-span trimming")

    # 1. Fit M0 jointly
    fit0 = fit_joint_z0_mle(
        lag, cs0.Q, z0, None, objective="z0_m0", tau0=tau0, delta_ref=delta_ref,
        beta_bounds=beta_bounds, zeta_bounds=zeta_bounds, fixed_alpha_f=fixed_alpha_f,
    )
    ll0_max = float(fit0["loglik"])
    b0_hat = float(fit0["beta"])
    z0_hat = float(fit0["zeta"])
    af0_hat = float(fit0["alpha_f"])
    eta0_hat = float(fit0["eta"])

    # 2. Single-Cholesky fixed-psi_0 scan over all candidates
    chol0 = factorize_intrinsic_cov(
        lag, cs0.Q, beta=b0_hat, alpha_f=af0_hat, zeta=z0_hat, tau0=tau0, delta_ref=delta_ref
    )
    V0_inv_z0 = linalg.cho_solve(chol0.cho_factor, z0, check_finite=False)
    rss0 = float(z0 @ V0_inv_z0)

    s0_list = [cs0.Q.T @ (t >= t0).astype(np.float64) for t0 in candidates]
    fixed_lrs = np.empty(candidates.size, dtype=np.float64)
    for k, s0_tilde in enumerate(s0_list):
        st_k = eval_signal_given_factorization(chol0, V0_inv_z0, rss0, m0, s0_tilde)
        fixed_lrs[k] = 2.0 * (float(st_k["loglik_z0_m1"]) - ll0_max)

    # 3. Re-optimize psi jointly only for the top-k dates
    k_refine = min(int(top_k), int(candidates.size))
    top_indices = np.argsort(fixed_lrs)[::-1][:k_refine]

    best_lr = -np.inf
    best_t0 = float(candidates[int(top_indices[0])])
    best_theta = 0.0
    best_init_rank = 0
    best_psi1 = (b0_hat, af0_hat, z0_hat)
    n_nesting_violations = 0
    n_jittered = int(fit0["n_jittered"])
    n_ill_cond = int(fit0["n_ill_conditioned"])

    for rank_idx, cand_idx in enumerate(top_indices):
        s0_tilde = s0_list[int(cand_idx)]
        fit1 = fit_joint_z0_mle(
            lag,
            cs0.Q,
            z0,
            s0_tilde,
            objective="z0_m1",
            tau0=tau0,
            delta_ref=delta_ref,
            beta_bounds=beta_bounds,
            zeta_bounds=zeta_bounds,
            fixed_alpha_f=fixed_alpha_f,
            starts=[(b0_hat, z0_hat, eta0_hat)],
        )
        n_jittered += int(fit1["n_jittered"])
        n_ill_cond += int(fit1["n_ill_conditioned"])
        lr = 2.0 * (float(fit1["loglik"]) - ll0_max)
        if lr < -1e-6:
            n_nesting_violations += 1
            msg = (
                f"Nested M1 optimizer finished below M0 optimum at t0={candidates[int(cand_idx)]:.2f} "
                f"(lr={lr:.4e})."
            )
            if strict_nesting:
                raise RuntimeError(msg)
            warnings.warn(msg, RuntimeWarning, stacklevel=2)

        if lr > best_lr:
            best_lr = lr
            best_t0 = float(candidates[int(cand_idx)])
            best_theta = float(fit1["stats"]["theta_hat"])  # type: ignore[index]
            best_init_rank = int(rank_idx)
            best_psi1 = (float(fit1["beta"]), float(fit1["alpha_f"]), float(fit1["zeta"]))

    top_k_stable = (k_refine == int(candidates.size)) or (best_init_rank < max(k_refine - 2, 1))
    return {
        "sup_lr": float(best_lr if best_lr < -1e-6 else max(best_lr, 0.0)),
        "t0_hat": best_t0,
        "theta_hat_cond_t0": best_theta,
        "beta_hat_m0": b0_hat,
        "alpha_f_hat_m0": af0_hat,
        "zeta_hat_m0": z0_hat,
        "psi_hat_m1": best_psi1,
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
    tau0: float = 1.0,
    delta_ref: float = 30.0,
    trim_frac: float = 0.12,
    top_k: int = 10,
    beta_bounds: tuple[float, float] = (0.02, 2.90),
    zeta_bounds: tuple[float, float] = (-11.5, 11.5),
    fixed_alpha_f: float | None = None,
    n_boot: int = 0,
    rng: np.random.Generator | None = None,
    strict_nesting: bool = False,
) -> dict[str, object]:
    """Full-rescan parametric bootstrap calibration for Case B common-z0 sup-LR.

    Set `n_boot = 1` inside Monte Carlo studies to generate warp-speed bootstrap draws.
    When `n_boot > 0`, returns `p_value_boot` and two post-selection intervals from the same draws:
    `ci_95_post_selection` (percentile) and `ci_95_post_selection_basic` (basic / reflected).

    CAUTION (audit 2026-12, plan A11): the bootstrap simulates from theta_hat at the selected date,
    which is inflated by the date search (winner's curse). The percentile interval then compounds
    that bias, and neither interval's coverage has been validated. Treat both as provisional until
    the Case B coverage pilot (notebook 03) is done. Raw draws: `theta_boot_draws`,
    `sup_lr_boot_draws`.
    """
    obs = fit_case_b_sup_lr_statistic(
        times, y, harmonics=harmonics, period=period, covariates=covariates, tau0=tau0, delta_ref=delta_ref,
        trim_frac=trim_frac, top_k=top_k, beta_bounds=beta_bounds, zeta_bounds=zeta_bounds,
        fixed_alpha_f=fixed_alpha_f, strict_nesting=strict_nesting,
    )
    obs["p_value_boot"] = None
    obs["ci_95_post_selection"] = None
    obs["ci_95_post_selection_basic"] = None
    obs["n_boot"] = n_boot

    if n_boot <= 0:
        return obs

    t = np.asarray(times, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    lag = pairwise_lags(t)
    X0 = build_nuisance_design(t, harmonics=harmonics, period=period, covariates=covariates)
    cs0 = build_contrast_space(X0)
    z0 = cs0.Q.T @ y_arr
    m0 = cs0.m

    gen = np.random.default_rng() if rng is None else rng

    # Null covariance factor under M0_hat
    b0 = float(obs["beta_hat_m0"])
    af0 = float(obs["alpha_f_hat_m0"])
    zt0 = float(obs["zeta_hat_m0"])
    chol0 = factorize_intrinsic_cov(
        lag, cs0.Q, beta=b0, alpha_f=af0, zeta=zt0, tau0=tau0, delta_ref=delta_ref
    )
    rss0 = float(z0 @ linalg.cho_solve(chol0.cho_factor, z0, check_finite=False))
    sigma0 = float(np.sqrt(rss0 / m0))
    L0 = extract_cholesky_lower(chol0.cho_factor)

    # Alternative covariance factor under M1_hat (for post-selection CI)
    b1, af1, zt1 = obs["psi_hat_m1"]  # type: ignore[misc]
    t0_hat = float(obs["t0_hat"])
    theta_hat = float(obs["theta_hat_cond_t0"])
    s_hat = (t >= t0_hat).astype(np.float64)
    s0_hat = cs0.Q.T @ s_hat
    chol1 = factorize_intrinsic_cov(
        lag, cs0.Q, beta=float(b1), alpha_f=float(af1), zeta=float(zt1), tau0=tau0, delta_ref=delta_ref
    )
    r1 = z0 - theta_hat * s0_hat
    rss1 = float(r1 @ linalg.cho_solve(chol1.cho_factor, r1, check_finite=False))
    sigma1 = float(np.sqrt(max(rss1, 1e-30) / m0))
    L1 = extract_cholesky_lower(chol1.cho_factor)

    lr_boot = np.empty(n_boot, dtype=np.float64)
    theta_boot = np.empty(n_boot, dtype=np.float64)

    for b_idx in range(n_boot):
        # Project synthetic z0 back into y-space via Q0 (exact because Q0^T Q0 = I)
        y_null = cs0.Q @ (sigma0 * (L0 @ gen.normal(size=m0)))
        res_null = fit_case_b_sup_lr_statistic(
            t, y_null, harmonics=harmonics, period=period, covariates=covariates, tau0=tau0, delta_ref=delta_ref,
            trim_frac=trim_frac, top_k=top_k, beta_bounds=beta_bounds, zeta_bounds=zeta_bounds,
            fixed_alpha_f=fixed_alpha_f, strict_nesting=strict_nesting,
        )
        lr_boot[b_idx] = float(res_null["sup_lr"])

        y_alt = theta_hat * s_hat + cs0.Q @ (sigma1 * (L1 @ gen.normal(size=m0)))
        res_alt = fit_case_b_sup_lr_statistic(
            t, y_alt, harmonics=harmonics, period=period, covariates=covariates, tau0=tau0, delta_ref=delta_ref,
            trim_frac=trim_frac, top_k=top_k, beta_bounds=beta_bounds, zeta_bounds=zeta_bounds,
            fixed_alpha_f=fixed_alpha_f, strict_nesting=strict_nesting,
        )
        theta_boot[b_idx] = float(res_alt["theta_hat_cond_t0"])

    obs["p_value_boot"] = float((1 + np.sum(lr_boot >= float(obs["sup_lr"]))) / (1 + n_boot))
    q_lo, q_hi = float(np.quantile(theta_boot, 0.025)), float(np.quantile(theta_boot, 0.975))
    obs["ci_95_post_selection"] = (q_lo, q_hi)
    obs["ci_95_post_selection_basic"] = (2.0 * theta_hat - q_hi, 2.0 * theta_hat - q_lo)
    obs["sup_lr_boot_draws"] = lr_boot
    obs["theta_boot_draws"] = theta_boot
    return obs


def fit_case_b_gprior_bayesian(
    times: np.ndarray,
    y: np.ndarray,
    harmonics: int = 2,
    period: float = 365.25,
    covariates: np.ndarray | None = None,
    tau0: float = 1.0,
    delta_ref: float = 30.0,
    trim_frac: float = 0.12,
    prior_m1: float = 0.5,
    beta_bounds: tuple[float, float] = (0.02, 2.90),
    zeta_bounds: tuple[float, float] = (-11.5, 11.5),
    a_f: float = 1.0,
    b_f: float = 1.0,
    n_gl_coarse: int = 7,
    n_gl_fine: int = 13,
    fixed_alpha_f: float | None = None,
    auto_refine: bool = True,
) -> dict[str, object]:
    """Bayesian Mode A unknown-date step inference via exact Zellner g-prior on common z0.

    Implements:
      - Time-uniform candidate date prior (Amendment A1).
      - Inner Gauss-Legendre integration over alpha_f (no M0-profiling bias).
      - Adaptive union-of-modes composite Simpson panels (M0 + top-candidate M_t0, forced beta=1.20 break).
      - Single Cholesky factorization per (beta, zeta, alpha_f) node reused across all candidate dates.
      - Nested refinement convergence check on log BF10 and conditional amplitude.
    """
    t = np.asarray(times, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    lag = pairwise_lags(t)

    X0 = build_nuisance_design(t, harmonics=harmonics, period=period, covariates=covariates)
    cs0 = build_contrast_space(X0)
    z0 = cs0.Q.T @ y_arr
    m0 = cs0.m
    g = float(m0)

    candidates, trim_window = trim_candidate_dates_by_time(t, p0=cs0.rank, trim_frac=trim_frac)
    if candidates.size == 0:
        raise ValueError("No valid candidate dates remain after time-span trimming")

    date_prior = time_uniform_date_prior(candidates, trim_window, times=t)
    log_date_prior = np.log(np.maximum(date_prior, 1e-300))
    s0_list = [cs0.Q.T @ (t >= t0).astype(np.float64) for t0 in candidates]

    # Locate M0 MAP and top-candidate M_t0 MAP to form union-of-modes adaptive panels
    m0_info = _coarse_scan_and_map_widths(
        lag, cs0.Q, z0, None, objective="z0_m0", tau0=tau0, delta_ref=delta_ref,
        beta_bounds=beta_bounds, zeta_bounds=zeta_bounds, a_f=a_f, b_f=b_f,
        fixed_alpha_f=fixed_alpha_f,
    )
    chol_m0 = factorize_intrinsic_cov(
        lag, cs0.Q, float(m0_info["b_map"]), float(m0_info["af_map"]), float(m0_info["z_map"]),
        tau0=tau0, delta_ref=delta_ref,
    )
    V0_inv_z0_m0 = linalg.cho_solve(chol_m0.cho_factor, z0, check_finite=False)
    rss0_m0 = float(z0 @ V0_inv_z0_m0)
    r2_scan = [
        eval_signal_given_factorization(chol_m0, V0_inv_z0_m0, rss0_m0, m0, s0_k)["r2"]
        for s0_k in s0_list
    ]
    top_k_idx = int(np.argmax(r2_scan))
    m1_info = _coarse_scan_and_map_widths(
        lag, cs0.Q, z0, s0_list[top_k_idx], objective="z0_m1", tau0=tau0, delta_ref=delta_ref,
        beta_bounds=beta_bounds, zeta_bounds=zeta_bounds, a_f=a_f, b_f=b_f,
        fixed_alpha_f=fixed_alpha_f,
    )

    extra_b = tuple(m0_info["extra_b"]) + ((float(m1_info["b_map"]), float(m1_info["hw_b"])),)  # type: ignore[operator]
    extra_z = tuple(m0_info["extra_z"]) + ((float(m1_info["z_map"]), float(m1_info["hw_z"])),)  # type: ignore[operator]

    g_shrink = g / (1.0 + g)
    log_bf_pref = -0.5 * float(np.log(1.0 + g))

    # Stack all candidate step contrasts once: S is (m0, K). Each grid node then needs ONE
    # triangular solve for all K candidates instead of K separate cho_solve calls.
    S_mat = np.column_stack(s0_list)
    s_norm2_all = np.einsum("ij,ij->j", S_mat, S_mat)
    if np.any(s_norm2_all <= 1e-24):
        raise ValueError("A candidate step vector lies inside the nuisance column space X_0")
    log_date_prior_vec = np.asarray(log_date_prior, dtype=np.float64)
    n_cand = int(candidates.size)
    # Mixture components more than exp(-40) below the running max are dropped; the discarded
    # mass is < (n_components * 4e-18), far below the 1e-3 probability tolerance.
    prune_log_gap = 40.0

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
        # Exact per-candidate log-accumulators (no pruning): give log Z1 and p(t0 | z0, M1).
        t0_logacc = np.full(n_cand, -np.inf, dtype=np.float64)
        # Pruned mixture components for the conditional amplitude posterior.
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
                    mode=(float(m1_info["af_map"]) if split_alpha else None),
                    half_width=(0.20 if split_alpha else None),
                )

            for iz, zt in enumerate(z_nodes):
                zt_fval = float(zt)
                log_quad_bz = float(np.log(b_w[ib] * z_w[iz]))
                log_pr_z = log_prior_zeta_beta(zt_fval, a_f=a_f, b_f=b_f)

                for af, waf in zip(af_nodes, af_weights):
                    chol = factorize_intrinsic_cov(
                        lag, cs0.Q, beta=b_fval, alpha_f=float(af), zeta=zt_fval,
                        tau0=tau0, delta_ref=delta_ref,
                    )
                    if chol.jitter_flagged:
                        n_jittered += 1
                    if chol.ill_conditioned:
                        n_ill_cond += 1
                    if np.isfinite(chol.cond_pocon):
                        max_cond = max(max_cond, chol.cond_pocon)

                    # Whitened quantities with the lower Cholesky factor L (V0 = L L^T):
                    #   w_z = L^-1 z0, W = L^-1 S  =>  rss0 = |w_z|^2, D_k = |W_k|^2,
                    #   b_k = s_k^T V0^-1 z0 = W_k^T w_z, theta_k = b_k / D_k.
                    L_low = chol.cho_factor[0]
                    w_z = linalg.solve_triangular(L_low, z0, lower=True, check_finite=False)
                    W = linalg.solve_triangular(L_low, S_mat, lower=True, check_finite=False)
                    rss0 = float(w_z @ w_z)
                    log_p_z0_m0 = -0.5 * chol.logdet - 0.5 * m0 * float(np.log(rss0))
                    base_lw = log_p_z0_m0 + log_pr_z + log_quad_bz + float(np.log(waf))
                    log_m0_terms.append(base_lw)

                    D_vec = np.einsum("ij,ij->j", W, W)
                    b_vec = W.T @ w_z
                    theta_vec = b_vec / D_vec
                    r2_vec = np.clip((b_vec * b_vec) / (D_vec * rss0), 0.0, 1.0 - 1e-15)
                    log_bf_vec = log_bf_pref - 0.5 * m0 * np.log1p(-g_shrink * r2_vec)
                    lw_vec = base_lw + log_date_prior_vec + log_bf_vec
                    t0_logacc = np.logaddexp(t0_logacc, lw_vec)

                    running_max = max(running_max, float(np.max(lw_vec)))
                    keep = lw_vec > (running_max - prune_log_gap)
                    if np.any(keep):
                        scale2_vec = g_shrink * rss0 * (1.0 - g_shrink * r2_vec) / (m0 * D_vec)
                        keep_lw.append(lw_vec[keep])
                        keep_loc.append(g_shrink * theta_vec[keep])
                        keep_scale.append(np.sqrt(np.maximum(scale2_vec[keep], 1e-30)))

        log_Z0 = float(special.logsumexp(log_m0_terms))
        log_Z1 = float(special.logsumexp(t0_logacc))
        log_bf10 = log_Z1 - log_Z0
        bf10 = float(np.exp(np.clip(log_bf10, -700.0, 700.0)))
        prior_odds = prior_m1 / (1.0 - prior_m1)
        # Computed on the log scale to avoid overflow for very large |log BF|.
        post_m1 = float(special.expit(np.log(prior_odds) + log_bf10))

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
            "n_jittered_nodes": n_jittered,
            "n_ill_conditioned_nodes": n_ill_cond,
            "max_cond_pocon": max_cond,
        }

    coarse = evaluate_grid(scale_factor=1, n_gl=n_gl_coarse, split_alpha=False)
    fine = evaluate_grid(scale_factor=2, n_gl=n_gl_fine, split_alpha=False)

    def _case_b_diffs(new: dict[str, object], old: dict[str, object]) -> dict[str, float]:
        """v5 §2.2.4 tolerances: <= 1% posterior SD on theta median and 95% CrI bounds;
        <= 1e-3 absolute on probabilities (P(M1 | z0), P_tail | M1)."""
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

    diffs = _case_b_diffs(fine, coarse)
    converged = _case_b_ok(diffs)

    if (not converged) and auto_refine:
        finer = evaluate_grid(scale_factor=3, n_gl=n_gl_fine, split_alpha=True)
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
