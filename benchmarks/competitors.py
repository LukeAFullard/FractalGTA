"""Stage 1 benchmark competitor suite split strictly by valid domain (FGTA v5.3 §3.3, A2 & A15).

Competitor valid domains (enforced explicitly so no method is evaluated outside its assumptions):
  1. Full irregular beta in (0, 2.4]:
     - `fit_oracle_gls`: Oracle GLS given the true N x N covariance (or contrast covariance).
     - `fit_reml_regime_selection`: FGTA family with REML selection of beta<1 / beta=1 / beta>1
       and inference conditional on the selected regime (Amendment A2).
  2. Regular-grid stationary / extended sub-benchmarks (Amendment A15):
     - `fit_seasonal_mann_kendall`: Hirsch-Slack-Smith (1982) Seasonal Mann-Kendall.
     - `fit_hamed_rao_mk`: Hamed & Rao (1998) autocorrelation-modified Mann-Kendall.
     - `fit_self_normalized_wilcoxon`: Betken (2016) self-normalized rank test (stationary beta<1).
  3. Irregular stationary beta < 1 sub-benchmark:
     - `fit_stationary_fgn_gls`: Continuous-time fGn-increment REML + GLS (beta in (0, 1)).
"""

from __future__ import annotations

import numpy as np
from scipy import linalg, optimize, stats

from fgta_stage1.reml import (
    build_contrast_space,
    build_nuisance_design,
    eval_common_z0_stats,
    fit_joint_z0_mle,
)
from fgta_stage1.variograms import build_lag_cache, pairwise_lags


def fit_oracle_gls(
    times: np.ndarray,
    y: np.ndarray,
    signal: np.ndarray,
    cov_true: np.ndarray,
    harmonics: int = 2,
    period: float = 365.25,
    covariates: np.ndarray | None = None,
    seasonality: str = "stationary",
) -> dict[str, float]:
    """Exact Oracle GLS in contrast space given the true N x N covariance matrix `cov_true`."""
    t = np.asarray(times, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    s_arr = np.asarray(signal, dtype=np.float64)
    X0 = build_nuisance_design(
        t, harmonics=harmonics, period=period, covariates=covariates, seasonality=seasonality
    )
    cs0 = build_contrast_space(X0)
    z0 = cs0.Q.T @ y_arr
    s0 = cs0.Q.T @ s_arr

    V0 = cs0.Q.T @ (np.asarray(cov_true, dtype=np.float64) @ cs0.Q)
    V0 = 0.5 * (V0 + V0.T)
    try:
        cho = linalg.cho_factor(V0, lower=True, check_finite=False)
    except linalg.LinAlgError:
        eps = 1e-12 * float(np.mean(np.diag(V0)))
        cho = linalg.cho_factor(V0 + eps * np.eye(V0.shape[0]), lower=True, check_finite=False)

    w_z = linalg.solve_triangular(cho[0], z0, lower=True, check_finite=False)
    w_s = linalg.solve_triangular(cho[0], s0, lower=True, check_finite=False)
    D = float(w_s @ w_s)
    theta_hat = float((w_s @ w_z) / D)
    # Exact oracle SE when cov_true has true scale; also compute REML-scaled Student-t SE
    se_exact = float(1.0 / np.sqrt(D))
    rss1 = max(float(w_z @ w_z - (theta_hat**2) * D), 1e-30)
    m1 = cs0.m - 1
    se_reml = float(np.sqrt(rss1 / (m1 * D)))
    z_stat = theta_hat / se_exact
    p_val_exact = float(2.0 * stats.norm.sf(abs(z_stat)))
    t_stat = theta_hat / se_reml
    p_val_t = float(2.0 * stats.t.sf(abs(t_stat), df=m1))
    crit_z = float(stats.norm.ppf(0.975))
    crit_t = float(stats.t.ppf(0.975, df=m1))
    return {
        "theta_hat": theta_hat,
        "se_exact": se_exact,
        "se_reml": se_reml,
        "ci_95_low": theta_hat - crit_t * se_reml,
        "ci_95_high": theta_hat + crit_t * se_reml,
        "ci_95_exact_low": theta_hat - crit_z * se_exact,
        "ci_95_exact_high": theta_hat + crit_z * se_exact,
        "p_value": p_val_t,
        "p_value_exact": p_val_exact,
    }


def fit_reml_regime_selection(
    times: np.ndarray,
    y: np.ndarray,
    signal: np.ndarray,
    harmonics: int = 2,
    period: float = 365.25,
    covariates: np.ndarray | None = None,
    seasonality: str = "stationary",
    tau0: float | None = None,
    delta_ref: float = 30.0,
) -> dict[str, object]:
    """REML Regime-Selection Baseline (Amendment A2).

    Fits the FGTA intrinsic variogram separately within each of the three regimes
    (stationary beta in [0.02, 0.98], boundary beta = 1.0, non-stationary beta in [1.02, 2.90]),
    selects the regime with highest REML log-likelihood, and performs conditional Student-t
    inference ignoring cross-regime parameter uncertainty.
    """
    from fgta_stage1.variograms import default_tau0

    t = np.asarray(times, dtype=np.float64)
    tau0_eff = default_tau0(t) if tau0 is None else float(tau0)
    y_arr = np.asarray(y, dtype=np.float64)
    s_arr = np.asarray(signal, dtype=np.float64)
    lag = build_lag_cache(t)
    X0 = build_nuisance_design(
        t, harmonics=harmonics, period=period, covariates=covariates, seasonality=seasonality
    )
    cs0 = build_contrast_space(X0)
    z0 = cs0.Q.T @ y_arr
    s0 = cs0.Q.T @ s_arr
    m1 = cs0.m - 1

    # 1. Stationary regime: beta in [0.02, 0.98]
    fit_stat = fit_joint_z0_mle(
        lag, cs0, z0, s0, objective="reml_m1", tau0=tau0_eff, delta_ref=delta_ref,
        beta_bounds=(0.02, 0.98), audit_cond=False,
    )
    # 2. Boundary regime: beta = 1.0 (optimize zeta and eta at fixed beta = 1.0)
    fit_b1 = fit_joint_z0_mle(
        lag, cs0, z0, s0, objective="reml_m1", tau0=tau0_eff, delta_ref=delta_ref,
        beta_bounds=(1.0 - 1e-6, 1.0 + 1e-6), audit_cond=False,
    )
    # 3. Non-stationary regime: beta in [1.02, 2.90]
    fit_nonstat = fit_joint_z0_mle(
        lag, cs0, z0, s0, objective="reml_m1", tau0=tau0_eff, delta_ref=delta_ref,
        beta_bounds=(1.02, 2.90), audit_cond=False,
    )

    candidates = [
        ("beta_lt_1", fit_stat),
        ("beta_eq_1", fit_b1),
        ("beta_gt_1", fit_nonstat),
    ]
    regime_name, best = max(candidates, key=lambda kv: float(kv[1]["loglik"]))
    st = best["stats"]
    theta_hat = float(st["theta_hat"])  # type: ignore[index]
    se_cond = float(st["se_cond"])  # type: ignore[index]
    t_stat = theta_hat / max(se_cond, 1e-30)
    crit = float(stats.t.ppf(0.975, df=m1))
    p_val = float(2.0 * stats.t.sf(abs(t_stat), df=m1))
    return {
        "regime": regime_name,
        "theta_hat": theta_hat,
        "se_cond": se_cond,
        "ci_95_low": theta_hat - crit * se_cond,
        "ci_95_high": theta_hat + crit * se_cond,
        "p_value": p_val,
        "beta_hat": float(best["beta"]),
        "alpha_f_hat": float(best["alpha_f"]),
        "zeta_hat": float(best["zeta"]),
        "loglik_reml": float(best["loglik"]),
    }


def _mk_s_and_var(x: np.ndarray) -> tuple[float, float]:
    """Exact Mann-Kendall S statistic and iid tie-corrected variance."""
    n = x.size
    if n < 3:
        return 0.0, 0.0
    diff = x[None, :] - x[:, None]
    tri = np.triu_indices(n, k=1)
    s_val = float(np.sum(np.sign(diff[tri])))
    _, counts = np.unique(x, return_counts=True)
    tie_term = float(np.sum(counts * (counts - 1) * (2 * counts + 5)))
    var_s = (n * (n - 1) * (2 * n + 5) - tie_term) / 18.0
    return s_val, max(var_s, 0.0)


def fit_seasonal_mann_kendall(
    times: np.ndarray,
    y: np.ndarray,
    n_seasons: int = 12,
    period: float = 365.25,
) -> dict[str, float]:
    """Hirsch-Slack-Smith (1982) Seasonal Mann-Kendall test on regular/monthly records."""
    t = np.asarray(times, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    order = np.argsort(t)
    t = t[order]
    y_arr = y_arr[order]

    season_idx = np.floor((t % period) / (period / n_seasons)).astype(int) % n_seasons
    s_tot = 0.0
    var_tot = 0.0
    for s in range(n_seasons):
        ys = y_arr[season_idx == s]
        sv, vv = _mk_s_and_var(ys)
        s_tot += sv
        var_tot += vv

    if var_tot <= 0.0:
        return {"s_stat": s_tot, "z_stat": 0.0, "p_value": 1.0}
    if s_tot > 0.0:
        z = (s_tot - 1.0) / np.sqrt(var_tot)
    elif s_tot < 0.0:
        z = (s_tot + 1.0) / np.sqrt(var_tot)
    else:
        z = 0.0
    return {"s_stat": float(s_tot), "z_stat": float(z), "p_value": float(2.0 * stats.norm.sf(abs(z)))}


def fit_hamed_rao_mk(
    times: np.ndarray,
    y: np.ndarray,
    deseasonalize: bool = True,
    harmonics: int = 2,
    period: float = 365.25,
) -> dict[str, float]:
    """Hamed & Rao (1998) autocorrelation-modified Mann-Kendall test (regular-grid baseline)."""
    t = np.asarray(times, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    order = np.argsort(t)
    t = t[order]
    y_arr = y_arr[order]
    n = y_arr.size

    if deseasonalize and harmonics > 0:
        X = build_nuisance_design(t, harmonics=harmonics, period=period)
        beta_ols, _, _, _ = linalg.lstsq(X, y_arr)
        # Remove only seasonal columns (keep intercept/trend intact)
        y_work = y_arr - X[:, 1:] @ beta_ols[1:]
    else:
        y_work = y_arr.copy()

    s_val, var_s = _mk_s_and_var(y_work)
    if var_s <= 0.0:
        return {"s_stat": s_val, "z_stat": 0.0, "p_value": 1.0, "ess_ratio": 1.0}

    # Remove Sen's slope before estimating lag autocorrelations of ranks (Hamed & Rao 1998)
    tri_i, tri_j = np.triu_indices(n, k=1)
    dt = t[tri_j] - t[tri_i]
    valid = dt > 0.0
    sen_slope = float(np.median((y_work[tri_j[valid]] - y_work[tri_i[valid]]) / dt[valid]))
    detrended = y_work - sen_slope * (t - float(np.mean(t)))
    ranks = stats.rankdata(detrended)
    r_c = ranks - float(np.mean(ranks))
    r_var = float(r_c @ r_c)

    if r_var <= 0.0:
        var_mod = var_s
        n_ratio = 1.0
    else:
        acf_sum = 0.0
        z_crit = float(stats.norm.ppf(0.975))
        for lag_k in range(1, n - 1):
            rk = float(r_c[:-lag_k] @ r_c[lag_k:]) / r_var
            # Hamed & Rao (1998) keep only autocorrelations significant at 5%
            if abs(rk) > z_crit / np.sqrt(n):
                acf_sum += (n - lag_k) * (n - lag_k - 1) * (n - lag_k - 2) * rk
        n_ratio = max(1.0 + (2.0 / (n * (n - 1) * (n - 2))) * acf_sum, 0.1)
        var_mod = var_s * n_ratio

    if s_val > 0.0:
        z = (s_val - 1.0) / np.sqrt(var_mod)
    elif s_val < 0.0:
        z = (s_val + 1.0) / np.sqrt(var_mod)
    else:
        z = 0.0
    return {
        "s_stat": float(s_val),
        "z_stat": float(z),
        "p_value": float(2.0 * stats.norm.sf(abs(z))),
        "ess_ratio": float(n_ratio),
    }


def fit_stationary_fgn_gls(
    times: np.ndarray,
    y: np.ndarray,
    signal: np.ndarray,
    harmonics: int = 2,
    period: float = 365.25,
    delta_cut: float = 0.25,
) -> dict[str, float]:
    """Stationary continuous-time fGn-increment REML + GLS baseline (valid for beta < 1)."""
    t = np.asarray(times, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    s_arr = np.asarray(signal, dtype=np.float64)
    lag = pairwise_lags(t)
    X0 = build_nuisance_design(t, harmonics=harmonics, period=period)
    cs0 = build_contrast_space(X0)
    z0 = cs0.Q.T @ y_arr
    s0 = cs0.Q.T @ s_arr
    m1 = cs0.m - 1
    log_s2 = float(np.log(s0 @ s0))

    def eval_fgn(beta: float, log_rho: float) -> tuple[float, float, float]:
        H = 0.5 * (beta + 1.0)
        two_H = 2.0 * H
        C = 0.5 * (
            np.power(np.abs(lag + delta_cut), two_H)
            + np.power(np.abs(lag - delta_cut), two_H)
            - 2.0 * np.power(lag, two_H)
        )
        C /= float(delta_cut**two_H)
        V = cs0.Q.T @ (C @ cs0.Q)
        V = 0.5 * (V + V.T)
        V[np.diag_indices(cs0.m)] += float(np.exp(log_rho))
        cho = linalg.cho_factor(V, lower=True, check_finite=False)
        logdet0 = 2.0 * float(np.sum(np.log(np.diag(cho[0]))))
        w_z = linalg.solve_triangular(cho[0], z0, lower=True, check_finite=False)
        w_s = linalg.solve_triangular(cho[0], s0, lower=True, check_finite=False)
        D = float(w_s @ w_s)
        th = float((w_s @ w_z) / D)
        rss1 = max(float(w_z @ w_z - (th**2) * D), 1e-30)
        se = float(np.sqrt(rss1 / (m1 * D)))
        logdet1 = logdet0 + float(np.log(D)) - log_s2
        ll = -0.5 * logdet1 - 0.5 * m1 * float(np.log(rss1))
        return ll, th, se

    res = optimize.minimize(
        lambda x: -eval_fgn(float(x[0]), float(x[1]))[0],
        x0=np.array([0.4, -4.0]),
        method="L-BFGS-B",
        bounds=[(0.02, 0.98), (-10.0, 4.0)],
    )
    ll, th, se = eval_fgn(float(res.x[0]), float(res.x[1]))
    crit = float(stats.t.ppf(0.975, df=m1))
    p_val = float(2.0 * stats.t.sf(abs(th / max(se, 1e-30)), df=m1))
    return {
        "theta_hat": th,
        "se_cond": se,
        "ci_95_low": th - crit * se,
        "ci_95_high": th + crit * se,
        "p_value": p_val,
        "beta_hat": float(res.x[0]),
        "loglik_reml": ll,
    }


def _dfa2_exponent(x: np.ndarray) -> float:
    """Quadratic Detrended Fluctuation Analysis (DFA2) scaling exponent alpha (beta = 2*alpha - 1)."""
    n = x.size
    profile = np.cumsum(x - float(np.mean(x)))
    s_min = 6
    s_max = max(s_min + 2, n // 4)
    scales = np.unique(np.round(np.geomspace(s_min, s_max, 14)).astype(int))
    scales = scales[(scales >= s_min) & (scales <= s_max)]
    if scales.size < 3:
        return 0.5

    log_s: list[float] = []
    log_f: list[float] = []
    for s in scales:
        n_seg = n // s
        if n_seg < 2:
            continue
        u = np.arange(s, dtype=np.float64)
        V = np.column_stack([np.ones(s), u, u * u])
        Q, _ = linalg.qr(V, mode="economic")
        # Forward + backward non-overlapping segments
        segs = np.vstack(
            [
                profile[: n_seg * s].reshape(n_seg, s),
                profile[n - n_seg * s :].reshape(n_seg, s),
            ]
        )
        proj = (segs @ Q) @ Q.T
        resid = segs - proj
        f_val = float(np.sqrt(np.mean(resid * resid)))
        if f_val > 1e-15:
            log_s.append(float(np.log(s)))
            log_f.append(float(np.log(f_val)))
    if len(log_s) < 2:
        return 0.5
    slope = float(np.polyfit(np.asarray(log_s), np.asarray(log_f), 1)[0])
    return float(np.clip(slope, 0.51, 1.49))


def fit_lennartz_bunde_dfa2(
    times: np.ndarray,
    y: np.ndarray,
    deseasonalize: bool = True,
    harmonics: int = 2,
    period: float = 365.25,
    n_surrogates: int = 500,
    rng: np.random.Generator | None = None,
) -> dict[str, float]:
    """Lennartz & Bunde (2011) DFA2-calibrated relative-trend test (regular-grid, beta in (0, 2))."""
    gen = np.random.default_rng() if rng is None else rng
    t = np.asarray(times, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    order = np.argsort(t)
    t = t[order]
    y_arr = y_arr[order]
    n = y_arr.size

    if deseasonalize and harmonics > 0:
        X = build_nuisance_design(t, harmonics=harmonics, period=period)
        b_ols, _, _, _ = linalg.lstsq(X, y_arr)
        y_work = y_arr - X[:, 1:] @ b_ols[1:]
    else:
        y_work = y_arr.copy()

    idx = np.arange(n, dtype=np.float64)
    idx_c = idx - float(np.mean(idx))
    denom = float(idx_c @ idx_c)

    def _rel_trend(series: np.ndarray) -> tuple[float, np.ndarray]:
        b_slope = float((idx_c @ (series - float(np.mean(series)))) / denom)
        resid = series - (float(np.mean(series)) + b_slope * idx_c)
        sd_r = max(float(np.std(resid, ddof=2)), 1e-15)
        return abs(b_slope * (n - 1)) / sd_r, resid

    x_obs, resid_obs = _rel_trend(y_work)
    alpha_hat = _dfa2_exponent(resid_obs)
    beta_hat = float(np.clip(2.0 * alpha_hat - 1.0, 0.02, 1.98))

    # Extended-domain FFT 1/f^beta_hat surrogates matching Lennartz & Bunde (2011)
    n_fft = 1 << int(np.ceil(np.log2(max(8 * n, 1024))))
    freqs = np.fft.rfftfreq(n_fft, d=1.0)
    amp = np.zeros_like(freqs)
    amp[1:] = np.power(freqs[1:], -0.5 * beta_hat)
    n_freq = freqs.size
    start = n_fft // 4

    x_null = np.empty(n_surrogates, dtype=np.float64)
    for m in range(n_surrogates):
        z = np.empty(n_freq, dtype=np.complex128)
        z[0] = 0.0
        z[1:-1] = (gen.normal(size=n_freq - 2) + 1j * gen.normal(size=n_freq - 2)) / np.sqrt(2.0)
        z[-1] = gen.normal()
        surr = np.fft.irfft(amp * z, n=n_fft)[start : start + n]
        x_null[m], _ = _rel_trend(surr)

    p_val = float((1 + np.sum(x_null >= x_obs)) / (1 + n_surrogates))
    return {
        "x_stat": float(x_obs),
        "alpha_dfa2": alpha_hat,
        "beta_hat": beta_hat,
        "p_value": p_val,
    }


def fit_self_normalized_wilcoxon(
    times: np.ndarray,
    y: np.ndarray,
    deseasonalize: bool = True,
    harmonics: int = 2,
    period: float = 365.25,
    trim_frac: float = 0.12,
    n_surrogates: int = 300,
    rng: np.random.Generator | None = None,
) -> dict[str, float]:
    """Betken (2016) / Shao-Zhang (2010) self-normalized rank test (regular-grid stationary beta < 1)."""
    gen = np.random.default_rng() if rng is None else rng
    t = np.asarray(times, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    order = np.argsort(t)
    t = t[order]
    y_arr = y_arr[order]
    n = y_arr.size

    if deseasonalize and harmonics > 0:
        X = build_nuisance_design(t, harmonics=harmonics, period=period)
        b_ols, _, _, _ = linalg.lstsq(X, y_arr)
        y_work = y_arr - X[:, 1:] @ b_ols[1:]
    else:
        y_work = y_arr.copy()

    k_lo = max(3, int(np.floor(trim_frac * n)))
    k_hi = min(n - 3, int(np.ceil((1.0 - trim_frac) * n)))

    def _sn_wilcoxon_stat(series: np.ndarray) -> tuple[float, int]:
        ranks = stats.rankdata(series) / float(n)
        r_c = ranks - float(np.mean(ranks))
        csum = np.cumsum(r_c)
        best_val = 0.0
        best_k = k_lo
        for k in range(k_lo, k_hi + 1):
            num = abs(float(csum[k - 1]))
            r1 = ranks[:k] - float(np.mean(ranks[:k]))
            r2 = ranks[k:] - float(np.mean(ranks[k:]))
            s1 = np.cumsum(r1)
            s2 = np.cumsum(r2[::-1])
            vk = (float(s1 @ s1) + float(s2 @ s2)) / float(n)
            if vk > 1e-18:
                stat = num / np.sqrt(vk)
                if stat > best_val:
                    best_val = stat
                    best_k = k
        return best_val, best_k

    t_obs, k_hat = _sn_wilcoxon_stat(y_work)
    # Self-normalized statistic is pivotal under H0 for fixed H; calibrate via DFA2-matched fGn
    alpha_hat = float(np.clip(_dfa2_exponent(y_work), 0.51, 0.99))
    beta_hat = 2.0 * alpha_hat - 1.0
    n_fft = 1 << int(np.ceil(np.log2(max(8 * n, 1024))))
    freqs = np.fft.rfftfreq(n_fft, d=1.0)
    amp = np.zeros_like(freqs)
    amp[1:] = np.power(freqs[1:], -0.5 * beta_hat)
    n_freq = freqs.size
    start = n_fft // 4
    t_null = np.empty(n_surrogates, dtype=np.float64)
    for m in range(n_surrogates):
        z = np.empty(n_freq, dtype=np.complex128)
        z[0] = 0.0
        z[1:-1] = (gen.normal(size=n_freq - 2) + 1j * gen.normal(size=n_freq - 2)) / np.sqrt(2.0)
        z[-1] = gen.normal()
        surr = np.fft.irfft(amp * z, n=n_fft)[start : start + n]
        t_null[m], _ = _sn_wilcoxon_stat(surr)

    p_val = float((1 + np.sum(t_null >= t_obs)) / (1 + n_surrogates))
    return {
        "t_stat": float(t_obs),
        "t0_hat": float(t[k_hat]),
        "beta_hat": float(beta_hat),
        "p_value": p_val,
    }

