"""Scaling-exponent estimation and scale-dependent (broken) beta models (Amendments A12-A13).

Two tools:

1. `fit_scaling`: maximum-likelihood estimate of (beta, alpha_f, f) under the FGTA Box-Cox variogram
   on the nuisance-free contrasts z0 = Q0^T y, plus a profile-likelihood interval for beta
   (each grid beta re-maximises over the nugget fraction and roughness). This is the univariate
   beta that FGTA uses for trend inference.

2. An OU-mixture broken-power-law model (EXPERIMENTAL, A13). The variogram is
       gamma(Delta) = sum_k v_k (1 - exp(-lambda_k Delta)),
   with log-spaced rates lambda_k. Weights v(lambda) ~ lambda^(1 - beta) give
   S(omega) ~ omega^(-beta) across the rate band. Piecewise weights give spectral slope beta_hi at
   time scales shorter than tau_c and beta_lo at longer scales. It is a valid variogram for any
   v_k >= 0 (a Bernstein function of the lag), so validity holds by construction in both break
   directions (flattening or steepening), but only for local slopes in (0, 2). It is used both
   as a neutral generator with a known covariance (oracle) and as a fit model to test for scaling
   breaks.
"""

from __future__ import annotations

import numpy as np
from scipy import linalg, optimize

from .reml import build_contrast_space, build_nuisance_design, fit_joint_z0_mle
from .variograms import boxcox_variogram, nugget_rho_from_zeta, pairwise_lags

# --------------------------------------------------------------------------------------------
# Box-Cox (single beta) estimation with a profile-likelihood interval
# --------------------------------------------------------------------------------------------

CHI2_1_95_HALF = 0.5 * 3.841458820694124  # half the 95% chi-square(1) quantile


def fit_scaling(
    times: np.ndarray,
    y: np.ndarray,
    harmonics: int = 2,
    period: float = 365.25,
    covariates: np.ndarray | None = None,
    signal: np.ndarray | None = None,
    tau0: float | str = 1.0,
    delta_ref: float = 30.0,
    beta_bounds: tuple[float, float] = (0.02, 2.90),
    profile_grid: np.ndarray | None = None,
    fixed_alpha_f: float | None = None,
    tau0_bounds: tuple[float, float] | None = None,
) -> dict[str, object]:
    """Estimate the scaling exponent beta (with alpha_f and nugget fraction f) by ML on z0.

    tau0 : the variogram's crossover time scale (days), or "free" (EXPERIMENTAL, plan A16).
        For beta < 1 a fixed tau0 ties the correlation between samples to beta and biases beta.
        With "free", tau0 is estimated by ML within `tau0_bounds` (default: 0.01 day to the median
        sampling interval). The upper bound keeps tau0 below the sampling interval: there it only
        sets the correlation amplitude, whereas a larger tau0 turns alpha_f into a second exponent
        and beta into the exponent of the longest lags only. The profile interval is computed at
        the estimated tau0 (conditional on it, so slightly narrow). Tested 2026-12-05 (plan A16,
        Appendix C): it does NOT remove the beta < 1 bias (it flips sign, to about -0.2 to -0.35,
        and the SD rises 2-4x) and it degrades beta >= 1.2. Use it only as a sensitivity check.

    Parameters
    ----------
    signal : optional (N,) fixed signal (e.g. a ramp). If given, beta is estimated under M1 with
        theta profiled out, so a real trend is not absorbed into beta. Otherwise M0 is used.
    profile_grid : beta values for the profile likelihood. Default: 15 points over beta_bounds.
        Pass an empty array to skip profiling (about 10x faster; use inside large Monte Carlo runs).

    Returns
    -------
    dict with beta_hat, alpha_f_hat, f_hat, loglik, profile_beta, profile_loglik (with the
    conditional maximisers profile_zeta and profile_alpha_f at each grid beta) and the
    asymptotic 95% profile-likelihood interval beta_ci_95 (points within chi2_1(0.95)/2 of the
    maximum, linearly interpolated). `ci_hits_bound` flags an interval that reaches a bound of
    beta_bounds, where the asymptotic interval is not reliable.
    """
    if isinstance(tau0, str):
        if tau0 != "free":
            raise ValueError("tau0 must be a positive number or 'free'")
        return _fit_scaling_free_tau0(
            times, y, harmonics=harmonics, period=period, covariates=covariates, signal=signal,
            delta_ref=delta_ref, beta_bounds=beta_bounds, profile_grid=profile_grid,
            fixed_alpha_f=fixed_alpha_f, tau0_bounds=tau0_bounds,
        )
    t = np.asarray(times, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    lag = pairwise_lags(t)
    X0 = build_nuisance_design(t, harmonics=harmonics, period=period, covariates=covariates)
    cs0 = build_contrast_space(X0)
    z0 = cs0.Q.T @ y_arr
    s0 = None if signal is None else cs0.Q.T @ np.asarray(signal, dtype=np.float64)
    objective = "z0_m0" if s0 is None else "z0_m1"

    starts = [(0.4, -2.5, 0.0), (1.0, -2.5, 0.0), (1.6, -4.0, 0.0), (2.3, -4.0, 0.0)]
    fit = fit_joint_z0_mle(
        lag, cs0.Q, z0, s0, objective=objective, tau0=tau0, delta_ref=delta_ref,
        beta_bounds=beta_bounds, fixed_alpha_f=fixed_alpha_f, starts=starts,
    )
    b_hat = float(fit["beta"])
    ll_hat = float(fit["loglik"])
    out: dict[str, object] = {
        "beta_hat": b_hat,
        "alpha_f_hat": float(fit["alpha_f"]),
        "f_hat": float(1.0 / (1.0 + np.exp(-float(fit["zeta"])))),
        "zeta_hat": float(fit["zeta"]),
        "loglik": ll_hat,
        "n": int(t.size),
        "m": int(cs0.m),
        "objective": objective,
    }

    grid = (
        np.linspace(beta_bounds[0], beta_bounds[1], 15)
        if profile_grid is None
        else np.asarray(profile_grid, dtype=np.float64)
    )
    if grid.size == 0:
        out.update(profile_beta=grid, profile_loglik=grid, profile_zeta=grid, profile_alpha_f=grid,
                   beta_ci_95=(np.nan, np.nan), ci_hits_bound=False)
        return out

    prof = np.empty(grid.size, dtype=np.float64)
    prof_z = np.empty(grid.size, dtype=np.float64)
    prof_af = np.empty(grid.size, dtype=np.float64)
    warm_z, warm_e = float(fit["zeta"]), float(fit["eta"])
    for i, b in enumerate(grid):
        fb = fit_joint_z0_mle(
            lag, cs0.Q, z0, s0, objective=objective, tau0=tau0, delta_ref=delta_ref,
            beta_bounds=(float(b), float(b)), fixed_alpha_f=fixed_alpha_f,
            starts=[(float(b), warm_z, warm_e), (float(b), -4.0, 0.0)],
        )
        prof[i] = float(fb["loglik"])
        prof_z[i] = float(fb["zeta"])
        prof_af[i] = float(fb["alpha_f"])
    # The profile maximum can exceed the joint optimum slightly if the joint optimiser stopped early.
    ll_max = max(ll_hat, float(np.max(prof)))
    lo, hi = _profile_interval(grid, prof, ll_max)
    out.update(
        profile_beta=grid,
        profile_loglik=prof,
        profile_zeta=prof_z,
        profile_alpha_f=prof_af,
        beta_ci_95=(lo, hi),
        ci_hits_bound=bool(lo <= grid[0] + 1e-12 or hi >= grid[-1] - 1e-12),
    )
    return out


def _fit_scaling_free_tau0(
    times: np.ndarray,
    y: np.ndarray,
    tau0_bounds: tuple[float, float] | None = None,
    profile_grid: np.ndarray | None = None,
    n_grid: int = 6,
    **kw,
) -> dict[str, object]:
    """ML over log tau0 within bounds: coarse log grid, then bounded Brent around the best node."""
    t = np.asarray(times, dtype=np.float64)
    dt = np.diff(np.sort(t))
    med = float(np.median(dt[dt > 0]))
    lo, hi = (0.01, med) if tau0_bounds is None else (float(tau0_bounds[0]), float(tau0_bounds[1]))
    if not (0.0 < lo < hi):
        raise ValueError(f"invalid tau0_bounds ({lo}, {hi})")
    none = np.array([])
    cache: dict[float, dict] = {}

    def fit_at(log_tau: float) -> dict:
        key = round(float(log_tau), 6)
        if key not in cache:
            cache[key] = fit_scaling(t, y, tau0=float(np.exp(log_tau)), profile_grid=none, **kw)
        return cache[key]

    grid = np.linspace(np.log(lo), np.log(hi), n_grid)
    lls = np.array([float(fit_at(g)["loglik"]) for g in grid])
    i = int(np.argmax(lls))
    a, b = grid[max(i - 1, 0)], grid[min(i + 1, grid.size - 1)]
    if b > a:
        optimize.minimize_scalar(lambda g: -float(fit_at(g)["loglik"]), bounds=(a, b),
                                 method="bounded", options={"xatol": 0.05})
    best = max(cache, key=lambda k: float(cache[k]["loglik"]))
    tau_hat = float(np.exp(best))
    out = fit_scaling(t, y, tau0=tau_hat, profile_grid=profile_grid, **kw)
    out["tau0_hat"] = tau_hat
    out["tau0_bounds"] = (lo, hi)
    out["tau0_at_bound"] = bool(best <= np.log(lo) + 0.05 or best >= np.log(hi) - 0.05)
    keys = sorted(cache)
    out["tau0_profile"] = (np.exp(np.array(keys)), np.array([float(cache[k]["loglik"]) for k in keys]))
    return out


def _profile_interval(grid: np.ndarray, prof: np.ndarray, ll_max: float) -> tuple[float, float]:
    """Interpolated {beta : ll_max - profile(beta) <= chi2_1(0.95)/2} (outermost crossings)."""
    inside = (ll_max - prof) <= CHI2_1_95_HALF
    if not np.any(inside):
        i = int(np.argmax(prof))
        return float(grid[i]), float(grid[i])
    idx = np.flatnonzero(inside)
    i_lo, i_hi = int(idx[0]), int(idx[-1])

    def cross(i_out: int, i_in: int) -> float:
        d_out = ll_max - prof[i_out] - CHI2_1_95_HALF
        d_in = ll_max - prof[i_in] - CHI2_1_95_HALF
        w = d_in / (d_in - d_out)
        return float(grid[i_in] + w * (grid[i_out] - grid[i_in]))

    lo = float(grid[0]) if i_lo == 0 else cross(i_lo - 1, i_lo)
    hi = float(grid[-1]) if i_hi == grid.size - 1 else cross(i_hi + 1, i_hi)
    return lo, hi


def projected_cov_boxcox(
    lag: np.ndarray,
    Q: np.ndarray,
    beta: float,
    alpha_f: float,
    zeta: float,
    tau0: float = 1.0,
    delta_ref: float = 30.0,
) -> np.ndarray:
    """V_tilde = Q^T (-Gamma + rho I) Q for the Box-Cox variogram (up to the scale sigma^2)."""
    G = boxcox_variogram(lag, beta=beta, alpha_f=alpha_f, tau0=tau0)
    rho = nugget_rho_from_zeta(zeta, beta=beta, alpha_f=alpha_f, tau0=tau0, delta_ref=delta_ref)
    V = -(Q.T @ (G @ Q))
    V = 0.5 * (V + V.T)
    V[np.diag_indices_from(V)] += rho
    return V


def gls_theta_se(V: np.ndarray, z0: np.ndarray, s0: np.ndarray) -> dict[str, float]:
    """Plug-in GLS estimate of theta and its SE on contrasts, sigma^2 profiled (df = m - 1)."""
    c = linalg.cho_factor(V, lower=True, check_finite=False)
    Vi_s = linalg.cho_solve(c, s0, check_finite=False)
    Vi_z = linalg.cho_solve(c, z0, check_finite=False)
    D = float(s0 @ Vi_s)
    theta = float(s0 @ Vi_z) / D
    r = z0 - theta * s0
    rss = float(r @ linalg.cho_solve(c, r, check_finite=False))
    m = z0.size
    sigma2 = rss / (m - 1)
    return {"theta_hat": theta, "se": float(np.sqrt(sigma2 / D)), "sigma2": sigma2, "D": D}


def trend_se_across_beta(
    times: np.ndarray,
    y: np.ndarray,
    signal: np.ndarray,
    harmonics: int = 2,
    period: float = 365.25,
    covariates: np.ndarray | None = None,
    tau0: float = 1.0,
    delta_ref: float = 30.0,
    profile_grid: np.ndarray | None = None,
) -> dict[str, object]:
    """Sensitivity diagnostic (A16): plug-in GLS trend estimate and SE at every beta on the profile.

    Fits the scaling model with the signal in the mean (M1), profiles beta, and at each grid value
    uses the conditional maximisers (f, alpha_f) to compute theta_hat and its SE. If the SE barely
    changes across the beta values the data cannot exclude (`in_ci`), the trend inference does not
    depend on the poorly identified exponent; if it changes a lot, it does, and a test that fixes
    beta at its estimate is not safe. Returns grid, theta, se, loglik, in_ci, the fit_scaling result,
    and se_ratio_in_ci = max/min SE over the interval.
    """
    t = np.asarray(times, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    s = np.asarray(signal, dtype=np.float64)
    grid = np.linspace(0.05, 2.5, 13) if profile_grid is None else np.asarray(profile_grid, dtype=np.float64)
    sc = fit_scaling(t, y_arr, harmonics=harmonics, period=period, covariates=covariates, signal=s,
                     tau0=tau0, delta_ref=delta_ref, profile_grid=grid)
    lag = pairwise_lags(t)
    cs0 = build_contrast_space(build_nuisance_design(t, harmonics=harmonics, period=period,
                                                     covariates=covariates))
    z0, s0 = cs0.Q.T @ y_arr, cs0.Q.T @ s
    theta = np.empty(grid.size)
    se = np.empty(grid.size)
    for i, b in enumerate(grid):
        V = projected_cov_boxcox(lag, cs0.Q, float(b), float(sc["profile_alpha_f"][i]),
                                 float(sc["profile_zeta"][i]), tau0=tau0, delta_ref=delta_ref)
        g = gls_theta_se(V, z0, s0)
        theta[i], se[i] = g["theta_hat"], g["se"]
    ll_max = max(float(sc["loglik"]), float(np.max(sc["profile_loglik"])))
    in_ci = (ll_max - np.asarray(sc["profile_loglik"])) <= CHI2_1_95_HALF
    ratio = float(se[in_ci].max() / se[in_ci].min()) if np.any(in_ci) else np.nan
    return {"grid": grid, "theta": theta, "se": se, "loglik": np.asarray(sc["profile_loglik"]),
            "in_ci": in_ci, "se_ratio_in_ci": ratio, "scaling": sc}


# --------------------------------------------------------------------------------------------
# OU-mixture broken power law (EXPERIMENTAL, A13)
# --------------------------------------------------------------------------------------------

def ou_mixture_rates(lam_min: float, lam_max: float, per_decade: int = 8) -> np.ndarray:
    """Log-spaced OU rates (rad / day) from lam_min to lam_max, `per_decade` per decade."""
    n = max(2, int(np.ceil(per_decade * np.log10(lam_max / lam_min))) + 1)
    return np.logspace(np.log10(lam_min), np.log10(lam_max), n)


def ou_mixture_weights(
    lam: np.ndarray,
    beta_hi: float,
    beta_lo: float | None = None,
    tau_c: float | None = None,
) -> np.ndarray:
    """Variances v_k (summing to 1) giving S(omega) ~ omega^-beta_hi above the break, ~ omega^-beta_lo below.

    The break rate is lambda_c = 2 pi / tau_c (tau_c in days), the corner frequency of an OU process
    with that time scale. With beta_lo None this is a pure power law.
    """
    lam = np.asarray(lam, dtype=np.float64)
    if beta_lo is None or tau_c is None:
        v = np.power(lam, 1.0 - float(beta_hi))
    else:
        lam_c = 2.0 * np.pi / float(tau_c)
        x = lam / lam_c
        v = np.where(x >= 1.0, np.power(x, 1.0 - float(beta_hi)), np.power(x, 1.0 - float(beta_lo)))
    return v / np.sum(v)


def ou_mixture_variogram(lag: np.ndarray, lam: np.ndarray, v: np.ndarray) -> np.ndarray:
    """gamma(Delta) = sum_k v_k (1 - exp(-lambda_k Delta))."""
    lag = np.asarray(lag, dtype=np.float64)
    out = np.zeros_like(lag)
    for lk, vk in zip(lam, v):
        out += vk * (-np.expm1(-lk * lag))
    return out


class OUMixtureBasis:
    """Pre-projected basis B_k = Q^T exp(-lambda_k |t_i - t_j|) Q for fast OU-mixture likelihoods.

    V_tilde(v, rho) = sum_k v_k B_k + rho I. Memory is K * m^2 * 8 bytes (about 0.45 GB for the
    N = 1400 burst mask with K = 29); use per_decade = 3-4 for large N.
    """

    def __init__(
        self,
        times: np.ndarray,
        Q: np.ndarray,
        lam_min: float | None = None,
        lam_max: float | None = None,
        per_decade: int = 4,
    ) -> None:
        t = np.asarray(times, dtype=np.float64)
        span = float(t.max() - t.min())
        dif = np.diff(np.unique(t))
        med = float(np.median(dif)) if dif.size else 1.0
        self.lam_min = 2.0 * np.pi / (100.0 * span) if lam_min is None else float(lam_min)
        # Faster components are white at the sampling resolution (equivalent to the nugget).
        self.lam_max = 2.0 * np.pi * 10.0 / med if lam_max is None else float(lam_max)
        self.lam = ou_mixture_rates(self.lam_min, self.lam_max, per_decade)
        lag = pairwise_lags(t)
        self.B = np.empty((self.lam.size, Q.shape[1], Q.shape[1]), dtype=np.float64)
        for k, lk in enumerate(self.lam):
            E = np.exp(-lk * lag)
            Bk = Q.T @ (E @ Q)
            self.B[k] = 0.5 * (Bk + Bk.T)
        self.m = Q.shape[1]

    def cov(self, v: np.ndarray, rho: float) -> np.ndarray:
        V = np.tensordot(v, self.B, axes=(0, 0))
        V[np.diag_indices(self.m)] += rho
        return V


def _ou_profile_loglik(V: np.ndarray, z0: np.ndarray, s0: np.ndarray | None) -> float:
    try:
        c = linalg.cho_factor(V, lower=True, check_finite=False)
    except linalg.LinAlgError:
        return -np.inf
    logdet = 2.0 * float(np.sum(np.log(np.diag(c[0]))))
    Vi_z = linalg.cho_solve(c, z0, check_finite=False)
    rss = float(z0 @ Vi_z)
    if s0 is not None:
        Vi_s = linalg.cho_solve(c, s0, check_finite=False)
        D = float(s0 @ Vi_s)
        rss -= float(s0 @ Vi_z) ** 2 / D
    m = z0.size
    return -0.5 * logdet - 0.5 * m * np.log(max(rss, 1e-300) / m)


def fit_broken_scaling(
    times: np.ndarray,
    y: np.ndarray,
    harmonics: int = 2,
    period: float = 365.25,
    covariates: np.ndarray | None = None,
    signal: np.ndarray | None = None,
    delta_ref: float = 30.0,
    per_decade: int = 4,
    beta_bounds: tuple[float, float] = (0.05, 1.95),
    tau_c_bounds: tuple[float, float] | None = None,
    basis: OUMixtureBasis | None = None,
) -> dict[str, object]:
    """EXPERIMENTAL (A13): ML fit of single-slope and broken-slope OU-mixture models on z0.

    Fits (a) a single power law (beta, zeta) and (b) a broken power law
    (beta_hi, beta_lo, log10 tau_c, zeta). The nugget is rho = exp(zeta) * gamma(delta_ref),
    as in the FGTA parameterisation. Returns both fits, the likelihood-ratio statistic
    lr_break = 2 (ll_broken - ll_single) and the AIC difference (positive favours the break).

    The LR does NOT have a chi-square reference distribution: tau_c is unidentified under the
    single-slope null (the Davies problem). Calibrate it by parametric bootstrap from the
    single-slope fit (see notebook 02) before treating it as a test.
    """
    t = np.asarray(times, dtype=np.float64)
    X0 = build_nuisance_design(t, harmonics=harmonics, period=period, covariates=covariates)
    cs0 = build_contrast_space(X0)
    z0 = cs0.Q.T @ np.asarray(y, dtype=np.float64)
    s0 = None if signal is None else cs0.Q.T @ np.asarray(signal, dtype=np.float64)
    if basis is None:
        basis = OUMixtureBasis(t, cs0.Q, per_decade=per_decade)
    lam = basis.lam
    span = float(t.max() - t.min())
    if tau_c_bounds is None:
        med = float(np.median(np.diff(np.unique(t))))
        tau_c_bounds = (max(2.0 * med, 2.0 * np.pi / lam.max()), span)
    lt_bounds = (float(np.log10(tau_c_bounds[0])), float(np.log10(tau_c_bounds[1])))

    def rho_of(v: np.ndarray, zeta: float) -> float:
        g_ref = float(np.sum(v * (-np.expm1(-lam * delta_ref))))
        return float(np.exp(zeta) * g_ref)

    def ll_single(p: np.ndarray) -> float:
        v = ou_mixture_weights(lam, p[0])
        return _ou_profile_loglik(basis.cov(v, rho_of(v, p[1])), z0, s0)

    def ll_broken(p: np.ndarray) -> float:
        v = ou_mixture_weights(lam, p[0], p[1], 10.0 ** p[2])
        return _ou_profile_loglik(basis.cov(v, rho_of(v, p[3])), z0, s0)

    zb = (-11.5, 11.5)
    best_s = None
    for b0 in (0.5, 1.0, 1.5):
        for z_init in (-3.0, 0.0):
            r = optimize.minimize(lambda p: -ll_single(p), [b0, z_init], method="L-BFGS-B",
                                  bounds=[beta_bounds, zb])
            if best_s is None or r.fun < best_s.fun:
                best_s = r
    bs, zs = float(best_s.x[0]), float(best_s.x[1])

    best_b = None
    lt_starts = np.linspace(lt_bounds[0], lt_bounds[1], 5)[1:-1]
    for lt0 in lt_starts:
        for b_lo0 in (max(beta_bounds[0], bs - 0.5), bs, min(beta_bounds[1], bs + 0.5)):
            r = optimize.minimize(lambda p: -ll_broken(p), [bs, b_lo0, lt0, zs], method="L-BFGS-B",
                                  bounds=[beta_bounds, beta_bounds, lt_bounds, zb])
            if best_b is None or r.fun < best_b.fun:
                best_b = r
    ll_s, ll_b = -float(best_s.fun), -float(best_b.fun)
    ll_b = max(ll_b, ll_s)  # the broken model nests the single one (beta_lo = beta_hi)
    return {
        "single": {"beta": bs, "zeta": zs, "loglik": ll_s},
        "broken": {
            "beta_hi": float(best_b.x[0]),
            "beta_lo": float(best_b.x[1]),
            "tau_c": float(10.0 ** best_b.x[2]),
            "zeta": float(best_b.x[3]),
            "loglik": ll_b,
        },
        "lr_break": 2.0 * (ll_b - ll_s),
        "delta_aic": 2.0 * (ll_b - ll_s) - 2.0 * 2,  # two extra parameters (beta_lo, tau_c)
        "basis": basis,
        "z0": z0,
        "s0": s0,
    }
