"""Trend tests written here because no maintained package implements them (NEW_METHODS_PROTOCOL.md), each with the
gate it must pass before any comparison.

fixed_b    Kiefer, Vogelsang and Bunzel (2000): the OLS t-test of one coefficient with the Bartlett-kernel HAC
           variance at bandwidth M = T (b = 1). Its null distribution is not normal and depends on the design, so the
           p-value is simulated with the record's own design under i.i.d. normal errors, which is what the fixed-b
           limit is a function of. Gate: in the location model the simulated two-sided 5% critical value (one-sided
           97.5%) must be within 1% of the analytical value 4.771 (Kiefer and Vogelsang 2005, Table I, b = 1; the
           value for b = 1 is exact, from Abadir and Paruolo 2002).
hlt        Harvey, Leybourne and Taylor (2007) z_lambda, as specified in the working paper (Granger Centre 06/01,
           sections 2 to 4): the OLS slope t-ratio in levels (z0) and in first differences (z1), each with a
           quadratic-spectral long-run variance and Newey and West (1994) automatic bandwidth (prior bandwidth
           floor(4 (T/100)^(2/25))), weighted by lambda = exp(-0.00025 (DF-GLS / KPSS)^2), where DF-GLS is Elliott,
           Rothenberg and Stock's test (c = -13.5, lags by Ng and Perron's MAIC, pmax = floor(12 (T/100)^(1/4)))
           and KPSS uses the same long-run variance as z0. Standard normal p-values. Gate: reproduce the paper's
           Table 2 empirical sizes of z_lambda (nominal 5%, upper tail) for c = 0 and c = T with theta = 0 at
           T = 100 and 200, each within two combined Monte Carlo standard errors (theirs: 50,000 replications).
"""
import numpy as np
from scipy import stats

KV_B1_975 = 4.771                     # Kiefer and Vogelsang (2005), Table I, Bartlett, b = 1, 97.5%
HLT_TABLE2 = {(100, "c=0"): 0.117, (200, "c=0"): 0.098, (100, "c=T"): 0.031, (200, "c=T"): 0.027}
HLT_REPS = 50_000


# ----------------------------------------------------------------------------------------------- fixed-b ------
def _bartlett_b1(v):
    """Bartlett HAC of the scores v (n x k) at bandwidth M = n: sum over |j| < n of (1 - |j|/n) Gamma_j."""
    n = len(v)
    out = v.T @ v / n
    for j in range(1, n):
        g = v[j:].T @ v[:-j] / n
        out += (1 - j / n) * (g + g.T)
    return out


def fixed_b_stat(X, u, j):
    """t-statistic of coefficient j (OLS) with the Bartlett b = 1 HAC variance, from the residuals u."""
    n = len(u)
    XtXi = np.linalg.inv(X.T @ X)
    beta_dev = XtXi @ (X.T @ u)               # (X'X)^-1 X'u: the coefficient error when u is the error vector
    res = u - X @ beta_dev
    V = n * XtXi @ _bartlett_b1(X * res[:, None]) @ XtXi
    return beta_dev[j] / np.sqrt(V[j, j])


def _fixed_b_batch(X, E, j):
    """fixed_b_stat for many error vectors at once (columns of E), using the partial-sum identity
    sum_{|j|<n} (1 - |j|/n) Gamma_j = (1/n^2) sum_{s,t} (n - |s - t|) v_s v_t, evaluated via cumulative sums."""
    n, k = X.shape
    XtXi = np.linalg.inv(X.T @ X)
    H = X @ XtXi                                     # n x k
    B = H.T @ E                                      # k x R: coefficient errors
    R = E - X @ B                                    # residuals
    a = XtXi[j] @ X.T                                # 1 x n: weights giving the coefficient's score combination
    w = a[:, None] * R                               # n x R: the scores of coefficient j
    # V_jj = (1/n) sum_{s,t} (n - |s - t|) w_s w_t, and n + 1 - |s - t| counts the m with s, t <= m plus those
    # with s, t >= m, so the double sum is sum_m [S_m^2 + (S_n - S_{m-1})^2] - S_n^2 (S: partial sums of w)
    S = np.cumsum(w, axis=0)
    tot = S[-1]
    Sm1 = np.vstack([np.zeros((1, w.shape[1])), S[:-1]])
    var = (np.sum(S ** 2 + (tot - Sm1) ** 2, axis=0) - tot ** 2) / n
    return B[j] / np.sqrt(var)


def _check_identity(seed=1):
    """The batched form must equal the direct form."""
    rng = np.random.default_rng(seed)
    n = 57
    X = np.column_stack([np.ones(n), np.arange(n), rng.normal(size=n)])
    E = rng.normal(size=(n, 4))
    direct = np.array([fixed_b_stat(X, E[:, r], 1) for r in range(4)])
    batch = _fixed_b_batch(X, E, 1)
    if not np.allclose(direct, batch, rtol=1e-10):
        raise RuntimeError(f"fixed-b batch form disagrees with the direct form: {direct} vs {batch}")
    return float(np.max(np.abs(direct - batch)))


def fixed_b(X, y, j, reps=9999, seed=0):
    """Two-sided fixed-b test of coefficient j: statistic, simulated p-value, and the 95% interval from the
    simulated 97.5% critical value."""
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    u = y - X @ coef
    n = len(y)
    XtXi = np.linalg.inv(X.T @ X)
    V = n * XtXi @ _bartlett_b1(X * u[:, None]) @ XtXi
    se = float(np.sqrt(V[j, j]))
    t = coef[j] / se
    rng = np.random.default_rng(seed)
    sims = []
    for start in range(0, reps, 2000):
        sims.append(_fixed_b_batch(X, rng.normal(size=(n, min(2000, reps - start))), j))
    sims = np.abs(np.concatenate(sims))
    p = (1 + np.sum(sims >= abs(t))) / (reps + 1)
    cv95, cv90 = np.quantile(sims, 0.95), np.quantile(sims, 0.90)
    return dict(p=float(p), estimate=float(coef[j]), se=se, t=float(t), cv95=float(cv95),
                lo95=float(coef[j] - cv95 * se), hi95=float(coef[j] + cv95 * se),
                lo90=float(coef[j] - cv90 * se), hi90=float(coef[j] + cv90 * se))


def gate_fixed_b(T=1000, reps=100_000, seed=20261229):
    """Location model, i.i.d. N(0, 1) errors: the simulated 97.5% quantile of t must be within 1% of 4.771."""
    _check_identity()
    X = np.ones((T, 1))
    rng = np.random.default_rng(seed)
    sims = np.concatenate([_fixed_b_batch(X, rng.normal(size=(T, 5000)), 0) for _ in range(reps // 5000)])
    q = float(np.quantile(sims, 0.975))
    return dict(method="fixed_b", target=KV_B1_975, reproduced=q, rel_diff=q / KV_B1_975 - 1,
                passed=bool(abs(q / KV_B1_975 - 1) <= 0.01), T=T, reps=reps)


# ----------------------------------------------------------------------------------------------- HLT ----------
def _qs(x):
    x = np.asarray(x, float)
    out = np.ones_like(x)
    nz = x != 0
    z = 6 * np.pi * x[nz] / 5
    out[nz] = 25 / (12 * np.pi ** 2 * x[nz] ** 2) * (np.sin(z) / z - np.cos(z))
    return out


def lrv_qs_nw94(e):
    """Long-run variance with the quadratic-spectral kernel and Newey and West (1994) automatic bandwidth:
    prior n = floor(4 (T/100)^(2/25)), s(q) = 2 sum_{j=1}^n j^q g_j (q = 2), s(0) = g_0 + 2 sum g_j,
    gamma = 1.3221 ((s(2)/s(0))^2)^(1/5), bandwidth = gamma T^(1/5); autocovariances divided by T."""
    e = np.asarray(e, float)
    T = len(e)
    g = np.array([e[j:] @ e[:T - j] / T for j in range(T)])
    nlag = int(np.floor(4 * (T / 100) ** (2 / 25)))
    jj = np.arange(1, nlag + 1)
    s0 = g[0] + 2 * g[1:nlag + 1].sum()
    s2 = 2 * np.sum(jj ** 2 * g[1:nlag + 1])
    bw = 1.3221 * ((s2 / s0) ** 2) ** 0.2 * T ** 0.2
    k = _qs(np.arange(1, T) / bw) if bw > 0 else np.zeros(T - 1)
    return float(g[0] + 2 * np.sum(k * g[1:]))


def dfgls(y, cbar=-13.5):
    """Elliott, Rothenberg and Stock (1996) DF-GLS t-statistic with a linear trend, lags by MAIC (Ng and Perron
    2001) up to floor(12 (T/100)^(1/4)), chosen on a common sample and then re-estimated on t = p+2..T."""
    y = np.asarray(y, float)
    T = len(y)
    a = 1 + cbar / T
    Z = np.column_stack([np.ones(T), np.arange(1, T + 1)])
    yc = np.concatenate([[y[0]], y[1:] - a * y[:-1]])
    Zc = np.vstack([Z[0], Z[1:] - a * Z[:-1]])
    d, *_ = np.linalg.lstsq(Zc, yc, rcond=None)
    u = y - Z @ d
    du = np.diff(u)
    pmax = int(np.floor(12 * (T / 100) ** 0.25))

    def reg(p, start):
        # rows t = start..T-1 (0-based) of du[t-1] = phi u[t-1] + sum_i psi_i du[t-1-i]
        rows = np.arange(start, T)
        Xr = [u[rows - 1]] + [du[rows - 1 - i] for i in range(1, p + 1)]
        Xr = np.column_stack(Xr)
        yr = du[rows - 1]
        b, *_ = np.linalg.lstsq(Xr, yr, rcond=None)
        res = yr - Xr @ b
        return b, res, Xr, yr

    best, best_p = np.inf, 0
    start = pmax + 1
    N = T - start
    for p in range(pmax + 1):
        b, res, Xr, _ = reg(p, start)
        s2 = res @ res / N
        tau = b[0] ** 2 * np.sum(u[start - 1:T - 1] ** 2) / s2
        maic = np.log(s2) + 2 * (tau + p) / N
        if maic < best:
            best, best_p = maic, p
    b, res, Xr, _ = reg(best_p, best_p + 1)
    s2 = res @ res / (len(res) - Xr.shape[1])
    se = np.sqrt(s2 * np.linalg.inv(Xr.T @ Xr)[0, 0])
    return float(b[0] / se), best_p


def hlt(y, t=None):
    """z_lambda of Harvey, Leybourne and Taylor (2007) for a linear trend in y (in sample order); t, if given, is
    used only to report the slope per unit of t. Two-sided p-value from N(0, 1)."""
    y = np.asarray(y, float)
    T = len(y)
    tt = np.arange(1, T + 1, dtype=float)
    Z = np.column_stack([np.ones(T), tt])
    b, *_ = np.linalg.lstsq(Z, y, rcond=None)
    uh = y - Z @ b
    w2u = lrv_qs_nw94(uh)
    s0 = np.sqrt(w2u / np.sum((tt - tt.mean()) ** 2))
    dy = np.diff(y)
    bt = dy.mean()
    v = dy - bt
    w2v = lrv_qs_nw94(v)
    s1 = np.sqrt(w2v / T)
    z0, z1 = b[1] / s0, bt / s1
    U, p_lag = dfgls(y)
    S = np.sum(np.cumsum(uh) ** 2) / (T ** 2 * w2u)
    lam = float(np.exp(-0.00025 * (U / S) ** 2))
    z = (1 - lam) * z0 + lam * z1
    est = (1 - lam) * b[1] + lam * bt          # reported only; the paper's recommended estimator is the OLS slope
    out = dict(p=float(2 * stats.norm.sf(abs(z))), z=float(z), z0=float(z0), z1=float(z1), lam=lam,
               dfgls=U, kpss=float(S), lags=p_lag, estimate=float(b[1]), weighted_estimate=float(est))
    if t is not None:
        span = (np.max(t) - np.min(t)) / (T - 1)
        out["estimate_per_unit_t"] = float(b[1] / span)
    return out


def _hlt_one(args):
    T, c, seed = args
    rng = np.random.default_rng(seed)
    e = rng.normal(size=T)
    rho = 1 - c / T
    u = np.zeros(T)
    for i in range(1, T):
        u[i] = rho * u[i - 1] + e[i]          # theta = 0, u_1 = 0, as in the paper's (22)
    return hlt(u)["z"] > stats.norm.ppf(0.95)


def gate_hlt(reps=20_000, seed=20261229, workers=None):
    """Empirical size of z_lambda (upper tail, nominal 5%) against Table 2."""
    from concurrent.futures import ProcessPoolExecutor
    import os
    rows = []
    with ProcessPoolExecutor(workers or os.cpu_count()) as ex:
        for (T, case), target in HLT_TABLE2.items():
            c = 0 if case == "c=0" else T
            jobs = [(T, c, seed + 7919 * i + T) for i in range(reps)]
            rej = float(np.mean(list(ex.map(_hlt_one, jobs, chunksize=200))))
            se = np.sqrt(target * (1 - target) * (1 / HLT_REPS + 1 / reps))
            rows.append(dict(method="hlt", design=f"T={T}, {case}, theta=0", target=target, reproduced=rej,
                             combined_mc_se=float(se), passed=bool(abs(rej - target) <= 2 * se), reps=reps))
    return rows


# ----------------------------------------------------------------------------------------------- TFPWcu -------
# Serinaldi and Kilsby (2016), Stoch Environ Res Risk Assess 30, 763-777, doi:10.1007/s00477-015-1041-5:
# trend-free pre-whitening with the residuals re-inflated by 1/(1 - rho) and rho corrected for bias in two stages
# (Appendix, Eqs. 19-24). Specification and gate: NEW_METHODS_PROTOCOL.md, amendment 18.
# Fig. 1d (Mann-Kendall after TFPWcu, Gaussian AR(1), no trend, 1,000 series per cell, nominal 5%), read exactly
# from the figure's vector drawing commands; rows rho = 0.0..0.9, columns T below.
SK_T = (20, 40, 60, 80, 100, 150, 200, 250)
SK_FIG1D = {
    0.0: (0.065, 0.053, 0.062, 0.054, 0.035, 0.054, 0.052, 0.054),
    0.1: (0.071, 0.069, 0.071, 0.048, 0.060, 0.057, 0.069, 0.073),
    0.2: (0.085, 0.058, 0.058, 0.046, 0.050, 0.046, 0.047, 0.058),
    0.3: (0.074, 0.066, 0.074, 0.041, 0.068, 0.072, 0.060, 0.049),
    0.4: (0.099, 0.072, 0.073, 0.061, 0.061, 0.059, 0.054, 0.062),
    0.5: (0.098, 0.092, 0.063, 0.052, 0.054, 0.047, 0.057, 0.049),
    0.6: (0.115, 0.094, 0.085, 0.071, 0.074, 0.075, 0.064, 0.052),
    0.7: (0.168, 0.114, 0.090, 0.086, 0.092, 0.074, 0.056, 0.057),
    0.8: (0.183, 0.113, 0.126, 0.084, 0.101, 0.071, 0.086, 0.057),
    0.9: (0.243, 0.227, 0.153, 0.143, 0.136, 0.105, 0.085, 0.091),
}
SK_REPS = 1000                        # series per cell in the paper
SK_GATE_CELLS = ((0.5, 20), (0.5, 100), (0.9, 20), (0.9, 100))     # amendment 18
SK_ALPHA = 0.05                       # the paper's nominal level
GATE_N_SE = 2                         # "within two combined Monte Carlo standard errors" (amendments 8 and 18)
WHITE_MUDELSEE_SWITCH = 0.88          # Eq. 24: White's expression below, Mudelsee's at or above
RHO_GRID_STEP, RHO_GRID_MAX = 0.001, 0.999


def mann_kendall(Y, alpha=None):
    """Two-sided Mann-Kendall test of each row of Y (or of a single series): S, Z with the continuity correction,
    Var(S) = n(n - 1)(2n + 5)/18 (no ties), and the normal p-value."""
    Y = np.atleast_2d(np.asarray(Y, float))
    n = Y.shape[1]
    S = np.zeros(Y.shape[0])
    for k in range(1, n):
        S += np.sign(Y[:, k:] - Y[:, :-k]).sum(axis=1)
    var = n * (n - 1) * (2 * n + 5) / 18
    Z = np.where(S > 0, (S - 1) / np.sqrt(var), np.where(S < 0, (S + 1) / np.sqrt(var), 0.0))
    return S, Z, 2 * stats.norm.sf(np.abs(Z))


def sen_slope_rows(Y):
    """Sen's slope of each row of Y against 1..n."""
    Y = np.atleast_2d(np.asarray(Y, float))
    n = Y.shape[1]
    i, j = np.triu_indices(n, 1)
    return np.median((Y[:, j] - Y[:, i]) / (j - i), axis=1)


def rho_hat_eq19(X):
    """Lag-1 autocorrelation of each row by the paper's Eq. 19."""
    X = np.atleast_2d(np.asarray(X, float))
    T = X.shape[1]
    d = X - X.mean(axis=1, keepdims=True)
    return (np.sum(d[:, :-1] * d[:, 1:], axis=1) / (T - 1)) / (np.sum(d ** 2, axis=1) / T)


def _t_prime(rho, T):
    """Eq. 23: effective sample size of an AR(1) process."""
    return T * (1 - rho) ** 2 / ((1 - rho ** 2) - 2 * rho * (1 - rho ** T) / T)


def _expected_rho_known_mean(rho, T):
    """Eq. 24: E[rho_hat] for AR(1) with known mean; White below the switch, Mudelsee at or above."""
    white = (1 - 2 / T + 4 / T ** 2 - 2 / T ** 3) * rho + 2 / T ** 2 * rho ** 3 + 2 / T ** 2 * rho ** 5
    with np.errstate(divide="ignore", invalid="ignore"):
        mud = rho - 2 * rho / (T - 1) + 2 / (T - 1) ** 2 * (rho - rho ** (2 * T - 1)) / (1 - rho ** 2)
    return np.where(rho < WHITE_MUDELSEE_SWITCH, white, mud)


def _bias_eq(rho, r_hat, T):
    tp = _t_prime(rho, T)
    return r_hat * (1 - 1 / tp) + 1 / tp - _expected_rho_known_mean(rho, T)


def rho_two_stage(r_hat, T):
    """The two-stage bias correction (Eqs. 22-24) as one equation in rho, solved on (-1, 1): grid bracketing, Brent
    refinement, the root nearest r_hat if several, the grid point of smallest |difference| if none (amendment 18)."""
    from scipy.optimize import brentq
    grid = np.arange(-RHO_GRID_MAX, RHO_GRID_MAX + RHO_GRID_STEP / 2, RHO_GRID_STEP)
    r_hat = np.atleast_1d(np.asarray(r_hat, float))
    with np.errstate(divide="ignore", invalid="ignore"):
        tp = _t_prime(grid, T)
        ok = np.isfinite(tp) & (tp > 0)
        H = (r_hat[:, None] * (1 - 1 / tp) + 1 / tp - _expected_rho_known_mean(grid, T))
    H[:, ~ok] = np.nan
    out = np.empty(r_hat.size)
    for m in range(r_hat.size):
        h = H[m]
        sc = np.where(np.isfinite(h[:-1]) & np.isfinite(h[1:]) & (np.sign(h[:-1]) * np.sign(h[1:]) <= 0))[0]
        if sc.size == 0:
            out[m] = grid[np.nanargmin(np.abs(h))]
            continue
        roots = []
        for k in sc:
            if h[k] == 0:
                roots.append(grid[k])
            elif h[k + 1] == 0:
                roots.append(grid[k + 1])
            else:
                roots.append(brentq(_bias_eq, grid[k], grid[k + 1], args=(r_hat[m], T), xtol=1e-12))
        roots = np.array(roots)
        out[m] = roots[np.argmin(np.abs(roots - r_hat[m]))]
    return out


def tfpwcu_series(Y):
    """TFPWcu (amendment 18, steps 1-5) for each row of Y in time order: the series to be tested, Sen's slope and
    the corrected rho."""
    Y = np.atleast_2d(np.asarray(Y, float))
    T = Y.shape[1]
    tt = np.arange(1, T + 1, dtype=float)
    b = sen_slope_rows(Y)
    X = Y - b[:, None] * tt
    rho = rho_two_stage(rho_hat_eq19(X), T)
    eps = X[:, 1:] - rho[:, None] * X[:, :-1]
    return b[:, None] * tt[1:] + eps / (1 - rho[:, None]), b, rho


def tfpwcu(y, t=None):
    """Mann-Kendall after TFPWcu for one series in sample order (one sample per step). t, if given, is used only to
    report Sen's slope per unit of t."""
    y = np.asarray(y, float)
    W, b, rho = tfpwcu_series(y[None, :])
    S, Z, p = mann_kendall(W)
    out = dict(p=float(p[0]), z=float(Z[0]), S=float(S[0]), rho=float(rho[0]), estimate=float(b[0]), n=int(y.size))
    if t is not None:
        out["estimate_per_unit_t"] = float(b[0] * (y.size - 1) / (np.max(t) - np.min(t)))
    return out


def _ar1(rho, T, R, rng):
    e = rng.normal(size=(R, T))
    x = np.empty((R, T))
    x[:, 0] = e[:, 0] / np.sqrt(1 - rho ** 2)
    for i in range(1, T):
        x[:, i] = rho * x[:, i - 1] + e[:, i]
    return x


def _tfpwcu_cell(args):
    rho, T, reps, seed = args
    rng = np.random.default_rng(seed)
    rej, rhos = 0, []
    for start in range(0, reps, 500):
        W, _, r = tfpwcu_series(_ar1(rho, T, min(500, reps - start), rng))
        rej += int(np.sum(mann_kendall(W)[2] <= SK_ALPHA))
        rhos.append(r)
    target = SK_FIG1D[rho][SK_T.index(T)]
    rate = rej / reps
    se = np.sqrt(target * (1 - target) * (1 / SK_REPS + 1 / reps))
    return dict(method="tfpwcu", design=f"AR(1) rho={rho}, T={T}", rho=rho, T=T, target=target, reproduced=rate,
                combined_mc_se=float(se), passed=bool(abs(rate - target) <= GATE_N_SE * se), reps=reps,
                gate_cell=(rho, T) in SK_GATE_CELLS, mean_rho_corrected=float(np.mean(np.concatenate(rhos))))


def gate_tfpwcu(reps=20_000, seed=20261230, workers=None, all_cells=True):
    """Fig. 1d: the four gate cells (all must pass), and, if all_cells, the other 76 cells reported."""
    from concurrent.futures import ProcessPoolExecutor
    import os
    cells = [(r, T) for r in SK_FIG1D for T in SK_T] if all_cells else list(SK_GATE_CELLS)
    jobs = [(r, T, reps, seed + 1000 * int(round(10 * r)) + T) for r, T in cells]
    with ProcessPoolExecutor(workers or os.cpu_count()) as ex:
        return list(ex.map(_tfpwcu_cell, jobs))
