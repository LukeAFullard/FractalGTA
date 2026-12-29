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
