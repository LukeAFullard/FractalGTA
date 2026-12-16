"""Head-to-head: the fgta_wq bootstrap trend test against the trend tests people actually use, on the
*same simulated datasets* as trend_calibration.py (same generator, same seeds), so the fgta_wq rows can be
read straight from trend_calibration_output.txt.

Competitors (all given the same mean model: level + 2 harmonics [+ same-day Q, Q^2, S90, S1095]):
  ols        OLS t-test on the trend. What a plain regression / WRTDS-style fit implies if serial
             correlation is ignored.
  wbt        OLS slope with a moving-block bootstrap SE (blocks of ~200 days of consecutive samples,
             B=200). This mimics the WRTDS Bootstrap Test (Hirsch et al. 2015), which uses 200-day blocks.
  sk         Seasonal Kendall (12 monthly seasons) on residuals from the mean model without the trend
             (flow-adjusted Seasonal Kendall).
  hr_mk      Hamed & Rao (1998) modified Mann-Kendall on the same residuals. It is the usual
             "autocorrelation-corrected" MK, treating the irregular grabs as an evenly spaced series.
  car1       REML GLS with continuous-time AR(1) (exponential) covariance + nugget and a plug-in t-test.
             This is the error model of GAM/gamm trend tools (e.g. corCAR1 in the Chesapeake 'baytrends').
  stage1     fgta_stage1.fit_case_a_frequentist (Matern-like intrinsic 1/f^beta with roughness + nugget):
             asymptotic chi2(1) profile-LR p-value, and a warp-speed bootstrap (one null draw per trial,
             Giacomini-Politis-White 2013) using the package's own null simulation from the M0 fit.
  scaling    fgta_scaling.estimate_reml_bochner_gp: beta only (pure DGPs), for the beta comparison.

Usage: python benchmark_vs_standard.py [trials]
"""
import os
import sys
import warnings

import numpy as np
from scipy import stats
from scipy.linalg import cho_factor, cho_solve
from concurrent.futures import ProcessPoolExecutor

import fgta_wq as fw
from fgta_wq.design import trend_column
from trend_calibration import gen

warnings.filterwarnings("ignore")


def ols_fit(X, y):
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ b
    s2 = r @ r / (len(y) - X.shape[1])
    cov = s2 * np.linalg.inv(X.T @ X)
    return b, cov, r


def mk_s_var(x):
    n = len(x)
    d = np.sign(x[None, :] - x[:, None])
    s = np.triu(d, 1).sum()
    _, c = np.unique(x, return_counts=True)
    var = (n * (n - 1) * (2 * n + 5) - np.sum(c * (c - 1) * (2 * c + 5))) / 18.0
    return s, var


def seasonal_kendall(t, r):
    month = (np.floor((t % 365.25) / 365.25 * 12)).astype(int)
    S = V = 0.0
    for m in range(12):
        x = r[month == m]
        if len(x) > 2:
            s, v = mk_s_var(x)
            S += s
            V += v
    z = (S - np.sign(S)) / np.sqrt(V)
    return 2 * stats.norm.sf(abs(z))


def hamed_rao(x):
    n = len(x)
    s, var = mk_s_var(x)
    i = np.arange(n)
    sen = np.median([(x[j] - x[k]) / (j - k) for k in range(n) for j in range(k + 1, n)])
    rk = stats.rankdata(x - sen * i)
    rk = rk - rk.mean()
    acf = np.array([np.sum(rk[:n - k] * rk[k:]) for k in range(n)]) / np.sum(rk * rk)
    lim = stats.norm.ppf(0.975) / np.sqrt(n)
    ks = np.arange(1, n - 1)
    sig = np.abs(acf[1:n - 1]) > lim
    corr = 1 + 2 / (n * (n - 1) * (n - 2)) * np.sum(((n - ks) * (n - ks - 1) * (n - ks - 2) * acf[1:n - 1])[sig])
    z = (s - np.sign(s)) / np.sqrt(var * max(corr, 1e-6))
    return 2 * stats.norm.sf(abs(z))


def block_boot(t, y, X, j, rng, B=200, block_days=200.0):
    n = len(y)
    L = max(2, int(round(block_days / np.median(np.diff(t)))))
    nb = int(np.ceil(n / L))
    slopes = np.empty(B)
    for b in range(B):
        starts = rng.integers(0, n - L + 1, nb)
        idx = (starts[:, None] + np.arange(L)[None, :]).ravel()[:n]
        bb, *_ = np.linalg.lstsq(X[idx], y[idx], rcond=None)
        slopes[b] = bb[j]
    return slopes.std(ddof=1)


TAUS = np.logspace(0.5, 3.7, 25)
FRACS = np.array([0.0, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8])


def car1(t, y, X, j):
    lag = np.abs(t[:, None] - t[None, :])
    n, p = X.shape
    best = None
    for tau in TAUS:
        R = np.exp(-lag / tau)
        for f in FRACS:
            K = (1 - f) * R + f * np.eye(n)
            cf = cho_factor(K, lower=True)
            KiX = cho_solve(cf, X)
            XtKiX = X.T @ KiX
            b = np.linalg.solve(XtKiX, KiX.T @ y)
            r = y - X @ b
            q = r @ cho_solve(cf, r)
            ll = -0.5 * (2 * np.sum(np.log(np.diag(cf[0]))) + np.linalg.slogdet(XtKiX)[1] + (n - p) * np.log(q))
            if best is None or ll > best[0]:
                best = (ll, b[j], np.sqrt(q / (n - p) * np.linalg.inv(XtKiX)[j, j]))
    _, bj, se = best
    return 2 * stats.t.sf(abs(bj / se), n - p)


def stage1(t, y, X0, seed):
    import fgta_stage1 as fg
    import fgta_stage1.matched_filter as mf
    calls = []
    orig = mf.fit_joint_z0_mle

    def rec(*a, **k):
        out = orig(*a, **k)
        calls.append(float(out["loglik"]))
        return out

    mf.fit_joint_z0_mle = rec
    try:
        cov = X0[:, 5:] if X0.shape[1] > 5 else None
        r = fg.fit_case_a_frequentist(t, y, trend_column(t), harmonics=2, covariates=cov, n_boot=1,
                                      rng=np.random.default_rng(seed))
    finally:
        mf.fit_joint_z0_mle = orig
    lr_boot = 2 * (calls[3] - calls[2])          # call order: obs m0, obs m1, null m0, null m1, alt m1
    return r.lr_stat, max(lr_boot, 0.0), stats.chi2.sf(r.lr_stat, 1), r.beta_hat_m0


def trial(args):
    dgp, seed, trend_sd = args
    t, y, X0, _ = gen(dgp, seed, trend_sd)
    tc = trend_column(t)
    X = np.column_stack([X0, tc])
    j = X.shape[1] - 1
    rng = np.random.default_rng(seed + 1)
    b, cov, _ = ols_fit(X, y)
    p_ols = 2 * stats.t.sf(abs(b[j] / np.sqrt(cov[j, j])), len(y) - X.shape[1])
    p_wbt = 2 * stats.norm.sf(abs(b[j] / block_boot(t, y, X, j, rng)))
    _, _, r0 = ols_fit(X0, y)
    p_sk = seasonal_kendall(t, r0)
    p_hr = hamed_rao(r0)
    p_car = car1(t, y, X, j)
    lr, lr_b, p_s1, beta_s1 = stage1(t, y, X0, seed)
    beta_wq = fw.estimate_beta(t, y, X).beta
    beta_sc = np.nan
    if dgp.startswith("pure"):
        import fgta_scaling as fs
        cov_sc = X0[:, 5:] if X0.shape[1] > 5 else None
        beta_sc = fs.estimate_reml_bochner_gp(t, y, harmonics=2, include_trend=True, covariates=cov_sc).beta_single
    return [p_ols, p_wbt, p_sk, p_hr, p_car, p_s1, lr, lr_b, beta_wq, beta_s1, beta_sc]


TRUE_BETA = {"pure_b05": 0.5, "pure_b10": 1.0, "pure_b15": 1.5}

if __name__ == "__main__":
    NTR = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    scen = [(d, 0.0) for d in ["pure_b05", "pure_b10", "pure_b15", "ou2", "heavy_nugget", "storage_dom",
                                "storage_mod"]] + [("pure_b10", 1.0), ("storage_mod", 1.0)]
    print(f"# {NTR} trials per row; same datasets as trend_calibration.py. Rejection rate at 5% "
          "(trend=0: false-positive rate; trend=1: raw power).")
    print(f"{'DGP':13s} {'trend':>5s} {'OLS':>6s} {'WBT':>6s} {'SK':>6s} {'HR-MK':>6s} {'CAR1':>6s} "
          f"{'s1-LR':>6s} {'s1-wsb':>6s}")
    lr_null = {}
    beta_rows = []
    for dgp, tr in scen:
        jobs = [(dgp, 10007 * i + (5 if tr else 0), tr) for i in range(NTR)]
        with ProcessPoolExecutor(4) as ex:
            R = np.array(list(ex.map(trial, jobs, chunksize=2)), dtype=float)
        rej = (R[:, :6] < 0.05).mean(0)
        if tr == 0.0:
            crit = np.quantile(R[:, 7], 0.95)     # warp-speed bootstrap critical value from null draws
            lr_null[dgp] = crit
        else:
            crit = lr_null[dgp]
        wsb = (R[:, 6] > crit).mean()
        print(f"{dgp:13s} {tr:5.1f} " + " ".join(f"{100 * x:5.1f}%" for x in rej) + f" {100 * wsb:5.1f}%",
              flush=True)
        if dgp in TRUE_BETA and tr == 0.0:
            beta_rows.append((dgp, R[:, 8], R[:, 9], R[:, 10]))
    print("\n# beta accuracy on the pure 1/f DGPs (25% nugget, 25 yr monthly, trend in the mean model)")
    print(f"{'DGP':10s} {'estimator':22s} {'median':>7s} {'bias':>7s} {'RMSE':>6s}")
    for dgp, bw, bs1, bsc in beta_rows:
        tb = TRUE_BETA[dgp]
        for name, b in [("fgta_wq (post. median)", bw), ("fgta_stage1 (MLE)", bs1), ("fgta_scaling (REML-GP)", bsc)]:
            b = b[np.isfinite(b)]
            print(f"{dgp:10s} {name:22s} {np.median(b):7.2f} {np.mean(b) - tb:+7.2f} "
                  f"{np.sqrt(np.mean((b - tb) ** 2)):6.3f}")
