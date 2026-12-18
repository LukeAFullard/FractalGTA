"""Calibration and power of regional pooling (fgta_wq.regional_test) for a region of K sites.

Each record: 25 yr of ~255 irregular monthly grabs per site, sampled on different days at each site, 1/f fractal noise
+ 25% nugget + season. Sites share weather, so their fractal noise is correlated across sites:
  indep      no cross-site correlation, beta = 1 at every site
  coh05      constant coherence 0.5, beta_i ~ U(0.7, 1.3)
  coh08      constant coherence 0.8, beta_i ~ U(0.7, 1.3)
  twoscale   NOT the model's cross-site structure: a regional 1/f^1.4 component (60% of the fractal variance) shared by
             all sites + local 1/f^0.8 components. Coherence is ~1 at decadal scales and lower at monthly ones
  storage    storage_mod catchments of trend_calibration.py with regional discharge (coherence 0.8) and correlated
             1/f noise (coherence 0.5); model uses same-day Q, Q^2, S90, S1095
Trend scenarios (change over the record, in SD of y; the same slope at every site unless stated):
  0           no trend anywhere
  0.5, 1.0    common trend
  het         site trends ~ N(0, 0.5 SD): heterogeneous, regional MEAN zero (the random-effects null)
Reported: rejection at 5% for the common-trend GLS test, the random-effects mean test, the naive independent
meta-analysis and the single-site test (average over sites); CI coverage of the common slope; rho estimates;
beta RMSE per site, unpooled vs pooled; coverage of the regional mean beta.
Usage: python regional_pooling.py [trials] [B] [K]     (set CACHE=DIR to make a run resumable)
"""
import os, sys, zlib, warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
import numpy as np
from scipy.stats import gamma as gam
from concurrent.futures import ProcessPoolExecutor
import fgta_wq as fw
from fgta_wq.design import harmonics, trend_column, ewma

YRS, BURN = 25, 5
ND = int((YRS + BURN) * 365.25)


def mask(rng):
    n = YRS * 12
    t = np.rint(15 + np.arange(n) * 365.25 / 12 + rng.uniform(-10, 10, n)).astype(int)
    t = t[rng.random(n) > 0.15]
    return np.unique(t) + int(BURN * 365.25)


def std(x):
    return (x - x.mean()) / x.std()


def gen(dgp, trend, seed, K):
    rng = np.random.default_rng(seed)
    T = [mask(rng) for _ in range(K)]
    days = [np.arange(ND)] * K
    betas = np.ones(K) if dgp == "indep" else rng.uniform(0.7, 1.3, K)
    if dgp in ("indep", "coh05", "coh08"):
        rho = {"indep": 0.0, "coh05": 0.5, "coh08": 0.8}[dgp]
        R = np.full((K, K), rho); np.fill_diagonal(R, 1.0)
        X = fw.simulate_joint_noise(T, betas, np.ones(K), np.zeros(K), R, 1, rng)
        F = [std(x[:, 0]) for x in X]
        flow = [None] * K
    elif dgp == "twoscale":
        s = fw.simulate_daily(1.4, ND, rng)
        s = s / s.std()
        betas = np.full(K, np.nan)
        F = []
        for t in T:
            l = fw.simulate_daily(0.8, ND, rng)
            F.append(std(np.sqrt(0.6) * s[t] + np.sqrt(0.4) * l[t] / l.std()))
        flow = [None] * K
    else:  # storage
        Rq = np.full((K, K), 0.8); np.fill_diagonal(Rq, 1.0)
        Rn = np.full((K, K), 0.5); np.fill_diagonal(Rn, 1.0)
        LQ = fw.simulate_joint_noise(days, np.full(K, 0.9), np.ones(K), np.zeros(K), Rq, 1, rng)
        NZ = fw.simulate_joint_noise(days, np.ones(K), np.ones(K), np.zeros(K), Rn, 1, rng)
        k = gam.pdf(np.arange(4 * 365), a=2.0, scale=365.0)
        betas = np.full(K, np.nan)            # residual noise is not a pure power law here
        F, flow = [], []
        for i, t in enumerate(T):
            lq = std(LQ[i][:, 0]); nz = std(NZ[i][:, 0])
            G = np.convolve(lq, k / k.sum())[:ND]
            c = 0.3 * lq + 0.6 * G / G[t].std() + nz
            F.append(c[t] / c[t].std())
            q0 = std(lq[t])
            S = np.column_stack([ewma(lq, 90)[t], ewma(lq, 1095)[t]]); S = (S - S.mean(0)) / S.std(0)
            flow.append(np.column_stack([q0, q0 ** 2, S]))
    if trend == "het":
        slopes = 0.5 * rng.standard_normal(K) / YRS
    else:
        slopes = np.full(K, float(trend) / YRS)
    sites = {}
    for i, t in enumerate(T):
        y = np.sqrt(0.75) * F[i] + np.sqrt(0.25) * rng.standard_normal(t.size)
        y = y / y.std() + 0.6 * np.sin(2 * np.pi * t / 365.25)
        tf = t.astype(float)
        y = y + slopes[i] * (tf - tf.mean()) / 365.25
        X0 = np.column_stack([np.ones(t.size), harmonics(tf, 2)] + ([flow[i]] if flow[i] is not None else []))
        sites[f"s{i}"] = (tf, y, X0, trend_column(tf))
    return sites, slopes, betas


CACHE = os.path.join(os.environ["CACHE"], "regional_pooling") if os.environ.get("CACHE") else None


def trial(args):
    dgp, trend, seed, B, K = args
    f = os.path.join(CACHE, f"{dgp}_{trend}_{seed}_{B}_{K}.npy") if CACHE else None
    if f and os.path.exists(f):
        return np.load(f)
    out = np.array(_trial(dgp, trend, seed, B, K), dtype=float)
    if f:
        np.save(f, out)
    return out


def _trial(dgp, trend, seed, B, K):
    sites, slopes, betas = gen(dgp, trend, seed, K)
    r = fw.regional_test(sites, B=B, rng=seed)
    sp = np.array([s.p_boot for s in r.sites])
    b_site = np.array([s.beta for s in r.sites])
    b_pool = np.array([s.beta_pooled for s in r.sites])
    true = slopes.mean()
    cov_c = r.common.ci95[0] <= true <= r.common.ci95[1]
    cov_r = r.random.ci95[0] <= true <= r.random.ci95[1]
    mb = np.nanmean(betas) if np.all(np.isfinite(betas)) else np.nan
    mu_cov = (r.beta_mu_ci95[0] <= mb <= r.beta_mu_ci95[1]) if np.isfinite(mb) else np.nan
    return [r.common.p < 0.05, r.random.p < 0.05, r.naive.p < 0.05, np.mean(sp < 0.05), cov_c, cov_r,
            r.rho_raw, r.rho_exchangeable, np.sqrt(np.nanmean((b_site - betas) ** 2)),
            np.sqrt(np.nanmean((b_pool - betas) ** 2)), mu_cov, r.common.se / r.naive.se]


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    NTR = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    B = int(sys.argv[2]) if len(sys.argv) > 2 else 199
    K = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    scen = [("indep", 0), ("coh05", 0), ("coh08", 0), ("twoscale", 0), ("storage", 0),
            ("coh05", "het"), ("indep", 1.0), ("coh05", 0.5), ("coh05", 1.0), ("storage", 1.0)]
    if CACHE:
        os.makedirs(CACHE, exist_ok=True)
    print(f"# {NTR} regions per row, K = {K} sites, B = {B}; rejection rate at 5% (MC SE ~{np.sqrt(.05*.95/NTR):.1%} at 5%)")
    print(f"{'DGP':9s} {'trend':>5s} {'common':>7s} {'random':>7s} {'naive':>7s} {'1 site':>7s} {'cov_c':>6s} {'cov_r':>6s} "
          f"{'rho_raw':>7s} {'rho_hat':>7s} {'bRMSE site':>10s} {'pooled':>7s} {'mu_cov':>6s} {'se/naive':>8s}")
    for dgp, tr in scen:
        jobs = [(dgp, tr, 7919 * i + zlib.crc32(f"{dgp}{tr}".encode()) % 1000, B, K) for i in range(NTR)]
        with ProcessPoolExecutor(int(os.environ.get("NWORK", 4))) as ex:
            R = np.array(list(ex.map(trial, jobs, chunksize=1)), dtype=float)
        m = np.nanmean(R, 0); med = np.nanmedian(R, 0)
        print(f"{dgp:9s} {str(tr):>5s} {m[0]:7.1%} {m[1]:7.1%} {m[2]:7.1%} {m[3]:7.1%} {m[4]:6.1%} {m[5]:6.1%} "
              f"{med[6]:7.2f} {med[7]:7.2f} {m[8]:10.3f} {m[9]:7.3f} {m[10]:6.1%} {med[11]:8.2f}", flush=True)
