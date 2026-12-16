"""False-positive rate, power and CI coverage of the fgta_wq bootstrap trend test vs the plug-in
GLS t-test, across data-generating processes that the model does and does not match.

DGPs (25 yr, ~255 irregular monthly grabs, 25% nugget unless stated):
  pure_b05 / pure_b10 / pure_b15 : model-consistent 1/f^beta (+ season)
  ou2                            : misspecified: two-pool OU storage (30 d + 2000 d) noise
  heavy_nugget                   : 1/f^1 with Student-t(3) nugget (storm outliers)
  storage_dom                    : concentration dominated by a Gamma(2, mean 2 yr) store of 1/f^0.9 flow;
                                   model uses same-day Q, Q^2, S90, S1095 (plug-in was 10.7% FPR in review T3)
  storage_mod                    : same, storage a minority driver
Usage: python trend_calibration.py [trials] [B]
"""
import os, sys
import numpy as np
from scipy.stats import gamma as gam
from concurrent.futures import ProcessPoolExecutor
import fgta_wq as fw
from fgta_wq.design import harmonics, trend_column, ewma

YRS, BURN = 25, 5

def mask(rng):
    n = YRS * 12
    t = np.rint(15 + np.arange(n) * 365.25 / 12 + rng.uniform(-10, 10, n)).astype(int)
    t = t[rng.random(n) > 0.15]
    return np.unique(t) + int(BURN * 365.25)

def ou(n, tau, rng):
    a = np.exp(-1 / tau)
    from scipy.signal import lfilter
    return lfilter([np.sqrt(1 - a * a)], [1, -a], rng.standard_normal(n))

def gen(dgp, seed, trend_sd):
    rng = np.random.default_rng(seed)
    nd = int((YRS + BURN) * 365.25)
    t = mask(rng)
    X0 = None
    if dgp.startswith("pure") or dgp == "heavy_nugget":
        beta = {"pure_b05": 0.5, "pure_b10": 1.0, "pure_b15": 1.5, "heavy_nugget": 1.0}[dgp]
        x = fw.simulate_daily(beta, nd, rng)[t]; x = x / x.std()
        nug = rng.standard_t(3, t.size) / np.sqrt(3) if dgp == "heavy_nugget" else rng.standard_normal(t.size)
        y = np.sqrt(0.75) * x + np.sqrt(0.25) * nug
    elif dgp == "ou2":
        x = (0.6 * ou(nd, 30, rng) + 0.8 * ou(nd, 2000, rng))[t]; x = x / x.std()
        y = np.sqrt(0.75) * x + np.sqrt(0.25) * rng.standard_normal(t.size)
    else:
        lq = fw.simulate_daily(0.9, nd, rng); lq = lq / lq.std()
        k = gam.pdf(np.arange(4 * 365), a=2.0, scale=365.0)
        G = np.convolve(lq, k / k.sum())[:nd]
        noise = fw.simulate_daily(1.0, nd, rng); noise = noise / noise.std()
        wG = 2.5 if dgp == "storage_dom" else 0.6
        c = 0.3 * lq + wG * G / G[t].std() + noise
        y = c[t]; y = y + 0.5 * y.std() * rng.standard_normal(t.size)
        q0 = lq[t]; q0 = (q0 - q0.mean()) / q0.std()
        S = np.column_stack([ewma(lq, 90)[t], ewma(lq, 1095)[t]]); S = (S - S.mean(0)) / S.std(0)
        X0 = np.column_stack([q0, q0 ** 2, S])
    y = y + 0.6 * np.sin(2 * np.pi * t / 365.25)
    sd = y.std()
    y = y + trend_sd * sd * (t - t.mean()) / (t.max() - t.min())
    Xn = np.column_stack([np.ones(t.size), harmonics(t, 2)] + ([X0] if X0 is not None else []))
    return t.astype(float), y, Xn, trend_sd * sd / ((t.max() - t.min()) / 365.25)

def trial(args):
    dgp, seed, trend_sd, B = args
    t, y, X0, true_slope = gen(dgp, seed, trend_sd)
    r = fw.signal_test(t, y, X0, trend_column(t), B=B, rng=seed, ci=True)
    cover = r.ci95[0] <= true_slope <= r.ci95[1]
    return [r.p_plugin < 0.05, r.p_boot < 0.05, cover, r.fit_h1.beta, r.se]

if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    NTR = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    B = int(sys.argv[2]) if len(sys.argv) > 2 else 199
    scen = [(d, 0.0) for d in ["pure_b05", "pure_b10", "pure_b15", "ou2", "heavy_nugget", "storage_dom", "storage_mod"]] \
         + [("pure_b10", 1.0), ("storage_mod", 1.0)]
    print(f"{'DGP':14s} {'trend':>5s}  plug-in rej  bootstrap rej (95% MC CI)   CI95 cover  median beta")
    for dgp, tr in scen:
        jobs = [(dgp, 10007 * i + (5 if tr else 0), tr, B) for i in range(NTR)]
        with ProcessPoolExecutor(4) as ex:
            R = np.array(list(ex.map(trial, jobs, chunksize=2)), dtype=float)
        pb = R[:, 1].mean(); se = np.sqrt(pb * (1 - pb) / NTR)
        print(f"{dgp:14s} {tr:5.1f}  {R[:,0].mean():10.1%}  {pb:10.1%} ({max(pb-1.96*se,0):.1%}-{pb+1.96*se:.1%})   {R[:,2].mean():8.1%}   {np.median(R[:,3]):.2f}", flush=True)
