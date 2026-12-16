"""Which beta point estimate is robust? MAP vs posterior mean vs posterior median, under two
outer scales of the true process (65,536 d = estimator's assumption; 16,384 d ~ 45 yr, i.e. the
power law flattens below ~1/45 yr), 25 yr monthly design, 25% nugget, trend + season in the model.
Usage: python beta_point_estimates.py [trials]"""
import sys
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import fgta_wq as fw
from fgta_wq.design import harmonics, trend_column

def trial(args):
    b, seed, M = args
    rng = np.random.default_rng(seed)
    nd = int(25 * 365.25)
    n = 300
    t = np.unique(np.rint(15 + np.arange(n) * 365.25 / 12 + rng.uniform(-10, 10, n)).astype(int)[rng.random(n) > 0.15])
    x = fw.simulate_daily(b, nd, rng, M=M)[t]; x = x / x.std()
    y = np.sqrt(0.75) * x + np.sqrt(0.25) * rng.standard_normal(t.size) + 0.6 * np.sin(2 * np.pi * t / 365.25)
    X = np.column_stack([np.ones(t.size), trend_column(t), harmonics(t, 2)])
    f = fw.estimate_beta(t.astype(float), y, X)
    return [f.beta_map, f.beta_post_mean, f.beta, f.beta_ci95[0] <= b <= f.beta_ci95[1]]

if __name__ == "__main__":
    NTR = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    betas = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5]
    for M in (65536, 16384):
        jobs = [(b, 31 * i + int(100 * b) + M, M) for b in betas for i in range(NTR)]
        with ProcessPoolExecutor(2) as ex:
            R = np.array(list(ex.map(trial, jobs, chunksize=4)), dtype=float).reshape(len(betas), NTR, -1)
        B = np.array(betas)[:, None]
        print(f"\n== true outer scale {M} d | {NTR} trials/beta ==")
        print(f"{'estimate':12s}" + " ".join(f"b={b:4.2f}" for b in betas) + "  RMSE[.75-1.5]  RMSE all")
        for j, lab in enumerate(["MAP", "post mean", "post median"]):
            e = R[..., j]; rm = np.sqrt(np.mean((e - B) ** 2, 1)); bias = (e - B).mean(1)
            print(f"{lab:12s}" + " ".join(f"{v:6.3f}" for v in rm) + f"  {np.sqrt(np.mean(rm[3:]**2)):10.3f}  {np.sqrt(np.mean(rm**2)):7.3f}")
            print(f"{'  bias':12s}" + " ".join(f"{v:+6.3f}" for v in bias))
        print("profile 95% CI coverage: " + " ".join(f"{v:4.0%}" for v in R[..., 3].mean(1)), flush=True)
