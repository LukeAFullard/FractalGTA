"""Tune the fgta_wq beta estimator on the notebook design (same data as beta_vs_notebook.py).
Variants differ in beta grid range, nugget-fraction cap and point estimate (posterior mean vs MAP).
Usage: python beta_variants.py <notebook.ipynb> [trials]"""
import sys, os
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import beta_vs_notebook as bvn
import fgta_wq as fw
from fgta_wq.engine import ETA_GRID_DEFAULT

E80 = ETA_GRID_DEFAULT[ETA_GRID_DEFAULT <= 4.0]
E90 = ETA_GRID_DEFAULT[ETA_GRID_DEFAULT <= 9.0]
B_02_22 = np.round(np.arange(0.0, 2.2001, 0.05), 3)
B_m2_20 = np.round(np.arange(-0.2, 2.0001, 0.05), 3)
B_m2_18 = np.round(np.arange(-0.2, 1.8001, 0.05), 3)
VARIANTS = {
    "post [0,2.2] f<=.97": (B_02_22, ETA_GRID_DEFAULT),
    "post [-.2,2] f<=.9": (B_m2_20, E90),
    "post [-.2,2] f<=.8": (B_m2_20, E80),
    "post [-.2,1.8] f<=.8": (B_m2_18, E80),
}

def trial(args):
    b_true, seed, extra = args
    rng = np.random.default_rng(seed)
    N_DAYS = 9125
    t = bvn.make_mask(rng, N_DAYS)
    s = (t - t[0]) / (t[-1] - t[0])
    sig = bvn.G["sim_daily_fractal"](N_DAYS, b_true, rng, pad=2)[t.astype(int)]
    sig = (sig - sig.mean()) / sig.std()
    y = np.sqrt(0.75) * sig + np.sqrt(0.25) * rng.standard_normal(t.size)
    y = y + 0.6 * np.sin(2*np.pi*t/365.25 + rng.uniform(0, 2*np.pi)) + 1.0 * (s - 0.5)
    X = bvn.design(t)
    out = []
    for name, (bg, eg) in VARIANTS.items():
        f = fw.FractalEngine(t, y, X, None, betas=bg, eta_grid=eg).fit(False)
        out += [f.beta_post_mean, f.beta_map, f.beta_post_ci90[0] <= b_true <= f.beta_post_ci90[1], f.beta_ci95[0] <= b_true <= f.beta_ci95[1]]
    return out

if __name__ == "__main__":
    bvn.NB = sys.argv[1]
    NTR = int(sys.argv[2]) if len(sys.argv) > 2 else 60
    betas = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5]
    jobs = [(b, 7919 * i + int(100 * b), False) for b in betas for i in range(NTR)]   # same seeds as beta_vs_notebook
    with ProcessPoolExecutor(4, initializer=bvn.init) as ex:
        R = np.array(list(ex.map(trial, jobs, chunksize=4)), dtype=float).reshape(len(betas), NTR, -1)
    B = np.array(betas)[:, None]
    print(f"{'variant':26s} " + " ".join(f"b={b:4.2f}" for b in betas) + "  RMSE[.75-1.5] RMSE all  cov90(post) cov95(prof)")
    for vi, name in enumerate(VARIANTS):
        for j, lab in [(0, "mean"), (1, "MAP")]:
            e = R[..., 4 * vi + j]; rm = np.sqrt(np.mean((e - B) ** 2, axis=1))
            cov = f"{R[..., 4*vi+2].mean():6.0%}      {R[..., 4*vi+3].mean():6.0%}" if j == 0 else ""
            print(f"{name+' '+lab:26s} " + " ".join(f"{v:6.3f}" for v in rm) + f"  {np.sqrt(np.mean(rm[3:]**2)):10.3f}  {np.sqrt(np.mean(rm**2)):7.3f}   {cov}")
