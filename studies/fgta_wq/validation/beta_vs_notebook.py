"""Head-to-head beta accuracy: the Colab notebook's Alias-Exact REML (cell 4 of
irregular_beta_estimation_benchmark.ipynb, executed verbatim) vs fgta_wq.estimate_beta,
on the notebook's own synthetic design (25 yr, ~255 grabs, +-10 d jitter, 15% gaps,
seasonality 0.6, trend 1.0, 25% nugget).

Usage: python beta_vs_notebook.py <path to irregular_beta_estimation_benchmark.ipynb> [trials]
"""
import json, sys, os
import numpy as np
from concurrent.futures import ProcessPoolExecutor

NB = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1].endswith(".ipynb") else None
NTR = int(sys.argv[2]) if len(sys.argv) > 2 else 100

def load_nb_cell4(path):
    nb = json.load(open(path))
    src = "".join(nb["cells"][4]["source"])
    g = {}
    exec("import numpy as np, pandas as pd\nfrom scipy import stats, signal, optimize\nSEED=2026\n" + src, g)
    return g

G = None
def init():
    global G
    G = load_nb_cell4(NB)

import fgta_wq as fw
from fgta_wq.design import harmonics

def design(t):
    s = (t - t[0]) / (t[-1] - t[0])
    return np.column_stack([np.ones_like(t), s - 0.5, harmonics(t, 2)])

def make_mask(rng, N_DAYS=9125):
    base_t = np.linspace(15, N_DAYS - 15, 300)
    t = np.unique(np.clip(base_t + rng.integers(-10, 11, 300), 0, N_DAYS - 1).astype(int))
    return t[rng.random(len(t)) >= 0.15].astype(float)

def trial(args):
    b_true, seed, extra = args
    rng = np.random.default_rng(seed)
    N_DAYS = 9125 if not extra else 10950
    t = make_mask(rng, N_DAYS)
    if extra:   # 30-yr record with ~150 extra random grabs (multi-sample months) -> N ~ 450
        t = np.unique(np.concatenate([t, rng.integers(0, N_DAYS, 150).astype(float)]))
    s = (t - t[0]) / (t[-1] - t[0])
    sig = G["sim_daily_fractal"](N_DAYS, b_true, rng, pad=2)[t.astype(int)]
    sig = (sig - sig.mean()) / sig.std()
    y = np.sqrt(0.75) * sig + np.sqrt(0.25) * rng.standard_normal(t.size)
    y = y + 0.6 * np.sin(2*np.pi*t/365.25 + rng.uniform(0, 2*np.pi)) + 1.0 * (s - 0.5)
    pc = G["precompute_reml_basis"](t, kernel_type="alias_exact", max_n=280)
    nbr = G["fit_reml_beta"](y, pc, nugget_mode="free")
    # notebook's QA anchor (prior on nugget FRACTION centred on truth +- 0.04, sd 0.06)
    qa = float(np.clip(0.25 + rng.normal(0, 0.04), 0.05, 0.6))
    nba = G["fit_reml_beta"](y, pc, nugget_mode="anchored", anchored_nug_frac=qa, nug_prior_sd=0.06)
    X = design(t)
    f = fw.estimate_beta(t, y, X)
    fa = fw.estimate_beta(t, y, X, nugget_prior=(0.25, 0.5))          # true nugget var, wide prior
    fa40 = fw.estimate_beta(t, y, X, nugget_prior=(0.25 * 0.4, 0.5))  # duplicates see only 40%
    return [nbr["beta_map"], nbr["beta_mean"], nba["beta_map"], f.beta_map, f.beta_post_mean, fa.beta_map, fa40.beta_map,
            f.beta_ci95[0] <= b_true <= f.beta_ci95[1], f.beta_post_ci90[0] <= b_true <= f.beta_post_ci90[1],
            nbr["beta_ci90"][0] <= b_true <= nbr["beta_ci90"][1], t.size]

if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    labels = ["NB free MAP", "NB free mean", "NB QA-anchor", "new REML", "new post-mean", "new anchor(true)", "new anchor(40%)"]
    for extra in (False, True):
        betas = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5]
        jobs = [(b, 7919 * i + int(100 * b) + (10**6 if extra else 0), extra) for b in betas for i in range(NTR)]
        with ProcessPoolExecutor(4, initializer=init) as ex:
            R = np.array(list(ex.map(trial, jobs, chunksize=4)), dtype=float).reshape(len(betas), NTR, -1)
        B = np.array(betas)[:, None]
        print(f"\n=== {'30-yr record, N~%d (notebook subsamples to 280)' % R[...,-1].mean() if extra else '25-yr, N~%d (notebook design)' % R[...,-1].mean()} | {NTR} trials/beta ===")
        print(f"{'estimator':18s} " + " ".join(f"b={b:4.2f}" for b in betas) + "   RMSE[.75-1.5]  RMSE all")
        for j, lab in enumerate(labels):
            e = R[..., j]; rm = np.sqrt(np.mean((e - B) ** 2, axis=1))
            print(f"{lab:18s} " + " ".join(f"{v:6.3f}" for v in rm) + f"   {np.sqrt(np.mean(rm[3:]**2)):10.3f}   {np.sqrt(np.mean(rm**2)):7.3f}")
        print("bias (new REML):   " + " ".join(f"{v:+6.3f}" for v in (R[..., 3] - B).mean(1)))
        print("bias (NB free MAP):" + " ".join(f"{v:+6.3f}" for v in (R[..., 0] - B).mean(1)))
        print("coverage new profile 95% CI: " + " ".join(f"{v:4.0%}" for v in R[..., 7].mean(1)))
        print("coverage new posterior 90%:  " + " ".join(f"{v:4.0%}" for v in R[..., 8].mean(1)))
        print("coverage NB posterior 90%:   " + " ".join(f"{v:4.0%}" for v in R[..., 9].mean(1)))
