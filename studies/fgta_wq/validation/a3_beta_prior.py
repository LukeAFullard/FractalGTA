"""Roadmap A3: why is fgta_wq's beta biased +0.19 at beta = 1, and why is the fgta_scaling GP better at low beta?

Hypotheses tested on identical data (25 yr monthly grabs, +/-10 d jitter, 15% gaps, season + trend in the model):
  H1  prior pile-up: with the nugget fraction f capped at 0.8, the last grid bin spans f in [~0.79, 1], so
      >20% of the prior mass sits AT the cap, on the "redder signal + bigger nugget" ridge.
  H2  prior shape: the GP uses an informative Beta(1.2, 3) prior on f (favouring small nuggets); fgta_wq uses a
      flat one.
  H3  a half-grid-step offset in how the posterior median is read off the grid CDF.

The likelihood grid is computed ONCE per data set over the wide nugget grid (f up to 0.97), then re-weighted under
each prior, so differences are due to the prior and the summary alone. True nugget fractions 0, 0.25 and 0.5 check
that an informative prior does not break the high-nugget case.

Usage: python a3_beta_prior.py [trials]            (pass 1: priors + GP, nugget 0 / 0.25 / 0.5)
       python a3_beta_prior.py [trials] --priors2  (pass 2: prior-strength sweep, nugget 0-0.6, no GP)
"""
import sys

import numpy as np
from scipy import stats
from concurrent.futures import ProcessPoolExecutor

import fgta_wq as fw
from fgta_wq.design import harmonics, trend_column
from fgta_wq.engine import ETA_GRID_WIDE

BETAS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5]
NUGS = [0.0, 0.25, 0.5]
F = ETA_GRID_WIDE / (1 + ETA_GRID_WIDE)


def bin_edges(f):
    return np.concatenate([[0.0], 0.5 * (f[1:] + f[:-1]), [1.0]])


def prior_logw(kind, cap):
    """log prior weight per eta grid point; -inf beyond the cap.
    kind: 'flat_lump' (current engine: flat, last bin runs to 1), 'flat' (flat, truncated at the cap),
          ('beta', a, b) (Beta(a, b) density on f, truncated at the cap)."""
    sel = F <= cap + 1e-12
    e = bin_edges(F[sel])
    if kind != "flat_lump":
        e[-1] = min(1.0, F[sel][-1] + 0.5 * (F[sel][-1] - F[sel][-2]))   # no lump: half-bin beyond last point
    if kind in ("flat", "flat_lump"):
        w = np.diff(e)
    else:
        _, a, b = kind
        w = np.diff(stats.beta.cdf(e, a, b))
    out = np.full(F.size, -np.inf)
    out[sel] = np.log(np.maximum(w, 1e-300))
    return out


PRIORS = {
    "current (flat f<=0.8, lump at cap)": ("flat_lump", 0.8),
    "flat f<=0.8, no lump": ("flat", 0.8),
    "flat f<=0.97": ("flat", 0.97),
    "Beta(1.2,3) f<=0.97 (GP prior)": (("beta", 1.2, 3.0), 0.97),
    "Beta(1.2,3) f<=0.8": (("beta", 1.2, 3.0), 0.8),
    "Beta(1,3) f<=0.97": (("beta", 1.0, 3.0), 0.97),
}
# second pass (--priors2): prior strength sweep on a finer nugget grid, no GP (fast)
PRIORS2 = {
    "current (flat f<=0.8, lump at cap)": ("flat_lump", 0.8),
    "flat f<=0.8, no lump": ("flat", 0.8),
    "Beta(1,1.5) f<=0.8": (("beta", 1.0, 1.5), 0.8),
    "Beta(1,2) f<=0.8": (("beta", 1.0, 2.0), 0.8),
    "Beta(1,2.5) f<=0.8": (("beta", 1.0, 2.5), 0.8),
    "Beta(1.2,3) f<=0.8": (("beta", 1.2, 3.0), 0.8),
}
if "--priors2" in sys.argv:
    PRIORS = PRIORS2
    NUGS = [0.0, 0.1, 0.25, 0.4, 0.6]
LOGW = {k: prior_logw(*v) for k, v in PRIORS.items()}


def summaries(ll, betas, logw):
    lp = ll + logw[None, :]
    lp -= lp[np.isfinite(lp)].max()
    wb = np.exp(lp).sum(1)
    wb /= wb.sum()
    h = betas[1] - betas[0]
    cdf = np.concatenate([[0.0], np.cumsum(wb)])
    edges = np.concatenate([betas - h / 2, [betas[-1] + h / 2]])
    med = float(np.interp(0.5, cdf, edges))               # corrected: CDF read at bin edges
    med_old = float(np.interp(0.5, np.cumsum(wb), betas))  # as in engine.fit (H3)
    return med, med_old, float(np.sum(wb * betas))


def trial(args):
    b, nug, seed, do_gp = args
    rng = np.random.default_rng(seed)
    nd, n = int(25 * 365.25), 300
    t = np.rint(15 + np.arange(n) * 365.25 / 12 + rng.uniform(-10, 10, n)).astype(int)
    t = np.unique(t[rng.random(n) > 0.15])
    x = fw.simulate_daily(b, nd, rng)[t]
    x = x / x.std()
    y = np.sqrt(1 - nug) * x + np.sqrt(nug) * rng.standard_normal(t.size) + 0.6 * np.sin(2 * np.pi * t / 365.25)
    t = t.astype(float)
    X = np.column_stack([np.ones(t.size), trend_column(t), harmonics(t, 2)])
    eng = fw.FractalEngine(t, y, X, None, eta_grid=ETA_GRID_WIDE)
    ll = eng.loglik_grid(eng._rotate(eng.z[:, None]), use_X1=False)[0][..., 0]
    out = []
    for k in PRIORS:
        out.extend(summaries(ll, eng.betas, LOGW[k]))
    if do_gp:
        import warnings
        import fgta_scaling as fs
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out.append(fs.estimate_reml_bochner_gp(t, y, harmonics=2, include_trend=True).beta_single)
    else:
        out.append(np.nan)
    return out


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    NTR = int(args[0]) if args else 60
    do_gp = "--priors2" not in sys.argv
    jobs = [(b, nug, 7919 * i + int(1000 * b) + int(100 * nug), do_gp) for nug in NUGS for b in BETAS for i in range(NTR)]
    with ProcessPoolExecutor(4) as ex:
        R = np.array(list(ex.map(trial, jobs, chunksize=4)), dtype=float).reshape(len(NUGS), len(BETAS), NTR, -1)
    names = []
    for k in PRIORS:
        names += [f"{k} | median", f"{k} | median (engine read-off)", f"{k} | mean"]
    if do_gp:
        names.append("fgta_scaling REML-GP (MAP)")
    tb = np.array(BETAS)[None, :, None]
    print(f"# {NTR} trials per cell; 25 yr monthly; columns are true beta; cells = bias / RMSE")
    for c, name in enumerate(names):
        print(f"\n{name}")
        tot = []
        for ni, nug in enumerate(NUGS):
            est = R[ni, :, :, c]
            bias = np.nanmean(est - tb[0], axis=1)
            rmse = np.sqrt(np.nanmean((est - tb[0]) ** 2, axis=1))
            tot.append(rmse)
            print(f"  nugget {nug:4.2f}: " + "  ".join(f"{bb:+.2f}/{rr:.2f}" for bb, rr in zip(bias, rmse))
                  + f"   | mean RMSE {rmse.mean():.3f}")
        print(f"  overall mean RMSE {np.mean(tot):.3f}; persistent zone (0.75-1.5) {np.mean(np.array(tot)[:, 3:]):.3f}")
