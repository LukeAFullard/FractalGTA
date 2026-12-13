"""Stress tests for realized_change and trend_test: steps, outliers, heavy tails, broken spectra.

Each replicate simulates the latent path at the sample times and on the daily grids of both
windows (first / last quarter), adds the perturbation, and records the coverage of the
realized-change intervals for the true D and the trend p-values (plug-in GLS and Seasonal Kendall).
Usage: python stress_validate.py NREP OUT.csv WORKERS
"""
import os as _os, sys as _sys

_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..", ".."))
_sys.path[:0] = [_os.path.join(_ROOT, "src"), _ROOT, _os.path.dirname(__file__)]

import csv, os, sys, time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from benchmarks.generators import generate
from fgta_scaling.trend_inference import realized_change, trend_test
from trend_power import seasonal_kendall
from validate_estimate_beta import make_mask, YR


def cells():
    C = []
    add = lambda name, **kw: C.append(dict(name=name, **kw))
    for b in (0.3, 1.0, 1.6):
        add(f"step_mid_b{b}", beta=b, step=1.0, step_range=(0.3, 0.7))
    add("step_any_b1.0", beta=1.0, step=1.0, step_range=(0.05, 0.95))
    for b in (0.3, 1.0, 1.6):
        add(f"outliers_b{b}", beta=b, outliers=0.03)
    add("t3noise_b1.0", beta=1.0, tnoise=3)
    add("break_hi1.8_lo0.4", beta=1.8, beta_lo=0.4, tau_c=365.25)
    add("break_hi0.4_lo1.8", beta=0.4, beta_lo=1.8, tau_c=365.25)
    add("break_hi0.4_lo1.8_trend1", beta=0.4, beta_lo=1.8, tau_c=365.25, delta=1.0)
    return C


def one(task):
    spec, seed = task
    rng = np.random.default_rng(seed)
    t = make_mask("m12", rng)
    span = t[-1] - t[0]
    early, late = (t[0], t[0] + 0.25 * span), (t[-1] - 0.25 * span, t[-1])
    ge = np.arange(early[0], early[1] + 1e-9, 1.0)
    gl = np.arange(late[0], late[1] + 1e-9, 1.0)
    allt = np.concatenate([t, ge, gl])
    order = np.argsort(allt, kind="stable")
    xs = np.empty_like(allt)
    xs[order] = generate("spectral", allt[order], spec["beta"], rng=rng, dt=1.0 / 24.0,
                         beta_lo=spec.get("beta_lo"), tau_c=spec.get("tau_c"))
    delta = spec.get("delta", 0.0)
    t_step = t[0] + rng.uniform(*spec.get("step_range", (0.5, 0.5))) * span
    sig = lambda s: delta * (s - t.mean()) / span + spec.get("step", 0.0) * (s >= t_step)
    x_t, x_e, x_l = xs[:t.size], xs[t.size:t.size + ge.size], xs[t.size + ge.size:]
    if spec.get("tnoise"):
        nu = spec["tnoise"]
        e = 0.3 * rng.standard_t(nu, size=t.size) / np.sqrt(nu / (nu - 2))
    else:
        e = 0.3 * rng.normal(size=t.size)
    y = x_t + sig(t) + e + 0.8 * np.cos(2 * np.pi * t / YR + rng.uniform(0, 2 * np.pi))
    if spec.get("outliers"):
        k = max(1, int(round(spec["outliers"] * t.size)))
        idx = rng.choice(t.size, size=k, replace=False)
        y[idx] += rng.choice([-1.0, 1.0], size=k) * 4.0 * np.std(x_t)
    D = float(np.mean(x_l + sig(gl)) - np.mean(x_e + sig(ge)))
    rc = realized_change(t, y, early, late)
    tt = trend_test(t, y)
    return dict(cell=spec["name"], seed=seed, D=D, est=rc.change, se=rc.se, lo=rc.ci95[0], hi=rc.ci95[1],
                rlo=rc.ci95_robust[0], rhi=rc.ci95_robust[1], p_plugin=tt.p_plugin, p_sk=seasonal_kendall(t, y),
                beta_hat=tt.beta_mle)


def summarise(d):
    rows = []
    for c, g in d.groupby("cell", sort=False):
        rows.append(dict(cell=c, n=len(g), sd_D=g.D.std(), rmse=np.sqrt(((g.est - g.D) ** 2).mean()),
                         mean_se=g.se.mean(), cov=((g.lo <= g.D) & (g.D <= g.hi)).mean(),
                         cov_rob=((g.rlo <= g.D) & (g.D <= g.rhi)).mean(),
                         excl0_rob=((g.rlo > 0) | (g.rhi < 0)).mean(),
                         trend_plugin=(g.p_plugin < 0.05).mean(), trend_sk=(g.p_sk < 0.05).mean(),
                         beta_hat=g.beta_hat.median()))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    nrep, outp, workers = int(sys.argv[1]), sys.argv[2], int(sys.argv[3])
    todo = [(c, 17_000_000 + 1000 * i + k) for i, c in enumerate(cells()) for k in range(nrep)]
    done = set()
    if os.path.exists(outp):
        with open(outp) as f:
            done = {int(r["seed"]) for r in csv.DictReader(f)}
    todo = [x for x in todo if x[1] not in done]
    print(f"{len(todo)} tasks", flush=True)
    t0, header = time.time(), not os.path.exists(outp)
    with Pool(workers) as p, open(outp, "a", newline="") as f:
        w = None
        for i, row in enumerate(p.imap_unordered(one, todo, chunksize=2)):
            if w is None:
                w = csv.DictWriter(f, fieldnames=list(row))
                if header:
                    w.writeheader()
            w.writerow(row); f.flush()
            if (i + 1) % 500 == 0:
                print(f"{i + 1}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
    print(summarise(pd.read_csv(outp)).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("stress validation finished", flush=True)
