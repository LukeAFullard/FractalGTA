"""Calibration of fgta_scaling.trend_inference.realized_change (realized change between windows).

The latent path is simulated at the sample times AND on the daily grids of both windows (first
and last quarter of the record), so the true realized change D = mean_late(trend + x) -
mean_early(trend + x) is known for every replicate. Checks: coverage of the plug-in and robust
95% intervals for D, and how often the interval excludes 0 (a change is reported).
Usage: python change_validate.py NREP OUT.csv WORKERS
"""
import os as _os, sys as _sys

_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..", ".."))
_sys.path[:0] = [_os.path.join(_ROOT, "src"), _ROOT, _os.path.dirname(__file__)]

import csv, os, sys, time
from multiprocessing import Pool

import numpy as np

from benchmarks.generators import generate
from fgta_scaling.trend_inference import realized_change
from validate_estimate_beta import make_mask, YR


def cells():
    C = []
    for b in (0.3, 0.6, 1.0, 1.6, 2.2):
        for d in (0.0, 1.0):
            C.append(dict(name=f"m12_b{b}_d{d}", mask="m12", dgp="spectral", beta=b, delta=d))
    for b in (0.6, 1.0, 1.6):
        C.append(dict(name=f"m30_b{b}_d0.0", mask="m30", dgp="spectral", beta=b, delta=0.0))
    C.append(dict(name="m12_ou_b1.0_d0.0", mask="m12", dgp="ou", beta=1.0, delta=0.0))
    return C


def one(task):
    spec, seed = task
    rng = np.random.default_rng(seed)
    t = make_mask(spec["mask"], rng)
    span = t[-1] - t[0]
    early, late = (t[0], t[0] + 0.25 * span), (t[-1] - 0.25 * span, t[-1])
    ge = np.arange(early[0], early[1] + 1e-9, 1.0)
    gl = np.arange(late[0], late[1] + 1e-9, 1.0)
    allt = np.concatenate([t, ge, gl])
    order = np.argsort(allt, kind="stable")
    xs = np.empty_like(allt)
    xs[order] = generate(spec["dgp"], allt[order], spec["beta"], rng=rng, dt=1.0 / 24.0)
    trend = lambda s: spec["delta"] * (s - t.mean()) / span
    x_t, x_e, x_l = xs[:t.size], xs[t.size:t.size + ge.size], xs[t.size + ge.size:]
    y = x_t + trend(t) + 0.3 * rng.normal(size=t.size) + 0.8 * np.cos(2 * np.pi * t / YR + rng.uniform(0, 2 * np.pi))
    D = float(np.mean(x_l + trend(gl)) - np.mean(x_e + trend(ge)))
    r = realized_change(t, y, early, late)
    return dict(cell=spec["name"], seed=seed, beta=spec["beta"], delta=spec["delta"], D=D, est=r.change,
                se=r.se, lo=r.ci95[0], hi=r.ci95[1], rlo=r.ci95_robust[0], rhi=r.ci95_robust[1],
                beta_hat=r.beta_mle, rt=r.runtime_sec)


if __name__ == "__main__":
    nrep, outp, workers = int(sys.argv[1]), sys.argv[2], int(sys.argv[3])
    todo = [(c, 13_000_000 + 1000 * i + k) for i, c in enumerate(cells()) for k in range(nrep)]
    done = set()
    if os.path.exists(outp):
        with open(outp) as f:
            done = {int(r["seed"]) for r in csv.DictReader(f)}
    todo = [x for x in todo if x[1] not in done]
    todo.sort(key=lambda x: x[0]["mask"] == "m30")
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
    import pandas as pd
    d = pd.read_csv(outp)
    rows = []
    for c, g in d.groupby("cell", sort=False):
        rows.append(dict(cell=c, n=len(g), sd_D=g.D.std(), rmse=np.sqrt(((g.est - g.D) ** 2).mean()),
                         mean_se=g.se.mean(),
                         cov=((g.lo <= g.D) & (g.D <= g.hi)).mean(), cov_rob=((g.rlo <= g.D) & (g.D <= g.rhi)).mean(),
                         excl0=((g.lo > 0) | (g.hi < 0)).mean(), excl0_rob=((g.rlo > 0) | (g.rhi < 0)).mean(),
                         true_absD_gt_2rmse=(g.D.abs() > 2 * np.sqrt(((g.est - g.D) ** 2).mean())).mean()))
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("change validation finished", flush=True)
