"""Trend test robustness: outlier rejection (robust=True) and a steep-long-term broken spectrum.

12-yr monthly masks, spectral synthesis (optionally broken: slope `beta` above, `beta_lo` below
the crossover 1/tau_c), noise SD 0.3, annual cycle 0.8, trend DELTA process SDs over the record,
optional 3% outliers of +-4 process SDs. trend_test with n_boot=499 (and robust where stated).
Usage: python trend_power3.py NREP OUT.csv WORKERS
"""
import os as _os, sys as _sys

_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..", ".."))
_sys.path[:0] = [_os.path.join(_ROOT, "src"), _ROOT, _os.path.dirname(__file__)]

import csv, os, sys, time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from benchmarks.generators import generate
from fgta_scaling.trend_inference import trend_test
from trend_power import seasonal_kendall
from validate_estimate_beta import make_mask, YR


def cells():
    C = []
    add = lambda name, **kw: C.append(dict(name=name, **kw))
    for b in (1.0, 1.6):
        add(f"outl_b{b}_d0.0_gauss", beta=b, outliers=0.03, robust=False)
        add(f"outl_b{b}_d0.0_robust", beta=b, outliers=0.03, robust=True)
    add("outl_b1.0_d2.0_gauss", beta=1.0, outliers=0.03, robust=False, delta=2.0)
    add("outl_b1.0_d2.0_robust", beta=1.0, outliers=0.03, robust=True, delta=2.0)
    add("clean_b1.0_d0.0_robust", beta=1.0, robust=True)
    add("clean_b1.0_d2.0_robust", beta=1.0, robust=True, delta=2.0)
    add("break_hi0.4_lo1.8_d0.0", beta=0.4, beta_lo=1.8, tau_c=365.25)
    return C


def one(task):
    spec, seed = task
    rng = np.random.default_rng(seed)
    t = make_mask("m12", rng)
    x = generate("spectral", t, spec["beta"], rng=rng, dt=1.0 / 24.0, beta_lo=spec.get("beta_lo"),
                 tau_c=spec.get("tau_c"))
    y = (x + spec.get("delta", 0.0) * (t - t.mean()) / (t.max() - t.min()) + 0.3 * rng.normal(size=t.size)
         + 0.8 * np.cos(2 * np.pi * t / YR + rng.uniform(0, 2 * np.pi)))
    if spec.get("outliers"):
        k = max(1, int(round(spec["outliers"] * t.size)))
        idx = rng.choice(t.size, size=k, replace=False)
        y[idx] += rng.choice([-1.0, 1.0], size=k) * 4.0 * np.std(x)
    r = trend_test(t, y, n_boot=499, random_state=rng, robust=spec.get("robust", False))
    return dict(cell=spec["name"], seed=seed, p_sk=seasonal_kendall(t, y), p_plugin=r.p_plugin, p_boot=r.p_boot,
                beta_hat=r.beta_mle, n_rej=len(r.diagnostics["rejected_index"]))


if __name__ == "__main__":
    nrep, outp, workers = int(sys.argv[1]), sys.argv[2], int(sys.argv[3])
    todo = [(c, 23_000_000 + 1000 * i + k) for i, c in enumerate(cells()) for k in range(nrep)]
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
    d = pd.read_csv(outp)
    rows = [dict(cell=c, n=len(g), sk=(g.p_sk < .05).mean(), plugin=(g.p_plugin < .05).mean(),
                 boot=(g.p_boot < .05).mean(), beta_hat=g.beta_hat.median(), n_rej=g.n_rej.mean())
            for c, g in d.groupby("cell", sort=False)]
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("trend power3 finished", flush=True)
