"""Two-slope trend test (trend_test_two_slope) vs single-slope trend_test on the same records.

Truths: single power law (beta 1.0, 1.6) or a spectrum that steepens at long timescales
(0.4 above, 1.8 below a 1-yr crossover). Model crossover 1 yr. Both tests with Monte Carlo
calibration (n_boot=199). Also records how well the long-timescale slope is constrained.
Usage: python trend_two_slope.py NREP OUT.csv WORKERS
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
from two_slope_trend import trend_test_two_slope
from validate_estimate_beta import make_mask, YR


def cells():
    C = []
    add = lambda name, **kw: C.append(dict(name=name, **kw))
    add("m12_single1.0_d0", mask="m12", bh=1.0, bl=1.0, delta=0.0)
    add("m12_single1.0_d2", mask="m12", bh=1.0, bl=1.0, delta=2.0)
    add("m12_single1.6_d0", mask="m12", bh=1.6, bl=1.6, delta=0.0)
    add("m12_steeplong_d0", mask="m12", bh=0.4, bl=1.8, delta=0.0)
    add("m12_steeplong_d2", mask="m12", bh=0.4, bl=1.8, delta=2.0)
    add("m30_steeplong_d0", mask="m30", bh=0.4, bl=1.8, delta=0.0)
    return C


def one(task):
    spec, seed = task
    rng = np.random.default_rng(seed)
    t = make_mask(spec["mask"], rng)
    broken = spec["bh"] != spec["bl"]
    x = generate("spectral", t, spec["bh"], rng=rng, dt=1.0 / 24.0, beta_lo=spec["bl"] if broken else None,
                 tau_c=365.25 if broken else None)
    y = (x + spec["delta"] * (t - t.mean()) / (t.max() - t.min()) + 0.3 * rng.normal(size=t.size)
         + 0.8 * np.cos(2 * np.pi * t / YR + rng.uniform(0, 2 * np.pi)))
    r1 = trend_test(t, y, n_boot=199, random_state=rng)
    r2 = trend_test_two_slope(t, y, n_boot=199, random_state=rng)
    return dict(cell=spec["name"], seed=seed, p1_plugin=r1.p_plugin, p1_boot=r1.p_boot, beta1=r1.beta_mle,
                p2_plugin=r2.p_plugin, p2_boot=r2.p_boot, bhi=r2.beta_hi_mle, blo=r2.beta_lo_mle,
                blo_lo=r2.beta_lo_set95[0], blo_hi=r2.beta_lo_set95[1],
                p2_at_true_lo=float(r2.p_by_beta_lo[int(np.argmin(np.abs(r2.beta_lo_grid - spec["bl"])))]))


if __name__ == "__main__":
    nrep, outp, workers = int(sys.argv[1]), sys.argv[2], int(sys.argv[3])
    todo = [(c, 29_000_000 + 1000 * i + k) for i, c in enumerate(cells()) for k in range(nrep)]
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
        for i, row in enumerate(p.imap_unordered(one, todo, chunksize=1)):
            if w is None:
                w = csv.DictWriter(f, fieldnames=list(row))
                if header:
                    w.writeheader()
            w.writerow(row); f.flush()
            if (i + 1) % 200 == 0:
                print(f"{i + 1}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
    d = pd.read_csv(outp)
    rows = [dict(cell=c, n=len(g), single_boot=(g.p1_boot < .05).mean(), two_plugin=(g.p2_plugin < .05).mean(),
                 two_boot=(g.p2_boot < .05).mean(), two_at_true_blo=(g.p2_at_true_lo < .05).mean(),
                 blo_median=g.blo.median(), blo_set_width=(g.blo_hi - g.blo_lo).median(),
                 blo_set_open=((g.blo_lo <= 0) & (g.blo_hi >= 2.8)).mean())
            for c, g in d.groupby("cell", sort=False)]
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("two-slope study finished", flush=True)
