"""Validation of trend_test's smallest-detectable-trend report, with the default beta cap (0-2).

Same records and seeds as record_length.py ("len" cells: beta 0.5 / 1.0 / 1.6, trend 0 / 0.5 /
1.0 SD per decade, first 10-40 yr of a 40-yr jittered monthly record). For each record:
trend_test(n_boot=199) with the default (capped) beta grid, recording the decision p-value,
the three detectable trends and the power the record's own Monte Carlo power curve predicts at
the true slope. Across replicates, the mean predicted power should match the observed rejection
rate if `mdt_test` is to be trusted.
Usage: python mdt_validate.py NREP OUT_PREFIX WORKERS   (env CELLS=name,name to run a subset)
"""
import os as _os, sys as _sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_v, "1")

_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..", ".."))
_sys.path[:0] = [_os.path.join(_ROOT, "src"), _ROOT, _os.path.dirname(__file__)]

import csv, os, sys, time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from fgta_scaling.trend_inference import trend_test
from record_length import LENGTHS, _series, cells
from validate_estimate_beta import YR


def one(task):
    spec, seed = task
    rng = np.random.default_rng(seed)
    t, y = _series(spec, rng)
    rows = []
    true_slope = spec["rate"] / 10.0  # per year (rate is in SD per decade)
    for L in LENGTHS:
        k = t <= t[0] + L * YR
        r = trend_test(t[k], y[k], n_boot=199, random_state=rng)
        pc = r.diagnostics["power_curve"]
        rows.append(dict(cell=spec["name"], seed=seed, L=L, n=int(k.sum()), true_slope=true_slope,
                         slope=r.slope_per_yr, p_boot=r.p_boot, p_boot_null=r.p_boot_null,
                         p_decision=r.p_decision, noise_dom=r.diagnostics["noise_dominated"],
                         beta_hat=r.beta_mle, beta_hi95=r.diagnostics["beta_hi95"],
                         mdt_known=r.mdt_known_beta, mdt_hi=r.mdt_beta_hi, mdt_test=r.mdt_test,
                         pred_power=float(np.interp(true_slope, pc["slope_per_yr"], pc["power"]))))
    return rows


def summarise(d):
    out = []
    for (c, L), g in d.groupby(["cell", "L"], sort=False):
        fin = np.isfinite(g.mdt_test)
        out.append(dict(cell=c, L=L, n=len(g), reject=(g.p_decision < 0.05).mean(),
                        pred_power=g.pred_power.mean(), mdt_known=g.mdt_known.median(),
                        mdt_hi=g.mdt_hi.median(), mdt_test=g.mdt_test[fin].median() if fin.any() else np.inf,
                        mdt_inf=1.0 - fin.mean(), noise_dom=g.noise_dom.mean(), beta_hat=g.beta_hat.median()))
    return pd.DataFrame(out).sort_values(["cell", "L"])


if __name__ == "__main__":
    nrep, prefix, workers = int(sys.argv[1]), sys.argv[2], int(sys.argv[3])
    outp = prefix + ".csv"
    only = [c for c in os.environ.get("CELLS", "").split(",") if c]
    todo = [(c, 31_000_000 + 1000 * i + k) for i, c in enumerate(cells()) if c["group"] == "len"
            and (not only or c["name"] in only) for k in range(nrep)]
    done = set()
    if os.path.exists(outp) and os.path.getsize(outp) > 0:
        with open(outp) as f:
            done = {int(r["seed"]) for r in csv.DictReader(f)}
    todo = [x for x in todo if x[1] not in done]
    print(f"{len(todo)} tasks", flush=True)
    t0, header = time.time(), not (os.path.exists(outp) and os.path.getsize(outp) > 0)
    with Pool(workers) as p, open(outp, "a", newline="") as f:
        w = None
        for i, rows in enumerate(p.imap_unordered(one, todo, chunksize=1)):
            for row in rows:
                if w is None:
                    w = csv.DictWriter(f, fieldnames=list(row))
                    if header:
                        w.writeheader()
                w.writerow(row)
            f.flush()
            if (i + 1) % 100 == 0:
                print(f"{i + 1}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
    pd.set_option("display.width", 250)
    print(summarise(pd.read_csv(outp)).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("mdt validation finished", flush=True)
