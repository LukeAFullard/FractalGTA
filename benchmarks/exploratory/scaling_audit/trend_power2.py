"""(1) Monte Carlo calibration of the plug-in trend test; (2) trend power with a flow covariate.

Group "mc": the trend_power.py design (spectral synthesis, noise SD 0.3, annual cycle 0.8,
trend = DELTA process SDs over the record) with trend_test(n_boot=499). Compares p_plugin,
the Monte Carlo-calibrated p_boot, the known-beta oracle and Seasonal Kendall.

Group "cov": concentration wandering = sqrt(s) g(q) + sqrt(1 - s) x, where q (log flow) and x
are independent persistent processes (unit SD) and s is the share of the wandering explained by
flow. trend_test is run without and with q as a covariate (linear), each with n_boot=499.
g(q) = q (linear) or a convex response exp(0.8 q), standardised (to test a misspecified C-Q
relation). DELTA is in units of the total wandering SD.
Usage: python trend_power2.py NREP OUT.csv WORKERS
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
from validate_estimate_beta import make_mask, simulate, YR

NB = 499


def cells():
    C = []
    for b in (0.3, 0.6, 1.0, 1.6, 2.2):
        C.append(dict(name=f"mc_m12_b{b}_d0.0", group="mc", mask="m12", dgp="spectral", beta=b, delta=0.0))
    C.append(dict(name="mc_m12_ou_b1.0_d0.0", group="mc", mask="m12", dgp="ou", beta=1.0, delta=0.0))
    for b in (1.0, 1.6):
        C.append(dict(name=f"mc_m30_b{b}_d0.0", group="mc", mask="m30", dgp="spectral", beta=b, delta=0.0))
    for b in (0.3, 1.0, 1.6):
        for d in (1.0, 2.0):
            C.append(dict(name=f"mc_m12_b{b}_d{d}", group="mc", mask="m12", dgp="spectral", beta=b, delta=d))
    for d in (0.0, 1.0, 2.0):
        C.append(dict(name=f"cov_q1.6_x1.6_s0.7_d{d}", group="cov", bq=1.6, bx=1.6, s=0.7, g="lin", delta=d))
    for d in (0.0, 2.0):
        C.append(dict(name=f"cov_q0.5_x1.6_s0.7_d{d}", group="cov", bq=0.5, bx=1.6, s=0.7, g="lin", delta=d))
        C.append(dict(name=f"cov_convex_q1.6_x1.6_s0.7_d{d}", group="cov", bq=1.6, bx=1.6, s=0.7, g="exp", delta=d))
    return C


def one(task):
    spec, seed = task
    rng = np.random.default_rng(seed)
    if spec["group"] == "mc":
        t, y = simulate(spec, rng)
        y = y + spec["delta"] * (t - t.mean()) / (t.max() - t.min())
        r = trend_test(t, y, n_boot=NB, random_state=rng)
        k = int(np.argmin(np.abs(r.beta_grid - spec["beta"])))
        return dict(cell=spec["name"], seed=seed, p_sk=seasonal_kendall(t, y), p_plugin=r.p_plugin,
                    p_boot=r.p_boot, p_oracle=float(r.p_by_beta[k]), beta_hat=r.beta_mle,
                    cv_p_plugin=np.nan, cv_p_boot=np.nan, cv_p_oracle=np.nan, cv_beta_hat=np.nan)
    t = make_mask("m12", rng)
    q = generate("spectral", t, spec["bq"], rng=rng, dt=1.0 / 24.0)
    x = generate("spectral", t, spec["bx"], rng=rng, dt=1.0 / 24.0)
    gq = q if spec["g"] == "lin" else np.exp(0.8 * q)
    gq = (gq - gq.mean()) / gq.std()
    wand = np.sqrt(spec["s"]) * gq + np.sqrt(1 - spec["s"]) * x
    y = (wand + spec["delta"] * (t - t.mean()) / (t.max() - t.min()) + 0.3 * rng.normal(size=t.size)
         + 0.8 * np.cos(2 * np.pi * t / YR + rng.uniform(0, 2 * np.pi)))
    r0 = trend_test(t, y, n_boot=NB, random_state=rng)
    r1 = trend_test(t, y, covariates=q[:, None], n_boot=NB, random_state=rng)
    k = int(np.argmin(np.abs(r1.beta_grid - spec["bx"])))
    return dict(cell=spec["name"], seed=seed, p_sk=seasonal_kendall(t, y), p_plugin=r0.p_plugin, p_boot=r0.p_boot,
                p_oracle=np.nan, beta_hat=r0.beta_mle, cv_p_plugin=r1.p_plugin, cv_p_boot=r1.p_boot,
                cv_p_oracle=float(r1.p_by_beta[k]), cv_beta_hat=r1.beta_mle)


def summarise(d, alpha=0.05):
    rows = []
    for c, g in d.groupby("cell", sort=False):
        r = dict(cell=c, n=len(g))
        for k in ("p_sk", "p_plugin", "p_boot", "p_oracle", "cv_p_plugin", "cv_p_boot", "cv_p_oracle"):
            v = g[k].dropna()
            r[k.replace("p_", "")] = float((v < alpha).mean()) if len(v) else np.nan
        r["beta_hat"] = g.beta_hat.median()
        r["cv_beta_hat"] = g.cv_beta_hat.median()
        rows.append(r)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    nrep, outp, workers = int(sys.argv[1]), sys.argv[2], int(sys.argv[3])
    todo = [(c, 19_000_000 + 1000 * i + k) for i, c in enumerate(cells()) for k in range(nrep)]
    done = set()
    if os.path.exists(outp):
        with open(outp) as f:
            done = {int(r["seed"]) for r in csv.DictReader(f)}
    todo = [x for x in todo if x[1] not in done]
    todo.sort(key=lambda x: x[0].get("mask") == "m30")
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
    print("trend power2 finished", flush=True)
