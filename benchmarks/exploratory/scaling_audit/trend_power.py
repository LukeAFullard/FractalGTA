"""Size and power of trend tests under persistence (fgta_scaling.trend_test vs classical tests).

Same simulator as validate_estimate_beta.py (spectral synthesis on a 1-hour grid, unit SD, white
noise SD 0.3, annual cycle 0.8) plus a linear trend whose total change over the record is DELTA
process SDs. Tests compared (two-sided, alpha = 0.05):
  sk        Seasonal Kendall (calendar-month seasons), independence assumed
  ols       OLS t-test with harmonics, independence assumed
  plugin    GLS at the REML beta (trend_test.p_plugin)
  marginal  integrated over beta and nugget (trend_test.p_marginal)
  robust    Berger-Boos worst case over the 99% beta set (trend_test.p_robust)
  oracle    GLS at the TRUE beta, nugget profiled (the power ceiling given the persistence)
Usage: python trend_power.py NREP OUT.csv WORKERS
"""
import os as _os, sys as _sys

_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..", ".."))
_sys.path[:0] = [_os.path.join(_ROOT, "src"), _ROOT, _os.path.dirname(__file__)]

import csv, os, sys, time
from multiprocessing import Pool

import numpy as np
from scipy import stats

from fgta_scaling.trend_inference import trend_test
from validate_estimate_beta import simulate

YR = 365.25


def seasonal_kendall(t, y):
    month = (np.floor((t % YR) / (YR / 12.0))).astype(int) % 12
    S = 0.0
    var = 0.0
    for s in range(12):
        v = y[month == s][np.argsort(t[month == s])]
        n = v.size
        if n < 2:
            continue
        d = np.sign(v[None, :] - v[:, None])
        S += float(np.sum(np.triu(d, 1)))
        var += n * (n - 1) * (2 * n + 5) / 18.0
    if var <= 0:
        return 1.0
    zz = (S - np.sign(S)) / np.sqrt(var)
    return float(2 * stats.norm.sf(abs(zz)))


def cells():
    C = []
    for b in (0.3, 0.6, 1.0, 1.6, 2.2):
        for d in (0.0, 0.5, 1.0, 2.0):
            C.append(dict(name=f"m12_b{b}_d{d}", mask="m12", dgp="spectral", beta=b, delta=d))
    for b in (0.6, 1.0, 1.6):
        for d in (0.0, 0.5, 1.0):
            C.append(dict(name=f"m30_b{b}_d{d}", mask="m30", dgp="spectral", beta=b, delta=d))
    C.append(dict(name="m12_ou_b1.0_d0.0", mask="m12", dgp="ou", beta=1.0, delta=0.0))
    return C


def one(task):
    spec, seed = task
    t, y = simulate(spec, np.random.default_rng(seed))
    span = t.max() - t.min()
    y = y + spec["delta"] * (t - t.mean()) / span
    r = trend_test(t, y)
    k = int(np.argmin(np.abs(r.beta_grid - spec["beta"])))
    return dict(cell=spec["name"], seed=seed, beta=spec["beta"], delta=spec["delta"], n=t.size,
                p_sk=seasonal_kendall(t, y), p_ols=r.p_ols, p_plugin=r.p_plugin, p_marginal=r.p_marginal,
                p_robust=r.p_robust, p_oracle=float(r.p_by_beta[k]), beta_hat=r.beta_mle,
                set_lo=r.beta_set[0], set_hi=r.beta_set[1], slope=r.slope_per_yr,
                true_slope=spec["delta"] / (span / YR), up_to=r.significant_up_to_beta, rt=r.runtime_sec)


if __name__ == "__main__":
    nrep, outp, workers = int(sys.argv[1]), sys.argv[2], int(sys.argv[3])
    todo = [(c, 11_000_000 + 1000 * i + k) for i, c in enumerate(cells()) for k in range(nrep)]
    done = set()
    if os.path.exists(outp):
        with open(outp) as f:
            done = {int(r["seed"]) for r in csv.DictReader(f)}
    todo = [x for x in todo if x[1] not in done]
    # long records last so partial results cover all 12-yr cells first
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
    print("trend power finished", flush=True)
