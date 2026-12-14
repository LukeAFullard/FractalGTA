"""How long must a record be? Trend-test power and beta precision versus record length.

Each replicate simulates ONE 40-yr jittered monthly record (5 multi-month gaps) and analyses
its first 10, 15, 20, 30 and 40 years, so all lengths see the same process (unit SD over 40 yr)
and the same trend RATE (SD per decade).

Group "len": single power law beta in {0.5, 1.0, 1.6}, rate in {0, 0.5, 1.0} SD/decade.
  trend_test(n_boot=199): p_plugin, p_boot, oracle (true beta), beta_hat, width of the 99% beta set.
Group "two": spectrum steepening at long timescales (0.4 above, 1.8 below 1 yr), no trend, at 20
  and 40 yr: does the single-slope test stay anti-conservative, and does the two-slope model
  constrain the long-timescale slope once the record is long?
Usage: python record_length.py NREP_LEN NREP_TWO OUT_PREFIX WORKERS   (env CELLS=name,name to run a subset)
"""
import os as _os, sys as _sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_v, "1")  # one BLAS thread per worker process; set before numpy loads

_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..", ".."))
_sys.path[:0] = [_os.path.join(_ROOT, "src"), _ROOT, _os.path.dirname(__file__)]

import csv, os, sys, time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from benchmarks.generators import generate, mask_jittered_monthly_gaps
from fgta_scaling.trend_inference import trend_test
from two_slope_trend import trend_test_two_slope
from validate_estimate_beta import YR

LENGTHS = (10, 15, 20, 30, 40)
BGRID = np.round(np.arange(0.0, float(os.environ.get("BMAX", 2.9)) + 1e-4, 0.1), 4)  # env BMAX caps the grid
HI2 = np.round(np.arange(0.0, 2.8001, 0.4), 4)
LO2 = np.round(np.arange(0.0, 2.8001, 0.2), 4)


def cells():
    C = []
    for b in (0.5, 1.0, 1.6):
        for r in (0.0, 0.5, 1.0):
            C.append(dict(name=f"len_b{b}_r{r}", group="len", bh=b, bl=b, rate=r))
    C.append(dict(name="two_steeplong_r0.0", group="two", bh=0.4, bl=1.8, rate=0.0))
    return C


def _series(spec, rng):
    t = mask_jittered_monthly_gaps(n_months=480, n_gaps=5, rng=rng) + 10.0
    broken = spec["bh"] != spec["bl"]
    x = generate("spectral", t, spec["bh"], rng=rng, dt=1.0 / 24.0, beta_lo=spec["bl"] if broken else None,
                 tau_c=YR if broken else None)
    y = (x + spec["rate"] * (t - t[0]) / (10 * YR) + 0.3 * rng.normal(size=t.size)
         + 0.8 * np.cos(2 * np.pi * t / YR + rng.uniform(0, 2 * np.pi)))
    return t, y


def one(task):
    spec, seed = task
    rng = np.random.default_rng(seed)
    t, y = _series(spec, rng)
    rows = []
    lengths = LENGTHS if spec["group"] == "len" else (20, 40)
    for L in lengths:
        k = t <= t[0] + L * YR
        r = trend_test(t[k], y[k], n_boot=199, random_state=rng, beta_grid=BGRID)
        row = dict(cell=spec["name"], seed=seed, L=L, n=int(k.sum()), p_plugin=r.p_plugin, p_boot=r.p_boot,
                   p_boot_null=r.p_boot_null, p_decision=r.p_decision,
                   p_oracle=float(r.p_by_beta[int(np.argmin(np.abs(r.beta_grid - spec["bh"])))]),
                   beta_hat=r.beta_mle, set99_width=r.beta_set[1] - r.beta_set[0],
                   p2_plugin=np.nan, blo=np.nan, blo_lo=np.nan, blo_hi=np.nan, p2_at_true_lo=np.nan)
        if spec["group"] == "two":
            r2 = trend_test_two_slope(t[k], y[k], beta_hi_grid=HI2, beta_lo_grid=LO2)
            row.update(p2_plugin=r2.p_plugin, blo=r2.beta_lo_mle, blo_lo=r2.beta_lo_set95[0],
                       blo_hi=r2.beta_lo_set95[1],
                       p2_at_true_lo=float(r2.p_by_beta_lo[int(np.argmin(np.abs(r2.beta_lo_grid - 1.8)))]))
        rows.append(row)
    return rows


if __name__ == "__main__":
    n_len, n_two, prefix, workers = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], int(sys.argv[4])
    outp = prefix + ".csv"
    only = [c for c in os.environ.get("CELLS", "").split(",") if c]  # optional subset of cell names
    todo = []
    for i, c in enumerate(cells()):
        if only and c["name"] not in only:
            continue
        for k in range(n_len if c["group"] == "len" else n_two):
            todo.append((c, 31_000_000 + 1000 * i + k))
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
    d = pd.read_csv(outp)
    out = []
    for (c, L), g in d.groupby(["cell", "L"], sort=False):
        out.append(dict(cell=c, L=L, n=len(g), N=int(g.n.median()), plugin=(g.p_plugin < .05).mean(),
                        boot=(g.p_boot < .05).mean(),
                        boot_null=(g.p_boot_null < .05).mean() if "p_boot_null" in g else np.nan,
                        decision=(g.p_decision < .05).mean() if "p_decision" in g else np.nan,
                        oracle=(g.p_oracle < .05).mean(),
                        beta_hat=g.beta_hat.median(), set99_w=g.set99_width.median(),
                        two_plugin=(g.p2_plugin < .05).mean() if g.p2_plugin.notna().any() else np.nan,
                        blo_med=g.blo.median(), blo_set_w=(g.blo_hi - g.blo_lo).median()))
    print(pd.DataFrame(out).sort_values(["cell", "L"]).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("record length study finished", flush=True)
