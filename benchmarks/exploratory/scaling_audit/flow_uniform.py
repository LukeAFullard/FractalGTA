"""Flow adjustment with `trend_test` and `uniform_trend_test` (docs/fgta_trend_inference.md, study 12).

Monthly grab samples over 20 yr (jittered, 3 multi-month gaps). Log flow on the sample day:
    q = qp + 0.5 e_q + 0.8 cos(2 pi t / yr + phi_q),
qp persistent (beta_q, unit SD), e_q white (event-scale flow variability). Log concentration:
    y = rate (t - t0) / decade + sqrt(s) g(q) + sqrt(1 - s) xr + 0.3 e + 0.8 cos(2 pi t / yr + phi),
xr persistent (beta_x, unit SD), g(q) = q (linear C-Q) or exp(0.8 q) (convex), standardised;
s is the share of the wandering carried by flow. `rate` is in SDs of the wandering
(sqrt(s) g + sqrt(1 - s) xr) per decade. In the "flow trend" cell the flow itself has a trend of
1 SD per decade and the concentration has none except through flow: the flow-adjusted trend is 0.

Each record is tested with and without log flow as a linear covariate, by trend_test
(p_decision, n_boot=499) and uniform_trend_test (caps 2 and 1.5).
Usage: python flow_uniform.py NREP OUT.csv WORKERS [CELL_PREFIX]
    CELL_PREFIX: run only the cells whose name starts with it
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

from benchmarks.generators import generate, mask_jittered_monthly_gaps
from fgta_scaling.trend_inference import trend_test
from fgta_scaling.uniform_trend import uniform_trend_test

YR = 365.25
NB = 499


def cells():
    C = []

    def add(name, rates, **kw):
        base = dict(bq=1.6, bx=1.6, s=0.7, g="lin", q_rate=0.0)
        base.update(kw)
        for r in rates:
            C.append(dict(base, name=f"{name}_r{r}", rate=r))

    add("lin_q1.6_x1.6_s0.7", (0.0, 0.5, 1.0))
    add("lin_q1.6_x1.0_s0.7", (0.0, 1.0), bx=1.0)
    add("lin_q0.5_x1.6_s0.7", (0.0, 1.0), bq=0.5)
    add("convex_q1.6_x1.6_s0.7", (0.0, 1.0), g="exp")
    add("lin_q1.6_x1.6_s0.3", (0.0, 1.0), s=0.3)
    add("flowtrend_q1.6_x1.6_s0.7", (0.0,), q_rate=1.0)
    return C


def series(spec, rng):
    t = mask_jittered_monthly_gaps(n_months=240, n_gaps=3, rng=rng) + 10.0
    qp = generate("spectral", t, spec["bq"], rng=rng, dt=1.0 / 24.0)
    q = qp + 0.5 * rng.normal(size=t.size) + 0.8 * np.cos(2 * np.pi * t / YR + rng.uniform(0, 2 * np.pi))
    q = q + spec["q_rate"] * (t - t[0]) / (10 * YR)
    xr = generate("spectral", t, spec["bx"], rng=rng, dt=1.0 / 24.0)
    gq = q if spec["g"] == "lin" else np.exp(0.8 * q)
    gq = (gq - gq.mean()) / gq.std()
    wand = np.sqrt(spec["s"]) * gq + np.sqrt(1 - spec["s"]) * xr
    y = (spec["rate"] * (t - t[0]) / (10 * YR) + wand + 0.3 * rng.normal(size=t.size)
         + 0.8 * np.cos(2 * np.pi * t / YR + rng.uniform(0, 2 * np.pi)))
    return t, y, q


def one(task):
    spec, seed = task
    rng = np.random.default_rng(seed)
    t, y, q = series(spec, rng)
    row = dict(cell=spec["name"], seed=seed, n=t.size)
    for tag, cov in (("raw", None), ("flow", q[:, None])):
        r = trend_test(t, y, covariates=cov, n_boot=NB, random_state=rng)
        u = uniform_trend_test(t, y, covariates=cov, tipping_caps=(1.5,), random_state=rng)
        row.update({f"{tag}_p_decision": r.p_decision, f"{tag}_p_boot_null": r.p_boot_null,
                    f"{tag}_beta_hat": r.beta_mle, f"{tag}_slope": r.slope_per_yr,
                    f"{tag}_p_uniform": u.p_value, f"{tag}_p_uniform_cap15": u.p_by_cap.get(1.5, np.nan),
                    f"{tag}_ci_lo": u.slope_ci[0], f"{tag}_ci_hi": u.slope_ci[1], f"{tag}_mdt": u.mdt,
                    f"{tag}_mdt_test": r.mdt_test})
    return row


def summarise(d, alpha=0.05):
    rows = []
    for c, g in d.groupby("cell", sort=False):
        r = dict(cell=c, n=len(g))
        for tag in ("raw", "flow"):
            for k in ("p_decision", "p_uniform", "p_uniform_cap15"):
                r[f"{tag}_{k}"] = float((g[f"{tag}_{k}"] < alpha + 1e-12).mean())
            r[f"{tag}_mdt_sd_dec"] = float(np.median(g[f"{tag}_mdt"])) * 10
            r[f"{tag}_beta_hat"] = float(np.median(g[f"{tag}_beta_hat"]))
        rows.append(r)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    nrep, outp, workers = int(sys.argv[1]), sys.argv[2], int(sys.argv[3])
    prefix = sys.argv[4] if len(sys.argv) > 4 else ""
    todo = [(c, 61_000_000 + 1000 * i + k) for i, c in enumerate(cells()) for k in range(nrep)
            if c["name"].startswith(prefix)]
    done = set()
    if os.path.exists(outp) and os.path.getsize(outp) > 0:
        done = set(pd.read_csv(outp).seed)
    todo = [x for x in todo if x[1] not in done]
    todo.sort(key=lambda x: x[1] % 1000)                  # replicate-major: partial runs cover all cells
    print(f"{len(todo)} tasks", flush=True)
    t0, header = time.time(), not (os.path.exists(outp) and os.path.getsize(outp) > 0)
    with Pool(workers) as p, open(outp, "a", newline="") as f:
        w = None
        for i, row in enumerate(p.imap_unordered(one, todo, chunksize=1)):
            if w is None:
                w = csv.DictWriter(f, fieldnames=list(row))
                if header:
                    w.writeheader()
            w.writerow(row)
            f.flush()
            if (i + 1) % 100 == 0:
                print(f"{i + 1}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
    print(summarise(pd.read_csv(outp)).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("flow uniform finished", flush=True)
