"""Does kendall_false_trend_rate predict how often Mann-Kendall / Seasonal Kendall report false trends?

Trend-free records from record_length.py's generator (spectral synthesis on a 1-hour grid, which
is NOT the fitted model; beta 0.5 / 1.0 / 1.6, white noise SD 0.3, annual cycle 0.8, jittered
monthly sampling with gaps), first 10 / 20 / 40 yr. For each record: the classical MK and SK
p-values (are they below 0.05?) and the false-trend rates kendall_false_trend_rate predicts from
that record alone (at beta-hat and the range over the 95% beta interval). Across records, the
observed rejection rate should match the mean predicted rate.
Usage: python kendall_validate.py NREP OUT.csv WORKERS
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

from fgta_scaling import kendall_false_trend_rate
from record_length import _series, cells
from validate_estimate_beta import YR

LENGTHS = (10, 20, 40)
BETAS = (0.5, 1.0, 1.6)


def one(task):
    spec, seed = task
    t, y = _series(spec, np.random.default_rng(seed))
    rows = []
    for L in LENGTHS:
        k = t <= t[0] + L * YR
        r = kendall_false_trend_rate(t[k], y[k], n_sim=400, random_state=seed + L)
        rows.append(dict(cell=spec["name"], seed=seed, L=L, n=int(k.sum()), p_mk=r.p_mk, p_sk=r.p_sk,
                         beta_hat=r.beta_mle, beta_lo=r.beta_ci95[0], beta_hi=r.beta_ci95[1],
                         mk_pred=r.mk_false_rate_at_mle, sk_pred=r.sk_false_rate_at_mle,
                         mk_pred_min=r.mk_false_rate.min(), mk_pred_max=r.mk_false_rate.max(),
                         sk_pred_min=r.sk_false_rate.min(), sk_pred_max=r.sk_false_rate.max(),
                         mk_cal=float(r.mk_p_calibrated[np.argmin(np.abs(r.betas - r.beta_mle))]),
                         sk_cal=float(r.sk_p_calibrated[np.argmin(np.abs(r.betas - r.beta_mle))]),
                         mk_cal_max=r.mk_p_calibrated.max(), sk_cal_max=r.sk_p_calibrated.max()))
    return rows


def summarise(d, alpha=0.05):
    out = []
    for (c, L), g in d.groupby(["cell", "L"], sort=False):
        out.append(dict(cell=c, L=L, n=len(g), beta_hat=g.beta_hat.median(),
                        mk_actual=(g.p_mk < alpha).mean(), mk_pred=g.mk_pred.mean(),
                        mk_pred_range=f"{g.mk_pred_min.mean():.2f}-{g.mk_pred_max.mean():.2f}",
                        sk_actual=(g.p_sk < alpha).mean(), sk_pred=g.sk_pred.mean(),
                        sk_pred_range=f"{g.sk_pred_min.mean():.2f}-{g.sk_pred_max.mean():.2f}",
                        mk_cal_rej=(g.mk_cal < alpha).mean(), sk_cal_rej=(g.sk_cal < alpha).mean(),
                        sk_calmax_rej=(g.sk_cal_max < alpha).mean()))
    return pd.DataFrame(out).sort_values(["cell", "L"])


if __name__ == "__main__":
    nrep, outp, workers = int(sys.argv[1]), sys.argv[2], int(sys.argv[3])
    names = [c["name"] for c in cells()]
    todo = [(c, 32_000_000 + 1000 * names.index(c["name"]) + k) for c in cells()
            if c["group"] == "len" and c["rate"] == 0.0 for k in range(nrep)]
    done = set()
    if os.path.exists(outp) and os.path.getsize(outp) > 0:
        with open(outp) as f:
            done = {int(r["seed"]) for r in csv.DictReader(f)}
    todo = [x for x in todo if x[1] not in done]
    todo.sort(key=lambda x: x[1] % 1000)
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
            if (i + 1) % 50 == 0:
                print(f"{i + 1}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
    pd.set_option("display.width", 250)
    print(summarise(pd.read_csv(outp)).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("kendall validation finished", flush=True)
