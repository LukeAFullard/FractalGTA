"""Same-bottle controls, two-band variant: each control enters as measured AND as its slow part.

A single regression coefficient per control assumes the target follows the control with the same
gain at every timescale. Under fractal residuals GLS weights the short timescales heavily, so the
coefficient is set where (for instance) a slowly responding control has little coherence with the
target, and the long-timescale coherence that matters for trends goes unused. Entering the slow
part of each control (de-seasonalised 12-month running mean at each sample time) as a second
covariate gives the long timescales their own gain.

Same data as common_mode.py (same cells, same seeds), methods:
  c1_2band   control c_1 and its slow part
  c4_2band   controls c_1..c_4 and their slow parts (8 covariates)
Usage: python common_mode2.py NREP OUT.csv WORKERS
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
from common_mode import cells as all_cells, simulate, NB, YR

KEEP = ("b1.6_sy0.8_d0.0", "b1.6_sy0.8_d2.0", "b1.6_sy0.8_d0.0_filt1yr", "b1.6_sy0.8_d2.0_filt1yr",
        "b1.6_sy0.8_d0.0_ctrltrend2", "b1.0_sy0.8_d0.0", "b1.0_sy0.8_d2.0")


def slow(t, c, half=YR / 2):
    """De-seasonalised 12-month running mean at each sample time."""
    w = 2 * np.pi * t / YR
    X = np.column_stack([np.ones_like(t), np.cos(w), np.sin(w), np.cos(2 * w), np.sin(2 * w)])
    r = c - X @ np.linalg.lstsq(X, c, rcond=None)[0]
    K = (np.abs(t[:, None] - t[None, :]) <= half).astype(float)
    return K @ r / K.sum(axis=1)


def one(task):
    spec, seed = task
    rng = np.random.default_rng(seed)
    t, y, C, h = simulate(spec, rng)
    row = dict(cell=spec["name"], seed=seed)
    for m, cov in (("c1_2band", np.column_stack([C[:, 0], slow(t, C[:, 0])])),
                   ("c4_2band", np.column_stack([C] + [slow(t, C[:, j]) for j in range(4)]))):
        r = trend_test(t, y, covariates=cov, n_boot=NB, random_state=rng)
        k = int(np.argmin(np.abs(r.beta_grid - spec["beta"])))
        row.update({f"{m}_p_boot": r.p_boot, f"{m}_p_boot_null": r.p_boot_null, f"{m}_p_decision": r.p_decision,
                    f"{m}_noise_dom": r.diagnostics["noise_dominated"], f"{m}_p_plugin": r.p_plugin,
                    f"{m}_p_true": float(r.p_by_beta[k]), f"{m}_se_true": float(r.se_by_beta[k]),
                    f"{m}_slope": r.slope_per_yr, f"{m}_beta_hat": r.beta_mle})
    return row


if __name__ == "__main__":
    nrep, outp, workers = int(sys.argv[1]), sys.argv[2], int(sys.argv[3])
    todo = [(c, 31_000_000 + 1000 * i + k) for i, c in enumerate(all_cells()) if c["name"] in KEEP
            for k in range(nrep)]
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
            if (i + 1) % 200 == 0:
                print(f"{i + 1}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
    print("common mode 2band finished", flush=True)
