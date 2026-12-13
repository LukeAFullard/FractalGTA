"""Coverage of the one-sided 95% bounds (beta_lower95, beta_upper95) of estimate_beta.

Same simulator and cell definitions as validate_estimate_beta.py. Usage:
    python validate_bounds.py NREP OUT.csv WORKERS
"""
import os as _os, sys as _sys

_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..", ".."))
_sys.path[:0] = [_os.path.join(_ROOT, "src"), _ROOT, _os.path.dirname(__file__)]

import csv, sys, time
from multiprocessing import Pool

import numpy as np

from fgta_scaling import estimate_beta
from validate_estimate_beta import cell_specs, simulate

CELLS = ["sp_m12_b0.2", "sp_m12_b0.5", "ou_m12_b0.5", "sp_m12_b1.0", "sp_m12_b1.6", "sp_m12_b2.0",
         "sp_m30_b0.5", "sp_m30_b1.0", "sp_m30_b1.6", "sp_w4_b1.0"]


def one(task):
    spec, seed = task
    t, y = simulate(spec, np.random.default_rng(seed))
    r = estimate_beta(t, y)
    nan = lambda v: float("nan") if v is None else v
    return dict(cell=spec["name"], seed=seed, beta=spec["beta"], mle=r.beta_mle,
                lower95=nan(r.beta_lower95), upper95=nan(r.beta_upper95), status=r.status)


if __name__ == "__main__":
    nrep, outp, workers = int(sys.argv[1]), sys.argv[2], int(sys.argv[3])
    specs = {s["name"]: s for s in cell_specs()}
    todo = [(specs[c], 9_000_000 + 1000 * i + k) for i, c in enumerate(CELLS) for k in range(nrep)]
    t0 = time.time()
    with Pool(workers) as p, open(outp, "w", newline="") as f:
        w = None
        for row in p.imap_unordered(one, todo, chunksize=4):
            if w is None:
                w = csv.DictWriter(f, fieldnames=list(row)); w.writeheader()
            w.writerow(row)
    import pandas as pd
    d = pd.read_csv(outp)
    rows = []
    for c, g in d.groupby("cell", sort=False):
        b = g.beta.iloc[0]
        rows.append(dict(cell=c, n=len(g), beta=b,
                         lower_cov=float(((g.lower95 <= b) | g.lower95.isna()).mean()),
                         upper_cov=float(((g.upper95 >= b) | g.upper95.isna()).mean()),
                         excl_white=float((g.lower95 > 0).mean()),
                         excl_ge2=float((g.upper95 < 2.0).mean()),
                         median_lower=float(g.lower95.median()),
                         has_upper=float(g.upper95.notna().mean())))
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"bounds validation finished in {time.time() - t0:.0f}s")
