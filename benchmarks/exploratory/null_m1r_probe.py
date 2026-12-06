"""Case A bootstrap null: M0 vs M1 (profile) vs M1-REML, paired in the same replicates (plan A17 follow-up).

Usage: python benchmarks/exploratory/null_m1r_probe.py N_REP OUT.csv [summary]
Warp-speed rule as in notebook 05: reject when the observed LR exceeds the 95% quantile of the
pooled one-draw-per-replicate bootstrap LRs of the same cell.
"""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT, os.path.join(ROOT, "src")]
import json
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
from benchmarks import experiments as E

CELLS = [dict(dgp="spectral", mask="jittered_gaps", beta=1.0, theta=0.0),
         dict(dgp="spectral", mask="monthly", beta=1.5, theta=0.0),
         dict(dgp="spectral", mask="monthly", beta=1.0, theta=0.0),
         dict(dgp="spectral", mask="monthly", beta=0.5, theta=0.0),
         dict(dgp="spectral", mask="monthly", beta=1.0, theta=2.0),
         dict(dgp="spectral", mask="monthly", beta=1.0, theta=3.0)]


def run(args):
    cell, rep = args
    c = dict(cell, signal="ramp", null_all=True)
    try:
        r = E.calib_case_a_rep(c, rep)
    except Exception as exc:  # noqa: BLE001 - recorded, not fatal
        r = {"error": repr(exc)}
    return {"cell": json.dumps(cell, sort_keys=True), "rep": rep, **cell, **r}


def summary(d):
    rows = []
    for key, g in d.groupby(["mask", "beta"]):
        g0 = g[g.theta == 0]
        crit = {k: float(np.quantile(g0[col], 0.95)) for k, col in
                (("m0", "fgta_lr_boot"), ("m1", "fgta_lr_boot_m1"), ("m1r", "fgta_lr_boot_m1r"))} if len(g0) else None
        for th, h in g.groupby("theta"):
            r = {"mask": key[0], "beta": key[1], "theta": th, "n_rep": len(h)}
            for k, col in (("m0", "fgta_lr_boot"), ("m1", "fgta_lr_boot_m1"), ("m1r", "fgta_lr_boot_m1r")):
                r[f"rej_{k}"] = 100 * np.mean(h.fgta_lr > np.quantile(h[col], 0.95))
            r["rej_chi2"] = 100 * np.mean(h.fgta_lr > 3.841)
            for k in ("m0", "m1", "m1r"):
                r[f"med_beta_{k}"] = h[f"fgta_beta_{k}"].median()
            rows.append(r)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    n, out = int(sys.argv[1]), sys.argv[2]
    if len(sys.argv) > 3:
        pd.set_option("display.width", 200)
        print(summary(pd.read_csv(out)).round(2).to_string(index=False)); sys.exit()
    done = pd.read_csv(out) if os.path.exists(out) else pd.DataFrame()
    have = set(zip(done.cell, done.rep)) if len(done) else set()
    jobs = [(c, r) for c in CELLS for r in range(n) if (json.dumps(c, sort_keys=True), r) not in have]
    rows = done.to_dict("records")
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "4"))) as ex:
        for i, r in enumerate(ex.map(run, jobs, chunksize=4)):
            rows.append(r)
            if (i + 1) % 100 == 0 or i + 1 == len(jobs):
                pd.DataFrame(rows).to_csv(out, index=False)
                print(f"  {i + 1}/{len(jobs)}", flush=True)
    print(summary(pd.DataFrame(rows)).round(2).to_string(index=False))
