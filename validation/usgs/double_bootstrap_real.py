"""The full double bootstrap: placebo test on the LAWA North Island records (DOUBLE_BOOTSTRAP_PROTOCOL.md, R1; run only
if the simulation passes). The flow- and storage-adjusted model, three placebos per record (one per placebo persistence
b = 0.5, 1.0, 1.5), B1 = 199, B2 = 99; the default p-value on the same placebos and first-level replicates.

Usage:  FGTA_SITES=lawa python double_bootstrap_real.py placebo OUTDIR CACHE [workers]
        FGTA_SITES=lawa python double_bootstrap_real.py score OUTDIR
"""
from __future__ import annotations

import json
import os
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "simulation"))
import usgs_data as ud  # noqa: E402
import placebo_calibration as pc  # noqa: E402
import trend_designs as td  # noqa: E402
import fgta_wq as fw  # noqa: E402
from fgta_wq.design import trend_column  # noqa: E402
from double_bootstrap import B1, B2, double_bootstrap_p  # noqa: E402

ALPHA = 0.05            # test level (protocol)
MAX_RATE = 0.075        # pass: false-positive rate at most this, with its interval including ALPHA (protocol)
CI_LEVEL = 0.95         # interval resampling whole records
DESIGN = "sponge_drift"


def placebo_one(args):
    w, q, lab, sp, cache, outdir = args
    f = outdir / "placebo" / f"{lab}_{sp}.json"
    if f.exists():
        return json.loads(f.read_text())
    d = td.load(w, q, sp, cache)
    if d is None:
        f.write_text("[]")
        return []
    t, y, X, _ = d
    X0 = np.column_stack([X[DESIGN], trend_column(t)])
    rng = np.random.default_rng(zlib.crc32(f"double-bootstrap placebo {lab} {sp}".encode()))
    pls = [(b, pc.placebo(b, t, rng)) for b in pc.PLACEBO_BETAS]
    base = fw.FractalEngine(t, y, X0, pls[0][1][:, None])
    rows = []
    for b, x1 in pls:
        eng = base.with_signal(x1[:, None])
        f1 = eng.fit(True)
        _, _, t_obs, _ = eng.refit_tstats(eng.z[:, None])[0]
        Z0 = eng.simulate_contrasts(f1.bi, f1.eta, f1.sigma2, None, B1, rng)
        tb = eng.refit_tstats(Z0)[:, 2]
        p_hat = (1 + np.sum(np.abs(tb) >= abs(t_obs))) / (B1 + 1)
        p_db, _ = double_bootstrap_p(eng, Z0, tb, p_hat, B2, rng)
        rows.append(dict(site=lab, species=sp, N=int(t.size), placebo_beta=b, p_default=float(p_hat), p_db=p_db,
                         beta_hat=float(f1.beta)))
    f.write_text(json.dumps(rows))
    return rows


def cluster_ci(D, col, rng, nboot=2000):
    g = D.groupby(["site", "species"])[col].agg(["sum", "count"]).to_numpy()
    s = []
    for _ in range(nboot):
        i = rng.integers(0, len(g), len(g))
        s.append(g[i, 0].sum() / g[i, 1].sum())
    q = (1 - CI_LEVEL) / 2
    return np.quantile(s, [q, 1 - q])


def score(outdir):
    D = pd.DataFrame([r for p in sorted((outdir / "placebo").glob("*.json")) for r in json.loads(p.read_text())])
    rng = np.random.default_rng(zlib.crc32(b"double-bootstrap score"))
    out = [f"# LAWA placebo, double bootstrap: {len(D)} placebo tests on {D.groupby(['site', 'species']).ngroups} "
           f"records, B1 = {B1}, B2 = {B2}, alpha = {ALPHA}; {CI_LEVEL:.0%} intervals resample whole records"]
    for m in ("default", "db"):
        D[f"r_{m}"] = D[f"p_{m}"] <= ALPHA
        lo, hi = cluster_ci(D, f"r_{m}", rng)
        rate = D[f"r_{m}"].mean()
        out.append(f"{m:8s} false positives {100 * rate:.1f}% ({100 * lo:.1f}-{100 * hi:.1f}%)   by placebo beta: "
                   + ", ".join(f"{b}: {100 * g[f'r_{m}'].mean():.1f}%" for b, g in D.groupby("placebo_beta")))
        if m == "db":
            ok = rate <= MAX_RATE and lo <= ALPHA <= hi
            out.append(f"R1 rule (at most {100 * MAX_RATE:.1f}% and interval includes {100 * ALPHA:.0f}%): "
                       f"{'passes' if ok else 'FAILS'}")
    out.append("by constituent (default / double): " + ", ".join(
        f"{sp} {100 * g.r_default.mean():.1f}/{100 * g.r_db.mean():.1f}%" for sp, g in D.groupby("species")))
    D.to_csv(ud.ROWS / "double_bootstrap_placebo_rows.csv", index=False)
    return "\n".join(out)


if __name__ == "__main__":
    stage, outdir = sys.argv[1], Path(sys.argv[2])
    if stage == "score":
        print(score(outdir))
        sys.exit()
    cache = Path(sys.argv[3])
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    (outdir / "placebo").mkdir(parents=True, exist_ok=True)
    jobs = [(w, q, lab, sp, cache, outdir) for w, q, lab in ud.SITES for sp in ud.SPECIES
            if not ud.left_out(lab, sp, "placebo")]
    with ProcessPoolExecutor(workers) as ex:
        n = sum(bool(r) for r in ex.map(placebo_one, jobs, chunksize=1))
    print(f"# {n} records", file=sys.stderr)
