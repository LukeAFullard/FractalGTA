"""Borrowing persistence from other sites: placebo tests on real records (BETA_BORROWING_PROTOCOL.md, R1 and R2).

R1 (scored):   FGTA_SITES=lawa, the LAWA North Island placebo records; groups are region x constituent.
R2 (reported): the 9 Chesapeake sites (Kansas excluded); groups are the variable.
Every record of a group (those that qualify for the regional pools) gives a beta profile under the flow- and
storage-adjusted design plus its own trend. Each placebo record is then tested with 12 placebos by the package's test
(C) and with the beta prior borrowed from the other records of its group (BR), B = 199.

Usage:  [FGTA_SITES=lawa] python beta_borrowing_real.py profiles OUTDIR CACHE [workers]
        [FGTA_SITES=lawa] python beta_borrowing_real.py placebo OUTDIR CACHE [workers]
        [FGTA_SITES=lawa] python beta_borrowing_real.py score OUTDIR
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
import usgs_data as ud  # noqa: E402
import placebo_calibration as pc  # noqa: E402
import trend_designs as td  # noqa: E402
import fgta_wq as fw  # noqa: E402
from fgta_wq.design import trend_column  # noqa: E402
sys.path.insert(0, str(HERE.parent / "simulation"))
from borrowing import beta_profile, borrowed_beta_prior, borrowed_signal_test  # noqa: E402

ALPHA = 0.05            # placebo test level (protocol)
MAX_RATE = 0.075        # R1 pass: false-positive rate at most this, with its interval including ALPHA (protocol)
CI_LEVEL = 0.95         # interval resampling whole records
B_TEST = 199
N_PER_BETA = 4          # placebos per placebo persistence (12 per record)
DESIGN = "sponge_drift"
LAWA = os.environ.get("FGTA_SITES", "") == "lawa"
TAG = "R1 LAWA North Island" if LAWA else "R2 Chesapeake"


def group_of():
    if LAWA:
        import lawa_data as ld
        reg = ld.regions()
        return lambda lab, sp: f"{reg[lab]} | {sp}"
    return lambda lab, sp: sp


def sites():
    return ud.SITES if LAWA else [s for s in ud.SITES if s[2] != "Kansas"]


def profile_one(args):
    w, q, lab, sp, cache, outdir = args
    f = outdir / "profiles" / f"{lab}_{sp}.json"
    if f.exists():
        return json.loads(f.read_text())
    d = td.load(w, q, sp, cache)
    row = None
    if d is not None:
        t, y, X, _ = d
        eng = fw.FractalEngine(t, y, X[DESIGN], trend_column(t)[:, None])
        row = dict(site=lab, species=sp, group=group_of()(lab, sp), betas=eng.betas.tolist(),
                   profile=beta_profile(eng).tolist(), beta=float(eng.fit(True).beta))
    f.write_text(json.dumps(row))
    return row


def placebo_one(args):
    w, q, lab, sp, cache, outdir, others = args
    f = outdir / "placebo" / f"{lab}_{sp}.json"
    if f.exists():
        return json.loads(f.read_text())
    d = td.load(w, q, sp, cache)
    if d is None:
        f.write_text("[]")
        return []
    t, y, X, _ = d
    X0 = np.column_stack([X[DESIGN], trend_column(t)])
    rng = np.random.default_rng(zlib.crc32(f"beta-borrowing placebo {lab} {sp}".encode()))
    pls = [(b, k, pc.placebo(b, t, rng)) for b in pc.PLACEBO_BETAS for k in range(N_PER_BETA)]
    base = fw.FractalEngine(t, y, X0, pls[0][2][:, None])
    prior = borrowed_beta_prior([o["profile"] for o in others], base.betas)
    rows = []
    for b, k, x1 in pls:
        e = base.with_signal(x1[:, None])
        rc = fw.signal_test(t, y, X0, x1, B=B_TEST, rng=rng, engine=e)
        rb, b_br = borrowed_signal_test(t, y, X0, x1, prior, B=B_TEST, rng=rng, engine=e)
        rows.append(dict(site=lab, species=sp, group=group_of()(lab, sp), n_others=len(others), N=int(t.size),
                         placebo_beta=b, draw=k, p_C=rc.p_boot, p_BR=rb.p_boot, beta_C=rc.fit_h1.beta,
                         beta_BR=b_br))
    f.write_text(json.dumps(rows))
    return rows


def _load_profiles(outdir):
    P = [json.loads(p.read_text()) for p in sorted((outdir / "profiles").glob("*.json"))]
    return [p for p in P if p]


def cluster_ci(D, col, rng, nboot=2000):
    """Interval for a rejection rate, resampling whole records (a record's placebos are dependent)."""
    g = D.groupby(["site", "species"])[col].agg(["sum", "count"]).to_numpy()
    s = []
    for _ in range(nboot):
        i = rng.integers(0, len(g), len(g))
        s.append(g[i, 0].sum() / g[i, 1].sum())
    q = (1 - CI_LEVEL) / 2
    return np.quantile(s, [q, 1 - q])


def score(outdir):
    D = pd.DataFrame([r for p in sorted((outdir / "placebo").glob("*.json")) for r in json.loads(p.read_text())])
    rng = np.random.default_rng(zlib.crc32(b"beta-borrowing score"))
    out = [f"# {TAG}: {len(D)} placebo tests on {D.groupby(['site', 'species']).ngroups} records, B = {B_TEST}, "
           f"alpha = {ALPHA}; {CI_LEVEL:.0%} intervals resample whole records"]
    for k in ("C", "BR"):
        D[f"r_{k}"] = D[f"p_{k}"] <= ALPHA
        lo, hi = cluster_ci(D, f"r_{k}", rng)
        rate = D[f"r_{k}"].mean()
        out.append(f"{k:3s} false positives {100 * rate:.1f}% ({100 * lo:.1f}-{100 * hi:.1f}%)   by placebo beta: "
                   + ", ".join(f"{b}: {100 * g[f'r_{k}'].mean():.1f}%" for b, g in D.groupby("placebo_beta")))
        if k == "BR" and LAWA:
            ok = rate <= MAX_RATE and lo <= ALPHA <= hi
            out.append(f"R1 rule (BR at most {100 * MAX_RATE:.1f}% and interval includes {100 * ALPHA:.0f}%): "
                       f"{'passes' if ok else 'FAILS'}")
    out.append("\n# by constituent: C / BR false positives, records, mean prior-informed beta - own beta")
    for sp, g in D.groupby("species"):
        out.append(f"  {sp:10s} {100 * g.r_C.mean():5.1f}% / {100 * g.r_BR.mean():5.1f}%  "
                   f"{g.groupby('site').ngroups:4d}  {(g.beta_BR - g.beta_C).mean():+.2f}")
    if LAWA:
        D["region"] = D.group.str.split(" | ", regex=False).str[0]
        out.append("\n# by region: C / BR false positives, records")
        for r, g in D.groupby("region"):
            out.append(f"  {r:22s} {100 * g.r_C.mean():5.1f}% / {100 * g.r_BR.mean():5.1f}%  "
                       f"{g.groupby(['site', 'species']).ngroups:4d}")
    out.append("\n# by number of other records in the group: C / BR false positives, records")
    D["kbin"] = pd.cut(D.n_others, [-1, 0, 3, 9, 10 ** 6], labels=["0", "1-3", "4-9", "10+"])
    for kb, g in D.groupby("kbin", observed=True):
        out.append(f"  {str(kb):5s} {100 * g.r_C.mean():5.1f}% / {100 * g.r_BR.mean():5.1f}%  "
                   f"{g.groupby(['site', 'species']).ngroups:4d}")
    D.drop(columns=["kbin"]).to_csv(ud.ROWS / "beta_borrowing_placebo_rows.csv", index=False)
    return "\n".join(out)


if __name__ == "__main__":
    stage, outdir = sys.argv[1], Path(sys.argv[2])
    if stage == "score":
        print(score(outdir))
        sys.exit()
    cache = Path(sys.argv[3])
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    (outdir / stage).mkdir(parents=True, exist_ok=True)
    if stage == "profiles":
        jobs = [(w, q, lab, sp, cache, outdir) for w, q, lab in sites() for sp in ud.SPECIES
                if not ud.left_out(lab, sp, "pool")]
        with ProcessPoolExecutor(workers) as ex:
            n = sum(r is not None for r in ex.map(profile_one, jobs, chunksize=1))
        print(f"# {n} profiles", file=sys.stderr)
    else:
        P = _load_profiles(outdir)
        grp = group_of()
        jobs = []
        for w, q, lab in sites():
            for sp in ud.SPECIES:
                if ud.left_out(lab, sp, "placebo"):
                    continue
                others = [p for p in P if p["group"] == grp(lab, sp) and p["site"] != lab]
                jobs.append((w, q, lab, sp, cache, outdir, others))
        with ProcessPoolExecutor(workers) as ex:
            for r in ex.map(placebo_one, jobs, chunksize=1):
                if r:
                    print(f"# done {r[0]['site']} {r[0]['species']}", file=sys.stderr, flush=True)
