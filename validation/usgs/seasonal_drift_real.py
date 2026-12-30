"""Seasonality that changes over time: real records (SEASONAL_DRIFT_PROTOCOL.md, R1 and R2).

S = the flow- and storage-adjusted model with the current seasonal terms; M = the same with each seasonal harmonic
times centred time added.

  placebo   R1 (scored), FGTA_SITES=lawa: the LAWA placebo records, 12 placebos each, S and M, B = 199
  trends    R2 (reported): the trend on each record under S and M, B = 499 (LAWA placebo records with
            FGTA_SITES=lawa, the 77 US development records without), and the change in seasonal coverage
  score     prints the summary and writes the rows

Usage:  [FGTA_SITES=lawa] python seasonal_drift_real.py placebo|trends OUTDIR CACHE [workers]
        [FGTA_SITES=lawa] python seasonal_drift_real.py score OUTDIR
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
from fgta_wq.design import DAYS_PER_YEAR, trend_column  # noqa: E402
from seasonal_drift import drift_columns  # noqa: E402

ALPHA = 0.05            # test level (protocol)
MAX_RATE = 0.075        # R1 pass: false-positive rate at most this, with its interval including ALPHA (protocol)
CI_LEVEL = 0.95         # interval resampling whole records
DIFF_SE = 1.0           # R2: a change of more than this many SEs of S counts as a real difference (protocol)
DIFF_SHARE = 0.05       # R2: share of records with such a change that shows the problem on real rivers (protocol)
B_PLACEBO, B_TREND = 199, 499
N_PER_BETA = 4
DESIGN = "sponge_drift"
LAWA = os.environ.get("FGTA_SITES", "") == "lawa"
TAG = "LAWA North Island" if LAWA else "US development records"


def _designs(X, t):
    S = X[DESIGN]
    return S, np.column_stack([S, drift_columns(t)])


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
    tr = trend_column(t)
    XS, XM = (np.column_stack([A, tr]) for A in _designs(X, t))
    rng = np.random.default_rng(zlib.crc32(f"seasonal-drift placebo {lab} {sp}".encode()))
    pls = [(b, k, pc.placebo(b, t, rng)) for b in pc.PLACEBO_BETAS for k in range(N_PER_BETA)]
    base = {nm: fw.FractalEngine(t, y, X0, pls[0][2][:, None]) for nm, X0 in (("S", XS), ("M", XM))}
    rows = []
    for b, k, x1 in pls:
        row = dict(site=lab, species=sp, N=int(t.size), placebo_beta=b, draw=k)
        for nm, X0 in (("S", XS), ("M", XM)):
            r = fw.signal_test(t, y, X0, x1, B=B_PLACEBO, rng=rng, engine=base[nm].with_signal(x1[:, None]))
            row[f"p_{nm}"] = r.p_boot
        rows.append(row)
    f.write_text(json.dumps(rows))
    return rows


def coverage_change(t):
    """Total-variation distance between the calendar-quarter shares of the first and second halves of a record."""
    quarter = np.floor((t % DAYS_PER_YEAR) / (DAYS_PER_YEAR / 4)).astype(int).clip(0, 3)
    late = t > t.min() + (t.max() - t.min()) / 2
    p1 = np.bincount(quarter[~late], minlength=4) / max((~late).sum(), 1)
    p2 = np.bincount(quarter[late], minlength=4) / max(late.sum(), 1)
    return float(0.5 * np.abs(p1 - p2).sum())


def trend_one(args):
    w, q, lab, sp, cache, outdir = args
    f = outdir / "trends" / f"{lab}_{sp}.json"
    if f.exists():
        return json.loads(f.read_text())
    d = td.load(w, q, sp, cache)
    if d is None:
        f.write_text("null")
        return None
    t, y, X, _ = d
    tr = trend_column(t)
    row = dict(site=lab, species=sp, N=int(t.size), coverage_change=coverage_change(t))
    for nm, X0 in zip("SM", _designs(X, t)):
        r = fw.signal_test(t, y, X0, tr, B=B_TREND, rng=np.random.default_rng(zlib.crc32(f"{lab}{sp}".encode())))
        row.update({f"est_{nm}": r.estimate, f"se_{nm}": r.se, f"p_{nm}": r.p_boot, f"beta_{nm}": r.fit_h1.beta})
    f.write_text(json.dumps(row))
    return row


def cluster_ci(D, col, rng, nboot=2000):
    g = D.groupby(["site", "species"])[col].agg(["sum", "count"]).to_numpy()
    s = []
    for _ in range(nboot):
        i = rng.integers(0, len(g), len(g))
        s.append(g[i, 0].sum() / g[i, 1].sum())
    q = (1 - CI_LEVEL) / 2
    return np.quantile(s, [q, 1 - q])


def score(outdir):
    out = []
    files = sorted((outdir / "placebo").glob("*.json"))
    if files:
        D = pd.DataFrame([r for p in files for r in json.loads(p.read_text())])
        rng = np.random.default_rng(zlib.crc32(b"seasonal-drift score"))
        out.append(f"# R1 placebo, {TAG}: {len(D)} placebo tests on {D.groupby(['site', 'species']).ngroups} records, "
                   f"B = {B_PLACEBO}, alpha = {ALPHA}; {CI_LEVEL:.0%} intervals resample whole records")
        for nm in "SM":
            D[f"r_{nm}"] = D[f"p_{nm}"] <= ALPHA
            lo, hi = cluster_ci(D, f"r_{nm}", rng)
            rate = D[f"r_{nm}"].mean()
            out.append(f"{nm} false positives {100 * rate:.1f}% ({100 * lo:.1f}-{100 * hi:.1f}%)   by placebo beta: "
                       + ", ".join(f"{b}: {100 * g[f'r_{nm}'].mean():.1f}%" for b, g in D.groupby("placebo_beta")))
            if nm == "M":
                ok = rate <= MAX_RATE and lo <= ALPHA <= hi
                out.append(f"R1 rule (M at most {100 * MAX_RATE:.1f}% and interval includes {100 * ALPHA:.0f}%): "
                           f"{'passes' if ok else 'FAILS'}")
        out.append("by constituent (S / M): " + ", ".join(f"{sp} {100 * g.r_S.mean():.1f}/{100 * g.r_M.mean():.1f}%"
                                                        for sp, g in D.groupby("species")))
        D.to_csv(ud.ROWS / "seasonal_drift_placebo_rows.csv", index=False)
    T = [json.loads(p.read_text()) for p in sorted((outdir / "trends").glob("*.json"))]
    T = pd.DataFrame([r for r in T if r])
    if len(T):
        T.to_csv(ud.ROWS / "seasonal_drift_trend_rows.csv", index=False)
        z = (T.est_M - T.est_S) / T.se_S
        sS, sM = T.p_S < ALPHA, T.p_M < ALPHA
        share = float(np.mean(np.abs(z) > DIFF_SE))
        out.append(f"\n# R2 trends, {TAG}: {len(T)} records, B = {B_TREND}")
        out.append(f"change M - S in SEs of S: median |z| {np.median(np.abs(z)):.2f}, 90th percentile "
                   f"{np.quantile(np.abs(z), 0.9):.2f}, largest {np.abs(z).max():.2f}; more than {DIFF_SE:g} SE in "
                   f"{int((np.abs(z) > DIFF_SE).sum())} records ({100 * share:.1f}%; the default rule needs at least "
                   f"{100 * DIFF_SHARE:.0f}%)")
        out.append(f"significant at {ALPHA}: S {int(sS.sum())}, M {int(sM.sum())}; both {int((sS & sM).sum())}, only S "
                   f"{int((sS & ~sM).sum())}, only M {int((~sS & sM).sum())}")
        out.append(f"SE ratio M / S: median {np.median(T.se_M / T.se_S):.3f} (IQR "
                   f"{np.quantile(T.se_M / T.se_S, 0.25):.3f}-{np.quantile(T.se_M / T.se_S, 0.75):.3f}); beta S "
                   f"{T.beta_S.median():.2f}, M {T.beta_M.median():.2f}")
        cc = T.coverage_change
        out.append(f"seasonal coverage change (total-variation distance of quarter shares, first vs second half): "
                   f"median {cc.median():.3f}, 90th percentile {cc.quantile(0.9):.3f}, largest {cc.max():.3f}; "
                   f"rank correlation with |z| {pd.Series(np.abs(z)).corr(cc, method='spearman'):.2f}")
        for _, r in T.assign(z=z).loc[np.abs(z) > DIFF_SE].sort_values("z").iterrows():
            out.append(f"  {r.site} {r.species}: z {r.z:+.2f}, p S {r.p_S:.3f} M {r.p_M:.3f}, coverage change "
                       f"{r.coverage_change:.3f}")
    return "\n".join(out)


if __name__ == "__main__":
    stage, outdir = sys.argv[1], Path(sys.argv[2])
    if stage == "score":
        print(score(outdir))
        sys.exit()
    cache = Path(sys.argv[3])
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    (outdir / stage).mkdir(parents=True, exist_ok=True)
    sel = "placebo" if LAWA else "trends"
    jobs = [(w, q, lab, sp, cache, outdir) for w, q, lab in ud.SITES for sp in ud.SPECIES
            if not ud.left_out(lab, sp, sel)]
    fn = placebo_one if stage == "placebo" else trend_one
    with ProcessPoolExecutor(workers) as ex:
        n = sum(bool(r) for r in ex.map(fn, jobs, chunksize=1))
    print(f"# {n} records", file=sys.stderr)
