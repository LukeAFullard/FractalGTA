"""Bands against the existing flow model, and flow_memory's false detections, on the LAWA North Island records
(BANDS_VS_MEMORY_PROTOCOL.md, parts A2, B2 and B3).

Usage:  FGTA_SITES=lawa python bands_vs_memory_real.py run OUTDIR LAWA_CACHE USGS_CACHE [workers]
        FGTA_SITES=lawa python bands_vs_memory_real.py score OUTDIR_OR_ROWS   (OUTDIR, or the committed
        ../simulation/bands_vs_memory_real_rows.jsonl: one record per line)
"""
from __future__ import annotations

import json
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "simulation"))
import usgs_data as ud  # noqa: E402
import fgta_wq as fw  # noqa: E402
from bands_vs_memory import (ALPHA, B, BAND_NAMES, CI_LEVEL, _seed, base_design, departs, departure,  # noqa: E402
                             strongest, synthetic, tau_split)
from flow_bands import LEAD_DAYS_DEFAULT, MIN_COVER_DEFAULT  # noqa: E402
from flow_timescales_real import us_flow, us_sites  # noqa: E402

N_FLOWS = 3                                       # placebo rivers per record (protocol)
US_FROM, US_TO = "1990-01-01", "2024-03-31"       # window the placebo rivers must cover (protocol)
MAX_RATE = 0.075                                  # A2 and B2 ceiling (protocol)
MIN_DEPART = 0.10                                 # B3: lower limit of the departure rate must exceed this (protocol)
MIN_AGREE = 0.50                                  # B3: lower limit of the sign agreement must exceed this (protocol)
MIN_REPLICATES = 30                               # B3: departing first halves needed (protocol)
MIN_HALF = 50                                     # samples in each half (protocol)
N_BOOT = 2000


def day(s):
    return int((pd.Timestamp(s) - ud.EPOCH).days)


def usable_us(usgs_cache):
    return [s for s in us_sites(usgs_cache) if us_flow(s, usgs_cache, day(US_FROM), day(US_TO)) is not None]


def _covered(t, q_day, q):
    """Whether band_flows' coverage rule holds for these sample days."""
    a, b = int(t.min()) - LEAD_DAYS_DEFAULT, int(t.max())
    return np.unique(q_day[(q_day >= a) & (q_day <= b) & (q > 0)]).size >= MIN_COVER_DEFAULT * (b - a + 1)


def one(args):
    w, qs, lab, sp, cache, usgs_cache, donors, outdir = args
    f = outdir / "rows" / f"{lab}_{sp}.json"
    if f.exists():
        return json.loads(f.read_text())
    d = ud.load_series(w, qs, sp, cache)
    out = None
    if d is not None:
        t, y = d[1], d[2]
        own = ud.fetch_daily_q(qs, ud.Q0, ud.WQ1, cache)
        q_day = (pd.to_datetime(own["date"]) - ud.EPOCH).dt.days.to_numpy()
        q = own["q"].to_numpy(float)
        tag = f"{lab} {sp}"
        out = dict(site=lab, species=sp, n=int(t.size), a2=[], b=None, halves=None)
        X = base_design(t, q_day, q)
        for us in np.random.default_rng(_seed("rivers", tag)).choice(donors, N_FLOWS, replace=False):
            dq = us_flow(us, usgs_cache, day(US_FROM), day(US_TO))
            fm = fw.flow_memory(t, y, np.arange(day(US_FROM), day(US_TO) + 1), dq, X0=X, B=B, alpha=ALPHA,
                                rng=_seed("A2", tag, us))
            out["a2"].append(dict(us=str(us), p_first=fm.p_value, tau_first=fm.tau, p_second=fm.slow.p_value,
                                  tau_second=fm.slow.tau))
        if _covered(t, q_day, q):
            p, est, taus, Xe, _ = departure(t, y, q_day, q, f"B3 {tag}")
            ys = synthetic(t, y, Xe, np.random.default_rng(_seed("B2", tag)))[0]
            ps = departure(t, ys, q_day, q, f"B2 {tag}")[0]
            out["b"] = dict(p=p.tolist(), est=est.tolist(), taus=list(map(float, taus)), p_syn=ps.tolist())
            m = (t.min() + t.max()) / 2
            h1, h2 = t < m, t >= m
            if min(h1.sum(), h2.sum()) >= MIN_HALF:
                if all(_covered(t[h], q_day, q) for h in (h1, h2)):
                    p1, e1, _, _, z1 = departure(t[h1], y[h1], q_day, q, f"half 1 {tag}")
                    e2 = departure(t[h2], y[h2], q_day, q, f"half 2 {tag}")[1]
                    out["halves"] = dict(p1=p1.tolist(), e1=e1.tolist(), e2=e2.tolist(), z1=z1.tolist())
    f.write_text(json.dumps(out))
    return out


def _site_ci(site, x, rng):
    """Mean of x with a CI_LEVEL percentile interval from resampling whole sites."""
    g = pd.DataFrame(dict(s=site, x=np.asarray(x, float))).groupby("s").x.agg(["sum", "size"]).to_numpy()
    i = rng.integers(0, len(g), (N_BOOT, len(g)))
    bs = g[i, 0].sum(1) / g[i, 1].sum(1)
    lo, hi = np.quantile(bs, [(1 - CI_LEVEL) / 2, 1 - (1 - CI_LEVEL) / 2])
    return float(np.mean(x)), float(lo), float(hi)


def _f(v):
    return f"{100 * v[0]:.1f}% ({100 * v[1]:.1f}-{100 * v[2]:.1f}%)"


def load(outdir):
    if outdir.is_file():
        rows = [json.loads(s) for s in outdir.read_text().splitlines()]
    else:
        rows = [json.loads(f.read_text()) for f in sorted((outdir / "rows").glob("*.json"))]
    return [r for r in rows if r]


def score(outdir):
    R = load(outdir)
    rng = np.random.default_rng(_seed("score"))
    a = pd.DataFrame([dict(site=r["site"], species=r["species"], **x) for r in R for x in r["a2"]])
    L_ = ["Bands against the existing flow model, and flow_memory's false detections: LAWA North Island records",
          f"{len(R)} records at {len({r['site'] for r in R})} sites; intervals resample whole sites", "",
          f"A2: stores of unrelated US rivers ({len(a)} pairings); fails above {MAX_RATE:.1%} or with the interval "
          f"wholly above {ALPHA:.0%}"]
    for w in ("first", "second"):
        hit = a[f"p_{w}"] <= ALPHA
        v = _site_ci(a.site, hit, rng)
        L_.append(f"  {w:6s} store detected {_f(v)}  {'FAILS' if v[0] > MAX_RATE or v[1] > ALPHA else 'ok'}  "
                  f"({tau_split(a[hit][f'tau_{w}'])})")
        L_.append("         by constituent: " + ", ".join(f"{s} {100 * g.mean():.1f}%" for s, g in hit.groupby(a.species)))
    b = [r for r in R if r["b"]]
    site = [r["site"] for r in b]
    p, est = np.array([r["b"]["p"] for r in b]), np.array([r["b"]["est"] for r in b])
    v = _site_ci(site, departs(np.array([r["b"]["p_syn"] for r in b])), rng)
    L_ += ["", f"B2: departure test on synthetic records from the existing model, real designs ({len(b)} records): "
           f"{_f(v)}  {'ok' if v[0] <= MAX_RATE else 'FAILS'} (ceiling {MAX_RATE:.1%})"]
    dep = departs(p)
    v = _site_ci(site, dep, rng)
    L_ += ["", f"B3: real records depart {_f(v)}  {'ok' if v[1] > MIN_DEPART else 'FAILS'} (lower limit must exceed "
           f"{MIN_DEPART:.0%})"]
    for j, nm in enumerate(BAND_NAMES):
        s = p[:, j] <= ALPHA / p.shape[1]
        L_.append(f"  {nm:12s} departs {100 * s.mean():5.1f}%  positive {np.sum(est[s, j] > 0)}, negative "
                  f"{np.sum(est[s, j] < 0)}" + (f", median size {100 * (10 ** np.median(np.abs(est[s, j])) - 1):.0f}% per SD"
                                                if s.any() else ""))
    sp = pd.Series(dep).groupby([r["species"] for r in b]).agg(["mean", "size"])
    L_.append("  by constituent: " + ", ".join(f"{k} {100 * r['mean']:.0f}% of {int(r['size'])}" for k, r in sp.iterrows()))
    h = [r for r in b if r["halves"]]
    p1 = np.array([r["halves"]["p1"] for r in h])
    d1 = departs(p1)
    k = np.array([strongest(r["halves"]["p1"], r["halves"]["z1"]) for r in h])
    i = np.arange(len(h))
    e1, e2 = np.array([r["halves"]["e1"] for r in h]), np.array([r["halves"]["e2"] for r in h])
    same = np.sign(e1[i, k]) == np.sign(e2[i, k])
    v = _site_ci(np.array([r["site"] for r in h])[d1], same[d1], rng)
    ok = d1.sum() >= MIN_REPLICATES and v[1] > MIN_AGREE
    L_.append(f"  replication: {len(h)} records with two halves; first half departs in {d1.sum()} "
              f"({100 * d1.mean():.1f}%); same sign in the second half {_f(v)}  {'ok' if ok else 'FAILS'} (lower limit "
              f"must exceed {MIN_AGREE:.0%}, from at least {MIN_REPLICATES})")
    return "\n".join(L_)


if __name__ == "__main__":
    stage, outdir = sys.argv[1], Path(sys.argv[2])
    if stage == "score":
        print(score(outdir))
        sys.exit()
    cache, usgs_cache = Path(sys.argv[3]), Path(sys.argv[4])
    workers = int(sys.argv[5]) if len(sys.argv) > 5 else 4
    (outdir / "rows").mkdir(parents=True, exist_ok=True)
    donors = usable_us(usgs_cache)
    print(f"# {len(donors)} placebo rivers", file=sys.stderr, flush=True)
    jobs = [(w, q, lab, sp, cache, usgs_cache, donors, outdir) for w, q, lab in ud.SITES for sp in ud.SPECIES
            if not ud.left_out(lab, sp, "placebo")]
    with ProcessPoolExecutor(workers) as ex:
        n = sum(r is not None for r in ex.map(one, jobs, chunksize=1))
    print(f"# {n} records", file=sys.stderr)
