"""Did this river change more at a known date than comparison rivers? Part B of COMPARISON_RIVERS_PROTOCOL.md: the LAWA
North Island records at random dates.

Usage:  FGTA_SITES=lawa python comparison_rivers_real.py run OUTDIR LAWA_CACHE [workers]
        FGTA_SITES=lawa python comparison_rivers_real.py score ROWS     (../simulation/comparison_rivers_real_rows.csv.gz)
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
from comparison_rivers import (ALPHA, B, DATE_RANGE, FALL_SCORED, FALLS, FAMILY_ALPHA, K_MAIN, SMOKE, _seed,  # noqa: E402
                               compare, design, fall, p_perm, p_t, read, save, step_change)

ROWS = HERE.parent / "simulation" / "comparison_rivers_real_rows.csv.gz"
N_DATES = 2                   # random dates per record (protocol)
MIN_SIDE, MIN_YEARS = 24, 3   # samples, and different years, on each side of t0 (protocol)
END_GAP = 365.25              # a comparison record must reach within this many days of river 0's ends (protocol)
MAX_POOLED, MAX_STRATUM = 0.075, 0.10         # ceilings (protocol)
MIN_GAIN = 0.10               # extra share of records in which FALL_SCORED is found (protocol)
CI_LEVEL = 0.95
N_BOOT = 2000
REC: dict = {}                # {constituent: {site: (t, y, X0)}}, filled before the workers fork


def usable(t, a, b, t0):
    """Whether a record's samples within river 0's years a..b meet the protocol's rule around t0."""
    u = t[(t >= a) & (t <= b)]
    if not u.size or u.min() > a + END_GAP or u.max() < b - END_GAP:
        return False
    return all(x.size >= MIN_SIDE and np.unique(x // 365.25).size >= MIN_YEARS for x in (u[u < t0], u[u >= t0]))


def load_one(args):
    w, qs, lab, sp, cache = args
    d = ud.load_series(w, qs, sp, cache)
    if d is None:
        return None
    t, y = np.asarray(d[1], float), np.asarray(d[2], float)
    own = ud.fetch_daily_q(qs, ud.Q0, ud.WQ1, cache)
    q_day = (pd.to_datetime(own["date"]) - ud.EPOCH).dt.days.to_numpy()
    F = fw.flow_features(q_day, own["q"].to_numpy(float), t.astype(int))["flow"]        # log Q and its square
    return sp, lab, t, y, F


def one(args):
    sp, lab, k, outdir = args
    f = outdir / "rows" / f"{lab}_{sp}_{k}.json"
    if f.exists():
        return json.loads(f.read_text())
    R = REC[sp]
    t, _, _ = R[lab]
    rng = np.random.default_rng(_seed("real", lab, sp, k))
    a, b = t.min(), t.max()
    t0 = a + rng.uniform(*DATE_RANGE) * (b - a)
    rows = []
    pool = [g for g in sorted(R) if g != lab and usable(R[g][0], a, b, t0)]
    if usable(t, a, b, t0) and len(pool) >= K_MAIN:
        for j, g in enumerate([lab] + list(rng.choice(pool, K_MAIN, replace=False))):
            tg, yg, Fg = R[g]
            m = (tg >= a) & (tg <= b)
            X = np.column_stack([design(tg[m]), Fg[m]])
            r = step_change(tg[m], yg[m], X, t0, _seed("real test", lab, sp, k, j))
            rows.append(dict(site=lab, species=sp, k=k, t0=round(t0), river=j, comparison=str(g), **r))
    f.write_text(json.dumps(rows))
    return rows


def run(outdir, cache, workers):
    (outdir / "rows").mkdir(parents=True, exist_ok=True)
    jobs = [(w, q, lab, sp, cache) for w, q, lab in ud.SITES for sp in ud.SPECIES if not ud.left_out(lab, sp, "placebo")]
    with ProcessPoolExecutor(workers) as ex:
        for r in ex.map(load_one, jobs, chunksize=8):
            if r is not None:
                REC.setdefault(r[0], {})[r[1]] = r[2:]
    todo = [(sp, lab, k, outdir) for k in range(N_DATES) for sp in REC for lab in REC[sp]]
    print(f"# {len(todo) // N_DATES} records", file=sys.stderr, flush=True)
    if SMOKE:
        todo = todo[::200]
    with ProcessPoolExecutor(workers) as ex:                      # forked after REC is filled
        out = list(ex.map(one, todo, chunksize=1))
    print(f"# {sum(bool(x) for x in out)} of {len(out)} record-dates used", file=sys.stderr)
    save(pd.DataFrame([r for x in out for r in x]), outdir / "rows.csv.gz" if SMOKE else ROWS)


# ------------------------------------------------------------------ scoring
def _resamples(site, rng):
    """N_BOOT x n_sites multiplicities of whole sites, and the site index of each record."""
    u, ix = np.unique(site, return_inverse=True)
    return rng.multinomial(u.size, np.full(u.size, 1 / u.size), N_BOOT), ix, u.size


def rate_ci(x, site, rng, level=CI_LEVEL):
    """Mean of x with a percentile interval from resampling whole sites."""
    x = np.asarray(x, float)
    M, ix, m = _resamples(site, rng)
    bs = (M @ np.bincount(ix, x, m)) / (M @ np.bincount(ix, minlength=m))
    return float(x.mean()), *(float(v) for v in np.quantile(bs, [(1 - level) / 2, (1 + level) / 2]))


def cut(p):
    """The largest critical p-value at which at most ALPHA of these null p-values reject."""
    v = np.sort(np.unique(p))
    ok = v[[np.mean(p <= x) <= ALPHA for x in v]]
    return ok.max() if ok.size else -1.0


def _f(v):
    return f"{100 * v[0]:5.1f}% ({100 * v[1]:.1f}-{100 * v[2]:.1f}%)"


def score(df):
    rng = np.random.default_rng(_seed("score"))
    df = df.assign(id=df.site + "|" + df.species + "|" + df.k.astype(str))
    W = {c: df.pivot(index="id", columns="river", values=c) for c in ("b", "s", "beta", "n")}
    r0 = df[df.river == 0].set_index("id").loc[W["b"].index]
    b, s, site = W["b"].to_numpy(float), W["s"].to_numpy(float), r0.site.to_numpy()
    P = {"T-t": lambda f: p_t(fall(b, f), s), "T-perm": lambda f: p_perm(fall(b, f), s),
         "package": lambda f: r0[f"p{round(100 * f)}"].to_numpy(float)}
    null = {m: g(0.0) for m, g in P.items()}
    L = ["A dated change against comparison rivers, part B: LAWA North Island records at random dates",
         f"{len(b)} record-dates at {np.unique(site).size} sites, K = {K_MAIN}, B = {B}; intervals resample whole sites",
         "", f"False positives, p <= {ALPHA} (T-t fails above {MAX_POOLED:.1%} or with the interval wholly above {ALPHA:.0%}; "
         "T-perm's pooled rate is right by arithmetic and not scored)"]
    for m, p in null.items():
        v = rate_ci(p <= ALPHA, site, rng)
        bad = v[0] > MAX_POOLED or v[1] > ALPHA
        L.append(f"  {m:8s} {_f(v)}" + (("  FAILS" if bad else "  ok") if m == "T-t" else ""))
        L.append("           by constituent: " + ", ".join(
            f"{k} {100 * g.mean():.1f}%" for k, g in pd.Series(p <= ALPHA).groupby(r0.species.to_numpy())))
    X = {"beta": W["beta"][0] - W["beta"].drop(columns=0).median(axis=1),
         "own SD": np.log(W["s"][0] / W["s"].drop(columns=0).median(axis=1)),
         "samples": np.log(W["n"][0] / W["n"].drop(columns=0).median(axis=1))}
    lev = 1 - FAMILY_ALPHA / (2 * len(X))
    L += ["", f"Strata: river 0 against its comparisons, lowest and highest thirds ({lev:.2%} intervals; fails above "
              f"{MAX_STRATUM:.0%} or with the interval wholly above {ALPHA:.0%})"]
    for nm, x in X.items():
        x = x.to_numpy(float)
        lo, hi = np.quantile(x, [1 / 3, 2 / 3])
        for lab, g in ((f"{nm}, lowest", x <= lo), (f"{nm}, highest", x >= hi)):
            row = f"  {lab:18s} n {g.sum():4d}"
            for m in P:
                v = rate_ci(null[m][g] <= ALPHA, site[g], rng, lev)
                bad = v[0] > MAX_STRATUM or v[1] > ALPHA
                row += f"   {m} {_f(v)}" + ((" FAILS" if bad else " ok") if m != "package" else "")
            L.append(row)
    c = {m: cut(p) for m, p in null.items()}
    L += ["", "Falls added at river 0: share found at p <= " + f"{ALPHA} (raw) and at the critical p-value giving {ALPHA:.0%} "
          "false positives here (adjusted): " + ", ".join(f"{m} {v:.3f}" for m, v in c.items())]
    for f in FALLS:
        L.append(f"  {f:4.0%}  " + "   ".join(
            f"{m} {100 * np.mean(g(f) <= ALPHA):.1f}% / {100 * np.mean(g(f) <= c[m]):.1f}%" for m, g in P.items()))
    base = (P["package"](FALL_SCORED) <= c["package"]).astype(float)
    L += ["", f"Gain at {FALL_SCORED:.0%}, adjusted, against the package's test (needs {100 * MIN_GAIN:.0f} points and a lower "
              "limit above 0)"]
    for m in ("T-t", "T-perm"):
        v = rate_ci((P[m](FALL_SCORED) <= c[m]) - base, site, rng)
        L.append(f"  {m:6s} {100 * v[0]:+.1f} points ({100 * v[1]:+.1f} to {100 * v[2]:+.1f})  "
                 f"{'yes' if v[0] >= MIN_GAIN and v[1] > 0 else 'no'}")
    _, _, se, phi = compare(b, s)
    L += ["", f"Median phi {np.median(phi):.2f} (quartiles {np.quantile(phi, .25):.2f}-{np.quantile(phi, .75):.2f}); median SE of "
              f"b0 - c over river 0's own SD {np.median(se / s[:, 0]):.2f}"]
    return "\n".join(L)


if __name__ == "__main__":
    if sys.argv[1] == "score":
        print(score(read(Path(sys.argv[2]) if len(sys.argv) > 2 else ROWS)))
    else:
        run(Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 4)
