"""Placebo test of pooled regional tests on real rivers (validation/simulation/POOLING_WEIGHTS_PROTOCOL.md, stage 2).

The US records of Oelsner et al. (2017), grouped by variable and major river basin (first two digits of the gauge
number). One random daily 1/f^b series per group and b is shared by all its sites, like a regional signal; it has no
relation to any river, so every rejection is a false positive.

Usage
    python pooling_placebo.py select DATADIR INFO.csv FLOWCACHE OUT     groups (counts only)
    python pooling_placebo.py run    DATADIR INFO.csv FLOWCACHE OUT [workers]     (resumable)
    python pooling_placebo.py score  OUT
"""
import os
import sys
import zlib
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "simulation")]
import national_trends as nt  # noqa: E402
import pooling_weights as pw  # noqa: E402

import fgta_wq as fw  # noqa: E402
from fgta_wq.design import harmonics, trend_column  # noqa: E402
from fgta_wq.regional import _regional_draws  # noqa: E402

B = 499                                       # the package default
BETAS = (0.5, 1.0, 1.5)
MIN_N, MIN_YEARS, MIN_SITES, LARGE = 100, 15, 4, 20
LIMIT, MARGIN, NBOOT = 0.075, 0.01, 5000      # P2, P1; resamples of basins


def select(datadir, info, cache, out):
    R = pd.read_csv(HERE / "national_trends_rows.csv", dtype={"site": str})
    g = pd.read_csv(info, dtype=str).drop_duplicates("Site_no").set_index("Site_no").Gage_number
    R["gauge"] = R.site.map(g).map(nt.gauge_id)
    R = R[(R.cens_frac == 0) & (R.n >= MIN_N) & (R.y1 - R.y0 + 1 >= MIN_YEARS)]
    R = R.sort_values(["n", "rid"], ascending=[False, True]).drop_duplicates(["gauge", "param"])
    R = R.sort_values(["gauge", "param"])
    keep = [len(load(r, datadir, cache)[0]) >= MIN_N for r in R.itertuples()]
    R = R[keep].assign(basin=lambda d: d.gauge.str[:2])
    R = R[R.groupby(["basin", "param"]).gauge.transform("size") >= MIN_SITES]
    R = R.sort_values(["basin", "param", "gauge"])[["basin", "param", "gauge", "site", "y0", "y1", "n"]]
    R.to_csv(out / "pool_placebo_sites.csv", index=False)
    k = R.groupby(["basin", "param"]).size()
    print(f"{len(R)} records in {len(k)} groups of {R.basin.nunique()} basins; sites per group {k.min()}-{k.max()}, median {k.median():g}")


@lru_cache(maxsize=8)
def flow_by_day(cache, gauge):
    return nt.daily_flow(cache, gauge).set_index("day").q


def load(r, datadir, cache):
    d = nt.load_samples(datadir, r.site, r.param, int(r.y0), int(r.y1))
    q = flow_by_day(cache, r.gauge).reindex(d.day).to_numpy()
    ok = np.isfinite(q) & (q > 0) & ~d.cens.to_numpy()
    return d.day.to_numpy()[ok], d.y.to_numpy()[ok], np.log10(q[ok])


def group(a):
    basin, param, datadir, cache, out = a
    R = pd.read_csv(out / "pool_placebo_sites.csv", dtype={"basin": str, "gauge": str, "site": str})
    R = R[(R.basin == basin) & (R.param == param)]
    base = {}
    for r in R.itertuples():
        t, y, lq = load(r, datadir, cache)
        lq = (lq - lq.mean()) / lq.std()
        tf = t.astype(float)
        base[r.gauge] = (tf, y, np.column_stack([np.ones(t.size), harmonics(tf, 2), lq, lq ** 2, trend_column(tf)]))
    d0 = int(min(v[0].min() for v in base.values()))
    span = int(max(v[0].max() for v in base.values())) - d0 + 1
    seed = zlib.crc32(f"poolplacebo{basin}{param}".encode())
    rng, engs, rows = np.random.default_rng(seed), None, []
    for b in BETAS:
        z = fw.simulate_daily(b, span, rng)
        z = (z - z.mean()) / z.std()
        x = {k: z[v[0].astype(int) - d0] for k, v in base.items()}
        if engs is not None:
            engs = {k: e.with_signal(x[k][:, None]) for k, e in engs.items()}
        st = _regional_draws({k: (*v, x[k]) for k, v in base.items()}, B=B, rng=[seed, int(10 * b)],
                             **{**pw.DEFAULTS, "engines": engs})
        engs = dict(zip(st.names, st.engs))
        rows += pw.rows_of(pw.pool_arms(st), basin=basin, param=param, b=b, K=len(base))
    return rows


def score(out):
    print(__doc__.split("Usage")[0].rstrip() + "\n")
    D = pd.read_csv(out / "pool_placebo_rows.csv", dtype={"basin": str})
    D["rej"] = (D.p <= pw.ALPHA).astype(float)
    rng = np.random.default_rng(0)
    for m in ("common", "random"):
        P = D[D.model == m].pivot(index=["basin", "param", "b", "K"], columns="arm", values="rej").reset_index()
        u = P.groupby("basin")[list(pw.ARMS)].agg("sum").assign(n=P.groupby("basin").size())
        pick = rng.integers(0, len(u), (NBOOT, len(u)))
        tot = {c: u[c].to_numpy()[pick].sum(1) for c in u}
        q = [(1 - pw.LEVEL) / 2, (1 + pw.LEVEL) / 2]
        print(f"{m}: {len(P)} placebo tests, {P.groupby(['basin', 'param']).ngroups} groups, {len(u)} basins; false positives at {pw.ALPHA:g}")
        for a in pw.ARMS:
            lo, hi = np.quantile(tot[a] / tot["n"], q)
            print(f"    {a:6s} {P[a].mean():6.1%} [{lo:.1%}, {hi:.1%}]   " + "  ".join(f"b {b:g}: {P[P.b == b][a].mean():.1%}" for b in BETAS)
                  + f"   K < {LARGE}: {P[P.K < LARGE][a].mean():.1%} ({(P.K < LARGE).sum()})   K >= {LARGE}: {P[P.K >= LARGE][a].mean():.1%} ({(P.K >= LARGE).sum()})")
        d = (tot["exact"] - tot["draws"]) / tot["n"]
        lo, hi = np.quantile(d, q)
        print(f"    P1 exact - draws {100 * (P.exact - P.draws).mean():+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}] points: "
              f"{'PASS' if hi <= MARGIN else 'FAIL'};  P2 exact at most {LIMIT:.1%}: {'PASS' if P.exact.mean() <= LIMIT else 'FAIL'}")
    c = D[D.model == "common"]
    print("\nmedian estimated coherence " + f"{c.drop_duplicates(['basin', 'param', 'b']).rho.median():.2f}; groups with a negative common weight: "
          + ", ".join(f"{a} {(c[c.arm == a].wmin < 0).mean():.0%}" for a in pw.ARMS))


if __name__ == "__main__":
    if sys.argv[1] == "score":
        score(Path(sys.argv[2]))
    else:
        datadir, info, cache, out = map(Path, sys.argv[2:6])
        if sys.argv[1] == "select":
            select(datadir, info, cache, out)
        else:
            R = pd.read_csv(out / "pool_placebo_sites.csv", dtype=str)
            size = R.assign(c=R.n.astype(float) ** 2).groupby(["basin", "param"]).c.sum().sort_values(ascending=False)
            jobs = [(b, p, datadir, cache, out) for b, p in size.index]
            f = out / "pool_placebo_rows.csv"
            if f.exists():
                d = pd.read_csv(f, dtype={"basin": str})
                done = set(zip(d.basin, d.param))
                jobs = [j for j in jobs if j[:2] not in done]
            pw.execute(group, jobs, [], f, int(sys.argv[6]) if len(sys.argv) > 6 else 2)
