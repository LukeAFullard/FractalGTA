"""Study S09, new methods (NEW_METHODS_PROTOCOL.md): regional trend tests on the simulated regions of the regional
pooling study (docs/validation.md §8).

The regions are those of validation/simulation/regional_pooling.py, rebuilt with its own generator (gen), seeds
(7919 i + crc32(dgp trend) mod 1000) and rows: 200 regions per row, 8 sites each, sampled on different days, with
correlated noise across sites in every row but the first. fgta_wq's common and random-effects tests are the S09
script notebook's rows; they are not run again. Each site's residuals of its mean model without the trend (level,
two harmonics, flow terms in the storage rows) go to:

  regional_kendall  rkt (Helsel and Frans 2006) with blocks = site x calendar month and correct = TRUE
  multisite_mk      trend::mult.mk.test (Lettenmaier 1988) on the monthly grid; months where any site lacks a
                    sample are dropped, because the function refuses missing values
"""
import zlib

import numpy as np
import pandas as pd

from . import core

STUDY = "S09"
N_REGIONS, N_SMOKE, K = 200, 2, 8
METHODS = ["regional_kendall", "multisite_mk"]
ROWS = [("indep", 0), ("coh05", 0), ("coh08", 0), ("twoscale", 0), ("storage", 0),
        ("coh05", "het"), ("indep", 1.0), ("coh05", 0.5), ("coh05", 1.0), ("storage", 1.0)]
NULL_ROWS = [r for r in ROWS if r[1] == 0]


def _row_name(dgp, tr):
    return f"{dgp}, trend {tr}"


def load_items(smoke=False):
    n = N_SMOKE if smoke else N_REGIONS
    items = []
    for dgp, tr in ROWS:
        for i in range(n):
            seed = 7919 * i + zlib.crc32(f"{dgp}{tr}".encode()) % 1000
            items.append((f"{dgp}_{tr}_{i:03d}", dict(scenario=_row_name(dgp, tr),
                                                     trend_true=0.0 if tr == 0 else (np.nan if tr == "het" else tr)),
                          dict(dgp=dgp, trend=tr, seed=seed)))
    return items


def m_new(p):
    from regional_pooling import gen
    from . import newm
    sites, _, _ = gen(p["dgp"], p["trend"], p["seed"], K)
    res = {}
    for name, (t, y, X0, _) in sites.items():
        coef, *_ = np.linalg.lstsq(X0, y, rcond=None)
        res[name] = (t, y - X0 @ coef)
    return newm.regional_test(p["method"], res, seed=p["seed"])


def run(method, smoke=False, workers=None, shard=0, nshard=1):
    from . import newm
    newm.setup(method)
    items = [(rid, meta, dict(pl, method=method)) for rid, meta, pl in load_items(smoke)]
    return core.run_records(STUDY, method, items, m_new, chunk=5, workers=workers, smoke=smoke,
                            shard=shard, nshard=nshard)


def first_look(rows):
    ok = rows[rows.error.fillna("") == ""]
    return ok.assign(reject=ok.p <= 0.05).groupby("scenario", sort=False).agg(
        regions=("reject", "size"), reject_at_5pct=("reject", "mean"), median_seconds=("seconds", "median"))


def documented():
    """fgta_wq's common and random-effects tests and the naive pooled test, from regional_pooling_output.txt."""
    rows = []
    for line in (core.REPO / "validation" / "simulation" / "regional_pooling_output.txt").read_text().splitlines():
        f = line.split()
        if len(f) > 5 and f[0] in {d for d, _ in ROWS} and f[2].endswith("%"):
            rows.append(dict(scenario=f"{f[0]}, trend {f[1]}", fgta_wq_common=float(f[2][:-1]) / 100,
                             fgta_wq_random=float(f[3][:-1]) / 100, naive_pooled=float(f[4][:-1]) / 100,
                             single_site=float(f[5][:-1]) / 100))
    return pd.DataFrame(rows)


def compare(smoke=False):
    """Rejection rate at 5% per row, with a 95% interval, beside the documented S09 rows. On the rows without a
    trend (and the heterogeneous row, whose regional mean is zero) this is the false-positive rate."""
    out = []
    for m in METHODS:
        d = core.collect(STUDY, m, smoke)
        if d.empty:
            continue
        ok = d[d.error.fillna("") == ""]
        for dgp, tr in ROWS:
            g = ok[ok.scenario == _row_name(dgp, tr)]
            if len(g):
                r, lo, hi, n = core.rate_ci(g.p <= 0.05)
                out.append(dict(scenario=_row_name(dgp, tr), method=m, reject=r, lo=lo, hi=hi, n=n,
                                failed=int((d.scenario == _row_name(dgp, tr)).sum()) - n))
    tab = pd.DataFrame(out)
    if tab.empty:
        return tab
    w = tab.pivot_table(index="scenario", columns="method", values="reject", sort=False).reset_index()
    return w.merge(documented(), on="scenario", how="left")
