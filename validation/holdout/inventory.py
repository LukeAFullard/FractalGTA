"""Download the out-of-sample sites (PROTOCOL.md) and list every site x constituent: samples, censoring, discharge
record, and whether the record enters the placebo test (at least 100 dates, at most 40% censored) and the injected
changes (log scale, at least 100 dates, at most 60% censored). Writes inventory.csv here.

Usage: python inventory.py CACHE_DIR
"""
from __future__ import annotations

import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ["FGTA_SITES"] = "holdout"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "usgs"))
import pandas as pd  # noqa: E402

import usgs_data as ud  # noqa: E402


def one(args):
    w, q, lab, sp, cache = args
    row = dict(site=lab, site_no=w, species=sp)
    try:
        raw = ud.fetch_samples(w, ud.SPECIES[sp][0], ud.WQ0, ud.WQ1, cache)
        g = ud.tidy_samples(raw)[0] if len(raw) else pd.DataFrame(columns=["date", "censored"])
        qd = ud.fetch_daily_q(q, ud.Q0, ud.WQ1, cache)
    except Exception as e:                                   # noqa: BLE001
        row.update(error=repr(e)[:120])
        return row
    qd["date"] = pd.to_datetime(qd["date"])
    g["date"] = pd.to_datetime(g["date"])
    inq = g[(g.date >= qd.date.min()) & (g.date <= qd.date.max())] if len(qd) else g.iloc[:0]
    n, c = len(inq), float(inq.censored.mean()) if len(inq) else float("nan")
    row.update(n_dates=len(g), n_with_flow=n, cens=c, first=str(g.date.min())[:10] if len(g) else "",
               last=str(g.date.max())[:10] if len(g) else "", q_first=str(qd.date.min())[:10] if len(qd) else "",
               q_days=len(qd), placebo=bool(n >= 100 and c <= 0.4),
               injected=bool(ud.SPECIES[sp][1] and n >= 100 and c <= 0.6))
    return row


if __name__ == "__main__":
    cache = Path(sys.argv[1])
    jobs = [(w, q, lab, sp, cache) for w, q, lab in ud.SITES for sp in ud.SPECIES]
    with ThreadPoolExecutor(6) as ex:
        rows = list(ex.map(one, jobs))
    d = pd.DataFrame(rows)
    d.to_csv(HERE / "inventory.csv", index=False)
    print(f"{len(ud.SITES)} sites, {len(d)} site x constituent pairs; placebo records {int(d.placebo.sum())}, "
          f"injected-change records {int(d.injected.sum())}")
    print(d.groupby("site").agg(placebo=("placebo", "sum"), injected=("injected", "sum"),
                                max_dates=("n_dates", "max"), q_first=("q_first", "first")).to_string())
