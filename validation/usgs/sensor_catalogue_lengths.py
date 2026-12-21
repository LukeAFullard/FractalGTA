"""How long are USGS continuous nitrate records? NWIS catalogue metadata only (no data values).

Counts stream sites with daily-mean nitrate (99133) and discharge (00060) series whose catalogue span covers a window
of L water years ending 30 September 2025, and whose nitrate value count is at least 80% of the window's days (an
upper bound on coverage within the window). Used to set the record lengths of
validation/simulation/LONG_RECORD_PROTOCOL.md.
Usage: python sensor_catalogue_lengths.py WORK_DIR > sensor_catalogue_lengths_output.txt
"""
import sys
import urllib.parse
from pathlib import Path

import pandas as pd

from sensor_twoslope import SITE_URL, STATES, get, rdb


def catalogue(work):
    f = work / "catalogue_meta.csv"
    if f.exists():
        return pd.read_csv(f, dtype=str)
    rows = []
    for st in STATES:
        q = dict(format="rdb", stateCd=st, parameterCd="99133", hasDataTypeCd="dv", outputDataTypeCd="dv",
                 seriesCatalogOutput="true", siteStatus="all")
        c = rdb(get(SITE_URL + "?" + urllib.parse.urlencode(q)))
        if c.empty:
            continue
        c = c[(c.data_type_cd == "dv") & (c.stat_cd == "00003") & c.site_tp_cd.str.startswith("ST")
              & c.parm_cd.isin(["99133", "00060"])]
        for site, g in c.groupby("site_no"):
            n, q60 = g[g.parm_cd == "99133"], g[g.parm_cd == "00060"]
            if n.empty or q60.empty:
                continue
            rows.append(dict(site=site, state=st, n_begin=n.begin_date.min(), n_end=n.end_date.max(),
                             n_count=pd.to_numeric(n.count_nu).max(), q_begin=q60.begin_date.min(),
                             q_end=q60.end_date.max()))
    C = pd.DataFrame(rows)
    work.mkdir(parents=True, exist_ok=True)
    C.to_csv(f, index=False)
    return C.astype(str)


def main(work):
    c = catalogue(Path(work))
    nb, ne = pd.to_datetime(c.n_begin), pd.to_datetime(c.n_end)
    qb, qe = pd.to_datetime(c.q_begin), pd.to_datetime(c.q_end)
    cnt = pd.to_numeric(c.n_count)
    end = pd.Timestamp("2025-09-30")
    print(f"stream sites with daily-mean 99133 and 00060 series: {len(c)}")
    print("window (water years ending 2025-09-30) | span covers | and value count >= 80% of days | states")
    for L in (5, 8, 10, 12, 15, 20, 25):
        start = pd.Timestamp(f"{2025 - L}-10-01")
        ok = (nb <= start) & (ne >= end) & (qb <= start) & (qe >= end)
        ok80 = ok & (cnt >= 0.8 * ((end - start).days + 1))
        print(f"{L:2d} years | {ok.sum():3d} | {ok80.sum():3d} | {c[ok80].state.nunique()}")


if __name__ == "__main__":
    main(sys.argv[1])
