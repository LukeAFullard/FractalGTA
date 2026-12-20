"""Pair council water-quality sites with CAMELS-NZ gauges and select the records, by the rules of PROTOCOL.md.

Needs CACHE/camels_nz/ with 1.CAMELS_NZ_Catchment_information.csv and the daily_flow_station_id_<id>.csv files
(CAMELS_NZ_Catchment_Atrributes.zip and CAMELS_NZ_daily_Streamflow.zip). Writes inventory.csv (read by nz_data.py)
and prints the summary kept in inventory_output.txt.
Usage: python inventory.py CACHE
"""
import csv
import math
import re
import sys
import urllib.parse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "usgs"))
sys.path.insert(0, str(HERE))
import usgs_data as ud  # noqa: E402
import nz_data as nz  # noqa: E402

MAX_KM, CODE_KM = 1.5, 0.25


def km(a, b, c, d):
    p = math.radians((a + c) / 2)
    return 6371.0 * math.hypot(math.radians(c - a), math.radians(d - b) * math.cos(p))


def river(name):
    s = re.sub(r"^[A-Z]{2}\s+", "", name.strip())         # leading station-type code ("HY", "WQ", ...)
    m = re.match(r"[A-Za-z\u0100-\u017f']+", s)
    return m.group(0).lower() if m else ""


def site_list(server, cache):
    f = cache / "nz_sites" / f"{server}.xml"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(ud._get(nz.SERVERS[server] + "?Service=Hilltop&Request=SiteList&Location=LatLong"))
    s = f.read_text(errors="ignore")
    return [(m.group(1), float(m.group(2)), float(m.group(3))) for m in re.finditer(
        r'<Site Name="([^"]*)">\s*<Latitude>([-\d.]+)</Latitude>\s*<Longitude>([-\d.]+)</Longitude>', s)]


def main(cache):
    gauges = []
    with open(cache / "camels_nz" / "1.CAMELS_NZ_Catchment_information.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            gauges.append((r["Station_ID"], r["Station Name"], float(r["Latitude (WGS 84)"]),
                           float(r["Longitude(WGS 84)"])))
    pairs = []
    for server in nz.SERVERS:
        for nm, la, lo in site_list(server, cache):
            g = min(gauges, key=lambda x: km(la, lo, x[2], x[3]))
            d = km(la, lo, g[2], g[3])
            if server == "ecan":
                ok = nm.startswith("SQ") and d <= CODE_KM
            else:
                ok = d <= MAX_KM and river(nm) and river(nm) == river(g[1])
            if ok:
                pairs.append((server, nm, g[0], g[1], round(d, 3)))
    print(f"# {len(pairs)} council sites paired with {len({p[2] for p in pairs})} CAMELS-NZ gauges")
    rows = []
    for server, nm, gid, gname, d in pairs:
        for sp in nz.SPECIES:
            raw = nz.fetch_samples(f"{server}|{nm}", sp, nz.WQ0, nz.WQ1, cache)
            n = 0
            if len(raw):
                g, _, _ = ud.tidy_samples(raw)
                n = len(g)
            rows.append(dict(server=server, site=nm, gauge=gid, gauge_name=gname, km=d, species=sp,
                             measurement=nz.wq_measurement(server, nm, sp, cache) or "", n_all=n))
    R = pd.DataFrame(rows)
    R = R[R.n_all > 0]
    # one council site per gauge and constituent: the one with the most sample dates
    R = R.sort_values(["gauge", "species", "n_all", "server", "site"], ascending=[True, True, False, True, True])
    R["chosen"] = ~R.duplicated(["gauge", "species"])
    out = []
    for _, r in R.iterrows():
        rec = r.to_dict()
        rec["label"] = re.sub(r"[^A-Za-z0-9]+", "", rec["gauge_name"].title())[:24] + "_" + rec["gauge"]
        rec.update(n=0, years=0.0, cens_frac=np.nan, q_cover=np.nan, selected=0, reason="")
        if not r.chosen:
            rec["reason"] = "another site at this gauge has more samples"
            out.append(rec)
            continue
        g, _, _ = ud.tidy_samples(nz.fetch_samples(f"{r.server}|{r.site}", r.species, nz.WQ0, nz.WQ1, cache))
        g["date"] = pd.to_datetime(g["date"])
        qd = nz.fetch_daily_q(r.gauge, "1972-01-01", nz.WQ1, cache)
        qdays = set(qd.date)
        g = g[g.date.isin(qdays)]
        rec["n"] = len(g)
        if len(g):
            t0, t1 = g.date.min(), g.date.max()
            rec["years"] = round((t1 - t0).days / 365.25, 1)
            rec["cens_frac"] = round(float(g.censored.mean()), 3)
            span = pd.date_range(t0 - pd.DateOffset(years=6), t1, freq="D")
            rec["q_cover"] = round(float(np.isin(span, qd.date.values).mean()), 3)
        if rec["n"] < 100:
            rec["reason"] = "fewer than 100 sample dates with discharge"
        elif rec["years"] < 10:
            rec["reason"] = "shorter than 10 years"
        elif rec["q_cover"] < 0.9:
            rec["reason"] = "discharge on fewer than 90% of days from 6 years before the first sample"
        else:
            rec["selected"] = 1
        out.append(rec)
    O = pd.DataFrame(out)
    cols = ["server", "site", "gauge", "gauge_name", "label", "km", "species", "measurement", "n_all", "n", "years",
            "cens_frac", "q_cover", "selected", "reason"]
    O[cols].to_csv(HERE / "inventory.csv", index=False)
    S = O[O.selected == 1]
    print(f"# {len(O[O.chosen])} gauge x constituent candidates; {len(S)} records pass the rules "
          f"({(S.cens_frac <= 0.4).sum()} with at most 40% non-detects, for the placebo test)")
    print(f"# {S.gauge.nunique()} gauges, councils: " + ", ".join(f"{k} {v}" for k, v in S.server.value_counts().items()))
    print("# records by constituent: " + ", ".join(f"{k} {v}" for k, v in S.species.value_counts().items()))
    print("# excluded: " + "; ".join(f"{k} {v}" for k, v in O[O.chosen & (O.selected == 0)].reason.value_counts().items()))
    print("# measurement names used: " + "; ".join(f"{s}/{sp}: {m}" for (s, sp, m), _ in
                                                   S.groupby(["server", "species", "measurement"])))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
