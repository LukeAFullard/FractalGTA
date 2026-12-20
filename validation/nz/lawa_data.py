"""LAWA North Island records (validation/nz/LAWA_PROTOCOL.md), paired with CAMELS-NZ daily discharge.

Used through validation/usgs/usgs_data.py with FGTA_SITES=lawa, which then takes its site list, sample and
discharge functions from here, so every validation script runs unchanged. Result tables go to validation/nz/lawa/.

Data: "LAWA River Water Quality Monitoring Data_North Island 1of3/2of3/3of3" (28 October 2026; CC BY 4.0, data
sourced from LAWA and LAWA partner agencies), and CAMELS-NZ (Bushra et al. 2025, CC BY 4.0): unzip
CAMELS_NZ_daily_Streamflow.zip and CAMELS_NZ_Catchment_Atrributes.zip into CACHE/camels_nz/.

Usage: python lawa_data.py prep XLSX_DIR CACHE     (one CSV per site and constituent in CACHE/lawa/)
       python lawa_data.py inventory CACHE         (pairing and rules; writes lawa/inventory.csv, prints a summary)
"""
from __future__ import annotations

import csv
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "lawa"
INDICATORS = {                       # constituent -> LAWA indicators in order of preference (the first one a site has)
    "NO3": ["Total oxidised nitrogen", "Nitrate nitrogen"],
    "NH4": ["Ammoniacal nitrogen"],
    "TN": ["Total nitrogen"],
    "TP": ["Total phosphorus"],
    "DRP": ["Dissolved reactive phosphorus"],
    "TURB": ["Turbidity (NTU)"],
    "ECOLI": ["E.coli"],
    "CLAR": ["Clarity (BDISC)"],
}
SPECIES = {k: (k, True) for k in INDICATORS}          # all on a log10 scale
UNITS = {"NO3": "mg/L as N", "NH4": "mg/L as N", "TN": "mg/L as N", "TP": "mg/L as P", "DRP": "mg/L as P",
         "TURB": "NTU", "ECOLI": "per 100 mL", "CLAR": "m"}
WQ0, WQ1, Q0 = "2004-01-01", "2024-03-31", "1990-01-01"
NEAR_KM, NAME_KM = 0.25, 1.5


def _code(ind):
    return re.sub(r"[^A-Za-z0-9]+", "_", ind).strip("_")


def prep(xdir: Path, cache: Path):
    import openpyxl
    d = cache / "lawa"
    d.mkdir(parents=True, exist_ok=True)
    keep = ["Region", "Agency", "Catchment", "LAWASiteID", "SiteID", "CouncilSiteID", "Latitude", "Longitude",
            "Indicator", "SampleDateTime", "Censor_Symbol", "Value", "Units"]
    sites, parts = {}, {}
    for f in sorted(xdir.glob("LAWA River Water Quality Monitoring Data_*.xlsx")):
        ws = openpyxl.load_workbook(f, read_only=True).worksheets[1]
        it = ws.iter_rows(values_only=True)
        hdr = list(next(it))
        ix = [hdr.index(k) for k in keep]
        for r in it:
            v = dict(zip(keep, (r[i] for i in ix)))
            sid = str(v["LAWASiteID"])
            sites.setdefault(sid, {k: v[k] for k in keep[:8]})
            t = v["SampleDateTime"]
            parts.setdefault((sid, v["Indicator"]), []).append(
                (t.isoformat() if hasattr(t, "isoformat") else str(t), v["Censor_Symbol"] or "", v["Value"], v["Units"]))
    for (sid, ind), rows in parts.items():
        pd.DataFrame(rows, columns=["time", "censor", "value", "units"]).to_csv(
            d / f"{sid}__{_code(ind)}.csv", index=False)
    pd.DataFrame(sites.values()).to_csv(d / "sites.csv", index=False)
    print(f"{len(sites)} sites, {len(parts)} site x indicator files")


def _indicator(sid, sp, cache):
    for ind in INDICATORS[sp]:
        if (cache / "lawa" / f"{sid}__{_code(ind)}.csv").exists():
            return ind
    return None


def fetch_samples(key: str, sp: str, start: str, end: str, cache: Path) -> pd.DataFrame:
    """Samples in the column layout of the USGS Samples API, so usgs_data.tidy_samples applies unchanged."""
    cols = ["Activity_StartDate", "Activity_TypeCode", "Result_Measure", "Result_ResultDetectionCondition",
            "DetectionLimit_MeasureA"]
    ind = _indicator(key, sp, cache)
    if ind is None:
        return pd.DataFrame(columns=cols)
    raw = pd.read_csv(cache / "lawa" / f"{key}__{_code(ind)}.csv", dtype=str).fillna("")
    day = raw["time"].str[:10]
    num = pd.to_numeric(raw["value"], errors="coerce")
    lt, gt = raw["censor"].str.strip() == "<", raw["censor"].str.strip() == ">"
    out = pd.DataFrame({"Activity_StartDate": day, "Activity_TypeCode": "Sample",
                        "Result_Measure": num.where(~lt), "Result_ResultDetectionCondition": np.where(lt, "Not Detected", ""),
                        "DetectionLimit_MeasureA": num.where(lt)})
    keep = ~gt & num.notna() & (num > 0) & (day >= start) & (day <= end)
    return out[keep].reset_index(drop=True)[cols]


def fetch_daily_q(gauge: str, start: str, end: str, cache: Path) -> pd.DataFrame:
    f = cache / "camels_nz" / f"daily_flow_station_id_{gauge}.csv"
    try:
        d = pd.read_csv(f)
    except pd.errors.EmptyDataError:                   # some CAMELS-NZ gauges have an empty file
        return pd.DataFrame({"date": pd.to_datetime([]), "q": []})
    d = pd.DataFrame({"date": pd.to_datetime(d["time"]), "q": pd.to_numeric(d["flow"], errors="coerce")})
    d = d[(d.date >= start) & (d.date <= end)].dropna()
    return d[d.q > 0].reset_index(drop=True)


def selected():
    """(key, gauge, label) per LAWA site and the set of (label, species) chosen by the inventory."""
    f = OUT / "inventory.csv"
    if not f.exists():
        return [], set()
    rows = [r for r in csv.DictReader(open(f, encoding="utf-8")) if r["selected"] == "1"]
    return (sorted({(r["site"], r["gauge"], r["label"]) for r in rows}),
            {(r["label"], r["species"]) for r in rows})


def seen(label):
    """True for a record at a gauge already used in the first New Zealand test (inventory.csv): the placebo test
    uses only gauges the method has not seen."""
    global _SEEN
    if "_SEEN" not in globals():
        f = HERE / "inventory.csv"
        _SEEN = {r["gauge"] for r in csv.DictReader(open(f)) if r["selected"] == "1"} if f.exists() else set()
    return label.rsplit("_", 1)[1] in _SEEN


def regions():
    """label -> region, for the selected records."""
    f = OUT / "inventory.csv"
    return {r["label"]: r["region"] for r in csv.DictReader(open(f, encoding="utf-8")) if r["selected"] == "1"}


def _km(a, b, c, d):
    p = math.radians((a + c) / 2)
    return 6371.0 * math.hypot(math.radians(c - a), math.radians(d - b) * math.cos(p))


def _river(name):
    m = re.match(r"[a-z\u0100-\u017f']+", str(name).strip().lower())
    return m.group(0) if m else ""


def inventory(cache: Path):
    sys.path.insert(0, str(HERE.parent / "usgs"))
    import usgs_data as ud
    gauges = []
    with open(cache / "camels_nz" / "1.CAMELS_NZ_Catchment_information.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            gauges.append((r["Station_ID"], r["Station Name"], float(r["Latitude (WGS 84)"]),
                           float(r["Longitude(WGS 84)"])))
    S = pd.read_csv(cache / "lawa" / "sites.csv", dtype=str)
    pairs = []
    for _, s in S.iterrows():
        la, lo = float(s.Latitude), float(s.Longitude)
        g = min(gauges, key=lambda x: _km(la, lo, x[2], x[3]))
        d = _km(la, lo, g[2], g[3])
        if d <= NEAR_KM or (d <= NAME_KM and _river(s.SiteID) and _river(s.SiteID) == _river(g[1])):
            pairs.append((s.LAWASiteID, s.SiteID, s.Region, g[0], g[1], round(d, 3)))
    print(f"# {len(pairs)} LAWA sites paired with {len({p[3] for p in pairs})} CAMELS-NZ gauges")
    rows = []
    for sid, name, region, gid, gname, d in pairs:
        for sp in SPECIES:
            raw = fetch_samples(sid, sp, WQ0, WQ1, cache)
            n = len(ud.tidy_samples(raw)[0]) if len(raw) else 0
            rows.append(dict(site=sid, site_name=name, region=region, gauge=gid, gauge_name=gname, km=d, species=sp,
                             indicator=_indicator(sid, sp, cache) or "", n_all=n))
    R = pd.DataFrame(rows)
    R = R[R.n_all > 0].sort_values(["gauge", "species", "n_all", "site"], ascending=[True, True, False, True])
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
        g, _, _ = ud.tidy_samples(fetch_samples(r.site, r.species, WQ0, WQ1, cache))
        g["date"] = pd.to_datetime(g["date"])
        qd = fetch_daily_q(r.gauge, "1972-01-01", WQ1, cache)
        g = g[g.date.isin(set(qd.date))]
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
    # A gauge whose constituents come from different LAWA sites gets one label per site, so that a record is always
    # read from the site chosen for it (the label must identify the site, not only the gauge).
    multi = O[O.chosen].groupby("gauge").site.nunique()
    for gid in multi[multi > 1].index:
        m = O.gauge == gid
        O.loc[m, "label"] = [re.sub(r"[^A-Za-z0-9]+", "", gn.title())[:16] + re.sub(r"[^A-Za-z0-9]+", "", st) + "_" + gid
                             for gn, st in zip(O.loc[m, "gauge_name"], O.loc[m, "site"])]
    OUT.mkdir(exist_ok=True)
    cols = ["region", "site", "site_name", "gauge", "gauge_name", "label", "km", "species", "indicator", "n_all", "n",
            "years", "cens_frac", "q_cover", "selected", "reason"]
    O[cols].to_csv(OUT / "inventory.csv", index=False)
    P = O[O.selected == 1]
    print(f"# {int(O.chosen.sum())} gauge x constituent candidates; {len(P)} records pass the rules "
          f"({int((P.cens_frac <= 0.4).sum())} with at most 40% non-detects)")
    print("# excluded: " + "; ".join(f"{k} {v}" for k, v in O[O.chosen & (O.selected == 0)].reason.value_counts().items()))
    print("# records by constituent: " + ", ".join(f"{k} {v}" for k, v in P.species.value_counts().items()))
    print("# indicators used: " + ", ".join(f"{k} {v}" for k, v in P.indicator.value_counts().items()))
    print("\n# by region: gauges, records")
    for reg, D in P.groupby("region"):
        print(f"  {reg:20s} {D.gauge.nunique():3d} {len(D):4d}")


if __name__ == "__main__":
    if sys.argv[1] == "prep":
        prep(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        inventory(Path(sys.argv[2]))
