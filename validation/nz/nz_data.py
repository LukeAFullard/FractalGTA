"""New Zealand data (validation/nz/PROTOCOL.md): council water-quality samples from Hilltop servers, paired with
CAMELS-NZ daily discharge.

Used through validation/usgs/usgs_data.py with FGTA_SITES=nz, which then takes its site list, sample and discharge
functions from here; every validation script runs unchanged. The pairing and record selection are made by
`inventory.py` (this folder) and read from inventory.csv.

CAMELS-NZ (Bushra et al. 2025, CC BY 4.0, doi:10.26021/canterburynz.28827644): unzip CAMELS_NZ_daily_Streamflow.zip
into CACHE/camels_nz/ (files daily_flow_station_id_<id>.csv, columns time, flow in m3/s).
"""
from __future__ import annotations

import csv
import re
import urllib.parse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SERVERS = {
    "nrc": "https://hilltop.nrc.govt.nz/WaterQuality.hts",
    "trc": "https://extranet.trc.govt.nz/getdata/LAWA_WQ.hts",
    "gw": "https://hilltop.gw.govt.nz/WaterQuality.hts",
    "tdc": "https://envdata.tasman.govt.nz/data.hts",
    "mdc": "https://hydro.marlborough.govt.nz/mdcwq.hts",
    "ecan": "http://wateruse.ecan.govt.nz/WQAll.hts",
}
# Measurement names, in order of preference, chosen from the servers' measurement lists before any value was fetched.
# Only discrete samples (Hilltop data type WQData) are used.
MEASUREMENTS = {
    "NO3": ["Nitrite-Nitrate Nitrogen", "Nitrate-N Nitrite-N", "Nitrate Nitrogen", "Nitrate - Nitrogen"],
    "NH4": ["Ammoniacal Nitrogen", "Ammonia - Nitrogen"],
    "TP": ["Total Phosphorus"],
    "SRP": ["Dissolved Reactive Phosphorus"],
    "TURB": ["Turbidity (Lab)", "Turbidity"],
    "DO": ["Dissolved Oxygen (Field)", "Dissolved Oxygen Concentration", "Dissolved Oxygen"],
}
SPECIES = {"NO3": ("NO3", True), "NH4": ("NH4", True), "TP": ("TP", True), "SRP": ("SRP", True),
           "TURB": ("TURB", True), "DO": ("DO", False)}
WQ0, WQ1, Q0 = "1995-01-01", "2024-12-31", "1985-01-01"


def _get(url):
    import usgs_data as ud            # the shared GET with retries
    return ud._get(url)


def measurement_list(server, site, cache):
    f = cache / "nz_mlists" / f"{server}__{urllib.parse.quote(site, safe='')}.xml"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        q = urllib.parse.urlencode({"Service": "Hilltop", "Request": "MeasurementList", "Site": site},
                                   quote_via=urllib.parse.quote)
        f.write_bytes(_get(SERVERS[server] + "?" + q))
    return f.read_text(errors="ignore")


def wq_measurement(server, site, sp, cache):
    """The measurement used for constituent sp at this site: the first preferred name held as discrete samples."""
    s = measurement_list(server, site, cache)
    held = set()
    for ds in re.finditer(r'<DataSource Name="[^"]*"[^>]*>(.*?)</DataSource>', s, re.S):
        if "<DataType>WQData</DataType>" in ds.group(1):
            held.update(re.findall(r'<Measurement Name="([^"]*)"', ds.group(1)))
    for nm in MEASUREMENTS[sp]:
        if nm in held:
            return nm
    return None


def fetch_samples(key: str, sp: str, start: str, end: str, cache: Path) -> pd.DataFrame:
    """Samples in the column layout of the USGS Samples API, so usgs_data.tidy_samples applies unchanged."""
    server, site = key.split("|", 1)
    cols = ["Activity_StartDate", "Activity_TypeCode", "Result_Measure", "Result_ResultDetectionCondition",
            "DetectionLimit_MeasureA"]
    f = cache / "nz_wq" / f"{server}__{urllib.parse.quote(site, safe='')}__{sp}.csv"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        nm = wq_measurement(server, site, sp, cache)
        rows = []
        if nm:
            q = urllib.parse.urlencode({"Service": "Hilltop", "Request": "GetData", "Site": site, "Measurement": nm,
                                        "From": start, "To": end}, quote_via=urllib.parse.quote)
            txt = _get(SERVERS[server] + "?" + q).decode(errors="ignore")
            for m in re.finditer(r"<E><T>([^<]+)</T><(?:Value|I1)>([^<]*)</(?:Value|I1)>", txt):
                rows.append((m.group(1), m.group(2).replace("&lt;", "<").replace("&gt;", ">").strip()))
        pd.DataFrame(rows, columns=["time", "value"]).to_csv(f, index=False)
    raw = pd.read_csv(f, dtype=str).fillna("")
    v = raw["value"].str.strip()
    lt, gt = v.str.startswith("<"), v.str.startswith(">")
    num = pd.to_numeric(v.str.lstrip("<>").str.strip(), errors="coerce")
    out = pd.DataFrame({"Activity_StartDate": raw["time"].str[:10], "Activity_TypeCode": "Sample",
                        "Result_Measure": num.where(~lt), "Result_ResultDetectionCondition": np.where(lt, "Not Detected", ""),
                        "DetectionLimit_MeasureA": num.where(lt)})
    return out[~gt & num.notna()].reset_index(drop=True)[cols]


def fetch_daily_q(gauge: str, start: str, end: str, cache: Path) -> pd.DataFrame:
    f = cache / "camels_nz" / f"daily_flow_station_id_{gauge}.csv"
    d = pd.read_csv(f)
    d = pd.DataFrame({"date": pd.to_datetime(d["time"]), "q": pd.to_numeric(d["flow"], errors="coerce")})
    d = d[(d.date >= start) & (d.date <= end)].dropna()
    return d[d.q > 0].reset_index(drop=True)


def selected():
    """(key, gauge, label) per council site and the set of (label, species) chosen by inventory.py."""
    f = HERE / "inventory.csv"
    if not f.exists():
        return [], set()
    rows = [r for r in csv.DictReader(open(f)) if r["selected"] == "1"]
    sites = sorted({(r["server"] + "|" + r["site"], r["gauge"], r["label"]) for r in rows})
    return sites, {(r["label"], r["species"]) for r in rows}
