"""Download and tidy USGS discrete water-quality samples (Samples API) and daily discharge (NWIS dv).

Keeps, per sample date: median of routine values, censoring flag and detection limit, whether the
sample was storm-targeted (Activity_HydrologicEvent == 'Storm' etc.), and field-replicate pairs for
an optional QA nugget anchor. Requires pandas.
"""

from __future__ import annotations

import io
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

SAMPLES_URL = "https://api.waterdata.usgs.gov/samples-data/results/fullphyschem"
NWIS_DV_URL = "https://waterservices.usgs.gov/nwis/dv/"
STORM_EVENTS = {"Storm", "Hurricane", "Flood", "Spring breakup", "Snowmelt"}


def _get(url: str, timeout: int = 300) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "fgta-wq-research/0.1"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def fetch_samples(site: str, pcode: str, start: str, end: str, cache: Path) -> pd.DataFrame:
    cache.mkdir(parents=True, exist_ok=True)
    f = cache / f"wq_{site}_{pcode}_{start}_{end}.csv.gz"
    if f.exists():
        return pd.read_csv(f, low_memory=False)
    q = dict(mimeType="text/csv", monitoringLocationIdentifier=f"USGS-{site}", usgsPCode=pcode,
             activityStartDateLower=start, activityStartDateUpper=end)
    raw = pd.read_csv(io.BytesIO(_get(SAMPLES_URL + "?" + urllib.parse.urlencode(q))), low_memory=False)
    keep = ["Activity_StartDate", "Activity_TypeCode", "Activity_HydrologicEvent", "Activity_HydrologicCondition",
            "Result_Measure", "Result_ResultDetectionCondition", "DetectionLimit_MeasureA", "Result_MeasureUnit"]
    raw = raw[[c for c in keep if c in raw.columns]].copy()
    raw.to_csv(f, index=False)
    return raw


def tidy_samples(raw: pd.DataFrame) -> tuple[pd.DataFrame, float | None, int]:
    """Return (daily table, replicate log10 variance or None, number of replicate pairs)."""
    d = raw.copy()
    d["date"] = pd.to_datetime(d["Activity_StartDate"], errors="coerce").dt.normalize()
    val = pd.to_numeric(d["Result_Measure"], errors="coerce")
    dl = pd.to_numeric(d.get("DetectionLimit_MeasureA"), errors="coerce")
    cens = d["Result_ResultDetectionCondition"].astype(str).str.contains("Not Detected|Below|less than", case=False, na=False)
    d["censored"] = cens
    d["value"] = np.where(cens, dl.where(dl > 0, val), val)
    d = d.dropna(subset=["date", "value"])
    d = d[d["value"] > 0]
    typ = d["Activity_TypeCode"].astype(str)
    routine = typ.str.startswith("Sample")
    rep = typ.str.contains("Replicate", case=False)
    # replicate pairs: replicate value vs routine value on the same date (uncensored only)
    r_day = d[routine & ~d.censored].groupby("date")["value"].median()
    q_day = d[rep & ~d.censored].groupby("date")["value"].median()
    both = r_day.to_frame("r").join(q_day.to_frame("q"), how="inner")
    rep_var = None
    if len(both) >= 5:
        diff = np.log10(both["r"]) - np.log10(both["q"])
        rep_var = float(np.mean(diff ** 2) / 2.0)          # per-sample variance from pair differences
    ev = d["Activity_HydrologicEvent"].astype(str) if "Activity_HydrologicEvent" in d else pd.Series("", index=d.index)
    d["storm"] = ev.isin(STORM_EVENTS)
    g = d[routine].groupby("date").agg(value=("value", "median"), censored=("censored", "max"), storm=("storm", "max"))
    return g.reset_index(), rep_var, len(both)


def fetch_daily_q(site: str, start: str, end: str, cache: Path) -> pd.DataFrame:
    cache.mkdir(parents=True, exist_ok=True)
    f = cache / f"dv_{site}_{start}_{end}.csv.gz"
    if f.exists():
        return pd.read_csv(f, low_memory=False)
    q = dict(format="rdb", sites=site, parameterCd="00060", statCd="00003", startDT=start, endDT=end)
    txt = _get(NWIS_DV_URL + "?" + urllib.parse.urlencode(q)).decode()
    raw = pd.read_csv(io.StringIO(txt), sep="\t", comment="#", low_memory=False).iloc[1:]
    col = [c for c in raw.columns if c.endswith("00060_00003")][0]
    out = pd.DataFrame({"date": pd.to_datetime(raw["datetime"]), "q": pd.to_numeric(raw[col], errors="coerce")})
    out = out.dropna()
    out = out[out.q > 0].reset_index(drop=True)
    out.to_csv(f, index=False)
    return out
