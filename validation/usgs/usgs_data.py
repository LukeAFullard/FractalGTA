"""USGS data for the real-river validation: download and tidy discrete water-quality samples (Samples API) and
daily discharge (NWIS), and the list of sites and constituents used throughout.

Per sample date the tidy table keeps: the median of routine values, the censoring flag and reporting limit, whether
the sample was storm-targeted (Activity_HydrologicEvent 'Storm' etc.), and field-replicate pairs (their log10
variance can anchor the measurement-noise estimate). Downloads are cached as compressed CSV.

The 10 sites (9 Chesapeake Bay tributaries and the Kansas River) and 8 constituents give 77 records with at least
100 samples and at most 40% censored values (78 at most 60% censored, as used by site_reports.py).
"""

from __future__ import annotations

import io
import os
import http.client
import urllib.parse
import urllib.request
from pathlib import Path

import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baselines import tobit_impute  # noqa: E402

SAMPLES_URL = "https://api.waterdata.usgs.gov/samples-data/results/fullphyschem"
NWIS_DV_URL = "https://waterservices.usgs.gov/nwis/dv/"
STORM_EVENTS = {"Storm", "Hurricane", "Flood", "Spring breakup", "Snowmelt"}


def _get(url: str, timeout: int = 300, tries: int = 6) -> bytes:
    """GET with retries (connection resets, responses cut off part-way, and HTTP 429/5xx), waiting 5, 10, 20, ... s."""
    import time
    import urllib.error
    req = urllib.request.Request(url, headers={"User-Agent": "fgta-wq-research/0.1"})
    for k in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code != 429 and e.code < 500 or k == tries - 1:
                raise
        except (urllib.error.URLError, ConnectionError, TimeoutError, http.client.IncompleteRead):
            if k == tries - 1:
                raise
        time.sleep(5 * 2 ** k)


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


# ----------------------------------------------------------------------------- the sites and constituents
# (water-quality site, discharge site, name). Potomac water quality is sampled at Chain Bridge (01646580), discharge
# is gauged at Little Falls (01646500).
SITES = [
    ("01491000", "01491000", "Choptank"), ("01578310", "01578310", "Susquehanna"),
    ("01594440", "01594440", "Patuxent"), ("01646580", "01646500", "Potomac"),
    ("01668000", "01668000", "Rappahannock"), ("01673000", "01673000", "Pamunkey"),
    ("01674500", "01674500", "Mattaponi"), ("02035000", "02035000", "James"),
    ("02041650", "02041650", "Appomattox"), ("06892350", "06892350", "Kansas"),
]
# Out-of-sample sites (validation/holdout/PROTOCOL.md), never used to choose the method or its defaults. Select them
# with the environment variable FGTA_SITES=holdout; result tables then go to validation/holdout/ (ROWS).
HOLDOUT_SITES = [
    ("01100000", "01100000", "Merrimack"), ("01184000", "01184000", "Connecticut"),
    ("01357500", "01357500", "Mohawk"), ("01463500", "01463500", "Delaware"),
    ("02089500", "02089500", "Neuse"), ("02198500", "02198500", "Savannah"),
    ("02320500", "02320500", "Suwannee"), ("02358000", "02358000", "Apalachicola"),
    ("03378500", "03378500", "Wabash"), ("03612600", "03612600", "Ohio"),
    ("04193500", "04193500", "Maumee"), ("05082500", "05082500", "RedNorth"),
    ("05330000", "05330000", "Minnesota"), ("05420500", "05420500", "MississippiClinton"),
    ("05586100", "05586100", "Illinois"), ("06329500", "06329500", "Yellowstone"),
    ("06610000", "06610000", "MissouriOmaha"), ("06934500", "06934500", "MissouriHermann"),
    ("07022000", "07022000", "MississippiThebes"), ("08116650", "08116650", "Brazos"),
    ("08313000", "08313000", "RioGrande"), ("09380000", "09380000", "Colorado"),
    ("11303500", "11303500", "SanJoaquin"), ("11447650", "11447650", "Sacramento"),
    ("12472800", "12472800", "Columbia"),
]
HOLDOUT = os.environ.get("FGTA_SITES", "") == "holdout"
if HOLDOUT:
    SITES = HOLDOUT_SITES
ROWS = Path(__file__).resolve().parents[1] / ("holdout" if HOLDOUT else "usgs")
# Out-of-sample records left out by length alone, before any result for them was seen (holdout/RESULTS.md): memory
# grows with the square of the number of sample dates.
HOLDOUT_LEFT_OUT = {("RioGrande", "SSC"): ("placebo", "injected"), ("SanJoaquin", "SSC"): ("placebo", "injected"),
                    ("Mohawk", "SSC"): ("injected",)}


def left_out(lab, sp, test):
    if NZ:
        return (lab, sp) not in NZ_SELECTED or (test == "placebo" and hasattr(_nz, "seen") and _nz.seen(lab))
    return HOLDOUT and test in HOLDOUT_LEFT_OUT.get((lab, sp), ())
# name: (USGS parameter code, analysed on a log10 scale)
SPECIES = {"NO3": ("00631", True), "NH4": ("00608", True), "TP": ("00665", True), "SRP": ("00671", True),
           "SSC": ("80154", True), "TURB": ("63680", True), "DO": ("00300", False), "DOC": ("00681", True)}
WQ0, WQ1, Q0 = "1995-01-01", "2025-12-31", "1985-01-01"     # samples from 1995; discharge from 1985 (10-yr lead-in)
EPOCH = pd.Timestamp("1970-01-01")


def load_series(wq_site, q_site, sp, cache):
    """One record as used by the placebo, trend-design, C-Q drift, regional and WRTDS comparisons. Returns None unless
    N >= 100 and at most 40% of values are censored; else (samples table, t days, y (log10 unless DO), flow
    features, replicate log10 variance, number of replicate pairs). Non-detects are imputed by an independent-errors
    Tobit conditional mean (site_reports.py instead passes them to the censoring-aware tests)."""
    import warnings

    import fgta_wq as fw
    from fgta_wq.design import harmonics, trend_column

    pcode, use_log = SPECIES[sp]
    raw = fetch_samples(wq_site, pcode, WQ0, WQ1, cache)
    if len(raw) == 0:
        return None
    g, rep_var, n_rep = tidy_samples(raw)
    if len(g) < 100 or g.censored.mean() > 0.4:
        return None
    qd = fetch_daily_q(q_site, Q0, WQ1, cache)
    qd["date"] = pd.to_datetime(qd["date"])
    qday = ((qd["date"] - EPOCH).dt.days).to_numpy()
    g["date"] = pd.to_datetime(g["date"])
    g = g[(g.date >= qd.date.min()) & (g.date <= qd.date.max())].reset_index(drop=True)
    t = ((g["date"] - EPOCH).dt.days).to_numpy().astype(float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        feats = fw.flow_features(qday, qd["q"].to_numpy(), t.astype(int), taus=(90.0, 1095.0))
    y = np.log10(g["value"].to_numpy()) if use_log else g["value"].to_numpy().astype(float)
    if g.censored.any():
        X = np.column_stack([np.ones(t.size), harmonics(t, 2), feats["flow"][:, :1], trend_column(t)])
        y = tobit_impute(y, g.censored.to_numpy(), X)
    return g, t, y, feats, rep_var, n_rep


# New Zealand records (validation/nz/PROTOCOL.md): FGTA_SITES=nz takes the site list, constituents and the sample and
# discharge functions from validation/nz/nz_data.py; result tables then go to validation/nz/.
# FGTA_SITES=lawa does the same for the LAWA North Island records (validation/nz/LAWA_PROTOCOL.md, lawa_data.py),
# with result tables in validation/nz/lawa/.
NZ = os.environ.get("FGTA_SITES", "") in ("nz", "lawa")
NZ_SELECTED = set()
if NZ:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nz"))
    if os.environ["FGTA_SITES"] == "lawa":
        import lawa_data as _nz  # noqa: E402
    else:
        import nz_data as _nz  # noqa: E402

    SITES, NZ_SELECTED = _nz.selected()
    SPECIES = _nz.SPECIES
    WQ0, WQ1, Q0 = _nz.WQ0, _nz.WQ1, _nz.Q0
    fetch_samples, fetch_daily_q = _nz.fetch_samples, _nz.fetch_daily_q
    ROWS = Path(__file__).resolve().parents[1] / "nz" / ("lawa" if os.environ["FGTA_SITES"] == "lawa" else "")


# Smoke tests of the validation notebooks only (validation/notebooks): FGTA_SITES_ONLY, a regular expression, keeps the
# sites whose label matches it. Unset (as in every documented run), it changes nothing.
if os.environ.get("FGTA_SITES_ONLY"):
    import re
    SITES = [s for s in SITES if re.fullmatch(os.environ["FGTA_SITES_ONLY"], s[2])]
