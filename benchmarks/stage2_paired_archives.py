"""Stage 2.1c: Paired Control–Impact Catchments, NZ LAWA / Hilltop, & High-Frequency Archives.

Pure NumPy / SciPy / stdlib module (zero hard `pandas` dependency; seamlessly accepts
`pandas.DataFrame`, `list[dict]`, CSV/TSV/ZIP paths, or raw XML/CSV text).

Implements §4 item 4 and §4.0 (A7) empirical benchmarks from `docs/fgta_end_to_end_plan_v5.md`:
  1. **New Zealand LAWA (`https://www.lawa.org.nz/download-data`)**:
     - Schema-resilient parser for official LAWA River Water Quality downloads (2004–2025)
       with transparent left-censoring audit (`stage2_eligible` vs `stage3_tobit_candidate`).
     - Automatic discovery of paired control–impact catchments (Native/Forest vs
       Pasture/Urban in same region/catchment) and same-site geogenic-vs-nutrient pairs.
     - Official LAWA State & Trend parser for side-by-side FGTA vs Seasonal Kendall
       comparison.
     - HTML link scraper for `lawa.org.nz/download-data` (auto-converting Google Sheets
       links to direct export URLs).
  2. **NZ Regional Council Live Public Hilltop REST Client** (zero-auth XML):
     - Pure-stdlib parser & fetcher for Greater Wellington (`hilltop.gw.govt.nz/Data.hts`),
       Otago (`gisdata.orc.govt.nz/hilltop/Global.hts`), Hawke's Bay, and Marlborough
       Hilltop servers — fetching BOTH water quality (with `<` censoring audit) AND
       matched continuous daily discharge for Stage 1 A16 flow adjustment.
  3. **Plynlimon Research Catchments (Wales, UKCEH EIDC — OGL) + UK NRFA Flow**:
     - **Strictly separate** loaders for the 20-yr weekly archive (`44095e17-...`) and
       the 22-month 7-hourly high-frequency archive (`551a10ae-...`) — never concatenated.
     - Seasonally modulated diurnal harmonic nuisance builder (`diurnal_modulated_covariates`)
       with automatic QR rank pruning for 7-hourly / sub-daily data.
     - Official UK NRFA `nrfa-csv` daily discharge parser & zero-auth fetcher
       (`54091`, `54092`, `54097`, `54022`).
  4. **Swiss Pre-Alps Daily Paired-Catchment Archive** (Knapp et al. 2024, *Sci. Data*):
     - Zero-auth Figshare REST API discovery + parser for Erlenbach, Vogelbach, and Alp
       daily major ions + discharge.
  5. **Unified Stage 2.1c Evaluator & Cross-Scale Transfer Audit**:
     - Runs A7 band-by-band coherence (weekly/monthly, daily, or 7-hourly sub-daily bands)
       + Stage 1 A16 vs Stage 2 Pairwise (`S2-P`) + leakage-free 70/30 Universal Kriging
       CRPS/RMSE, plus `compare_highfreq_vs_lowfreq_transfer` to map where high-to-low
       frequency transfer succeeds (conservative tracers) vs breaks down (reactive solutes).
"""

from __future__ import annotations

import csv
import datetime as dt_mod
import io
import json
import math
import re
import ssl
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

import fgta_stage1 as fg1
from benchmarks import a7_coherence as a7
from benchmarks import stage2_validation as s2v


# ---------------------------------------------------------------------------
# Band definitions & canonical domain tables
# ---------------------------------------------------------------------------

MONTHLY_WEEKLY_BANDS: tuple[tuple[str, float, float], ...] = a7.DEFAULT_COHERENCE_BANDS

DAILY_COHERENCE_BANDS: tuple[tuple[str, float, float], ...] = (
    ("storm_3_14d", 3.0, 14.0),
    ("submonthly_14_60d", 14.0, 60.0),
    ("seasonal_60_240d", 60.0, 240.0),
    ("annual_240_550d", 240.0, 550.0),
    ("interannual_1.5_4yr", 550.0, 1461.0),
)

HIGHFREQ_7H_BANDS: tuple[tuple[str, float, float], ...] = (
    ("diurnal_synoptic_0.75_2.5d", 0.75, 2.5),
    ("storm_2.5_14d", 2.5, 14.0),
    ("submonthly_14_60d", 14.0, 60.0),
    ("seasonal_60_240d", 60.0, 240.0),
    ("annual_240_550d", 240.0, 550.0),
)

CONSERVATIVE_SOLUTES: frozenset[str] = frozenset({"CL", "SC", "EC", "CA", "MG", "NA", "SI", "SR", "BA"})
REACTIVE_SOLUTES: frozenset[str] = frozenset(
    {"NO3", "NNN", "TN", "NH4", "DRP", "TP", "SO4", "DOC", "ALK", "TURB", "CLAR"}
)
LINEAR_ANALYTES: frozenset[str] = frozenset({"PH", "TEMP", "DO", "D18O", "D2H"})

LAWA_INDICATOR_ALIASES: dict[str, str] = {
    "TON": "NNN",
    "NNN": "NNN",
    "NO3N": "NNN",
    "NO3-N": "NNN",
    "NO3": "NNN",
    "NITRATE": "NNN",
    "NITRATE-NITROGEN": "NNN",
    "NITRATE NITROGEN": "NNN",
    "NITRATE + NITRITE NITROGEN": "NNN",
    "NITRITE/NITRATE NITROGEN": "NNN",
    "TOTAL OXIDISED NITROGEN": "NNN",
    "TN": "TN",
    "TOTAL NITROGEN": "TN",
    "NH4": "NH4",
    "NH4N": "NH4",
    "NH4-N": "NH4",
    "AMMONIACAL NITROGEN": "NH4",
    "DRP": "DRP",
    "DISSOLVED REACTIVE PHOSPHORUS": "DRP",
    "TP": "TP",
    "TOTAL PHOSPHORUS": "TP",
    "EC": "EC",
    "SC": "EC",
    "COND": "EC",
    "CONDUCTIVITY": "EC",
    "ELECTRICAL CONDUCTIVITY": "EC",
    "ELECTRICAL CONDUCTIVITY (FIELD)": "EC",
    "ELECTRICAL CONDUCTIVITY (LAB)": "EC",
    "SPECIFIC CONDUCTANCE": "EC",
    "TURB": "TURB",
    "TURBIDITY": "TURB",
    "TURBIDITY (LAB)": "TURB",
    "TURBIDITY (FIELD)": "TURB",
    "BDISC": "CLAR",
    "CLAR": "CLAR",
    "CLARITY": "CLAR",
    "BLACK DISC": "CLAR",
    "VISUAL CLARITY": "CLAR",
    "TEMP": "TEMP",
    "TEMPERATURE": "TEMP",
    "WATER TEMPERATURE": "TEMP",
    "WATER TEMPERATURE (FIELD)": "TEMP",
    "PH": "PH",
    "PH (FIELD)": "PH",
    "PH (LAB)": "PH",
    "DO": "DO",
    "DISSOLVED OXYGEN": "DO",
    "ECOLI": "ECOLI",
    "E.COLI": "ECOLI",
    "E. COLI": "ECOLI",
    "ESCHERICHIA COLI": "ECOLI",
    "CL": "CL",
    "CHLORIDE": "CL",
    "SO4": "SO4",
    "SULPHATE": "SO4",
    "SULFATE": "SO4",
    "CA": "CA",
    "CALCIUM": "CA",
    "MG": "MG",
    "MAGNESIUM": "MG",
    "NA": "NA",
    "SODIUM": "NA",
    "K": "K",
    "POTASSIUM": "K",
    "DOC": "DOC",
    "DISSOLVED ORGANIC CARBON": "DOC",
    "ALK": "ALK",
    "ALKALINITY": "ALK",
    "SI": "SI",
    "SILICA": "SI",
}

PLYNLIMON_EIDC_UUIDS: dict[str, str] = {
    "weekly": "44095e17-43b0-45d4-a781-aab4f72da025",
    "7hourly": "551a10ae-b8ed-4ebd-ab38-033dd597a374",
}

PLYNLIMON_NRFA_STATIONS: dict[str, str] = {
    "Lower Hafren": "54091",
    "Upper Hafren": "54091",
    "Lower Hore": "54092",
    "Upper Hore": "54097",
    "Plynlimon Flume": "54022",
}

NZ_HILLTOP_SERVERS: dict[str, dict[str, Any]] = {
    "gwrc": {
        "name": "Greater Wellington Regional Council",
        "urls": [
            "https://hilltop.gw.govt.nz/Data.hts",
            "http://hilltop.gw.govt.nz/data.hts",
        ],
        "curated_pairs": [
            {
                "pair_id": "gwrc_hutt_kaitoke_vs_boulcott",
                "river": "Hutt River",
                "control_keywords": ["Hutt River at Kaitoke", "Kaitoke"],
                "impact_keywords": ["Hutt River at Boulcott", "Hutt River at Silverstream", "Boulcott"],
                "flow_keywords": ["Hutt River at Kaitoke", "Hutt River at Birchville", "Hutt River at Taita Gorge"],
            },
            {
                "pair_id": "gwrc_wainuiomata_manuka_vs_leonard",
                "river": "Wainuiomata River",
                "control_keywords": ["Wainuiomata River at Manuka Track", "Manuka Track"],
                "impact_keywords": ["Wainuiomata River at Leonard Wood Park", "Wainuiomata River u/s of White Bridge", "Leonard Wood"],
                "flow_keywords": ["Wainuiomata River at Manuka Track", "Wainuiomata River at Leonard Wood Park"],
            },
            {
                "pair_id": "gwrc_ruamahanga_mtbruce_vs_waihenga",
                "river": "Ruamahanga River",
                "control_keywords": ["Ruamahanga River at Mt Bruce", "Mt Bruce"],
                "impact_keywords": ["Ruamahanga River at Waihenga", "Ruamahanga River at Gladstone", "Waihenga"],
                "flow_keywords": ["Ruamahanga River at Wardells", "Ruamahanga River at Waihenga"],
            },
        ],
    },
    "orc": {
        "name": "Otago Regional Council",
        "urls": [
            "http://gisdata.orc.govt.nz/hilltop/WaterQuality.hts",
            "http://gisdata.orc.govt.nz/hilltop/Global.hts",
            "https://gisdata.orc.govt.nz/hilltop/Global.hts",
        ],
        "curated_pairs": [
            {
                "pair_id": "orc_taieri_stonehenge_vs_outram",
                "river": "Taieri River",
                "control_keywords": ["Taieri at Stonehenge", "Taieri at Linnburn", "Taieri at Canadian Flat", "Taieri at Waipiata"],
                "impact_keywords": ["Taieri at Outram", "Taieri at Allanton", "Taieri at Sutton"],
                "flow_keywords": ["Taieri at Outram", "Taieri at Sutton", "Taieri at Tiroiti"],
            },
        ],
    },
    "ecan": {
        "name": "Environment Canterbury (ECan)",
        "urls": [
            "https://data.ecan.govt.nz/WQAll.hts",
            "http://data.ecan.govt.nz/WQAll.hts",
        ],
        "flow_urls": [
            "https://data.ecan.govt.nz/FlowAll.hts",
            "http://data.ecan.govt.nz/FlowAll.hts",
        ],
        "curated_pairs": [
            {
                "pair_id": "ecan_selwyn_whitecliffs_vs_coesford",
                "river": "Selwyn River",
                "control_keywords": ["Selwyn River at Whitecliffs", "Whitecliffs"],
                "impact_keywords": ["Selwyn River at Coes Ford", "Coes Ford"],
                "flow_keywords": ["Selwyn River at Whitecliffs", "Selwyn River at Coes Ford"],
            },
            {
                "pair_id": "ecan_ashburton_gorge_vs_sh1",
                "river": "Ashburton River",
                "control_keywords": ["Ashburton River at Mt Somers", "Ashburton River South Branch", "Mt Somers"],
                "impact_keywords": ["Ashburton River at SH1", "Ashburton River at State Highway 1"],
                "flow_keywords": ["Ashburton River at SH1", "Ashburton River at Mt Somers"],
            },
            {
                "pair_id": "ecan_hurunui_mandamus_vs_sh1",
                "river": "Hurunui River",
                "control_keywords": ["Hurunui River at Mandamus", "Mandamus"],
                "impact_keywords": ["Hurunui River at SH1", "Hurunui River at State Highway 1"],
                "flow_keywords": ["Hurunui River at Mandamus", "Hurunui River at SH1"],
            },
        ],
    },
    "hbrc": {
        "name": "Hawke's Bay Regional Council",
        "urls": [
            "https://data.hbrc.govt.nz/Envirodata/EMAR.hts",
            "http://data.hbrc.govt.nz/Envirodata/EMAR.hts",
        ],
        "curated_pairs": [
            {
                "pair_id": "hbrc_tukituki_sh50_vs_redbridge",
                "river": "Tukituki River",
                "control_keywords": ["Tukituki River at SH50", "Tukituki River at Shag Rock", "SH50"],
                "impact_keywords": ["Tukituki River at Red Bridge", "Red Bridge"],
                "flow_keywords": ["Tukituki River at Red Bridge", "Tukituki River at Tapairu"],
            },
        ],
    },
    "horizons": {
        "name": "Horizons Regional Council",
        "urls": [
            "https://hilltopserver.horizons.govt.nz/data.hts",
            "http://hilltopserver.horizons.govt.nz/data.hts",
        ],
        "curated_pairs": [
            {
                "pair_id": "hrc_manawatu_weber_vs_teachers",
                "river": "Manawatu River",
                "control_keywords": ["Manawatu at Weber", "Manawatu at Upper Gorge", "Pohangina at Mais"],
                "impact_keywords": ["Manawatu at Teachers College", "Manawatu at Hopelands", "Teachers College"],
                "flow_keywords": ["Manawatu at Teachers College", "Manawatu at Upper Gorge"],
            },
        ],
    },
}

_EPOCH = dt_mod.datetime(1970, 1, 1)


# ---------------------------------------------------------------------------
# Internal helpers (timestamps, tables, numeric & censoring parsing)
# ---------------------------------------------------------------------------


def parse_timestamp_to_days(value: Any, *, dayfirst: bool = False) -> float:
    """Parse ISO-8601, day-first UK/NZ, or datetime objects into fractional days since 1970-01-01."""
    if value is None:
        return float("nan")
    if isinstance(value, (int, float, np.floating)):
        v = float(value)
        return v if math.isfinite(v) else float("nan")
    if hasattr(value, "to_pydatetime"):
        value = value.to_pydatetime()
    if isinstance(value, dt_mod.datetime):
        if value.tzinfo is not None:
            value = value.astimezone(dt_mod.timezone.utc).replace(tzinfo=None)
        return (value - _EPOCH).total_seconds() / 86400.0
    if isinstance(value, dt_mod.date):
        return (dt_mod.datetime(value.year, value.month, value.day) - _EPOCH).total_seconds() / 86400.0

    s = str(value).strip()
    if not s or s.lower() in ("nan", "nat", "none", "na", "null"):
        return float("nan")
    # Strip trailing Z or timezone offset like +12:00 / +00:00
    s_clean = re.sub(r"(Z|[+-]\d{2}:?\d{2})$", "", s).strip()
    # Try fast ISO-8601 first
    try:
        d = dt_mod.datetime.fromisoformat(s_clean)
        return (d - _EPOCH).total_seconds() / 86400.0
    except ValueError:
        pass

    fmts = (
        ("%d/%m/%Y %H:%M:%S", "%d/%m/%Y %H:%M", "%d/%m/%Y", "%d-%m-%Y %H:%M:%S", "%d-%m-%Y %H:%M", "%d-%m-%Y", "%d-%b-%Y %H:%M", "%d-%b-%Y", "%Y/%m/%d %H:%M:%S", "%Y/%m/%d %H:%M", "%Y/%m/%d", "%m/%d/%Y %H:%M", "%m/%d/%Y")
        if dayfirst
        else ("%Y/%m/%d %H:%M:%S", "%Y/%m/%d %H:%M", "%Y/%m/%d", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d", "%d/%m/%Y %H:%M:%S", "%d/%m/%Y %H:%M", "%d/%m/%Y", "%d-%b-%Y %H:%M", "%d-%b-%Y", "%m/%d/%Y %H:%M", "%m/%d/%Y")
    )
    for fmt in fmts:
        try:
            d = dt_mod.datetime.strptime(s_clean, fmt)
            return (d - _EPOCH).total_seconds() / 86400.0
        except ValueError:
            continue
    return float("nan")


def _records_from_table(table: Any) -> tuple[list[str], list[dict[str, Any]]]:
    """Convert a pandas DataFrame, list of dicts, or dict of columns to `(columns, rows)`."""
    if hasattr(table, "to_dict") and hasattr(table, "columns"):
        cols = [str(c) for c in table.columns]
        return cols, list(table.to_dict(orient="records"))
    if isinstance(table, dict):
        cols = [str(k) for k in table.keys()]
        if not cols:
            return [], []
        n = len(next(iter(table.values())))
        rows = [{c: table[c][i] for c in cols} for i in range(n)]
        return cols, rows
    if isinstance(table, list):
        if not table:
            return [], []
        cols = [str(k) for k in table[0].keys()]
        return cols, table
    raise TypeError(f"Unsupported table type: {type(table).__name__}")


def _find_col_name(columns: list[str], candidates: tuple[str, ...]) -> str | None:
    lower_map = {str(c).strip().lower(): str(c) for c in columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    for cand in candidates:
        cl = cand.lower()
        for k, orig in lower_map.items():
            if cl in k:
                return orig
    return None


def _parse_value_and_censor_scalar(raw_val: Any, raw_sym: Any = None) -> tuple[float, bool, bool]:
    cen_l = False
    cen_r = False
    if raw_sym is not None:
        ss = str(raw_sym).strip().lower()
        if ss in ("<", "left", "l", "true", "lt", "<dl", "below"):
            cen_l = True
        elif ss in (">", "right", "r", "gt"):
            cen_r = True

    if raw_val is None:
        return float("nan"), cen_l, cen_r
    if isinstance(raw_val, (int, float, np.floating)):
        v = float(raw_val)
        return (v if math.isfinite(v) else float("nan")), cen_l, cen_r

    txt = str(raw_val).strip()
    if not txt or txt.lower() in ("nan", "none", "na", "null", "nd"):
        return float("nan"), cen_l, cen_r
    if txt.startswith("<"):
        cen_l = True
        txt = txt[1:].strip()
    elif txt.startswith(">"):
        cen_r = True
        txt = txt[1:].strip()
    try:
        v = float(txt)
        return (v if math.isfinite(v) else float("nan")), cen_l, cen_r
    except ValueError:
        return float("nan"), cen_l, cen_r


def _safe_float(val: Any) -> float:
    if val is None:
        return float("nan")
    try:
        v = float(val)
        return v if math.isfinite(v) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


# ---------------------------------------------------------------------------
# 1. Seasonally modulated diurnal covariates & causal flow alignment
# ---------------------------------------------------------------------------


def diurnal_modulated_covariates(
    t_days: np.ndarray,
    *,
    period_annual: float = 365.25,
    diurnal_harmonics: int = 1,
    include_seasonal_modulation: bool = True,
    annual_harmonics: int = 2,
    rank_tol: float = 1e-5,
) -> np.ndarray:
    """Build standardized diurnal & seasonally modulated diurnal nuisance columns.

    Required by Plan §4 item 4 for Plynlimon 7-hourly (and other sub-daily) hydrochemistry
    where summer biological uptake induces seasonally varying diurnal cycles.

    Columns are rank-checked against `[1, annual_harmonics]` via QR projection so that
    if timestamps lack sub-daily phase diversity (e.g., all midnight dates), collinear columns
    are automatically pruned and a safe `(n, k)` matrix (`k >= 0`) is returned.
    """
    t = np.asarray(t_days, dtype=np.float64).ravel()
    n = t.size
    if n == 0:
        return np.empty((0, 0), dtype=np.float64)

    cols: list[np.ndarray] = []
    w_day = 2.0 * np.pi
    w_yr = 2.0 * np.pi / float(period_annual)

    for k in range(1, max(int(diurnal_harmonics), 1) + 1):
        cols.extend([np.cos(k * w_day * t), np.sin(k * w_day * t)])

    if include_seasonal_modulation:
        c_d1 = np.cos(w_day * t)
        s_d1 = np.sin(w_day * t)
        c_y1 = np.cos(w_yr * t)
        s_y1 = np.sin(w_yr * t)
        cols.extend([c_y1 * c_d1, c_y1 * s_d1, s_y1 * c_d1, s_y1 * s_d1])

    raw = np.column_stack(cols)
    base = fg1.build_nuisance_design(t, harmonics=annual_harmonics, period=period_annual)
    Q_acc, _ = np.linalg.qr(base, mode="reduced")

    kept: list[np.ndarray] = []
    for j in range(raw.shape[1]):
        col = raw[:, j].copy()
        sd_raw = float(np.std(col))
        if sd_raw < rank_tol:
            continue
        col = (col - float(np.mean(col))) / sd_raw
        resid = col - Q_acc @ (Q_acc.T @ col)
        norm_ratio = float(np.linalg.norm(resid)) / max(float(np.linalg.norm(col)), 1e-12)
        if norm_ratio >= rank_tol:
            kept.append(col)
            Q_acc = np.column_stack([Q_acc, resid / float(np.linalg.norm(resid))])

    if not kept:
        return np.empty((n, 0), dtype=np.float64)
    return np.column_stack(kept)


def align_flow_covariates(
    t_wq_days: np.ndarray,
    t_q_days: np.ndarray | None,
    q_vals: np.ndarray | None,
    *,
    max_gap_days: float = 3.0,
    nonlinear_degree: int = 2,
    seasonal_interaction: bool = True,
    harmonics: int = 1,
    antecedent_taus: tuple[float, ...] = (7.0, 30.0),
    include_rising_limb: bool = True,
    extra_covariates: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Align continuous discharge to irregular WQ timestamps and build Stage 1 A16 covariates."""
    tw = np.asarray(t_wq_days, dtype=np.float64).ravel()
    n = tw.size
    if t_q_days is None or q_vals is None or len(t_q_days) == 0:
        keep = np.ones(n, dtype=bool)
        if extra_covariates is not None and extra_covariates.shape[1] > 0:
            return keep, np.asarray(extra_covariates, dtype=np.float64)
        return keep, None

    tq = np.asarray(t_q_days, dtype=np.float64).ravel()
    qv = np.asarray(q_vals, dtype=np.float64).ravel()
    valid_q = np.isfinite(tq) & np.isfinite(qv) & (qv > 0.0)
    tq, qv = tq[valid_q], qv[valid_q]
    if tq.size < 10:
        keep = np.ones(n, dtype=bool)
        if extra_covariates is not None and extra_covariates.shape[1] > 0:
            return keep, np.asarray(extra_covariates, dtype=np.float64)
        return keep, None

    order = np.argsort(tq)
    tq, qv = tq[order], qv[order]

    # Strictly causal match: greatest index with tq[idx] <= tw[i]
    idx = np.searchsorted(tq, tw, side="right") - 1
    in_bounds = idx >= 0
    dt_gap = np.full(n, np.inf, dtype=np.float64)
    dt_gap[in_bounds] = tw[in_bounds] - tq[idx[in_bounds]]
    keep = in_bounds & (dt_gap <= float(max_gap_days))

    if int(np.sum(keep)) < 20:
        return keep, None

    tw_k = tw[keep]
    q_matched = qv[idx[keep]]
    flow_cov = fg1.flow_covariates(
        discharge=q_matched,
        times=tw_k,
        log_transform=True,
        seasonal_interaction=seasonal_interaction,
        harmonics=harmonics,
        nonlinear_degree=nonlinear_degree,
        antecedent_taus=antecedent_taus,
        continuous_times=tq,
        continuous_discharge=qv,
        include_rising_limb=include_rising_limb,
    )
    if extra_covariates is not None and extra_covariates.shape[1] > 0:
        ex_k = np.asarray(extra_covariates, dtype=np.float64)[keep]
        cov_all = np.column_stack([flow_cov, ex_k])
    else:
        cov_all = flow_cov
    return keep, cov_all


def select_contiguous_window(
    times: np.ndarray,
    values: np.ndarray,
    covariates: np.ndarray | None = None,
    *,
    max_n: int | None = None,
    prefer: str = "latest",
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Select an unbroken contiguous window of length `<= max_n` without thinning short lags."""
    t = np.asarray(times, dtype=np.float64).ravel()
    y = np.asarray(values, dtype=np.float64).ravel()
    if max_n is None or t.size <= int(max_n):
        return t, y, covariates
    k = int(max_n)
    sl = slice(-k, None) if prefer == "latest" else slice(0, k)
    cov_sub = None if covariates is None else np.asarray(covariates, dtype=np.float64)[sl]
    return t[sl], y[sl], cov_sub


# ---------------------------------------------------------------------------
# 2. New Zealand LAWA ingestion, censoring audit, and paired-catchment finder
# ---------------------------------------------------------------------------


def canonicalize_indicator(raw_name: str) -> str:
    """Map LAWA / NZ council / Plynlimon analyte names onto canonical uppercase codes."""
    s = re.sub(r"\s+", " ", str(raw_name).strip()).upper()
    if s in LAWA_INDICATOR_ALIASES:
        return LAWA_INDICATOR_ALIASES[s]
    s_no_unit = re.sub(r"\s*\([^)]*\)\s*$", "", s).strip()
    if s_no_unit in LAWA_INDICATOR_ALIASES:
        return LAWA_INDICATOR_ALIASES[s_no_unit]
    for pat, code in (
        ("NITRATE", "NNN"),
        ("OXIDISED NITROGEN", "NNN"),
        ("TOTAL NITROGEN", "TN"),
        ("AMMONIA", "NH4"),
        ("REACTIVE PHOSPHORUS", "DRP"),
        ("TOTAL PHOSPHORUS", "TP"),
        ("CONDUCTIV", "EC"),
        ("TURBID", "TURB"),
        ("CLARITY", "CLAR"),
        ("BLACK DISC", "CLAR"),
        ("WATER TEMP", "TEMP"),
        ("CHLORIDE", "CL"),
        ("SULPHATE", "SO4"),
        ("SULFATE", "SO4"),
        ("ORGANIC CARBON", "DOC"),
        ("ALKALIN", "ALK"),
        ("CALCIUM", "CA"),
        ("MAGNESIUM", "MG"),
        ("SODIUM", "NA"),
    ):
        if pat in s:
            return code
    return s_no_unit or s


def _classify_landcover(text: str) -> str:
    s = str(text or "").strip().lower()
    if any(k in s for k in ("native", "indigenous", "forest", "natural", "alpine", "tussock", "upland", "conservation")):
        return "control"
    if any(k in s for k in ("pasture", "pastoral", "rural", "agri", "dairy", "farm", "urban", "exotic", "lowland")):
        return "impact"
    return "unknown"


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(max(0.0, a))))


def scrape_lawa_download_links(html_text: str) -> list[dict[str, str]]:
    """Extract downloadable dataset links (CSV/XLSX/ZIP/Google Sheets) from LAWA download HTML/JSON."""
    links: list[dict[str, str]] = []
    seen: set[str] = set()

    def _add_candidate(href: str, label: str) -> None:
        href = href.replace("\\/", "/").strip()
        if not href or href in seen:
            return
        gs_match = re.search(r"docs\.google\.com/spreadsheets/d/([A-Za-z0-9_-]+)", href)
        gd_match = re.search(r"drive\.google\.com/file/d/([A-Za-z0-9_-]+)", href)
        if gs_match:
            sheet_id = gs_match.group(1)
            export_url = f"https://docs.google.com/spreadsheets/d/{sheet_id}/export?format=xlsx"
            kind = "google_sheet"
        elif gd_match:
            file_id = gd_match.group(1)
            export_url = f"https://drive.google.com/uc?export=download&id={file_id}"
            kind = "google_drive"
        elif re.search(r"\.(csv|xlsx|xls|zip)(\?|$)", href, flags=re.I):
            export_url = urllib.parse.urljoin("https://www.lawa.org.nz/", href)
            kind = "direct_file"
        else:
            return

        seen.add(href)
        comb = f"{label} {href}".lower()
        if "river" in comb and ("monitoring" in comb or "north island" in comb or "south island" in comb or "wq" in comb):
            category = "river_wq_monitoring"
        elif "river" in comb and ("state" in comb or "trend" in comb):
            category = "river_state_trend"
        elif "groundwater" in comb:
            category = "groundwater_wq"
        else:
            category = "other"
        links.append(
            {
                "label": label or Path(urllib.parse.urlparse(href).path).name,
                "href": href,
                "export_url": export_url,
                "kind": kind,
                "category": category,
            }
        )

    for m in re.finditer(r'<a[^>]+href=["\']([^"\']+)["\'][^>]*>(.*?)</a>', html_text, flags=re.I | re.S):
        lbl = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", m.group(2))).strip()
        _add_candidate(m.group(1), lbl)

    # Also scan inline JS/JSON/data-attributes for Google Sheets & media files
    html_norm = html_text.replace("\\/", "/")
    for m in re.finditer(
        r'(https?://(?:docs\.google\.com/spreadsheets/d/[A-Za-z0-9_-]+[^\s"\'<>]*|drive\.google\.com/file/d/[A-Za-z0-9_-]+[^\s"\'<>]*|[^\s"\'<>]+?\.(?:csv|xlsx|xls|zip)))',
        html_norm,
        flags=re.I,
    ):
        url_raw = m.group(1)
        ctx = html_norm[max(0, m.start() - 180) : min(len(html_norm), m.end() + 80)]
        ctx_clean = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", ctx)).strip()
        _add_candidate(url_raw, ctx_clean[:90])

    return links


def parse_lawa_river_wq_records(
    table: Any,
    *,
    max_censored_pct: float = 15.0,
    min_samples: int = 60,
    min_span_yr: float = 8.0,
) -> tuple[dict[tuple[str, str], dict[str, Any]], list[dict[str, Any]]]:
    """Standardize a LAWA River Water Quality table and produce a transparent censoring audit.

    Accepts a `pandas.DataFrame`, `list[dict]`, or `dict[str, sequence]`.
    Returns:
        series_map: `{(site_id, indicator): {t_days, values, censored_left, censored_right, ...}}`
        audit_rows: Per-(site_id, indicator) censoring & record-length audit dicts marking
            `stage2_eligible` (`pct_censored_left <= max_censored_pct`) vs
            `stage3_tobit_candidate` (`pct_censored_left > max_censored_pct`).
    """
    columns, rows = _records_from_table(table)
    col_site_id = _find_col_name(columns, ("LawaSiteID", "LAWA_ID", "SiteID", "CouncilSiteID", "Site"))
    col_site_name = _find_col_name(columns, ("SiteName", "CouncilSiteID", "Site", "LawaSiteID"))
    col_region = _find_col_name(columns, ("Region", "Agency", "Council"))
    col_catchment = _find_col_name(columns, ("Catchment", "River", "SWQAltitude", "Altitude"))
    col_land = _find_col_name(columns, ("Landcover", "SWQLanduse", "LandUse", "Land_Use"))
    col_lat = _find_col_name(columns, ("Lat", "Latitude", "Y"))
    col_lon = _find_col_name(columns, ("Long", "Longitude", "Lon", "X"))
    col_date = _find_col_name(columns, ("SampleDateTime", "SampleDate", "Date", "DateTime", "Timestamp"))
    col_ind = _find_col_name(columns, ("Indicator", "Parameter", "Measurement", "Determinand", "Variable"))
    col_val = _find_col_name(columns, ("RawValue", "Value", "NumericValue", "Result", "Concentration"))
    col_sym = _find_col_name(columns, ("Symbol", "CensorSymbol", "CenType", "Censored", "Qualifier"))

    if col_site_id is None or col_date is None or col_ind is None or col_val is None:
        raise ValueError(
            f"Missing required LAWA columns. Found={columns}; "
            f"matched site={col_site_id}, date={col_date}, ind={col_ind}, val={col_val}"
        )

    grouped: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        t_d = parse_timestamp_to_days(row.get(col_date))
        if not math.isfinite(t_d):
            continue
        ind = canonicalize_indicator(str(row.get(col_ind, "")))
        val, cl, cr = _parse_value_and_censor_scalar(row.get(col_val), row.get(col_sym) if col_sym else None)
        if not math.isfinite(val):
            continue
        if ind not in LINEAR_ANALYTES and val <= 0.0:
            continue
        sid = str(row.get(col_site_id, "")).strip()
        if not sid:
            continue
        key = (sid, ind)
        bucket = grouped.get(key)
        if bucket is None:
            land_raw = str(row.get(col_land, "") or "").strip() if col_land else "unknown"
            bucket = {
                "site_id": sid,
                "site_name": str(row.get(col_site_name, sid) or sid).strip() if col_site_name else sid,
                "region": str(row.get(col_region, "Unknown") or "Unknown").strip() if col_region else "Unknown",
                "catchment": str(row.get(col_catchment, "") or "").strip() if col_catchment else "",
                "landcover": land_raw,
                "land_group": _classify_landcover(land_raw),
                "lat": _safe_float(row.get(col_lat)) if col_lat else float("nan"),
                "lon": _safe_float(row.get(col_lon)) if col_lon else float("nan"),
                "indicator": ind,
                "_t": [],
                "_v": [],
                "_cl": [],
                "_cr": [],
            }
            grouped[key] = bucket
        bucket["_t"].append(t_d)
        bucket["_v"].append(val)
        bucket["_cl"].append(cl)
        bucket["_cr"].append(cr)

    series_map: dict[tuple[str, str], dict[str, Any]] = {}
    audit_rows: list[dict[str, Any]] = []
    for key, b in grouped.items():
        t_arr = np.asarray(b.pop("_t"), dtype=np.float64)
        v_arr = np.asarray(b.pop("_v"), dtype=np.float64)
        cl_arr = np.asarray(b.pop("_cl"), dtype=bool)
        cr_arr = np.asarray(b.pop("_cr"), dtype=bool)
        order = np.argsort(t_arr)
        t_arr, v_arr, cl_arr, cr_arr = t_arr[order], v_arr[order], cl_arr[order], cr_arr[order]

        b["t_days"] = t_arr
        b["values"] = v_arr
        b["censored_left"] = cl_arr
        b["censored_right"] = cr_arr
        series_map[key] = b

        n_tot = int(t_arr.size)
        n_cl = int(np.sum(cl_arr))
        pct_cl = 100.0 * n_cl / max(n_tot, 1)
        unc_mask = (~cl_arr) & (~cr_arr)
        t_u = t_arr[unc_mask]
        n_unc = int(t_u.size)
        span_yr = float((t_u[-1] - t_u[0]) / 365.25) if n_unc >= 2 else 0.0
        uniq_t = np.unique(t_u)
        med_dt = float(np.median(np.diff(uniq_t))) if uniq_t.size >= 2 else float("nan")
        audit_rows.append(
            {
                "site_id": b["site_id"],
                "site_name": b["site_name"],
                "region": b["region"],
                "catchment": b["catchment"],
                "landcover": b["landcover"],
                "land_group": b["land_group"],
                "lat": b["lat"],
                "lon": b["lon"],
                "indicator": b["indicator"],
                "n_total": n_tot,
                "n_censored_left": n_cl,
                "pct_censored_left": round(pct_cl, 2),
                "n_uncensored": n_unc,
                "span_yr": round(span_yr, 2),
                "median_dt_days": round(med_dt, 2) if math.isfinite(med_dt) else float("nan"),
                "stage2_eligible": bool(pct_cl <= max_censored_pct and n_unc >= min_samples and span_yr >= min_span_yr),
                "stage3_tobit_candidate": bool(pct_cl > max_censored_pct and n_tot >= min_samples),
            }
        )
    return series_map, audit_rows


# Alias for backward/DataFrame clarity
parse_lawa_river_wq_df = parse_lawa_river_wq_records


def parse_lawa_state_trend_records(table: Any) -> list[dict[str, Any]]:
    """Standardize LAWA official State & Trend table for FGTA vs Seasonal Kendall comparison."""
    columns, rows = _records_from_table(table)
    col_sid = _find_col_name(columns, ("LawaSiteID", "LAWA_ID", "SiteID", "CouncilSiteID"))
    col_ind = _find_col_name(columns, ("Indicator", "Parameter", "Measurement"))
    col_per = _find_col_name(columns, ("TrendPeriod", "Period", "Duration"))
    col_dir = _find_col_name(columns, ("TrendDirection", "TrendDescription", "TrendCategory", "Trend"))
    col_score = _find_col_name(columns, ("TrendScore", "MKStat", "Likelihood", "Confidence"))
    col_slope = _find_col_name(columns, ("AnnualSenSlope", "SenSlope", "Slope", "PercentAnnualChange"))
    if col_sid is None or col_ind is None:
        raise ValueError(f"Missing required LAWA State & Trend columns in {columns}")
    out: list[dict[str, Any]] = []
    for row in rows:
        out.append(
            {
                "site_id": str(row.get(col_sid, "")).strip(),
                "indicator": canonicalize_indicator(str(row.get(col_ind, ""))),
                "period": str(row.get(col_per, "")).strip() if col_per else "",
                "lawa_trend_direction": str(row.get(col_dir, "")).strip() if col_dir else "",
                "lawa_trend_score": row.get(col_score) if col_score else None,
                "lawa_sen_slope": _safe_float(row.get(col_slope)) if col_slope else float("nan"),
            }
        )
    return out


parse_lawa_state_trend_df = parse_lawa_state_trend_records


def discover_lawa_paired_catchments(
    series_map: dict[tuple[str, str], dict[str, Any]],
    audit_rows: list[dict[str, Any]],
    *,
    target_indicators: tuple[str, ...] = ("NNN", "TN", "DRP", "TP", "TURB", "EC"),
    same_site_refs: tuple[str, ...] = ("EC", "TEMP", "PH", "CLAR", "TURB"),
    min_overlap_yr: float = 8.0,
    min_n: int = 70,
    max_dist_km: float = 45.0,
    max_paired_catchments: int = 16,
    max_same_site: int = 10,
) -> list[dict[str, Any]]:
    """Auto-discover (a) Paired Control–Impact Catchments and (b) Same-Site pairs from LAWA data."""
    elig = [r for r in audit_rows if r.get("stage2_eligible")]
    if not elig:
        return []

    span_map: dict[tuple[str, str], tuple[float, float, int]] = {}
    for key, s in series_map.items():
        unc = (~s["censored_left"]) & (~s["censored_right"])
        t_u = s["t_days"][unc]
        if t_u.size >= min_n:
            span_map[key] = (float(t_u[0]), float(t_u[-1]), int(t_u.size))

    # (a) Paired Control–Impact Catchments
    paired_candidates: list[dict[str, Any]] = []
    for ind in target_indicators:
        sub = [r for r in elig if r["indicator"] == ind]
        ctrls = [r for r in sub if r["land_group"] == "control"]
        imps = [r for r in sub if r["land_group"] == "impact"]
        if not ctrls or not imps:
            continue
        for ic in imps:
            key_y = (ic["site_id"], ind)
            if key_y not in span_map:
                continue
            y0, y1, ny = span_map[key_y]
            best_c = None
            best_score = -1e9
            same_reg = [c for c in ctrls if c["region"] == ic["region"]]
            pool = same_reg if same_reg else ctrls
            for cc in pool:
                if cc["site_id"] == ic["site_id"]:
                    continue
                key_r = (cc["site_id"], ind)
                if key_r not in span_map:
                    continue
                r0, r1, nr = span_map[key_r]
                ov_yr = (min(y1, r1) - max(y0, r0)) / 365.25
                if ov_yr < min_overlap_yr:
                    continue
                dist_km = float("nan")
                if all(math.isfinite(x) for x in (ic["lat"], ic["lon"], cc["lat"], cc["lon"])):
                    dist_km = _haversine_km(ic["lat"], ic["lon"], cc["lat"], cc["lon"])
                    if dist_km > max_dist_km:
                        continue
                same_catch = bool(ic["catchment"]) and ic["catchment"].lower() == cc["catchment"].lower()
                score = (
                    20.0 * float(same_catch)
                    + ov_yr
                    + 0.02 * min(ny, nr)
                    - (0.25 * dist_km if math.isfinite(dist_km) else 5.0)
                    - 0.2 * (float(ic["pct_censored_left"]) + float(cc["pct_censored_left"]))
                )
                if score > best_score:
                    best_score = score
                    best_c = (cc, ov_yr, dist_km)
            if best_c is not None:
                cc, ov_yr, dist_km = best_c
                paired_candidates.append(
                    {
                        "pair_type": "paired_catchment",
                        "pair_name": f"LAWA__{ic['region']}__{ind}__{ic['site_id']}_vs_{cc['site_id']}",
                        "region": ic["region"],
                        "target_site_id": ic["site_id"],
                        "target_site_name": ic["site_name"],
                        "target_indicator": ind,
                        "ref_site_id": cc["site_id"],
                        "ref_site_name": cc["site_name"],
                        "ref_indicator": ind,
                        "overlap_yr": round(ov_yr, 2),
                        "dist_km": round(dist_km, 2) if math.isfinite(dist_km) else None,
                        "pct_censored_y": float(ic["pct_censored_left"]),
                        "pct_censored_r": float(cc["pct_censored_left"]),
                        "recommended_role": "shared_forced",
                        "score": float(best_score),
                    }
                )

    paired_candidates.sort(key=lambda d: d["score"], reverse=True)
    selected: list[dict[str, Any]] = []
    seen_ti: set[tuple[str, str]] = set()
    for p in paired_candidates:
        ti = (p["target_site_id"], p["target_indicator"])
        if ti in seen_ti:
            continue
        seen_ti.add(ti)
        selected.append(p)
        if len(selected) >= max_paired_catchments:
            break

    # (b) Same-site geogenic-vs-nutrient pairs
    by_site: dict[str, dict[str, dict[str, Any]]] = {}
    for r in elig:
        by_site.setdefault(r["site_id"], {})[r["indicator"]] = r

    same_candidates: list[dict[str, Any]] = []
    for sid, avail in by_site.items():
        for tind in ("NNN", "TN", "DRP", "TP"):
            if tind not in avail or (sid, tind) not in span_map:
                continue
            y0, y1, ny = span_map[(sid, tind)]
            for rind in same_site_refs:
                if rind == tind or rind not in avail or (sid, rind) not in span_map:
                    continue
                r0, r1, nr = span_map[(sid, rind)]
                ov_yr = (min(y1, r1) - max(y0, r0)) / 365.25
                if ov_yr < min_overlap_yr:
                    continue
                score = ov_yr + 0.02 * min(ny, nr) - 0.3 * (
                    float(avail[tind]["pct_censored_left"]) + float(avail[rind]["pct_censored_left"])
                )
                same_candidates.append(
                    {
                        "pair_type": "same_site",
                        "pair_name": f"LAWA_SameSite__{avail[tind]['region']}__{sid}__{tind}_vs_{rind}",
                        "region": avail[tind]["region"],
                        "target_site_id": sid,
                        "target_site_name": avail[tind]["site_name"],
                        "target_indicator": tind,
                        "ref_site_id": sid,
                        "ref_site_name": avail[rind]["site_name"],
                        "ref_indicator": rind,
                        "overlap_yr": round(ov_yr, 2),
                        "dist_km": 0.0,
                        "pct_censored_y": float(avail[tind]["pct_censored_left"]),
                        "pct_censored_r": float(avail[rind]["pct_censored_left"]),
                        "recommended_role": "idiosyncratic_forced",
                        "score": float(score),
                    }
                )

    same_candidates.sort(key=lambda d: d["score"], reverse=True)
    seen_ss: set[tuple[str, str]] = set()
    n_ss = 0
    for p in same_candidates:
        key = (p["target_site_id"], p["target_indicator"])
        if key in seen_ss:
            continue
        seen_ss.add(key)
        selected.append(p)
        n_ss += 1
        if n_ss >= max_same_site:
            break
    return selected


# ---------------------------------------------------------------------------
# 3. NZ Regional Council live public Hilltop XML REST client (zero-auth)
# ---------------------------------------------------------------------------


def parse_hilltop_sitelist(xml_bytes: bytes) -> list[dict[str, Any]]:
    """Parse a Hilltop `Request=SiteList` XML response."""
    root = ET.fromstring(xml_bytes)
    sites: list[dict[str, Any]] = []
    for elem in root.iter("Site"):
        name = elem.attrib.get("Name") or (elem.text or "").strip()
        if not name:
            continue
        sites.append(
            {
                "site_name": name.strip(),
                "easting": _safe_float(elem.findtext("Easting")),
                "northing": _safe_float(elem.findtext("Northing")),
                "lat": _safe_float(elem.findtext("Latitude")),
                "lon": _safe_float(elem.findtext("Longitude")),
            }
        )
    return sites


def parse_hilltop_measurement_list(xml_bytes: bytes) -> list[dict[str, Any]]:
    """Parse a Hilltop `Request=MeasurementList&Site=...` XML response."""
    root = ET.fromstring(xml_bytes)
    out: list[dict[str, Any]] = []
    for ds in root.iter("DataSource"):
        ds_name = ds.attrib.get("Name", "")
        from_t = (ds.findtext("From") or "").strip()
        to_t = (ds.findtext("To") or "").strip()
        for meas in ds.findall("Measurement"):
            m_name = meas.attrib.get("Name") or (meas.findtext("Name") or "").strip()
            if not m_name:
                continue
            out.append(
                {
                    "datasource": ds_name,
                    "measurement": m_name.strip(),
                    "units": (meas.findtext("Units") or "").strip(),
                    "from": from_t,
                    "to": to_t,
                }
            )
    if not out:
        for meas in root.iter("Measurement"):
            m_name = meas.attrib.get("Name") or ""
            if m_name:
                out.append(
                    {
                        "datasource": "",
                        "measurement": m_name.strip(),
                        "units": (meas.findtext("Units") or "").strip(),
                        "from": (meas.findtext("From") or "").strip(),
                        "to": (meas.findtext("To") or "").strip(),
                    }
                )
    return out


def parse_hilltop_getdata_xml(xml_bytes: bytes) -> dict[str, Any]:
    """Parse a Hilltop `Request=GetData` XML time series (Standard & WQSample), auditing `<` censoring."""
    root = ET.fromstring(xml_bytes)
    t_list: list[float] = []
    v_list: list[float] = []
    cl_list: list[bool] = []
    cr_list: list[bool] = []
    raw_list: list[str] = []

    for e in root.iter("E"):
        t_txt = e.findtext("T")
        v_txt = e.findtext("I1")
        if v_txt is None:
            v_txt = e.findtext("Value")
        if v_txt is None:
            v_txt = e.findtext("V")
        if v_txt is None:
            # Hilltop WQSample format stores values in <Parameter Name="Value" Value="..."/>
            for p_el in e.findall("Parameter"):
                if str(p_el.attrib.get("Name", "")).lower() in ("value", "result", "i1"):
                    v_txt = p_el.attrib.get("Value")
                    break
        if not t_txt or v_txt is None:
            continue
        t_d = parse_timestamp_to_days(t_txt)
        v, cl, cr = _parse_value_and_censor_scalar(v_txt)
        if math.isfinite(t_d) and math.isfinite(v):
            t_list.append(t_d)
            v_list.append(v)
            cl_list.append(cl)
            cr_list.append(cr)
            raw_list.append(str(v_txt).strip())

    if not t_list:
        return {
            "t_days": np.empty(0, dtype=np.float64),
            "values": np.empty(0, dtype=np.float64),
            "censored_left": np.empty(0, dtype=bool),
            "censored_right": np.empty(0, dtype=bool),
            "raw_text": [],
            "n_total": 0,
            "pct_censored_left": 0.0,
        }

    t_arr = np.asarray(t_list, dtype=np.float64)
    v_arr = np.asarray(v_list, dtype=np.float64)
    cl_arr = np.asarray(cl_list, dtype=bool)
    cr_arr = np.asarray(cr_list, dtype=bool)
    order = np.argsort(t_arr)
    t_arr, v_arr, cl_arr, cr_arr = t_arr[order], v_arr[order], cl_arr[order], cr_arr[order]
    raw_sorted = [raw_list[i] for i in order]
    n_tot = int(t_arr.size)
    return {
        "t_days": t_arr,
        "values": v_arr,
        "censored_left": cl_arr,
        "censored_right": cr_arr,
        "raw_text": raw_sorted,
        "n_total": n_tot,
        "pct_censored_left": round(100.0 * float(np.sum(cl_arr)) / max(n_tot, 1), 2),
    }


def fetch_hilltop_xml(base_url: str, params: dict[str, str], timeout: int = 35) -> bytes:
    """Execute a Hilltop HTTP GET request with safe URL encoding and SSL fallback for NZ councils."""
    full_params = {"Service": "Hilltop", **params}
    qs = urllib.parse.urlencode(full_params, quote_via=urllib.parse.quote)
    url = f"{base_url}?{qs}"
    req = urllib.request.Request(url, headers={"User-Agent": "FractalGTA-Stage2/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read()
    except Exception as exc:
        if "CERTIFICATE_VERIFY_FAILED" in str(exc) or isinstance(exc, ssl.SSLError):
            ctx = ssl._create_unverified_context()
            with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
                return resp.read()
        raise


def fetch_hilltop_site_measurement(
    base_url: str,
    site: str,
    measurement: str,
    *,
    from_date: str = "2004-01-01",
    to_date: str | None = None,
    method: str | None = None,
    interval: str | None = None,
    timeout: int = 45,
) -> dict[str, Any]:
    """Fetch and parse a single Hilltop `(site, measurement)` time series."""
    to_str = to_date or dt_mod.date.today().isoformat()
    params: dict[str, str] = {
        "Request": "GetData",
        "Site": site,
        "Measurement": measurement,
        "From": from_date,
        "To": to_str,
    }
    if method:
        params["Method"] = method
    if interval:
        params["Interval"] = interval
    xml_bytes = fetch_hilltop_xml(base_url, params, timeout=timeout)
    out = parse_hilltop_getdata_xml(xml_bytes)
    if out["n_total"] == 0 and method is None:
        # Fallback for Hilltop builds that prefer TimeInterval=P25Y over explicit From/To
        params_ti = {
            "Request": "GetData",
            "Site": site,
            "Measurement": measurement,
            "TimeInterval": "P25Y",
        }
        try:
            out_ti = parse_hilltop_getdata_xml(fetch_hilltop_xml(base_url, params_ti, timeout=timeout))
            if out_ti["n_total"] > 0:
                return out_ti
        except Exception:
            pass
    return out


# ---------------------------------------------------------------------------
# 4. Plynlimon (UKCEH EIDC Weekly & 7-Hourly — strictly separate) + UK NRFA
# ---------------------------------------------------------------------------


def parse_nrfa_daily_flow_csv(csv_text: str) -> dict[str, np.ndarray]:
    """Parse an official UK NRFA `format=nrfa-csv&data-type=gdf` daily discharge file."""
    t_list: list[float] = []
    q_list: list[float] = []
    date_re = re.compile(r"^\d{4}-\d{2}-\d{2}$")
    for line in csv_text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2 or not date_re.match(parts[0]):
            continue
        q_val = _safe_float(parts[1])
        if math.isfinite(q_val) and q_val > 0.0:
            t_d = parse_timestamp_to_days(parts[0])
            if math.isfinite(t_d):
                t_list.append(t_d)
                q_list.append(q_val)
    if not t_list:
        return {"t_days": np.empty(0, dtype=np.float64), "flow_m3s": np.empty(0, dtype=np.float64)}
    t_arr = np.asarray(t_list, dtype=np.float64)
    q_arr = np.asarray(q_list, dtype=np.float64)
    order = np.argsort(t_arr)
    return {"t_days": t_arr[order], "flow_m3s": q_arr[order]}


def fetch_nrfa_daily_flow(
    station_id: str,
    cache_dir: Path | None = None,
    timeout: int = 35,
) -> dict[str, np.ndarray]:
    """Fetch zero-auth UK NRFA Gauged Daily Flow (GDF) CSV with optional local caching."""
    cache_path = None if cache_dir is None else (Path(cache_dir) / f"nrfa_{station_id}_gdf.csv")
    if cache_path is not None and cache_path.exists():
        return parse_nrfa_daily_flow_csv(cache_path.read_text(encoding="utf-8", errors="ignore"))
    url = f"https://nrfaapps.ceh.ac.uk/nrfa/ws/time-series?format=nrfa-csv&data-type=gdf&station={station_id}"
    req = urllib.request.Request(url, headers={"User-Agent": "FractalGTA-Stage2/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        text = resp.read().decode("utf-8", errors="ignore")
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(text, encoding="utf-8")
    return parse_nrfa_daily_flow_csv(text)


def try_download_eidc_package(uuid: str, dest_zip: Path, timeout: int = 60) -> tuple[bool, str]:
    """Attempt direct download of a UKCEH EIDC OGL zip package; detect login redirects cleanly."""
    dest_zip = Path(dest_zip)
    if dest_zip.exists() and dest_zip.stat().st_size > 1000:
        with open(dest_zip, "rb") as fh:
            if fh.read(4) == b"PK\x03\x04":
                return True, f"Cached EIDC ZIP ready: {dest_zip.name}"

    url = f"https://data-package.ceh.ac.uk/data/{uuid}.zip"
    req = urllib.request.Request(url, headers={"User-Agent": "FractalGTA-Stage2/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read()
        if data[:4] == b"PK\x03\x04":
            dest_zip.parent.mkdir(parents=True, exist_ok=True)
            dest_zip.write_bytes(data)
            return True, f"Downloaded EIDC ZIP ({len(data)/1e6:.2f} MB): {dest_zip.name}"
        return (
            False,
            f"UKCEH EIDC returned HTML/login page for {uuid}. Download manually (free OGL) from "
            f"https://catalogue.ceh.ac.uk/id/{uuid} and place the ZIP in {dest_zip.parent}",
        )
    except Exception as exc:
        return (
            False,
            f"Direct EIDC fetch unavailable ({exc}). Download free OGL ZIP from "
            f"https://catalogue.ceh.ac.uk/id/{uuid} into {dest_zip.parent}",
        )


def _normalize_plynlimon_site(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", " ", str(name).lower()).strip()
    if any(k in s for k in ("uhf", "upper hafren", "hafren upper", "u hafren")):
        return "Upper Hafren"
    if any(k in s for k in ("lhf", "lower hafren", "hafren lower", "l hafren", "hafren flume")):
        return "Lower Hafren"
    if any(k in s for k in ("uho", "upper hore", "hore upper", "u hore")):
        return "Upper Hore"
    if any(k in s for k in ("lho", "lower hore", "hore lower", "l hore", "hore flume")):
        return "Lower Hore"
    if "tanllwyth" in s or s == "tan":
        return "Tanllwyth"
    if "gwy" in s:
        return "Gwy"
    return str(name).strip()


def _normalize_plynlimon_analyte_col(col_name: str) -> str | None:
    s = str(col_name).strip()
    # Strip parenthesized/bracketed units and trailing slash/dot/space units & ionic charges
    su = re.sub(r"\s*[\(\[][^\)\]]*[\)\]]", "", s).strip().upper()
    su = re.sub(
        r"[_.\s/]+(MG[_/\s-]*L(-?1)?|UG[_/\s-]*L(-?1)?|MG[_/\s-]*N[_/\s-]*L(-?1)?|US[_/\s-]*CM(-?1)?|UEQ[_/\s-]*L(-?1)?|MMOL[_/\s-]*L(-?1)?|MM[_/\s-]*D(-?1)?|M3[_/\s-]*S(-?1)?|PPM|PPB|DEG[_.\s]*C)$",
        "",
        su,
    ).strip()
    su_nocharge = re.sub(r"(2\+|2-|\+|-)$", "", su).strip()
    mapping = {
        "CL": "CL",
        "CHLORIDE": "CL",
        "SO4": "SO4",
        "SO4-S": "SO4",
        "SO4S": "SO4",
        "SULPHATE": "SO4",
        "SULFATE": "SO4",
        "NO3": "NO3",
        "NO3-N": "NO3",
        "NO3N": "NO3",
        "NITRATE": "NO3",
        "DOC": "DOC",
        "CA": "CA",
        "CALCIUM": "CA",
        "MG": "MG",
        "MAGNESIUM": "MG",
        "NA": "NA",
        "SODIUM": "NA",
        "K": "K",
        "POTASSIUM": "K",
        "SI": "SI",
        "SILICA": "SI",
        "SILICON": "SI",
        "ALK": "ALK",
        "ALKALINITY": "ALK",
        "GRAN ALK": "ALK",
        "GRAN ALKALINITY": "ALK",
        "COND": "SC",
        "CONDUCTIVITY": "SC",
        "SC": "SC",
        "EC": "SC",
        "PH": "PH",
        "TEMP": "TEMP",
        "TEMPERATURE": "TEMP",
        "FLOW": "FLOW",
        "DISCHARGE": "FLOW",
        "Q": "FLOW",
    }
    for cand in (su, su_nocharge):
        if cand in mapping:
            return mapping[cand]
    # Clean token-prefix matching (handles Cl_mg_l, Ca_mg_l, Mg_mg_l, Na_mg_l, GranAlk, etc.)
    tok = re.split(r"[\s_./:-]+", su_nocharge)[0] if su_nocharge else ""
    if tok in mapping:
        return mapping[tok]
    for prefix, code in (
        ("NO3", "NO3"),
        ("SO4", "SO4"),
        ("DOC", "DOC"),
        ("COND", "SC"),
        ("ALK", "ALK"),
        ("GRAN", "ALK"),
        ("TEMP", "TEMP"),
        ("CHLORID", "CL"),
        ("CALCIUM", "CA"),
        ("MAGNES", "MG"),
        ("SODIUM", "NA"),
        ("SILIC", "SI"),
    ):
        if su_nocharge.startswith(prefix):
            return code
    return None


def _read_delimited_records(text: str, delimiter: str | None = None) -> tuple[list[str], list[dict[str, str]]]:
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return [], []
    # Skip leading metadata/comment lines until a header containing date/time/site/determinand appears
    header_idx = 0
    for idx, ln in enumerate(lines[:15]):
        low = ln.lower()
        if any(k in low for k in ("date", "time", "site", "determinand", "sample")):
            header_idx = idx
            break
    lines = lines[header_idx:]
    if delimiter is None:
        header = lines[0]
        if "\t" in header:
            delimiter = "\t"
        elif ";" in header and "," not in header:
            delimiter = ";"
        else:
            delimiter = ","
    reader = csv.DictReader(io.StringIO("\n".join(lines)), delimiter=delimiter)
    cols = [c.strip() for c in (reader.fieldnames or []) if c is not None]
    rows = [{k.strip(): v for k, v in r.items() if k is not None} for r in reader]
    return cols, rows


def parse_plynlimon_table(
    table: Any,
    *,
    archive_kind: str,
    default_site: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Parse a Plynlimon wide OR long CSV table into per-site dicts with exact fractional `t_days`.

    `archive_kind` MUST be `'weekly'` or `'7hourly'` to enforce strict separation (Plan §4 item 4).
    """
    if archive_kind not in ("weekly", "7hourly"):
        raise ValueError(f"archive_kind must be 'weekly' or '7hourly', got {archive_kind!r}")

    columns, rows = _records_from_table(table)
    col_dt = _find_col_name(columns, ("Date_Time", "DateTime", "DATE_TIME", "Timestamp", "SampleDateTime"))
    col_date = _find_col_name(columns, ("Date", "DATE", "Sample_Date", "SampleDate", "Sample Date"))
    col_time = _find_col_name(columns, ("Time", "TIME", "Hour", "Sample_Time", "Sample Time"))
    col_site = _find_col_name(columns, ("Site", "SITE", "Site_Code", "Site_ID", "SiteName", "Location", "Catchment"))

    if col_dt is None and col_date is None:
        raise ValueError(f"Could not locate Date/DateTime column in Plynlimon table: {columns}")

    # Detect long format (Determinand / Variable / Parameter + Value / Result)
    col_det = _find_col_name(columns, ("Determinand", "Variable", "Parameter", "Analyte", "Measurement"))
    col_val = _find_col_name(columns, ("Value", "Result", "Concentration", "NumericValue", "Reading"))

    col_map: dict[str, str] = {}
    for c in columns:
        if c in (col_dt, col_date, col_time, col_site, col_det, col_val):
            continue
        code = _normalize_plynlimon_analyte_col(c)
        if code is not None and code not in col_map:
            col_map[code] = c

    per_site_by_t: dict[str, dict[float, dict[str, float]]] = {}
    all_codes_by_site: dict[str, set[str]] = {}

    if not col_map and col_det is not None and col_val is not None:
        # Long format table
        for row in rows:
            if col_dt is not None:
                t_d = parse_timestamp_to_days(row.get(col_dt), dayfirst=True)
            elif col_time is not None:
                t_d = parse_timestamp_to_days(f"{row.get(col_date, '')} {row.get(col_time, '')}", dayfirst=True)
            else:
                t_d = parse_timestamp_to_days(row.get(col_date), dayfirst=True)
            if not math.isfinite(t_d):
                continue
            code = _normalize_plynlimon_analyte_col(str(row.get(col_det, "")))
            if code is None:
                continue
            sname = _normalize_plynlimon_site(row.get(col_site) if col_site else (default_site or "Unknown"))
            v, cl, _ = _parse_value_and_censor_scalar(row.get(col_val))
            if cl or not math.isfinite(v) or v <= -900.0:
                v = float("nan")
            elif code not in LINEAR_ANALYTES and v <= 0.0:
                v = float("nan")
            per_site_by_t.setdefault(sname, {}).setdefault(t_d, {})[code] = v
            all_codes_by_site.setdefault(sname, set()).add(code)
    else:
        # Wide format table
        for row in rows:
            if col_dt is not None:
                t_d = parse_timestamp_to_days(row.get(col_dt), dayfirst=True)
            elif col_time is not None:
                t_d = parse_timestamp_to_days(f"{row.get(col_date, '')} {row.get(col_time, '')}", dayfirst=True)
            else:
                t_d = parse_timestamp_to_days(row.get(col_date), dayfirst=True)
            if not math.isfinite(t_d):
                continue
            sname = _normalize_plynlimon_site(row.get(col_site) if col_site else (default_site or "Unknown"))
            slot = per_site_by_t.setdefault(sname, {}).setdefault(t_d, {})
            for code, orig_c in col_map.items():
                v, cl, _ = _parse_value_and_censor_scalar(row.get(orig_c))
                if cl or not math.isfinite(v) or v <= -900.0:
                    v = float("nan")
                elif code not in LINEAR_ANALYTES and v <= 0.0:
                    v = float("nan")
                slot[code] = v
                all_codes_by_site.setdefault(sname, set()).add(code)

    result: dict[str, dict[str, Any]] = {}
    for sname, t_map in per_site_by_t.items():
        sorted_ts = sorted(t_map.keys())
        t_arr = np.asarray(sorted_ts, dtype=np.float64)
        codes = sorted(all_codes_by_site.get(sname, set()))
        analytes = {
            code: np.asarray([t_map[t_d].get(code, float("nan")) for t_d in sorted_ts], dtype=np.float64)
            for code in codes
        }
        result[sname] = {
            "site_name": sname,
            "archive_kind": archive_kind,
            "t_days": t_arr,
            "analytes": analytes,
            "n_rows": int(t_arr.size),
        }
    return result


def inspect_archive_headers(source_path: Path) -> list[dict[str, Any]]:
    """Return file names & detected column headers inside a ZIP/CSV/dir for transparent diagnostics."""
    src = Path(source_path)
    out: list[dict[str, Any]] = []
    if src.is_file() and src.suffix.lower() == ".zip":
        with zipfile.ZipFile(src, "r") as zf:
            for name in zf.namelist():
                if "__MACOSX" in name or name.endswith("/"):
                    continue
                if name.lower().endswith((".csv", ".tsv", ".txt")):
                    txt = zf.read(name).decode("utf-8", errors="ignore")[:4000]
                    cols, _ = _read_delimited_records(txt)
                    out.append({"file": name, "columns": cols[:25], "n_cols": len(cols)})
    return out


def load_plynlimon_archive(source_path: Path, *, archive_kind: str) -> dict[str, dict[str, Any]]:
    """Load a Plynlimon EIDC ZIP, CSV, or directory strictly as `'weekly'` OR `'7hourly'`."""
    if archive_kind not in ("weekly", "7hourly"):
        raise ValueError(f"archive_kind must be 'weekly' or '7hourly', got {archive_kind!r}")
    src = Path(source_path)
    if not src.exists():
        raise FileNotFoundError(f"Plynlimon archive path not found: {src}")

    raw_tables: list[tuple[str, list[dict[str, str]]]] = []
    if src.is_file() and src.suffix.lower() == ".zip":
        with zipfile.ZipFile(src, "r") as zf:
            for name in zf.namelist():
                if not name.lower().endswith((".csv", ".tsv", ".txt")) or "__MACOSX" in name:
                    continue
                if any(skip in name.lower() for skip in ("readme", "metadata", "licence", "license", "manifest")):
                    continue
                try:
                    txt = zf.read(name).decode("utf-8", errors="ignore")
                    _, recs = _read_delimited_records(txt)
                    if recs:
                        raw_tables.append((Path(name).stem, recs))
                except Exception:
                    continue
    elif src.is_file():
        _, recs = _read_delimited_records(src.read_text(encoding="utf-8", errors="ignore"))
        if recs:
            raw_tables.append((src.stem, recs))
    elif src.is_dir():
        for csv_p in sorted(src.rglob("*")):
            if not csv_p.is_file() or csv_p.suffix.lower() not in (".csv", ".tsv", ".txt"):
                continue
            try:
                _, recs = _read_delimited_records(csv_p.read_text(encoding="utf-8", errors="ignore"))
                if recs:
                    raw_tables.append((csv_p.stem, recs))
            except Exception:
                continue

    merged: dict[str, dict[str, Any]] = {}
    for stem, recs in raw_tables:
        try:
            parsed = parse_plynlimon_table(recs, archive_kind=archive_kind, default_site=stem)
        except ValueError:
            continue
        for sname, sdict in parsed.items():
            if not sdict["analytes"]:
                continue
            if sname not in merged:
                merged[sname] = sdict
            else:
                prev = merged[sname]
                all_codes = sorted(set(prev["analytes"]) | set(sdict["analytes"]))
                t_comb = np.concatenate([prev["t_days"], sdict["t_days"]])
                order = np.argsort(t_comb)
                t_sorted = t_comb[order]
                uniq_mask = np.ones(t_sorted.size, dtype=bool)
                if t_sorted.size > 1:
                    uniq_mask[1:] = np.diff(t_sorted) > 1e-9
                new_analytes: dict[str, np.ndarray] = {}
                for code in all_codes:
                    a1 = prev["analytes"].get(code, np.full(prev["t_days"].size, np.nan))
                    a2 = sdict["analytes"].get(code, np.full(sdict["t_days"].size, np.nan))
                    new_analytes[code] = np.concatenate([a1, a2])[order][uniq_mask]
                t_final = t_sorted[uniq_mask]
                merged[sname] = {
                    "site_name": sname,
                    "archive_kind": archive_kind,
                    "t_days": t_final,
                    "analytes": new_analytes,
                    "n_rows": int(t_final.size),
                }
    return merged


# ---------------------------------------------------------------------------
# 5. Swiss Pre-Alps daily paired-catchment loader (Knapp et al. 2024)
# ---------------------------------------------------------------------------


def fetch_swiss_prealps_figshare(cache_dir: Path, timeout: int = 60) -> Path | None:
    """Locate & download Knapp et al. (2024) Swiss Pre-Alps daily dataset via Figshare API (articles + collections)."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached = sorted(cache_dir.glob("swiss_prealps_daily*.txt")) + sorted(cache_dir.glob("swiss_prealps_daily*.csv"))
    if cached and cached[0].stat().st_size > 10_000:
        return cached[0]

    def _try_article_id(art_id: int) -> Path | None:
        detail_req = urllib.request.Request(
            f"https://api.figshare.com/v2/articles/{art_id}",
            headers={"User-Agent": "FractalGTA-Stage2/1.0"},
        )
        with urllib.request.urlopen(detail_req, timeout=timeout) as dresp:
            detail = json.loads(dresp.read().decode("utf-8"))
        for fmeta in detail.get("files", []):
            fname = str(fmeta.get("name", ""))
            dl_url = fmeta.get("download_url")
            if not dl_url:
                continue
            fl = fname.lower()
            if fl.endswith((".txt", ".csv", ".tsv")):
                dest = cache_dir / f"swiss_prealps_daily{Path(fname).suffix.lower()}"
                dl_req = urllib.request.Request(dl_url, headers={"User-Agent": "FractalGTA-Stage2/1.0"})
                with urllib.request.urlopen(dl_req, timeout=timeout) as fresp:
                    dest.write_bytes(fresp.read())
                return dest
            if fl.endswith(".zip"):
                dl_req = urllib.request.Request(dl_url, headers={"User-Agent": "FractalGTA-Stage2/1.0"})
                with urllib.request.urlopen(dl_req, timeout=timeout) as fresp:
                    zbytes = fresp.read()
                with zipfile.ZipFile(io.BytesIO(zbytes), "r") as zf:
                    for zname in zf.namelist():
                        if zname.lower().endswith((".txt", ".csv", ".tsv")) and "__MACOSX" not in zname:
                            dest = cache_dir / f"swiss_prealps_daily{Path(zname).suffix.lower()}"
                            dest.write_bytes(zf.read(zname))
                            return dest
        return None

    queries = [
        ("collections", "Multi-year time series of daily solute and isotope measurements"),
        ("articles", "Multi-year time series of daily solute and isotope measurements"),
        ("articles", "Erlenbach Vogelbach daily solute"),
        ("collections", "Erlenbach Vogelbach"),
    ]
    for endpoint, q in queries:
        try:
            payload = json.dumps({"search_for": q, "page_size": 8}).encode("utf-8")
            req = urllib.request.Request(
                f"https://api.figshare.com/v2/{endpoint}/search",
                data=payload,
                headers={"Content-Type": "application/json", "User-Agent": "FractalGTA-Stage2/1.0"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                hits = json.loads(resp.read().decode("utf-8"))
            for hit in hits:
                title = str(hit.get("title", "")).lower()
                if not any(k in title for k in ("swiss", "pre-alpine", "erlenbach", "solute")):
                    continue
                if endpoint == "collections":
                    cid = hit.get("id")
                    if not cid:
                        continue
                    creq = urllib.request.Request(
                        f"https://api.figshare.com/v2/collections/{cid}/articles",
                        headers={"User-Agent": "FractalGTA-Stage2/1.0"},
                    )
                    with urllib.request.urlopen(creq, timeout=timeout) as cresp:
                        arts = json.loads(cresp.read().decode("utf-8"))
                    for art in arts:
                        aid = art.get("id")
                        if aid:
                            got = _try_article_id(int(aid))
                            if got is not None:
                                return got
                else:
                    aid = hit.get("id")
                    if aid:
                        got = _try_article_id(int(aid))
                        if got is not None:
                            return got
        except Exception:
            continue
    return None


def parse_swiss_prealps_table(table_or_path: Any) -> dict[str, dict[str, Any]]:
    """Parse Knapp et al. (2024) Swiss Pre-Alps daily table into Erlenbach / Vogelbach / Alp."""
    if isinstance(table_or_path, (str, Path)):
        p = Path(table_or_path)
        columns, rows = _read_delimited_records(p.read_text(encoding="utf-8", errors="ignore"))
    else:
        columns, rows = _records_from_table(table_or_path)

    col_date = _find_col_name(columns, ("Date", "Datetime", "SampleDate", "Time"))
    col_site = _find_col_name(columns, ("Site", "Catchment", "Location", "Station"))
    col_type = _find_col_name(columns, ("Sample_Type", "Type", "Water_Source", "Source"))
    if col_date is None or col_site is None:
        raise ValueError(f"Swiss Pre-Alps table missing Date/Site columns: {columns}")

    col_map: dict[str, str] = {}
    for c in columns:
        if c in (col_date, col_site, col_type):
            continue
        code = _normalize_plynlimon_analyte_col(c)
        if code is None:
            cu = c.upper()
            if cu.startswith("SR"):
                code = "SR"
            elif cu.startswith("BA"):
                code = "BA"
            elif "Q_" in cu or cu in ("Q", "DISCHARGE", "RUNOFF", "FLOW_MM_D"):
                code = "FLOW"
        if code is not None and code not in col_map:
            col_map[code] = c

    per_site: dict[str, list[tuple[float, dict[str, float]]]] = {}
    for row in rows:
        if col_type is not None:
            tp = str(row.get(col_type, "")).lower()
            if tp and not re.search(r"stream|river|runoff|sw|\bq\b", tp):
                continue
        t_d = parse_timestamp_to_days(row.get(col_date))
        if not math.isfinite(t_d):
            continue
        s_low = str(row.get(col_site, "")).strip().lower()
        if "erlen" in s_low or s_low == "erl":
            sname = "Erlenbach"
        elif "vogel" in s_low or s_low == "vog":
            sname = "Vogelbach"
        elif "alp" in s_low:
            sname = "Alp"
        else:
            sname = str(row.get(col_site, "")).strip()

        vr: dict[str, float] = {}
        for code, orig_c in col_map.items():
            v = _safe_float(row.get(orig_c))
            if not math.isfinite(v) or v <= -900.0:
                v = float("nan")
            elif code not in LINEAR_ANALYTES and v <= 0.0:
                v = float("nan")
            vr[code] = v
        per_site.setdefault(sname, []).append((t_d, vr))

    out: dict[str, dict[str, Any]] = {}
    for sname, items in per_site.items():
        items.sort(key=lambda x: x[0])
        t_arr = np.asarray([x[0] for x in items], dtype=np.float64)
        analytes = {
            code: np.asarray([x[1].get(code, float("nan")) for x in items], dtype=np.float64)
            for code in col_map
        }
        out[sname] = {
            "site_name": sname,
            "t_days": t_arr,
            "analytes": analytes,
            "n_rows": int(t_arr.size),
        }
    return out


parse_swiss_prealps_df = parse_swiss_prealps_table


# ---------------------------------------------------------------------------
# 6. Unified Stage 2.1c Evaluator & Cross-Scale Transfer Audit
# ---------------------------------------------------------------------------


def _choose_bands_and_tau0(t_days: np.ndarray, archive_cadence: str) -> tuple[tuple[tuple[str, float, float], ...], float]:
    if archive_cadence == "7hourly":
        return HIGHFREQ_7H_BANDS, float(fg1.default_tau0(t_days, max_tau0=0.25))
    if archive_cadence == "daily":
        return DAILY_COHERENCE_BANDS, float(fg1.default_tau0(t_days, max_tau0=0.50))
    return MONTHLY_WEEKLY_BANDS, 1.0


def evaluate_stage2_1c_pair(
    *,
    pair_name: str,
    archive: str,
    archive_cadence: str,
    pair_type: str,
    target_analyte: str,
    ref_analyte: str,
    t_y: np.ndarray,
    y_raw: np.ndarray,
    t_r: np.ndarray,
    r_raw: np.ndarray,
    t_q_y: np.ndarray | None = None,
    q_y: np.ndarray | None = None,
    t_q_r: np.ndarray | None = None,
    q_r: np.ndarray | None = None,
    role: str = "shared_forced",
    fit_lag: bool = True,
    fit_same_bottle_nugget: bool = True,
    include_diurnal: bool = False,
    max_exact_n: int | None = 850,
    n_surrogates: int = 100,
    run_bayesian: bool = True,
    n_is: int = 192,
    maxiter: int = 160,
    run_ref_step_guard: bool = True,
    pct_censored_y: float = 0.0,
    pct_censored_r: float = 0.0,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run full Stage 2.1c battery (A7 band coherence + Stage 1 A16 vs Stage 2 S2-P + 70/30 CRPS)."""
    ty = np.asarray(t_y, dtype=np.float64).ravel()
    yr = np.asarray(y_raw, dtype=np.float64).ravel()
    tr = np.asarray(t_r, dtype=np.float64).ravel()
    rr = np.asarray(r_raw, dtype=np.float64).ravel()

    t_code = canonicalize_indicator(target_analyte)
    r_code = canonicalize_indicator(ref_analyte)
    mask_y = np.isfinite(ty) & np.isfinite(yr) & ((yr > 0.0) if t_code not in LINEAR_ANALYTES else True)
    mask_r = np.isfinite(tr) & np.isfinite(rr) & ((rr > 0.0) if r_code not in LINEAR_ANALYTES else True)
    ty, yr = ty[mask_y], yr[mask_y]
    tr, rr = tr[mask_r], rr[mask_r]

    oy = np.argsort(ty)
    or_ = np.argsort(tr)
    ty, yr = ty[oy], yr[oy]
    tr, rr = tr[or_], rr[or_]

    # Trim to shared overlap window
    t_lo = max(float(ty[0]), float(tr[0]))
    t_hi = min(float(ty[-1]), float(tr[-1]))
    my = (ty >= t_lo - 1.0) & (ty <= t_hi + 1.0)
    mr = (tr >= t_lo - 1.0) & (tr <= t_hi + 1.0)
    ty, yr = ty[my], yr[my]
    tr, rr = tr[mr], rr[mr]

    yv = np.log(yr) if t_code not in LINEAR_ANALYTES else yr.copy()
    rv = np.log(rr) if r_code not in LINEAR_ANALYTES else rr.copy()

    span_yr_full = float((ty[-1] - ty[0]) / 365.25) if ty.size >= 2 else 0.0
    harmonics = 2 if span_yr_full >= 1.5 else 1
    diurn_y = diurnal_modulated_covariates(ty, annual_harmonics=harmonics) if include_diurnal else None
    diurn_r = diurnal_modulated_covariates(tr, annual_harmonics=harmonics) if include_diurnal else None

    ky, cov_y = align_flow_covariates(ty, t_q_y, q_y, extra_covariates=diurn_y)
    kr, cov_r = align_flow_covariates(tr, t_q_r, q_r, extra_covariates=diurn_r)
    ty, yv = ty[ky], yv[ky]
    tr, rv = tr[kr], rv[kr]

    if ty.size < 45 or tr.size < 45:
        raise ValueError(f"Insufficient aligned samples for {pair_name}: n_y={ty.size}, n_r={tr.size}")

    bands, tau0 = _choose_bands_and_tau0(ty, archive_cadence)

    # 1. Full-record A7 band-by-band coherence (uses ALL samples)
    a7_res = a7.run_a7_coherence_pilot_pair(
        t_target=ty,
        y_target=yv,
        t_ref=tr,
        y_ref=rv,
        target_covariates=cov_y,
        ref_covariates=cov_r,
        harmonics=harmonics,
        bands=bands,
        n_surrogates=n_surrogates,
        run_ref_trend_check=False,
        rng=np.random.default_rng(2026),
    )

    # 2. Exact Tier 1 Stage 2 Pairwise evaluation (contiguous unbroken window if n > max_exact_n)
    ty_e, yv_e, cov_y_e = select_contiguous_window(ty, yv, cov_y, max_n=max_exact_n, prefer="latest")
    tr_e, rv_e, cov_r_e = select_contiguous_window(tr, rv, cov_r, max_n=max_exact_n, prefer="latest")
    if max_exact_n is not None and (ty_e.size < ty.size or tr_e.size < tr.size):
        t_lo_e = max(float(ty_e[0]), float(tr_e[0]))
        t_hi_e = min(float(ty_e[-1]), float(tr_e[-1]))
        my_e = (ty_e >= t_lo_e - 1.0) & (ty_e <= t_hi_e + 1.0)
        mr_e = (tr_e >= t_lo_e - 1.0) & (tr_e <= t_hi_e + 1.0)
        ty_e, yv_e = ty_e[my_e], yv_e[my_e]
        tr_e, rv_e = tr_e[mr_e], rv_e[mr_e]
        cov_y_e = None if cov_y_e is None else cov_y_e[my_e]
        cov_r_e = None if cov_r_e is None else cov_r_e[mr_e]

    span_yr_e = float((ty_e[-1] - ty_e[0]) / 365.25)
    harmonics_e = 2 if span_yr_e >= 1.5 else 1

    eval_res = s2v.evaluate_real_pairwise_target(
        t_y=ty_e,
        y=yv_e,
        cov_y=cov_y_e,
        t_r=tr_e,
        r=rv_e,
        cov_r=cov_r_e,
        role=role,
        fit_lag=fit_lag,
        fit_same_bottle_nugget=fit_same_bottle_nugget,
        tau0=tau0,
        run_bayesian=run_bayesian,
        n_is=n_is,
        pair_name=pair_name,
        harmonics=harmonics_e,
        maxiter=maxiter,
        run_ref_step_guard=run_ref_step_guard,
    )

    solute_class = (
        "conservative"
        if t_code in CONSERVATIVE_SOLUTES
        else ("reactive" if t_code in REACTIVE_SOLUTES else "other")
    )
    a7_bands_compact = {
        b["band_name"]: {
            "r_obs": float(b["r_obs"]),
            "r_mag_obs": float(b.get("r_mag_obs", float("nan"))),
            "p_surr": float(b["p_value_surr"]),
            "p_mag_surr": float(b.get("p_value_mag_surr", float("nan"))),
            "group_delay_days": float(b.get("group_delay_days", float("nan"))),
        }
        for b in a7_res["bands"]
    }

    return {
        **eval_res,
        "archive": archive,
        "archive_cadence": archive_cadence,
        "pair_type": pair_type,
        "target_analyte": t_code,
        "ref_analyte": r_code,
        "solute_class": solute_class,
        "tau0_days": float(tau0),
        "include_diurnal": bool(include_diurnal),
        "n_diurnal_cols": int(0 if diurn_y is None else diurn_y.shape[1]),
        "flow_adjusted_y": bool(t_q_y is not None and q_y is not None),
        "flow_adjusted_r": bool(t_q_r is not None and q_r is not None),
        "n_y_full_a7": int(ty.size),
        "n_r_full_a7": int(tr.size),
        "pct_censored_y": float(pct_censored_y),
        "pct_censored_r": float(pct_censored_r),
        "a7_decision": a7_res["a7_decision"],
        "a7_max_r_annual_plus": float(
            max(a7_res["max_long_band_r"], a7_res["max_long_band_r_mag_excess"])
        ),
        "a7_bands": a7_bands_compact,
        "metadata": metadata or {},
    }


def compare_highfreq_vs_lowfreq_transfer(
    hf_results: list[dict[str, Any]],
    lf_results: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Compare high-frequency (7-hourly/daily) vs low-frequency (weekly/monthly) transfer stability."""
    lf_index = {
        (r["pair_type"], r["target_analyte"], r["ref_analyte"], r.get("metadata", {}).get("site_key", "")): r
        for r in lf_results
    }
    rows: list[dict[str, Any]] = []
    for hf in hf_results:
        key = (hf["pair_type"], hf["target_analyte"], hf["ref_analyte"], hf.get("metadata", {}).get("site_key", ""))
        lf = lf_index.get(key)
        if lf is None:
            for k2, v2 in lf_index.items():
                if k2[:3] == key[:3]:
                    lf = v2
                    break
        if lf is None:
            continue

        g_hf = float(hf["stage2_gamma_hat"])
        g_lf = float(lf["stage2_gamma_hat"])
        r2_hf = float(hf["r_eff_squared"])
        r2_lf = float(lf["r_eff_squared"])
        crps_hf = float(hf.get("holdout", {}).get("crps_improvement_pct", float("nan")))
        crps_lf = float(lf.get("holdout", {}).get("crps_improvement_pct", float("nan")))

        if r2_hf >= 0.25 and r2_lf >= 0.25 and abs(g_hf - g_lf) <= 0.5 * max(abs(g_hf), abs(g_lf), 0.25):
            regime = "SCALE_CONSISTENT"
        elif r2_hf >= 0.25 and r2_lf < 0.20:
            regime = "HF_ONLY_STORM_COUPLED_TRANSFER_BREAKDOWN"
        elif r2_hf < 0.20 and r2_lf >= 0.25:
            regime = "LF_ONLY_REGIONAL_COHERENCE"
        else:
            regime = "UNCOUPLED_OR_WEAK"

        rows.append(
            {
                "site_key": hf.get("metadata", {}).get("site_key", ""),
                "pair_type": hf["pair_type"],
                "target_analyte": hf["target_analyte"],
                "ref_analyte": hf["ref_analyte"],
                "solute_class": hf["solute_class"],
                "hf_cadence": hf["archive_cadence"],
                "lf_cadence": lf["archive_cadence"],
                "gamma_hf": round(g_hf, 3),
                "gamma_lf": round(g_lf, 3),
                "mu_tau_hf_d": round(float(hf["stage2_mu_tau_hat"]), 2),
                "mu_tau_lf_d": round(float(lf["stage2_mu_tau_hat"]), 2),
                "beta_c_hf": round(float(hf["stage2_beta_c_hat"]), 3),
                "beta_c_lf": round(float(lf["stage2_beta_c_hat"]), 3),
                "r_eff_sq_hf": round(r2_hf, 3),
                "r_eff_sq_lf": round(r2_lf, 3),
                "crps_imp_hf_pct": round(crps_hf, 2) if math.isfinite(crps_hf) else None,
                "crps_imp_lf_pct": round(crps_lf, 2) if math.isfinite(crps_lf) else None,
                "transfer_regime": regime,
            }
        )
    return rows
