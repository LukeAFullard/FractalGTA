"""Real-world USGS water-quality and streamflow validation of REML-Bochner GP and Regularized SF."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import gzip
import http.client
import io
import json
from multiprocessing import Pool
from pathlib import Path
import time
import urllib.error
import urllib.request

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fgta_stage1.covariates import flow_covariates
from fgta_scaling import (
    DAYS_PER_YEAR,
    compute_empirical_sf,
    compute_irregular_multitaper_psd,
    estimate_regularized_sf,
    estimate_reml_bochner_gp,
    eval_psd,
    ols_residuals,
)

DEFAULT_OUTPUT_DIR = Path(
    os.environ.get(
        "FGTA_SCALING_OUTPUT_DIR",
        str(Path(__file__).resolve().parents[1] / "outputs" / "usgs_validation"),
    )
)
ARTIFACT_DIR = DEFAULT_OUTPUT_DIR
SCRATCH_DIR = ARTIFACT_DIR / "scratch"
CACHE_DIR = SCRATCH_DIR / "usgs_cache"

EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


def _date_to_days(date_str: str) -> float:
    dt = datetime.strptime(date_str[:10], "%Y-%m-%d").replace(tzinfo=timezone.utc)
    return (dt - EPOCH).total_seconds() / 86400.0


def _download_bytes_with_retry(url: str, max_retries: int = 5, timeout: int = 120) -> bytes:
    """Download URL with gzip support, timeout, and exponential backoff on transient HTTP errors."""
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": "FractalGTA-Validation/1.0",
                "Accept-Encoding": "gzip",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
                if (resp.headers.get("Content-Encoding") or "").lower().strip() == "gzip":
                    raw = gzip.decompress(raw)
                return raw
        except (
            http.client.IncompleteRead,
            urllib.error.URLError,
            TimeoutError,
            OSError,
        ) as exc:
            last_exc = exc
            if attempt + 1 < max_retries:
                time.sleep(min(2.0 ** attempt, 12.0))
    raise RuntimeError(f"Failed to download {url} after {max_retries} attempts") from last_exc


def fetch_wqp_series(site_id: str, pcode: str) -> tuple[np.ndarray, np.ndarray]:
    """Fetch discrete grab-sample water-quality data from Water Quality Portal (cached)."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"wqp_{site_id}_{pcode}.csv"
    if not cache_path.exists():
        url = (
            f"https://www.waterqualitydata.us/data/Result/search?"
            f"siteid={site_id}&pCode={pcode}&mimeType=csv&zip=no&providers=NWIS&sorted=yes"
        )
        tmp_path = cache_path.with_suffix(".csv.tmp")
        tmp_path.write_bytes(_download_bytes_with_retry(url))
        tmp_path.replace(cache_path)

    txt = cache_path.read_text(encoding="utf-8", errors="replace")
    reader = csv.DictReader(io.StringIO(txt))
    by_day: dict[float, list[float]] = {}
    for row in reader:
        d_str = (row.get("ActivityStartDate") or "").strip()
        v_str = (row.get("ResultMeasureValue") or "").strip()
        if not d_str or not v_str:
            continue
        try:
            fv = float(v_str)
            if not np.isfinite(fv) or fv <= 0.0:
                continue
            td = _date_to_days(d_str)
        except Exception:
            continue
        by_day.setdefault(td, []).append(fv)

    if not by_day:
        raise RuntimeError(f"No valid positive numeric observations for WQP {site_id} pCode={pcode}")
    days = np.array(sorted(by_day.keys()), dtype=np.float64)
    vals = np.array([float(np.median(by_day[d])) for d in days], dtype=np.float64)
    return days, vals


def fetch_nwis_dv(site_no: str, pcode: str, start: str, end: str) -> tuple[np.ndarray, np.ndarray]:
    """Fetch USGS NWIS daily values JSON (cached), picking primary mean series with max coverage."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"nwis_dv_{site_no}_{pcode}_{start}_{end}.json"
    if not cache_path.exists():
        url = (
            f"https://waterservices.usgs.gov/nwis/dv/?format=json&sites={site_no}"
            f"&parameterCd={pcode}&startDT={start}&endDT={end}"
        )
        tmp_path = cache_path.with_suffix(".json.tmp")
        tmp_path.write_bytes(_download_bytes_with_retry(url))
        tmp_path.replace(cache_path)

    payload = json.loads(cache_path.read_text(encoding="utf-8"))
    ts_list = payload.get("value", {}).get("timeSeries", [])
    if not ts_list:
        raise RuntimeError(f"No NWIS dv timeSeries for {site_no} pCode={pcode}")

    candidates = []
    for ts in ts_list:
        options = ts.get("variable", {}).get("options", {}).get("option", [])
        stat_code = ""
        for opt in options:
            if opt.get("name") == "Statistic":
                stat_code = str(opt.get("optionCode", ""))
        raw_vals = ts.get("values", [{}])[0].get("value", [])
        parsed = []
        for item in raw_vals:
            v_str = item.get("value", "")
            dt_str = item.get("dateTime", "")
            if not dt_str or v_str in ("", "-999999", "-999999.0"):
                continue
            try:
                fv = float(v_str)
                if np.isfinite(fv) and fv >= 0.0:
                    parsed.append((_date_to_days(dt_str), fv))
            except Exception:
                continue
        is_mean = 1 if (stat_code == "00003" or stat_code == "") else 0
        candidates.append((is_mean, len(parsed), parsed))

    candidates.sort(key=lambda c: (c[0], c[1]), reverse=True)
    best = candidates[0][2]
    if not best:
        raise RuntimeError(f"Empty valid daily values for {site_no} pCode={pcode}")

    # Deduplicate/sort strictly ascending
    by_day = {d: v for d, v in best}
    days = np.array(sorted(by_day.keys()), dtype=np.float64)
    vals = np.array([by_day[d] for d in days], dtype=np.float64)
    return days, vals


def filter_date_window(
    t_days: np.ndarray,
    vals: np.ndarray,
    start_date: str,
    end_date: str,
) -> tuple[np.ndarray, np.ndarray]:
    t0 = _date_to_days(start_date)
    t1 = _date_to_days(end_date)
    mask = (t_days >= t0) & (t_days <= t1)
    return t_days[mask], vals[mask]


def subsample_irregular_cadence(
    t_days: np.ndarray,
    vals: np.ndarray,
    seed: int,
    step_days: float = 30.4375,
    jitter_days: float = 5.0,
    drop_prob: float = 0.05,
    max_tol_days: float = 12.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Subsample real observations onto irregular target visit dates without interpolation."""
    rng = np.random.default_rng(seed)
    t0 = float(t_days[0])
    t1 = float(t_days[-1])
    targets = np.arange(t0, t1 + 1e-9, step_days, dtype=np.float64)
    if targets.size > 2:
        targets = targets + rng.uniform(-jitter_days, jitter_days, size=targets.size)
        targets = np.clip(targets, t0, t1)
    chosen_idx = []
    seen = set()
    for tgt in targets:
        if rng.random() < drop_prob:
            continue
        pos = int(np.searchsorted(t_days, tgt))
        cand = []
        if pos < t_days.size:
            cand.append(pos)
        if pos > 0:
            cand.append(pos - 1)
        best_i = min(cand, key=lambda idx: abs(float(t_days[idx]) - tgt))
        if abs(float(t_days[best_i]) - tgt) <= max_tol_days and best_i not in seen:
            seen.add(best_i)
            chosen_idx.append(best_i)
    chosen_idx.sort()
    idx_arr = np.asarray(chosen_idx, dtype=np.int64)
    return t_days[idx_arr], vals[idx_arr]


def match_flow_at_times(
    t_wq: np.ndarray,
    t_q: np.ndarray,
    q_vals: np.ndarray,
    max_gap_days: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return boolean mask for t_wq and matched daily Q values within max_gap_days."""
    keep = np.zeros(t_wq.size, dtype=bool)
    q_out = np.zeros(t_wq.size, dtype=np.float64)
    for i, tw in enumerate(t_wq):
        pos = int(np.searchsorted(t_q, tw))
        cand = []
        if pos < t_q.size:
            cand.append(pos)
        if pos > 0:
            cand.append(pos - 1)
        if not cand:
            continue
        best_j = min(cand, key=lambda j: abs(float(t_q[j]) - float(tw)))
        if abs(float(t_q[best_j]) - float(tw)) <= max_gap_days:
            keep[i] = True
            q_out[i] = max(float(q_vals[best_j]), 1e-6)
    return keep, q_out[keep]


def compute_daily_fft_reference(
    t_days: np.ndarray,
    y_vals: np.ndarray,
    harmonics: int = 2,
    period: float = DAYS_PER_YEAR,
) -> dict:
    """Compute Hann-tapered daily FFT + log-binned slopes and annual-mean slope as continuous truth ref."""
    t_grid = np.arange(float(np.round(t_days[0])), float(np.round(t_days[-1])) + 0.5, 1.0, dtype=np.float64)
    y_dense = np.interp(t_grid, t_days, y_vals)
    resid = ols_residuals(t_grid, y_dense, harmonics=harmonics, period=period, include_trend=True)
    n = resid.size
    win = np.hanning(n)
    win = win / np.sqrt(np.mean(win ** 2))
    yf = np.fft.rfft(resid * win)
    freqs_day = np.fft.rfftfreq(n, d=1.0)
    psd = (np.abs(yf) ** 2) / n

    # Drop DC and frequencies above 0.35 d^-1 (Nyquist 0.5 rolloff)
    valid = (freqs_day >= 2.0 / n) & (freqs_day <= 0.35)
    f_v = freqs_day[valid]
    p_v = psd[valid]

    # Log-spaced bin means for clean OLS slopes without high-f density bias
    edges = np.geomspace(float(f_v[0]), float(f_v[-1]), 34)
    bin_f, bin_p = [], []
    for i in range(edges.size - 1):
        m = (f_v >= edges[i]) & (f_v < edges[i + 1] if i < edges.size - 2 else f_v <= edges[i + 1])
        if np.any(m):
            bin_f.append(float(np.exp(np.mean(np.log(f_v[m])))))
            bin_p.append(float(np.mean(p_v[m])))
    bf = np.asarray(bin_f, dtype=np.float64)
    bp = np.asarray(bin_p, dtype=np.float64)

    def _fit_slope(mask: np.ndarray) -> float | None:
        if np.sum(mask) < 4:
            return None
        slope, _ = np.polyfit(np.log10(bf[mask]), np.log10(bp[mask]), 1)
        return float(-slope)

    beta_global = _fit_slope(np.ones_like(bf, dtype=bool))
    beta_high = _fit_slope(bf >= (1.0 / 90.0))
    beta_low = _fit_slope(bf <= (1.0 / 60.0))

    # Annual means spectrum (Tu, Comte & Ruhi 2023 definition)
    yrs = np.array([datetime.fromtimestamp(d * 86400.0, tz=timezone.utc).year for d in t_grid], dtype=int)
    ann_vals = []
    ann_yrs = []
    for yr in range(int(yrs.min()), int(yrs.max()) + 1):
        m = yrs == yr
        if np.sum(m) >= 300:
            ann_yrs.append(float(yr))
            ann_vals.append(float(np.mean(y_dense[m])))
    beta_annual = None
    if len(ann_vals) >= 10:
        ay = np.asarray(ann_vals, dtype=np.float64)
        ax = np.asarray(ann_yrs, dtype=np.float64)
        # Detrend linear trend on annual means
        coef = np.polyfit(ax, ay, 1)
        ay_det = ay - np.polyval(coef, ax)
        w_a = np.hanning(ay_det.size)
        w_a /= np.sqrt(np.mean(w_a ** 2))
        pa = (np.abs(np.fft.rfft(ay_det * w_a)) ** 2) / ay_det.size
        fa = np.fft.rfftfreq(ay_det.size, d=1.0)
        ma = (fa > 0.0) & (fa <= 0.45)
        if np.sum(ma) >= 4:
            sa, _ = np.polyfit(np.log10(fa[ma]), np.log10(np.maximum(pa[ma], 1e-18)), 1)
            beta_annual = float(-sa)

    return {
        "n_daily": int(n),
        "beta_daily_global": beta_global,
        "beta_daily_high_sub90d": beta_high,
        "beta_daily_low_gt60d": beta_low,
        "beta_annual": beta_annual,
        "bin_f_yr": (bf * DAYS_PER_YEAR).tolist(),
        "bin_psd": bp.tolist(),
    }


def _bin_log_psd(freqs_day: np.ndarray, psd: np.ndarray, n_bins: int = 24) -> tuple[np.ndarray, np.ndarray]:
    m = (freqs_day > 0.0) & np.isfinite(psd) & (psd > 0.0)
    f = freqs_day[m]
    p = psd[m]
    edges = np.geomspace(float(f.min()), float(f.max()), n_bins + 1)
    bf, bp = [], []
    for i in range(n_bins):
        sel = (f >= edges[i]) & (f < edges[i + 1] if i < n_bins - 1 else f <= edges[i + 1])
        if np.any(sel):
            bf.append(float(np.exp(np.mean(np.log(f[sel])))))
            bp.append(float(np.mean(p[sel])))
    return np.asarray(bf, dtype=np.float64), np.asarray(bp, dtype=np.float64)


@dataclass(frozen=True)
class CaseSpec:
    case_id: str
    category: str  # "water_quality" or "streamflow"
    site_id: str
    site_label: str
    analyte_label: str
    source_kind: str  # "wqp" or "nwis_dv"
    pcode: str
    start_date: str
    end_date: str
    transform: str  # "raw", "log", "log1p"
    sampling_mode: str  # "raw_grab", "sub_monthly", "sub_biweekly", "sub_4day", "flow_adj_monthly"
    seed: int
    published_beta: str
    citation: str


CASES: list[CaseSpec] = [
    # --- Water Quality Cases ---
    CaseSpec(
        "biscuit_cl_1995_2004_biweekly",
        "water_quality",
        "USGS-01434025",
        "Biscuit Brook NY",
        "Chloride (raw)",
        "wqp",
        "00940",
        "1995-01-01",
        "2004-10-31",
        "raw",
        "sub_biweekly",
        101,
        "0.98 ± 0.27 (FFT+dealias); 1.12 ± 0.14 (Welch)",
        "Shaw et al. (2008), J. Hydrol. 348:245-256",
    ),
    CaseSpec(
        "biscuit_cl_1995_2004_monthly",
        "water_quality",
        "USGS-01434025",
        "Biscuit Brook NY",
        "Chloride (raw)",
        "wqp",
        "00940",
        "1995-01-01",
        "2004-10-31",
        "raw",
        "sub_monthly",
        102,
        "0.98 ± 0.27 (FFT+dealias); 1.12 ± 0.14 (Welch)",
        "Shaw et al. (2008), J. Hydrol. 348:245-256",
    ),
    CaseSpec(
        "biscuit_cl_30yr_monthly",
        "water_quality",
        "USGS-01434025",
        "Biscuit Brook NY",
        "log(Cl-)",
        "wqp",
        "00940",
        "1993-01-01",
        "2022-12-31",
        "log",
        "sub_monthly",
        103,
        "~1.05 ± 0.15 (1/f solutes); ~1.0 (Shaw 2008)",
        "Shaw et al. (2008); Kirchner & Neal (2013)",
    ),
    CaseSpec(
        "biscuit_cl_30yr_monthly_flowadj",
        "water_quality",
        "USGS-01434025",
        "Biscuit Brook NY",
        "log(Cl-) + flow_cov",
        "wqp",
        "00940",
        "1993-01-01",
        "2022-12-31",
        "log",
        "flow_adj_monthly",
        103,
        "~1.05 ± 0.15 (flow-adjusted 1/f)",
        "Kirchner & Neal (2013), PNAS 110(30):12213",
    ),
    CaseSpec(
        "biscuit_no3_30yr_monthly",
        "water_quality",
        "USGS-01434025",
        "Biscuit Brook NY",
        "log(NO3-)",
        "wqp",
        "00618",
        "1993-01-01",
        "2022-12-31",
        "log",
        "sub_monthly",
        104,
        "~1.05 ± 0.15 (1/f reactive & passive solutes)",
        "Kirchner & Neal (2013), PNAS 110(30):12213",
    ),
    CaseSpec(
        "raccoon_no3_sensor_monthly",
        "water_quality",
        "USGS-05484500",
        "Raccoon River Van Meter IA",
        "log(NO3 sensor)",
        "nwis_dv",
        "99133",
        "2012-06-01",
        "2024-10-31",
        "log1p",
        "sub_monthly",
        105,
        "~1.0 (1/f with 1yr & 0.5yr cycles)",
        "Zhang & Schilling (2005), Adv. Water Resour.",
    ),
    CaseSpec(
        "raccoon_no3_sensor_biweekly",
        "water_quality",
        "USGS-05484500",
        "Raccoon River Van Meter IA",
        "log(NO3 sensor)",
        "nwis_dv",
        "99133",
        "2012-06-01",
        "2024-10-31",
        "log1p",
        "sub_biweekly",
        106,
        "~1.0 (1/f with 1yr & 0.5yr cycles)",
        "Zhang & Schilling (2005), Adv. Water Resour.",
    ),
    CaseSpec(
        "mississippi_no3_30yr_grab",
        "water_quality",
        "USGS-07373420",
        "Mississippi R. St. Francisville LA",
        "log(NO3+NO2 real grab)",
        "wqp",
        "00631",
        "1993-01-01",
        "2023-12-31",
        "log",
        "raw_grab",
        107,
        "~1.05 ± 0.15 (1/f universal solute range)",
        "Kirchner & Neal (2013), PNAS 110(30):12213",
    ),
    CaseSpec(
        "potomac_cl_30yr_grab",
        "water_quality",
        "USGS-01646580",
        "Potomac R. Chain Bridge DC",
        "log(Cl- real grab)",
        "wqp",
        "00940",
        "1993-01-01",
        "2023-12-31",
        "log",
        "raw_grab",
        108,
        "~1.05 ± 0.15 (1/f catchment tracer)",
        "Godsey et al. (2010); Kirchner & Neal (2013)",
    ),
    CaseSpec(
        "lochvale_no3_grab",
        "water_quality",
        "USGS-401733105392404",
        "Loch Vale CO",
        "log(NO3+NO2 real grab)",
        "wqp",
        "00631",
        "1984-01-01",
        "2023-12-31",
        "log",
        "raw_grab",
        109,
        "~1.05 ± 0.15 (alpine catchment 1/f)",
        "Godsey et al. (2010); Kirchner & Neal (2013)",
    ),
    CaseSpec(
        "hubbard_spc_monthly",
        "water_quality",
        "USGS-08086212",
        "Hubbard Creek TX",
        "log(Sp. Conductance)",
        "nwis_dv",
        "00095",
        "1990-01-01",
        "2019-12-31",
        "log1p",
        "sub_monthly",
        110,
        "Daily sensor reference + flash catchment",
        "Compare vs. full 12,462-d sensor FFT",
    ),
    # --- Streamflow Regime & Bilinear Break Validation Cases ---
    CaseSpec(
        "hubbard_q_monthly",
        "streamflow",
        "USGS-08086212",
        "Hubbard Creek TX",
        "log1p(Q) monthly",
        "nwis_dv",
        "00060",
        "1990-01-01",
        "2019-12-31",
        "log1p",
        "sub_monthly",
        201,
        "White daily [-0.5,0.5] / White annual [-0.5,0.5]",
        "Tu, Comte & Ruhi (2023), Nat. Comms Fig. 1-2",
    ),
    CaseSpec(
        "newhalem_q_monthly",
        "streamflow",
        "USGS-12178100",
        "Newhalem Creek WA",
        "log1p(Q) monthly",
        "nwis_dv",
        "00060",
        "1990-01-01",
        "2019-12-31",
        "log1p",
        "sub_monthly",
        202,
        "Pink daily (0.5-1.5] / Blue annual (-1.5,-0.5]",
        "Tu, Comte & Ruhi (2023), Nat. Comms Fig. 1-2",
    ),
    CaseSpec(
        "newriver_q_monthly",
        "streamflow",
        "USGS-10255550",
        "New River CA",
        "log1p(Q) monthly",
        "nwis_dv",
        "00060",
        "1990-01-01",
        "2019-12-31",
        "log1p",
        "sub_monthly",
        203,
        "Red daily (1.5-2.5] / Pink annual (0.5-1.5]",
        "Tu, Comte & Ruhi (2023), Nat. Comms Fig. 1-2",
    ),
    CaseSpec(
        "satilla_q_monthly",
        "streamflow",
        "USGS-02228000",
        "Satilla River GA",
        "log1p(Q) monthly",
        "nwis_dv",
        "00060",
        "1990-01-01",
        "2019-12-31",
        "log1p",
        "sub_monthly",
        204,
        "Black daily (>2.5) / White annual [-0.5,0.5] (convex)",
        "Tu, Comte & Ruhi (2023), Nat. Comms Fig. 1-2",
    ),
    CaseSpec(
        "satilla_q_4day",
        "streamflow",
        "USGS-02228000",
        "Satilla River GA",
        "log1p(Q) 4-day (4 yr)",
        "nwis_dv",
        "00060",
        "2015-01-01",
        "2018-12-31",
        "log1p",
        "sub_4day",
        205,
        "Black daily (>2.5) -> low-f rollover (convex)",
        "Tu, Comte & Ruhi (2023), Nat. Comms Fig. 1-2",
    ),
    CaseSpec(
        "raccoon_q_4day",
        "streamflow",
        "USGS-05484500",
        "Raccoon River Van Meter IA",
        "log1p(Q) 4-day (4 yr)",
        "nwis_dv",
        "00060",
        "2018-01-01",
        "2021-12-31",
        "log1p",
        "sub_4day",
        206,
        "Convex break around ~18-45 d (daily ~2 -> low-f flat)",
        "Zhang & Schilling (2005), Adv. Water Resour.",
    ),
]


def _apply_transform(vals: np.ndarray, transform: str) -> np.ndarray:
    if transform == "raw":
        return vals.astype(np.float64)
    if transform == "log":
        return np.log(np.maximum(vals.astype(np.float64), 1e-6))
    if transform == "log1p":
        return np.log1p(np.maximum(vals.astype(np.float64), 0.0))
    raise ValueError(f"Unknown transform {transform}")


def _prepare_case_inputs(spec: CaseSpec) -> dict:
    """Download/load data synchronously, apply sampling mask & transform, and compute daily FFT if dense."""
    site_num = spec.site_id.replace("USGS-", "")
    if spec.source_kind == "wqp":
        t_raw, v_raw = fetch_wqp_series(spec.site_id, spec.pcode)
    else:
        t_raw, v_raw = fetch_nwis_dv(site_num, spec.pcode, "1983-01-01", "2024-12-31")

    t_win, v_win = filter_date_window(t_raw, v_raw, spec.start_date, spec.end_date)
    y_win = _apply_transform(v_win, spec.transform)

    daily_ref = None
    if spec.source_kind == "nwis_dv":
        # Compute continuous daily reference over longer 30yr or full sensor span
        if spec.pcode == "00060":
            t_full, v_full = filter_date_window(t_raw, v_raw, "1990-01-01", "2019-12-31")
        else:
            t_full, v_full = t_win, v_win
        daily_ref = compute_daily_fft_reference(t_full, _apply_transform(v_full, spec.transform))
        if spec.pcode == "00060":
            daily_ref_raw = compute_daily_fft_reference(t_full, v_full)
            daily_ref["raw_q_beta_daily_global"] = daily_ref_raw["beta_daily_global"]
            daily_ref["raw_q_beta_daily_high"] = daily_ref_raw["beta_daily_high_sub90d"]
            daily_ref["raw_q_beta_annual"] = daily_ref_raw["beta_annual"]

    cov = None
    if spec.sampling_mode in ("sub_monthly", "flow_adj_monthly"):
        t_sub, y_sub = subsample_irregular_cadence(
            t_win, y_win, spec.seed, step_days=30.4375, jitter_days=5.0, drop_prob=0.05, max_tol_days=14.0
        )
        if spec.sampling_mode == "flow_adj_monthly":
            tq, qv = fetch_nwis_dv(site_num, "00060", "1990-01-01", "2024-12-31")
            keep, q_matched = match_flow_at_times(t_sub, tq, qv)
            t_sub = t_sub[keep]
            y_sub = y_sub[keep]
            cov = flow_covariates(q_matched, times=t_sub, log_transform=True, harmonics=2, period=DAYS_PER_YEAR)
    elif spec.sampling_mode == "sub_biweekly":
        t_sub, y_sub = subsample_irregular_cadence(
            t_win, y_win, spec.seed, step_days=14.0, jitter_days=2.5, drop_prob=0.05, max_tol_days=6.5
        )
    elif spec.sampling_mode == "sub_4day":
        t_sub, y_sub = subsample_irregular_cadence(
            t_win, y_win, spec.seed, step_days=4.0, jitter_days=1.2, drop_prob=0.04, max_tol_days=1.9
        )
    elif spec.sampling_mode == "raw_grab":
        # Use genuine irregular grab timestamps directly; thin uniformly in count only if N > 360
        if t_win.size > 360:
            idx = np.unique(np.round(np.linspace(0, t_win.size - 1, 350)).astype(int))
            t_sub, y_sub = t_win[idx], y_win[idx]
        else:
            t_sub, y_sub = t_win, y_win
    else:
        raise ValueError(f"Unknown sampling_mode {spec.sampling_mode}")

    # Shift t_sub to start near 0 days for clean numerical display while preserving spacing
    t_rel = t_sub - t_sub[0]
    y_log_alt = _apply_transform(v_win, "log") if spec.transform == "raw" else None
    t_alt_sub = None
    if y_log_alt is not None:
        _, y_log_alt = subsample_irregular_cadence(
            t_win,
            y_log_alt,
            spec.seed,
            step_days=(14.0 if spec.sampling_mode == "sub_biweekly" else 30.4375),
            jitter_days=(2.5 if spec.sampling_mode == "sub_biweekly" else 5.0),
            drop_prob=0.05,
            max_tol_days=(6.5 if spec.sampling_mode == "sub_biweekly" else 14.0),
        )
        t_alt_sub = t_rel

    return {
        "spec": spec,
        "t_days": t_rel,
        "y": y_sub,
        "cov": cov,
        "daily_ref": daily_ref,
        "t_full_raw": (t_win - t_win[0]),
        "y_full_raw": y_win,
        "y_log_alt": y_log_alt,
        "span_yr": float((t_rel[-1] - t_rel[0]) / DAYS_PER_YEAR),
        "median_dt_days": float(np.median(np.diff(t_rel))),
        "date_range_obs": (
            datetime.fromtimestamp(float(t_sub[0]) * 86400.0, tz=timezone.utc).strftime("%Y-%m-%d"),
            datetime.fromtimestamp(float(t_sub[-1]) * 86400.0, tz=timezone.utc).strftime("%Y-%m-%d"),
        ),
    }


def _extract_res_dict(res) -> dict:
    return {
        "selected_model": res.selected_model,
        "beta_single": float(res.beta_single),
        "beta_low": float(res.beta_low),
        "beta_high": float(res.beta_high),
        "f_break_yr": float(res.f_break_yr) if res.f_break_yr is not None else None,
        "period_break_yr": float(res.period_break_yr) if res.period_break_yr is not None else None,
        "break_resolvable": bool(res.break_resolvable),
        "nugget_fraction": float(res.nugget_fraction) if res.nugget_fraction is not None else None,
        "delta_evidence": float(res.delta_evidence),
        "runtime_sec": float(res.runtime_sec),
        "max_cond_pocon": res.diagnostics.get("max_cond_pocon") if isinstance(res.diagnostics, dict) else None,
    }


def _evaluate_one_case(item: dict) -> dict:
    spec: CaseSpec = item["spec"]
    t = item["t_days"]
    y = item["y"]
    cov = item["cov"]
    dt_med = item["median_dt_days"]
    # For sub-monthly cadence (~4-day or biweekly), allow f_cut_day up to 0.5 / dt_med cleanly
    f_cut = min(0.5, max(0.5 / max(dt_med, 1.0), 0.15))
    # Cap sub-monthly cut at 0.45 d^-1 unless daily; 0.5 default already handles up to 2d Nyquist cleanly!
    f_cut = 0.5 if dt_med >= 1.5 else 0.5

    r_gp = estimate_reml_bochner_gp(t, y, harmonics=2, period=DAYS_PER_YEAR, include_trend=True, covariates=cov, f_cut_day=f_cut)
    r_gpt = estimate_reml_bochner_gp(
        t, y, harmonics=2, period=DAYS_PER_YEAR, include_trend=True, covariates=cov, f_cut_day=f_cut, robust_t_df=4.0
    )
    r_sf = estimate_regularized_sf(t, y, harmonics=2, period=DAYS_PER_YEAR, include_trend=True, covariates=cov, f_cut_day=f_cut)

    alt_log = None
    if item["y_log_alt"] is not None:
        r_gp_log = estimate_reml_bochner_gp(t, item["y_log_alt"], harmonics=2, period=DAYS_PER_YEAR)
        alt_log = _extract_res_dict(r_gp_log)

    # Save MT empirical binned curve + SF curve + GP posterior weights for plotting without recomputing
    resid = ols_residuals(t, y, harmonics=2, period=DAYS_PER_YEAR, include_trend=True, covariates=cov)
    f_mt, psd_mt, _, _ = compute_irregular_multitaper_psd(t, resid, harmonics=2, period=DAYS_PER_YEAR)
    bf_mt, bp_mt = _bin_log_psd(f_mt, psd_mt, n_bins=20)
    lags_sf, sf_obs, _ = compute_empirical_sf(t, resid)

    daily_ref = item["daily_ref"]
    daily_ref_compact = None
    if daily_ref is not None:
        daily_ref_compact = {k: v for k, v in daily_ref.items() if k not in ("bin_f_yr", "bin_psd")}

    print(
        f"  Done {spec.case_id:32s} N={t.size:3d} ({item['span_yr']:.1f}y, dt={dt_med:.1f}d) | "
        f"GP={r_gp.selected_model}({r_gp.beta_low:.2f}->{r_gp.beta_high:.2f}, bf={r_gp.delta_evidence:.1f}) | "
        f"GPt={r_gpt.selected_model}({r_gpt.beta_low:.2f}->{r_gpt.beta_high:.2f}) | "
        f"SF={r_sf.selected_model}({r_sf.beta_low:.2f}->{r_sf.beta_high:.2f})",
        flush=True,
    )

    return {
        "case_id": spec.case_id,
        "category": spec.category,
        "site_id": spec.site_id,
        "site_label": spec.site_label,
        "analyte_label": spec.analyte_label,
        "pcode": spec.pcode,
        "transform": spec.transform,
        "sampling_mode": spec.sampling_mode,
        "date_start": item["date_range_obs"][0],
        "date_end": item["date_range_obs"][1],
        "n_obs": int(t.size),
        "span_yr": round(item["span_yr"], 2),
        "median_dt_days": round(dt_med, 2),
        "published_beta": spec.published_beta,
        "citation": spec.citation,
        "daily_ref": daily_ref_compact,
        "daily_ref_plot": (
            {"f_yr": daily_ref["bin_f_yr"], "psd": daily_ref["bin_psd"]} if daily_ref is not None else None
        ),
        "mt_binned_plot": {"f_yr": (bf_mt * DAYS_PER_YEAR).tolist(), "psd": bp_mt.tolist()},
        "sf_plot": {"lags_yr": (lags_sf / DAYS_PER_YEAR).tolist(), "sf": sf_obs.tolist()},
        "gp": _extract_res_dict(r_gp),
        "gp_t": _extract_res_dict(r_gpt),
        "sf": _extract_res_dict(r_sf),
        "gp_log_alt": alt_log,
    }


def _plot_psd_panel(ax, rec: dict, title: str, ref_lines: list[tuple[float, str, str]] | None = None) -> None:
    """Plot empirical binned PSD (daily ref if present, else irregular M^2NuFFT) alongside GP, GPt, and SF PSDs."""
    # Choose reference empirical points for scale anchor
    if rec.get("daily_ref_plot") is not None:
        ef = np.asarray(rec["daily_ref_plot"]["f_yr"], dtype=np.float64)
        ep = np.asarray(rec["daily_ref_plot"]["psd"], dtype=np.float64)
        e_label = f"Full daily FFT (b={rec['daily_ref']['beta_daily_global']:.2f})"
    else:
        ef = np.asarray(rec["mt_binned_plot"]["f_yr"], dtype=np.float64)
        ep = np.asarray(rec["mt_binned_plot"]["psd"], dtype=np.float64)
        e_label = "Irregular binned PSD (M²NuFFT)"

    f_min = float(ef.min())
    f_max = float(ef.max())
    # Restrict irregular model comparison to observed irregular band (1/span up to 0.5*DAYS/dt)
    f_lo = max(1.0 / max(rec["span_yr"], 1.0), f_min)
    f_hi = min(0.5 * DAYS_PER_YEAR / max(rec["median_dt_days"], 1.0), f_max)
    fg_yr = np.geomspace(f_lo, f_hi, 180)
    fg_day = fg_yr / DAYS_PER_YEAR

    anchor_f = 1.0 if (f_lo <= 1.0 <= f_hi) else float(np.sqrt(f_lo * f_hi))
    anchor_idx_emp = int(np.argmin(np.abs(ef - anchor_f)))
    anchor_idx_mod = int(np.argmin(np.abs(fg_yr - anchor_f)))
    ep_norm = ep / ep[anchor_idx_emp]

    ax.loglog(ef, ep_norm, "o", color="0.35", markersize=4, alpha=0.8, label=e_label)

    for key, lbl_prefix, col, ls in [
        ("gp", "GP", "#1f77b4", "-"),
        ("gp_t", "GP(t)", "#17becf", "--"),
        ("sf", "Reg. SF", "#d62728", "-."),
    ]:
        r = rec[key]
        p_mod = eval_psd(
            fg_day,
            r["selected_model"],
            r["beta_low"],
            None if r["selected_model"] == "single" else r["beta_high"],
            None if r["f_break_yr"] is None else (r["f_break_yr"] / DAYS_PER_YEAR),
        )
        p_mod = p_mod / p_mod[anchor_idx_mod]
        if r["selected_model"] == "single":
            s_lbl = f"{lbl_prefix}: {r['beta_single']:.2f}"
        else:
            pb = r["period_break_yr"]
            s_lbl = f"{lbl_prefix}: {r['beta_low']:.2f}->{r['beta_high']:.2f} @{pb:.2f}y"
        ax.loglog(fg_yr, p_mod, linestyle=ls, color=col, linewidth=1.9, label=s_lbl)
        if r["selected_model"] != "single" and r["f_break_yr"] is not None:
            ax.axvline(r["f_break_yr"], color=col, linestyle=":", alpha=0.65, linewidth=1.2)

    if ref_lines:
        for b_ref, r_lbl, r_col in ref_lines:
            p_ref = (fg_yr / anchor_f) ** (-b_ref)
            ax.loglog(fg_yr, p_ref, linestyle=":", color=r_col, linewidth=1.6, label=r_lbl)

    ymin, ymax = ax.get_ylim()
    ax.set_ylim(ymin * 0.25, ymax * 2.5)
    ax.set_xlabel("Frequency (yr^-1)")
    ax.set_ylabel("Normalized PSD")
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=7.5, loc="lower left" if rec["gp"]["beta_low"] > 0.7 else "upper right", ncol=1)
    ax.grid(True, which="both", alpha=0.2)


def make_figure(records: list[dict]) -> None:
    """Create 2x3 USGS validation diagnostic PNG figure."""
    by_id = {r["case_id"]: r for r in records}
    plt.rcParams.update({"font.size": 9.2, "axes.titlesize": 10.2, "axes.labelsize": 9.2})
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 9.2), constrained_layout=True)

    # Panel A: Summary beta comparison across key sites
    ax = axes[0, 0]
    summary_specs = [
        ("biscuit_cl_1995_2004_biweekly", "Biscuit Cl\n95-04 (2wk)", (0.71, 1.25), 0.98),
        ("biscuit_cl_30yr_monthly", "Biscuit Cl\n30yr (1mo)", (0.90, 1.20), 1.05),
        ("biscuit_cl_30yr_monthly_flowadj", "Biscuit Cl\nFlow-Adj", (0.90, 1.20), 1.05),
        ("biscuit_no3_30yr_monthly", "Biscuit NO3\n30yr (1mo)", (0.90, 1.20), 1.05),
        ("raccoon_no3_sensor_monthly", "Raccoon NO3\n12yr (1mo)", (0.75, 1.25), None),
        ("mississippi_no3_30yr_grab", "Miss. NO3\n30yr grab", (0.90, 1.20), 1.05),
        ("lochvale_no3_grab", "Loch Vale\nNO3 grab", (0.90, 1.20), 1.05),
        ("hubbard_q_monthly", "Hubbard Q\nWhite", (-0.50, 0.50), None),
        ("newhalem_q_monthly", "Newhalem Q\nPink", (0.50, 1.50), None),
        ("satilla_q_4day", "Satilla Q\n4-day hi-f", (2.50, 2.95), None),
    ]
    xs = np.arange(len(summary_specs))
    for i, (cid, _, band, line_val) in enumerate(summary_specs):
        rec = by_id[cid]
        ax.fill_between([i - 0.36, i + 0.36], band[0], band[1], color="#dddddd", alpha=0.7, zorder=1)
        if line_val is not None:
            ax.plot([i - 0.36, i + 0.36], [line_val, line_val], color="0.3", linestyle="-", linewidth=1.3, zorder=2)
        if rec.get("daily_ref") is not None:
            dref = rec["daily_ref"]
            ref_b = dref["beta_daily_high_sub90d"] if "4day" in cid else dref["beta_daily_global"]
            if ref_b is not None:
                ax.scatter(
                    i, ref_b, marker="D", s=44, color="black", zorder=5,
                    label="Full daily FFT ref" if i == 4 else None,
                )
        # For high-f Satilla Q 4-day show beta_high; otherwise beta_single (comparable global effective exponent)
        val_gp = rec["gp"]["beta_high"] if "4day" in cid else rec["gp"]["beta_single"]
        val_gpt = rec["gp_t"]["beta_high"] if "4day" in cid else rec["gp_t"]["beta_single"]
        val_sf = rec["sf"]["beta_high"] if "4day" in cid else rec["sf"]["beta_single"]
        ax.scatter(i - 0.14, val_gp, s=42, color="#1f77b4", zorder=4, label="REML-Bochner GP" if i == 0 else None)
        ax.scatter(i, val_gpt, s=42, marker="^", color="#17becf", zorder=4, label="REML-Bochner GP(t)" if i == 0 else None)
        ax.scatter(i + 0.14, val_sf, s=42, marker="s", color="#d62728", zorder=4, label="Reg. SF Inv." if i == 0 else None)

    ax.fill_between([], [], [], color="#dddddd", alpha=0.7, label="Published range / 95% CI")
    ax.set_xticks(xs)
    ax.set_xticklabels([s[1] for s in summary_specs], rotation=35, ha="right", fontsize=7.8)
    ax.set_ylabel("Estimated Spectral Slope beta")
    ax.set_ylim(-0.6, 3.35)
    ax.set_title("A. Real USGS Estimates vs. Published beta & Daily Ref")
    ax.legend(frameon=False, fontsize=7.2, loc="upper left", ncol=2)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Biscuit Brook Cl- (1995-2004 biweekly vs Shaw et al. 2008 0.98)
    _plot_psd_panel(
        axes[0, 1],
        by_id["biscuit_cl_1995_2004_biweekly"],
        "B. Biscuit Brook Cl- (1995-2004, Biweekly Grab)",
        ref_lines=[(0.98, "Shaw 2008 FFT (0.98)", "black")],
    )
    axes[0, 1].legend(frameon=False, fontsize=7.4, loc="lower left", ncol=1)

    # Panel C: Raccoon River NO3 sensor (monthly vs full daily sensor FFT)
    _plot_psd_panel(
        axes[0, 2],
        by_id["raccoon_no3_sensor_monthly"],
        "C. Raccoon River NO3 Sensor (Monthly Sample vs Daily FFT)",
        ref_lines=[(1.00, "Zhang & Schilling 2005 (1/f)", "purple")],
    )
    axes[0, 2].legend(frameon=False, fontsize=7.4, loc="lower left", ncol=1)

    # Panel D: Mississippi R. St. Francisville real irregular grab NO3
    miss_rec = by_id["mississippi_no3_30yr_grab"]
    _plot_psd_panel(
        axes[1, 0],
        miss_rec,
        f"D. Mississippi R. St. Francisville NO3 (Real Grab, N={miss_rec['n_obs']})",
        ref_lines=[(1.05, "Kirchner & Neal 2013 (1.05)", "black")],
    )
    axes[1, 0].legend(frameon=False, fontsize=7.4, loc="lower left", ncol=1)

    # Panel E: Satilla River GA Q 4-day vs Daily FFT (Convex bilinear break: Black -> White)
    _plot_psd_panel(
        axes[1, 1],
        by_id["satilla_q_4day"],
        "E. Satilla R. GA Streamflow (4-day vs 30yr Daily FFT)",
    )
    axes[1, 1].legend(frameon=False, fontsize=7.3, loc="lower left", ncol=1)

    # Panel F: Raccoon River Q 4-day (Zhang & Schilling ~18-45d break)
    _plot_psd_panel(
        axes[1, 2],
        by_id["raccoon_q_4day"],
        "F. Raccoon R. IA Streamflow (4-day vs Zhang & Schilling Break)",
    )
    # Add reference break band ~18-45 days (P_b = 0.05 to 0.123 yr -> f_b = 8 to 20 yr^-1)
    axes[1, 2].axvspan(DAY_F_LOW := DAYS_PER_YEAR / 45.0, DAY_F_HIGH := DAYS_PER_YEAR / 18.0, color="#9467bd", alpha=0.14,
                       label="Z&S 2005 Q/BF break (18-45d)")
    axes[1, 2].legend(frameon=False, fontsize=7.2, loc="lower left", ncol=1)

    fig.suptitle("USGS Real-World Water-Quality & Streamflow Validation: REML-Bochner GP vs. Regularized SF", fontsize=12)
    out_png = ARTIFACT_DIR / "usgs_validation_diagnostics.png"
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    print(f"Saved diagnostic figure -> {out_png}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--replot-only", action="store_true")
    args = parser.parse_args()

    global ARTIFACT_DIR, SCRATCH_DIR, CACHE_DIR
    ARTIFACT_DIR = args.output_dir
    SCRATCH_DIR = ARTIFACT_DIR / "scratch"
    CACHE_DIR = SCRATCH_DIR / "usgs_cache"
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    json_path = SCRATCH_DIR / "usgs_validation_results.json"
    csv_path = SCRATCH_DIR / "usgs_validation_results.csv"

    if args.replot_only:
        records = json.loads(json_path.read_text(encoding="utf-8"))
        make_figure(records)
        return

    print("Fetching/loading USGS datasets into cache...", flush=True)
    t0 = time.perf_counter()
    prepared = [_prepare_case_inputs(spec) for spec in CASES]
    print(f"Prepared {len(prepared)} USGS test series in {time.perf_counter() - t0:.1f}s.", flush=True)

    print(f"Evaluating GP, GP(t), and Reg. SF across {args.workers} workers...", flush=True)
    t1 = time.perf_counter()
    with Pool(processes=args.workers) as pool:
        records = list(pool.map(_evaluate_one_case, prepared, chunksize=1))
    print(f"Completed all {len(records)} USGS evaluations in {time.perf_counter() - t1:.1f}s.", flush=True)

    json_path.write_text(json.dumps(records, indent=2), encoding="utf-8")

    csv_fields = [
        "case_id",
        "category",
        "site_id",
        "site_label",
        "analyte_label",
        "pcode",
        "sampling_mode",
        "date_start",
        "date_end",
        "n_obs",
        "span_yr",
        "median_dt_days",
        "published_beta",
        "citation",
        "daily_ref_global",
        "daily_ref_high_sub90d",
        "daily_ref_low_gt60d",
        "daily_ref_annual",
        "gp_model",
        "gp_beta_single",
        "gp_beta_low",
        "gp_beta_high",
        "gp_period_break_yr",
        "gp_nugget_frac",
        "gp_log_bf",
        "gp_runtime_s",
        "gpt_model",
        "gpt_beta_single",
        "gpt_beta_low",
        "gpt_beta_high",
        "gpt_period_break_yr",
        "gpt_log_bf",
        "gpt_runtime_s",
        "sf_model",
        "sf_beta_single",
        "sf_beta_low",
        "sf_beta_high",
        "sf_period_break_yr",
        "sf_delta_bic",
        "sf_runtime_s",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for r in records:
            dr = r.get("daily_ref") or {}
            writer.writerow(
                {
                    "case_id": r["case_id"],
                    "category": r["category"],
                    "site_id": r["site_id"],
                    "site_label": r["site_label"],
                    "analyte_label": r["analyte_label"],
                    "pcode": r["pcode"],
                    "sampling_mode": r["sampling_mode"],
                    "date_start": r["date_start"],
                    "date_end": r["date_end"],
                    "n_obs": r["n_obs"],
                    "span_yr": r["span_yr"],
                    "median_dt_days": r["median_dt_days"],
                    "published_beta": r["published_beta"],
                    "citation": r["citation"],
                    "daily_ref_global": dr.get("beta_daily_global", ""),
                    "daily_ref_high_sub90d": dr.get("beta_daily_high_sub90d", ""),
                    "daily_ref_low_gt60d": dr.get("beta_daily_low_gt60d", ""),
                    "daily_ref_annual": dr.get("beta_annual", ""),
                    "gp_model": r["gp"]["selected_model"],
                    "gp_beta_single": round(r["gp"]["beta_single"], 3),
                    "gp_beta_low": round(r["gp"]["beta_low"], 3),
                    "gp_beta_high": round(r["gp"]["beta_high"], 3),
                    "gp_period_break_yr": (
                        round(r["gp"]["period_break_yr"], 3) if r["gp"]["period_break_yr"] is not None else ""
                    ),
                    "gp_nugget_frac": round(r["gp"]["nugget_fraction"], 3),
                    "gp_log_bf": round(r["gp"]["delta_evidence"], 2),
                    "gp_runtime_s": round(r["gp"]["runtime_sec"], 2),
                    "gpt_model": r["gp_t"]["selected_model"],
                    "gpt_beta_single": round(r["gp_t"]["beta_single"], 3),
                    "gpt_beta_low": round(r["gp_t"]["beta_low"], 3),
                    "gpt_beta_high": round(r["gp_t"]["beta_high"], 3),
                    "gpt_period_break_yr": (
                        round(r["gp_t"]["period_break_yr"], 3) if r["gp_t"]["period_break_yr"] is not None else ""
                    ),
                    "gpt_log_bf": round(r["gp_t"]["delta_evidence"], 2),
                    "gpt_runtime_s": round(r["gp_t"]["runtime_sec"], 2),
                    "sf_model": r["sf"]["selected_model"],
                    "sf_beta_single": round(r["sf"]["beta_single"], 3),
                    "sf_beta_low": round(r["sf"]["beta_low"], 3),
                    "sf_beta_high": round(r["sf"]["beta_high"], 3),
                    "sf_period_break_yr": (
                        round(r["sf"]["period_break_yr"], 3) if r["sf"]["period_break_yr"] is not None else ""
                    ),
                    "sf_delta_bic": round(r["sf"]["delta_evidence"], 2),
                    "sf_runtime_s": round(r["sf"]["runtime_sec"], 2),
                }
            )

    make_figure(records)
    print(f"Saved JSON -> {json_path}")
    print(f"Saved CSV  -> {csv_path}")


if __name__ == "__main__":
    main()
