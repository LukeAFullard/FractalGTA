"""Real dated changes: wastewater treatment upgrades as a test of the known-date step test
(validation/usgs/DATED_CHANGE_PROTOCOL.md).

Usage (WORK holds the inputs and outputs; CACHE the downloaded USGS and NLDI files):
  python -I dated_changes.py effluent DMRDIR STATE OUT.csv     monthly effluent TN/TP loads of one state's DMR files
  python -I dated_changes.py select WORK CACHE [threads]       WORK/monthly/*.csv + WORK/outfalls.csv -> cases.csv
  python -I dated_changes.py run WORK CACHE [workers]          the step tests -> WORK/runs/*.json
  python -I dated_changes.py score WORK                        criteria K1, K2 and the reported tables
  python -I dated_changes.py posthoc WORK CACHE                analysis done after the result (labelled)

Inputs: EPA ECHO state DMR files (NPDES_by_state_year/ST_FYyyyy_NPDES_DMRS_LIMITS.zip, FY2009-2026) and the NPDES
outfall layer (npdes_outfalls_layer.csv, cut to WORK/outfalls.csv). River data: USGS Samples API and NWIS daily
values (usgs_data.py), basins and river network from the NLDI.
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import io
import json
import urllib.parse
import zipfile
import zlib
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.path import Path as MPath

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import usgs_data as ud  # noqa: E402

_get0 = ud._get


def _get_retry(url: str, timeout: int = 300, tries: int = 6) -> bytes:
    """usgs_data._get, also retrying truncated transfers (http.client.IncompleteRead, RemoteDisconnected)."""
    import http.client
    import time
    for k in range(tries):
        try:
            return _get0(url, timeout=timeout, tries=tries)
        except http.client.HTTPException:
            if k == tries - 1:
                raise
            time.sleep(5 * 2 ** k)


ud._get = _get_retry

NLDI = "https://api.water.usgs.gov/nldi/linked-data"
SITE_URL = "https://waterservices.usgs.gov/nwis/site/"
SUMMARY_URL = "https://api.waterdata.usgs.gov/samples-data/summary/"
WY0, WY1 = "2008-10-01", "2025-09-30"            # water years 2009-2025
PCODES = {"TN": ["00600", "62855", "00625", "00631"], "TP": ["00665"]}
THRESH = {"TN": 25.0, "TP": 2.5}                 # kg/d, step 1
RATIO = 0.6
P_MIN = 0.05
NAV_KM = 300
B = 999
# Amendment A1 (DATED_CHANGE_PROTOCOL.md): no ratio gate at the gauge. FGTA_DATED_AS_WRITTEN=1 gives the selection as
# first written.
GAUGE_ANY_CUT = os.environ.get("FGTA_DATED_AS_WRITTEN") != "1"
CFS = 0.028316846592                             # m3/s per ft3/s


# ============================================================================ effluent (protocol "Data")
def effluent(raw: Path, st: str, out: Path):
    cols = ["EXTERNAL_PERMIT_NMBR", "PERM_FEATURE_NMBR", "PERM_FEATURE_TYPE_CODE", "PARAMETER_CODE",
            "MONITORING_LOCATION_CODE", "STATISTICAL_BASE_CODE", "DMR_UNIT_DESC", "DMR_VALUE_NMBR",
            "MONITORING_PERIOD_END_DATE", "NODI_CODE"]
    keep = {"00600": "TN", "00665": "TP", "50050": "Q"}
    parts = []
    for f in sorted(raw.glob(f"{st}_FY*_NPDES_DMRS_LIMITS.zip")):
        with zipfile.ZipFile(f) as z:
            name = [n for n in z.namelist() if n.endswith("_DMRS.csv")][0]
            for ch in pd.read_csv(z.open(name), dtype=str, usecols=cols, chunksize=500_000):
                ch = ch[ch.PARAMETER_CODE.isin(keep) & (ch.PERM_FEATURE_TYPE_CODE == "EXO")
                        & (ch.MONITORING_LOCATION_CODE == "1") & ch.DMR_VALUE_NMBR.notna()]
                parts.append(ch)
    d = pd.concat(parts, ignore_index=True)
    d["v"] = pd.to_numeric(d.DMR_VALUE_NMBR, errors="coerce")
    d["end"] = pd.to_datetime(d.MONITORING_PERIOD_END_DATE, format="%m/%d/%Y", errors="coerce")
    d = d.dropna(subset=["v", "end"])
    d["month"] = d.end.dt.to_period("M")
    d["par"] = d.PARAMETER_CODE.map(keep)
    days = d.month.dt.days_in_month
    LB = 0.45359237
    d["kgd"] = np.nan
    for (u, s), c in {("lb/d", "MK"): LB, ("kg/d", "MK"): 1.0}.items():
        m = (d.DMR_UNIT_DESC == u) & (d.STATISTICAL_BASE_CODE == s)
        d.loc[m, "kgd"] = d.v[m] * c
    for u, c in (("lb/mo", LB), ("kg/mo", 1.0)):
        m = (d.DMR_UNIT_DESC == u) & (d.STATISTICAL_BASE_CODE == "MP")
        d.loc[m, "kgd"] = d.v[m] * c / days[m]
    conc = d[(d.DMR_UNIT_DESC == "mg/L") & (d.STATISTICAL_BASE_CODE == "MK") & d.par.isin(["TN", "TP"])]
    q = d[(d.par == "Q") & (d.STATISTICAL_BASE_CODE == "MK") & d.DMR_UNIT_DESC.isin(["MGD", "gal/d"])].copy()
    q["mgd"] = np.where(q.DMR_UNIT_DESC == "MGD", q.v, q.v / 1e6)
    key = ["EXTERNAL_PERMIT_NMBR", "PERM_FEATURE_NMBR", "month"]
    qm = q.groupby(key).mgd.max().rename("mgd").reset_index()
    cm = conc.groupby(key + ["par"]).v.max().rename("mgl").reset_index().merge(qm, on=key)
    cm["kgd_c"] = cm.mgl * cm.mgd * 3.785411784
    ld = d[d.kgd.notna() & d.par.isin(["TN", "TP"])].groupby(key + ["par"]).kgd.max().reset_index()
    m = cm.merge(ld, on=key + ["par"], how="outer")
    m["load"] = m.kgd.fillna(m.kgd_c)
    m["src"] = np.where(m.kgd.notna(), "load", "conc x flow")
    fac = m.groupby(["EXTERNAL_PERMIT_NMBR", "month", "par"]).agg(load=("load", "sum"), n_out=("load", "size"),
                                                                   src=("src", "first")).reset_index()
    qf = qm.groupby(["EXTERNAL_PERMIT_NMBR", "month"]).mgd.sum().rename("mgd").reset_index()
    fac = fac.merge(qf, on=["EXTERNAL_PERMIT_NMBR", "month"], how="left")
    fac["month"] = fac.month.astype(str)
    fac.to_csv(out, index=False)
    print(len(fac), fac.EXTERNAL_PERMIT_NMBR.nunique(), fac.src.value_counts().to_dict())


# ============================================================================ step 1: events
MONTH0 = pd.Period("2008-10", "M")
MONTHS = pd.period_range("2008-10", "2026-09", freq="M")


def clean_series(load: pd.Series) -> pd.Series:
    """Monthly loads indexed by Period, cleaned (<= 0 and > 10 x the median removed), on the full month grid."""
    s = load[load > 0]
    s = s[s <= 10 * s.median()]
    return s.reindex(MONTHS)


def event_rule(v: np.ndarray, thr: float):
    """Protocol step 1 on a monthly array on MONTHS: (index, ratio, pre, post) of the smallest post / pre, or None.
    A window needs at least 12 of its 24 months with a value."""
    best = None
    for i in range(24, len(v) - 29):
        a, b = v[i - 24:i], v[i + 6:i + 30]
        if np.isfinite(a).sum() < 12 or np.isfinite(b).sum() < 12:
            continue
        pre, post = np.nanmedian(a), np.nanmedian(b)
        if pre <= 0:
            continue
        if best is None or post / pre < best[1]:
            best = (i, post / pre, pre, post)
    if best is None:
        return None
    return best + (bool(best[1] <= RATIO and best[2] - best[3] >= thr),)


def load_monthly(work: Path) -> dict:
    """(permit, par) -> cleaned monthly series on MONTHS."""
    out = {}
    for f in sorted((work / "monthly").glob("*.csv")):
        d = pd.read_csv(f, dtype={"EXTERNAL_PERMIT_NMBR": str})
        for (pid, par), g in d.groupby(["EXTERNAL_PERMIT_NMBR", "par"]):
            s = pd.Series(g.load.to_numpy(float), index=pd.PeriodIndex(g.month, freq="M")).groupby(level=0).sum()
            out[(pid, par)] = clean_series(s)
    return out


# ============================================================================ network helpers (cached)
def cached(cache: Path, name: str, url: str, kind="json"):
    f = cache / "net" / name
    if f.exists():
        txt = f.read_text()
    else:
        f.parent.mkdir(parents=True, exist_ok=True)
        try:
            txt = ud._get(url, timeout=180).decode()
        except Exception as e:                                   # noqa: BLE001
            if "404" in repr(e) or "400" in repr(e):
                txt = ""
            else:
                raise
        f.write_text(txt)
    if kind == "json":
        return json.loads(txt) if txt.strip() else None
    return txt


def comid_at(cache, lon, lat):
    d = cached(cache, f"pos_{lon:.5f}_{lat:.5f}.json",
               f"{NLDI}/comid/position?coords=POINT({lon}%20{lat})&f=json")
    try:
        return str(d["features"][0]["properties"]["comid"])
    except (TypeError, KeyError, IndexError):
        return None


def nav_sites(cache, comid, mode):
    d = cached(cache, f"nav_{mode}_{comid}.json", f"{NLDI}/comid/{comid}/navigation/{mode}/nwissite?distance={NAV_KM}&f=json")
    if not d:
        return []
    return sorted({f["properties"]["identifier"].removeprefix("USGS-") for f in d["features"]
                   if f["properties"]["identifier"].startswith("USGS-")})


def site_info(cache, sites):
    """Sites with daily discharge (00060): {site: drainage area (sq mi) or nan}."""
    out = {}
    for k in range(0, len(sites), 100):
        chunk = sites[k:k + 100]
        q = dict(format="rdb", sites=",".join(chunk), siteOutput="expanded", hasDataTypeCd="dv", parameterCd="00060")
        name = "site_" + format(zlib.crc32(",".join(chunk).encode()), "08x") + ".rdb"
        txt = cached(cache, name, SITE_URL + "?" + urllib.parse.urlencode(q), kind="text")
        if not txt.strip():
            continue
        t = pd.read_csv(io.StringIO(txt), sep="\t", comment="#", dtype=str).iloc[1:]
        for _, r in t.iterrows():
            out[r.site_no] = float(r.drain_area_va) if str(r.drain_area_va) not in ("nan", "") else np.nan
    return out


def basin_paths(cache, site):
    d = cached(cache, f"basin_{site}.json", f"{NLDI}/nwissite/USGS-{site}/basin?f=json")
    if not d or not d.get("features"):
        return None
    g = d["features"][0]["geometry"]
    polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
    return [MPath(np.asarray(p[0])) for p in polys]          # outer rings


def in_basin(paths, lon, lat):
    pts = np.column_stack([lon, lat])
    inside = np.zeros(len(pts), bool)
    for p in paths:
        (x0, y0), (x1, y1) = p.vertices.min(axis=0), p.vertices.max(axis=0)
        box = (pts[:, 0] >= x0) & (pts[:, 0] <= x1) & (pts[:, 1] >= y0) & (pts[:, 1] <= y1) & ~inside
        if box.any():
            inside[np.flatnonzero(box)[p.contains_points(pts[box])]] = True
    return inside


def catalogue_ok(cache, site, par, t0: pd.Period):
    """Catalogue screen: enough results of the constituent spanning t0 - 3 yr .. t0 + 6 mo + 3 yr."""
    txt = cached(cache, f"sum_{site}.csv", SUMMARY_URL + f"USGS-{site}?mimeType=text%2Fcsv", kind="text")
    if not txt.strip():
        return False
    s = pd.read_csv(io.StringIO(txt), dtype=str)
    u = s.characteristicUserSupplied.fillna("")
    if par == "TN":
        m = u.str.startswith("Total nitrogen (nitrate + nitrite + total ammonia + organic nitrogen) as nitrogen, water, unfiltered") \
            | u.str.startswith("Total ammonia (NH4+ and NH3) plus organic nitrogen as nitrogen, water, unfiltered")
    else:
        m = u == "Phosphorus as phosphorus, water, unfiltered"
    s = s[m]
    if s.empty:
        return False
    first = pd.to_datetime(s.firstActivity).min()
    last = pd.to_datetime(s.mostRecentActivity).max()
    lo = (t0 - 36).to_timestamp()
    hi = (t0 + 6 + 36).to_timestamp()
    return bool(pd.to_numeric(s.resultCount).max() >= 48 and first <= lo and last >= hi)


# ============================================================================ river records
def river(cache, site, par):
    """(daily samples table: date, value, censored) for WY2009-2025, or None."""
    rc = cache / "wq"
    if par == "TP":
        raw = ud.fetch_samples(site, "00665", WY0, WY1, rc)
        if raw.empty:
            return None
        g, _, _ = ud.tidy_samples(raw)
        return g[["date", "value", "censored"]]
    tabs = {}
    for pc in PCODES["TN"]:
        raw = ud.fetch_samples(site, pc, WY0, WY1, rc)
        if not raw.empty:
            g, _, _ = ud.tidy_samples(raw)
            tabs[pc] = g.set_index("date")[["value", "censored"]]
    rows = {}
    for pc in ("00600", "62855"):
        if pc in tabs:
            for dte, r in tabs[pc].iterrows():
                rows.setdefault(dte, (r.value, bool(r.censored)))
    if "00625" in tabs and "00631" in tabs:
        both = tabs["00625"].join(tabs["00631"], lsuffix="_k", rsuffix="_n", how="inner")
        for dte, r in both.iterrows():
            rows.setdefault(dte, (r.value_k + r.value_n, bool(r.censored_k)))
    if not rows:
        return None
    return pd.DataFrame([(d_, v, c) for d_, (v, c) in sorted(rows.items())], columns=["date", "value", "censored"])


def flow(cache, site):
    """Daily discharge, WY2009-2025; empty when the gauge has none in the window."""
    try:
        q = ud.fetch_daily_q(site, WY0, WY1, cache / "dv")
    except (IndexError, KeyError, pd.errors.EmptyDataError):
        return pd.DataFrame({"date": pd.to_datetime([]), "q": []})
    q["date"] = pd.to_datetime(q.date)
    return q


def record_ok(dates: pd.Series, t0: pd.Period):
    a = dates[dates < t0.to_timestamp()]
    b = dates[dates >= (t0 + 6).to_timestamp()]
    return bool(len(a) >= 24 and a.dt.year.nunique() >= 3 and (a.max() - a.min()).days >= 3 * 365 - 31
                and len(b) >= 24 and b.dt.year.nunique() >= 3 and (b.max() - b.min()).days >= 3 * 365 - 31)


# ============================================================================ selection (steps 2-7)
def total_upstream(series: dict, permits: list, par: str):
    """T(m) on MONTHS from the permits' cleaned series: internal gaps interpolated, held at the nearest value outside
    a permit's record; also returns each permit's first and last month with a value."""
    T = np.zeros(len(MONTHS))
    spans = {}
    for pid in permits:
        s = series.get((pid, par))
        if s is None or s.notna().sum() == 0:
            continue
        v = s.to_numpy(float)
        ok = np.isfinite(v)
        i0, i1 = np.flatnonzero(ok)[[0, -1]]
        T += np.interp(np.arange(len(v)), np.flatnonzero(ok), v[ok])
        spans[pid] = (i0, i1, v)
    return T, spans


def select(work: Path, cache: Path, threads: int = 4):
    series = load_monthly(work)
    ev = []
    for (pid, par), s in series.items():
        r = event_rule(s.to_numpy(float), THRESH[par])
        if r is not None:
            ev.append(dict(permit=pid, par=par, month=str(MONTHS[r[0]]), ratio=r[1], pre=r[2], post=r[3], event=r[4]))
    E = pd.DataFrame(ev)
    E.to_csv(work / "effluent_events.csv", index=False)
    E = E[E.event].reset_index(drop=True)
    print(f"effluent events: TN {int((E.par == 'TN').sum())}, TP {int((E.par == 'TP').sum())}", flush=True)
    O = pd.read_csv(work / "outfalls.csv", dtype=str)
    O["lat"] = pd.to_numeric(O.LATITUDE83, errors="coerce")
    O["lon"] = pd.to_numeric(O.LONGITUDE83, errors="coerce")
    O = O.dropna(subset=["lat", "lon"]).drop_duplicates(["EXTERNAL_PERMIT_NMBR", "lat", "lon"])
    has = {par: {pid for (pid, p) in series if p == par} for par in ("TN", "TP")}
    Opar = {par: O[O.EXTERNAL_PERMIT_NMBR.isin(has[par])].reset_index(drop=True) for par in ("TN", "TP")}
    log = []

    def downstream(i):
        e = E.loc[i]
        locs = O[O.EXTERNAL_PERMIT_NMBR == e.permit][["lon", "lat"]].to_numpy()
        if len(locs) == 0:
            return i, None, [], []
        comids = sorted({c for lon, lat in locs if (c := comid_at(cache, lon, lat))})
        dn = sorted({s for c in comids for s in nav_sites(cache, c, "DM")})
        up = sorted({s for c in comids for s in nav_sites(cache, c, "UM")})
        return i, comids, dn, up

    with ThreadPoolExecutor(threads) as ex:
        nav = {i: (c, dn, up) for i, c, dn, up in ex.map(downstream, range(len(E)))}
    allsites = sorted({s for c, dn, up in nav.values() for s in dn + up})
    info = site_info(cache, allsites)
    print(f"sites on the network: {len(allsites)}, with daily discharge: {len(info)}", flush=True)

    memo = {}
    import threading
    from collections import defaultdict
    locks = defaultdict(threading.Lock)
    glock = threading.Lock()

    def gauge_case(site, par, ev_month, ev_permit):
        """Steps 2-5 at one gauge. Returns (status, details). One thread per gauge at a time (shared cache files)."""
        key = (site, par, ev_month)
        with glock:
            lk = locks[site]
        with lk:
            if key in memo:
                return memo[key]
            try:
                res = _gauge_case(site, par, ev_month)
            except Exception as e:                               # noqa: BLE001  (logged, gauge excluded)
                res = ("error: " + repr(e)[:150], {})
            memo[key] = res
            return res

    def _gauge_case(site, par, ev_month):
        t_ev = pd.Period(ev_month, "M")
        if not catalogue_ok(cache, site, par, t_ev):
            return "catalogue", {}
        q = flow(cache, site)
        days = pd.date_range(WY0, WY1, freq="D")
        cov = q.date.isin(days).sum() / len(days)
        if cov < 0.9:
            return "discharge < 90%", {}
        paths = basin_paths(cache, site)
        if paths is None:
            return "no basin", {}
        Op = Opar[par]                                       # outfalls of permits that report this constituent
        inb = in_basin(paths, Op.lon.to_numpy(), Op.lat.to_numpy())
        permits = sorted(set(Op.EXTERNAL_PERMIT_NMBR[inb]))
        T, spans = total_upstream(series, permits, par)
        r = event_rule(T, THRESH[par])
        if r is None or not (r[4] if not GAUGE_ANY_CUT else r[2] - r[3] >= THRESH[par]):
            return "no gauge-level event", {"permits": len(permits)}
        i, ratio, pre, post, _ = r
        t0 = MONTHS[i]
        lo, hi = i - 24, i + 29
        bad = [pid for pid, (i0, i1, v) in spans.items() if i0 > lo or i1 < hi]
        prev = {pid: np.nanmedian(np.interp(np.arange(len(v)), np.flatnonzero(np.isfinite(v)), v[np.isfinite(v)])[lo:i])
                for pid, (i0, i1, v) in spans.items()}
        share_bad = sum(prev[p] for p in bad) / max(sum(prev.values()), 1e-12)
        if share_bad >= 0.10:
            return "gap in a large permit", {"t0": str(t0)}
        wq = river(cache, site, par)
        if wq is None:
            return "no samples", {"t0": str(t0)}
        wq["date"] = pd.to_datetime(wq.date)
        if not record_ok(wq.date, t0):
            return "record too short around t0", {"t0": str(t0)}
        pre_s = wq[wq.date < t0.to_timestamp()].merge(q, on="date")
        pre_s = pre_s[(pre_s.q > 0) & (pre_s.value > 0)]
        dL = post - pre
        rr = dL / (86.4 * pre_s.q.to_numpy() * CFS * pre_s.value.to_numpy())
        P = float(np.mean(np.log10(np.maximum(1 + rr, 0.05))))
        det = dict(t0=str(t0), ratio=ratio, pre=pre, post=post, dL=dL, P=P, n_pre=int(len(pre_s)), permits=len(permits),
                   event_permits=";".join(pid for pid in permits
                                          if (pid, par) in ev_index and ev_index[(pid, par)]),
                   share_gap=share_bad)
        if abs(P) < P_MIN:
            return "|P| < 0.05", det
        return "kept", det

    ev_index = {(r.permit, r.par): True for r in E.itertuples()}
    def screen(i):
        e = E.loc[i]
        c, dn, up = nav[i]
        if c is None:
            return i, [dict(permit=e.permit, par=e.par, site="", status="no outfall location")], None, 0
        cand = sorted([s for s in dn if s in info], key=lambda s: (np.nan_to_num(info[s], nan=1e12), s))
        kept, lg = [], []
        for s in cand:
            st, det = gauge_case(s, e.par, e.month, e.permit)
            lg.append(dict(permit=e.permit, par=e.par, site=s, area=info[s], status=st, **det))
            if st == "kept":
                kept.append((s, det))
        case = None
        if kept:
            s, det = kept[0]                                   # nearest: smallest drainage area
            case = dict(event_permit=e.permit, par=e.par, site=s, area=info[s], **det,
                        farther=";".join(k for k, _ in kept[1:]))
        return i, lg, case, len(cand)

    cases = []
    with ThreadPoolExecutor(threads) as ex:
        for k, (i, lg, case, nc) in enumerate(ex.map(screen, range(len(E)))):
            log += lg
            if case:
                cases.append(case)
            print(f"{k + 1}/{len(E)} {E.permit[i]} {E.par[i]}: {nc} gauges, {int(case is not None)} kept", flush=True)
    pd.DataFrame(log).to_csv(work / "select_log.csv", index=False)
    C = pd.DataFrame(cases)
    if C.empty:
        print("no cases")
        return
    C = C.sort_values(["site", "par", "area"]).drop_duplicates(["site", "par"]).reset_index(drop=True)
    # controls (step 7): nearest gauge upstream on the main stem whose basin has none of the event's outfalls
    ctrl = []
    for _, cse in C.iterrows():
        evp = [p for p in str(cse.event_permits).split(";") if p] or [cse.event_permit]
        locs = O[O.EXTERNAL_PERMIT_NMBR.isin(evp)][["lon", "lat"]].to_numpy()
        ups = sorted({s for p in evp for i in E.index[(E.permit == p) & (E.par == cse.par)] for s in nav[i][2]})
        cand = sorted([s for s in ups if s in info], key=lambda s: (-np.nan_to_num(info[s], nan=-1), s))
        found = None
        for s in cand:
            paths = basin_paths(cache, s)
            if paths is None or in_basin(paths, locs[:, 0], locs[:, 1]).any():
                continue
            t0 = pd.Period(cse.t0, "M")
            if not catalogue_ok(cache, s, cse.par, t0):
                continue
            q = flow(cache, s)
            if q.date.isin(pd.date_range(WY0, WY1, freq="D")).sum() / len(pd.date_range(WY0, WY1, freq="D")) < 0.9:
                continue
            wq = river(cache, s, cse.par)
            if wq is None:
                continue
            wq["date"] = pd.to_datetime(wq.date)
            if record_ok(wq.date, t0):
                found = s
                break
        if found:
            ctrl.append(dict(case_site=cse.site, par=cse.par, site=found, area=info[found], t0=cse.t0))
    C.to_csv(work / "cases.csv", index=False)
    pd.DataFrame(ctrl).to_csv(work / "controls.csv", index=False)
    print(f"cases: {len(C)} (TN {int((C.par == 'TN').sum())}, TP {int((C.par == 'TP').sum())}); controls: {len(ctrl)}")


# ============================================================================ the test
def one(args):
    work, cache, kind, site, par, t0 = args
    out = work / "runs" / f"{kind}_{site}_{par}.json"
    if out.exists():
        return out.name
    import fgta_wq as fw
    from fgta_wq.changes import step_column
    from fgta_wq.design import flow_features, harmonics, trend_column
    t0p = pd.Period(t0, "M")
    wq = river(cache, site, par)
    wq["date"] = pd.to_datetime(wq.date)
    q = flow(cache, site)
    wq = wq[(wq.date < t0p.to_timestamp()) | (wq.date >= (t0p + 6).to_timestamp())]
    wq = wq.merge(q, on="date")
    wq = wq[(wq.q > 0) & (wq.value > 0)].sort_values("date").reset_index(drop=True)
    t = ((wq.date - ud.EPOCH).dt.days).to_numpy()
    y = np.log10(wq.value.to_numpy())
    cens = wq.censored.to_numpy(bool)
    qd = ((q.date - ud.EPOCH).dt.days).to_numpy()
    f = flow_features(qd, q.q.to_numpy(), t)
    tr = trend_column(t)
    x1 = step_column(t, float((t0p.to_timestamp() - ud.EPOCH).days))
    X0 = np.column_stack([np.ones(len(t)), harmonics(t, 2), f["flow"], tr])
    X0n = np.column_stack([np.ones(len(t)), harmonics(t, 2), f["flow"]])
    seed = zlib.crc32(f"dated {kind} {site} {par}".encode())
    res = dict(kind=kind, site=site, par=par, t0=t0, n=int(len(t)), n_cens=int(cens.sum()),
               n_pre=int((x1 == 0).sum()), n_post=int((x1 == 1).sum()))
    for lab, X in (("trend", X0), ("notrend", X0n)):
        if cens.any():
            from fgta_wq.report import default_limits
            r = fw.censored_signal_test(t, y, cens, default_limits(t, y, cens), X, x1, B=B, rng=seed)
        else:
            r = fw.signal_test(t, y, X, x1, B=B, rng=seed)
        lo, hi = r.ci(0.95)
        res[lab] = dict(b=float(r.estimate), se=float(r.se), lo=float(lo), hi=float(hi), p=float(r.p_boot),
                        beta=float(r.fit_h1.beta))
        if lab == "trend":
            res["_r"] = r
    r = res.pop("_r")
    res["power_grid"] = {f"{th:.3f}": float(r.power(th)) for th in np.round(np.arange(-0.6, 0.6001, 0.005), 3)}
    try:
        if not cens.any():
            sc = fw.step_scan(t, y, X0, B=199, rng=seed, ci=False)
            res["scan_date"] = str((ud.EPOCH + pd.Timedelta(days=float(sc.day))).date())
            res["scan_p"] = float(sc.p_boot)
    except Exception as e:                                       # noqa: BLE001
        res["scan_error"] = repr(e)[:200]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res))
    return out.name


def run(work: Path, cache: Path, workers: int = 4):
    C = pd.read_csv(work / "cases.csv", dtype={"site": str})
    K = pd.read_csv(work / "controls.csv", dtype={"site": str}) if (work / "controls.csv").stat().st_size > 2 else \
        pd.DataFrame(columns=["site", "par", "t0"])
    jobs = [(work, cache, "case", r.site, r.par, r.t0) for r in C.itertuples()]
    jobs += [(work, cache, "control", r.site, r.par, r.t0) for r in K.itertuples()]
    with ProcessPoolExecutor(workers) as ex:
        for k, name in enumerate(ex.map(one, jobs)):
            print(k, name, flush=True)


# ============================================================================ scoring
def score(work: Path):
    from scipy.stats import binom
    print(__doc__.split("Usage")[0].strip())
    C = pd.read_csv(work / "cases.csv", dtype={"site": str})
    rows = []
    for r in C.itertuples():
        f = work / "runs" / f"case_{r.site}_{r.par}.json"
        if not f.exists():
            continue
        j = json.loads(f.read_text())
        g = {float(k): v for k, v in j["power_grid"].items()}
        pw = lambda th: float(np.interp(th, sorted(g), [g[k] for k in sorted(g)]))   # noqa: E731
        rows.append(dict(site=r.site, par=r.par, t0=r.t0, plants=r.event_permits, dL=r.dL, P=r.P, n=j["n"],
                         b=j["trend"]["b"], lo=j["trend"]["lo"], hi=j["trend"]["hi"], se=j["trend"]["se"],
                         p=j["trend"]["p"], beta=j["trend"]["beta"], power1=pw(r.P), power05=pw(0.5 * r.P),
                         b_nt=j["notrend"]["b"], p_nt=j["notrend"]["p"], scan=j.get("scan_date")))
    D = pd.DataFrame(rows)
    N = len(D)
    print(f"\nCases: {N} (TN {int((D.par == 'TN').sum())}, TP {int((D.par == 'TP').sum())})")
    pd.set_option("display.width", 250)
    print(D.round(3).to_string(index=False))
    if N == 0:
        return
    wrong = int(((D.p < 0.05) & (D.b > 0)).sum())
    lim = int(binom.ppf(0.95, N, 0.025))
    k1 = wrong <= lim

    def delta(d):
        w = 1 / d.se.to_numpy() ** 2
        return float(np.sum(w * d.b * d.P) / np.sum(w * d.P ** 2))

    rng = np.random.default_rng(20261222)
    dh = delta(D)
    bs = np.array([delta(D.iloc[rng.integers(0, N, N)]) for _ in range(2000)])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    k2 = bool(lo > 0 and hi >= 0.5 and lo <= 1.0)
    print(f"\nK1 significant wrong-direction steps: {wrong} (limit {lim}) -> {'pass' if k1 else 'FAIL'}")
    print(f"K2 pooled delivery delta = {dh:.2f} [{lo:.2f}, {hi:.2f}] -> {'pass' if k2 else 'FAIL'}")
    if N < 8:
        print("N < 8: reported without a verdict")
    det = int(((D.p < 0.05) & (D.b < 0)).sum())
    print(f"\nDetected decreases: {det} of {N}; expected from power(P): {D.power1.sum():.1f} at delta = 1, "
          f"{D.power05.sum():.1f} at delta = 0.5")
    z = (D.b - dh * D.P) / D.se
    print(f"Standardised residuals beyond +-1.96: {int((z.abs() > 1.96).sum())} of {N}")
    for par in ("TN", "TP"):
        d = D[D.par == par]
        if len(d):
            print(f"{par}: {len(d)} cases, delta = {delta(d):.2f}, detected {int(((d.p < 0.05) & (d.b < 0)).sum())}")
    print(f"Without the trend term: delta = "
          f"{float(np.sum(D.b_nt * D.P / D.se ** 2) / np.sum(D.P ** 2 / D.se ** 2)):.2f}, "
          f"detected {int(((D.p_nt < 0.05) & (D.b_nt < 0)).sum())}")
    K = pd.read_csv(work / "controls.csv", dtype={"site": str}) if (work / "controls.csv").stat().st_size > 2 else None
    if K is not None and len(K):
        kp = []
        for r in K.itertuples():
            f = work / "runs" / f"control_{r.site}_{r.par}.json"
            if f.exists():
                kp.append(json.loads(f.read_text())["trend"]["p"])
        print(f"Controls: {sum(p < 0.05 for p in kp)} of {len(kp)} with p < 0.05")
    D.to_csv(work / "dated_changes_rows.csv", index=False)


def posthoc(work: Path, cache: Path):
    """Done after the result (K2 failed), and labelled so: (1) the share of pre-change samples whose river load is
    smaller than the load removed (r <= -1, impossible under conservative mixing); (2) a load-based prediction
    P_load = log10(1 + dL / mean river load at the pre-change samples), with the pooled delivery and expected
    detections recomputed from it."""
    C = pd.read_csv(work / "cases.csv", dtype={"site": str})
    rows = []
    for r in C.itertuples():
        t0 = pd.Period(r.t0, "M")
        wq = river(cache, r.site, r.par)
        wq["date"] = pd.to_datetime(wq.date)
        q = flow(cache, r.site)
        pre = wq[wq.date < t0.to_timestamp()].merge(q, on="date")
        pre = pre[(pre.q > 0) & (pre.value > 0)]
        rr = r.dL / (86.4 * pre.q * CFS * pre.value)
        load = 86.4 * float(np.mean(pre.q * CFS * pre.value))
        j = json.loads((work / "runs" / f"case_{r.site}_{r.par}.json").read_text())
        g = {float(k): v for k, v in j["power_grid"].items()}
        ks = sorted(g)
        Pl = float(np.log10(1 + r.dL / load))
        rows.append(dict(site=r.site, par=r.par, plant_load_pre=r.pre, dL=r.dL, river_load=load, cut_share=-r.dL / load,
                         impossible=float(np.mean(rr <= -1)), P=r.P, P_load=Pl, b=j["trend"]["b"], se=j["trend"]["se"],
                         power_load=float(np.interp(Pl, ks, [g[k] for k in ks]))))
    X = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print("POST HOC (after the result)\n" + X.round(3).to_string(index=False))

    def dl(d):
        return float(np.sum(d.b * d.P_load / d.se ** 2) / np.sum(d.P_load ** 2 / d.se ** 2))
    rng = np.random.default_rng(20261222)
    bs = np.array([dl(X.iloc[rng.integers(0, len(X), len(X))]) for _ in range(2000)])
    print(f"\ncases with impossible samples: {int((X.impossible > 0).sum())} of {len(X)}; median cut share "
          f"{X.cut_share.median():.2f}")
    print(f"load-based delivery = {dl(X):.2f} [{np.percentile(bs, 2.5):.2f}, {np.percentile(bs, 97.5):.2f}]; expected "
          f"detections at delta = 1: {X.power_load.sum():.1f} of {len(X)}; cases with |P_load| > 2 se: "
          f"{int((X.P_load.abs() > 2 * X.se).sum())}")
    X.to_csv(work / "dated_changes_posthoc.csv", index=False)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "effluent":
        effluent(Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]))
    elif cmd == "select":
        select(Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 4)
    elif cmd == "run":
        run(Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 4)
    elif cmd == "score":
        score(Path(sys.argv[2]))
    elif cmd == "posthoc":
        posthoc(Path(sys.argv[2]), Path(sys.argv[3]))
