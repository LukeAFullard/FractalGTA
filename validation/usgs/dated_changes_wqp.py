"""Real dated changes, second test: non-USGS records from the Water Quality Portal
(validation/usgs/DATED_CHANGE_WQP_PROTOCOL.md). Shares the effluent events, the event rule and the network helpers
with dated_changes.py (the first test).

Usage (WORK holds monthly/*.csv and outfalls.csv as for dated_changes.py, and the outputs; CACHE the downloaded
files; SUMS the WQP period-of-record summaries, one CSV per state and characteristic, stream sites):
  python -I dated_changes_wqp.py select WORK CACHE SUMS [threads]   -> WORK/cases.csv, select_log.csv, stations.csv
  python -I dated_changes_wqp.py run WORK CACHE [workers]           the step tests -> WORK/runs/*.json
  python -I dated_changes_wqp.py score WORK FIRST_CASES.csv         criteria K0-K2 and the reported tables

Data: WQP (waterqualitydata.us; results profile resultPhysChem and the period-of-record summaries), NLDI, NWIS daily
values, and the EPA discharge monitoring reports as in the first test.
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import io
import json
import threading
import urllib.parse
import zlib
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dated_changes as dc  # noqa: E402

WQP = "https://www.waterqualitydata.us/data/Result/search"
CHARS = {"TP": ["Phosphorus"], "TN": ["Nitrogen", "Total Nitrogen, mixed forms"]}
NAV_GAUGE_KM = 50
RATIO_LO, RATIO_HI = 0.67, 1.5
P_MIN = 0.05
# FGTA_WQP_AMEND=1: two selection changes explored after the selection as written gave 4 cases, before any step
# test (event month only among windows without a large-permit gap; discharge coverage over the river record's span).
# They gave 11 cases, still below the protocol's K0 minimum of 15, and were not adopted. Kept so that the explored
# counts (dated_changes_wqp/selection_explored/) reproduce.
AMEND = os.environ.get("FGTA_WQP_AMEND") == "1"
UNITS = {"mg/l": 1.0, "ppm": 1.0, "ug/l": 1e-3, "ppb": 1e-3}
CENS_WORDS = ("not detected", "below", "not quantified")


# ============================================================================ events and stations
def events(series: dict) -> pd.DataFrame:
    ev = []
    for (pid, par), s in series.items():
        r = dc.event_rule(s.to_numpy(float), dc.THRESH[par])
        if r is not None and r[4]:
            ev.append(dict(permit=pid, par=par, month=str(dc.MONTHS[r[0]])))
    return pd.DataFrame(ev)


def nav_wqp(cache, comid):
    d = dc.cached(cache, f"navwqp_DM_{comid}.json", f"{dc.NLDI}/comid/{comid}/navigation/DM/WQP?distance=300&f=json")
    return [] if not d else [(f["properties"]["identifier"], str(f["properties"]["comid"])) for f in d["features"]]


def summaries(sums: Path) -> pd.DataFrame:
    """Non-USGS result counts by station, constituent and water year (max over the TN characteristic names)."""
    fs = [f for f in sorted(sums.glob("*.csv")) if f.stat().st_size > 0]
    S = pd.concat([pd.read_csv(f, dtype=str, usecols=["MonitoringLocationIdentifier", "YearSummarized",
                                                      "CharacteristicName", "ResultCount"]) for f in fs])
    S = S[~S.MonitoringLocationIdentifier.str.startswith("USGS-")]
    S["par"] = np.where(S.CharacteristicName == "Phosphorus", "TP", "TN")
    S["y"] = pd.to_numeric(S.YearSummarized, errors="coerce")
    S["n"] = pd.to_numeric(S.ResultCount, errors="coerce")
    return S.groupby(["MonitoringLocationIdentifier", "par", "y"]).n.max().reset_index()


def catalogue_ok(S_idx, station, par, month):
    """At least 24 results in at least 3 water years on each side of the event's water year, WY2006-2025."""
    m = pd.Period(month, "M")
    wy = m.year + (m.month >= 10)
    try:
        g = S_idx.loc[(station, par)]
    except KeyError:
        return False
    g = g[(g.y >= 2006) & (g.y <= 2025)]
    a, b = g[g.y < wy], g[g.y > wy]
    return bool(a.n.sum() >= 24 and a.y.nunique() >= 3 and b.n.sum() >= 24 and b.y.nunique() >= 3)


def area_km2(geom):
    polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
    tot = 0.0
    for p in polys:
        ring = np.asarray(p[0])
        lat0 = np.radians(ring[:, 1].mean())
        x = np.radians(ring[:, 0]) * 6371.0 * np.cos(lat0)
        y = np.radians(ring[:, 1]) * 6371.0
        tot += 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
    return tot


def station_basin(cache, station, comid):
    """(outer-ring paths, area km2) of the station's NLDI basin, or (None, nan)."""
    d = dc.cached(cache, f"wqpbasin_{station}.json", f"{dc.NLDI}/comid/{comid}/basin?f=json")
    if not d or not d.get("features"):
        return None, np.nan
    g = d["features"][0]["geometry"]
    polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
    return [dc.MPath(np.asarray(p[0])) for p in polys], area_km2(g)


def near_gauges(cache, comid):
    g = []
    for mode in ("UM", "DM"):
        d = dc.cached(cache, f"nav50_{mode}_{comid}.json",
                      f"{dc.NLDI}/comid/{comid}/navigation/{mode}/nwissite?distance={NAV_GAUGE_KM}&f=json")
        g += [f["properties"]["identifier"].removeprefix("USGS-") for f in (d or {}).get("features", [])
              if f["properties"]["identifier"].startswith("USGS-")]
    return sorted(set(g))


def gap_share(spans, i):
    """Share of the pre-window median load carried by permits whose record does not span months i-24 .. i+29."""
    lo, hi = i - 24, i + 29
    bad = [pid for pid, (i0, i1, v) in spans.items() if i0 > lo or i1 < hi]
    prev = {pid: np.nanmedian(np.interp(np.arange(len(v)), np.flatnonzero(np.isfinite(v)), v[np.isfinite(v)])[lo:i])
            for pid, (i0, i1, v) in spans.items()}
    return sum(prev[p] for p in bad) / max(sum(prev.values()), 1e-12)


def event_complete(T, spans, thr):
    """Candidate amendment B1: dc.event_rule restricted to months whose windows have no gap in a permit carrying
    >= 10% of the load (the window rule, min post / pre, pre - post >= thr). Same result as gap_share per month."""
    pids = list(spans)
    I = np.array([np.interp(np.arange(len(v)), np.flatnonzero(np.isfinite(v)), v[np.isfinite(v)])
                  for (i0, i1, v) in spans.values()]) if pids else np.zeros((0, len(T)))
    i0s = np.array([spans[p][0] for p in pids])
    i1s = np.array([spans[p][1] for p in pids])
    best = None
    for i in range(24, len(T) - 29):
        a, b = T[i - 24:i], T[i + 6:i + 30]
        pre, post = np.nanmedian(a), np.nanmedian(b)
        if pre <= 0 or pre - post < thr:
            continue
        if pids:
            prev = np.nanmedian(I[:, i - 24:i], axis=1)
            bad = (i0s > i - 24) | (i1s < i + 29)
            if prev[bad].sum() / max(prev.sum(), 1e-12) >= 0.10:
                continue
        if best is None or post / pre < best[1]:
            best = (i, post / pre, pre, post, True)
    return best


# ============================================================================ river records
def river(cache, station, par):
    """Daily table (date, value mg/L, censored) for WY2009-2025 under the protocol's rules, or None."""
    f = cache / "wqp" / f"{station}_{par}.csv"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        q = [("siteid", station)] + [("characteristicName", c) for c in CHARS[par]] + [
            ("startDateLo", "10-01-2008"), ("startDateHi", "09-30-2025"), ("mimeType", "csv"), ("zip", "no"),
            ("dataProfile", "resultPhysChem")]
        txt = dc._get_retry(WQP + "?" + urllib.parse.urlencode(q), timeout=600).decode("utf-8", "replace")
        tmp = f.with_suffix(".part")
        tmp.write_text(txt)
        tmp.rename(f)
    txt = f.read_text()
    if not txt.strip():
        return None
    d = pd.read_csv(io.StringIO(txt), dtype=str, keep_default_na=False)
    if d.empty:
        return None
    col = lambda c: d[c].str.strip() if c in d else pd.Series("", index=d.index)      # noqa: E731
    act, media, status = col("ActivityTypeCode"), col("ActivityMediaName"), col("ResultStatusIdentifier")
    frac, spec = col("ResultSampleFractionText").str.lower(), col("MethodSpeciationName").str.lower()
    keep = (media.str.lower() == "water") & act.str.startswith("Sample") & ~act.str.contains("Quality Control") \
        & (status.str.lower() != "rejected")
    okfrac = frac.isin(["total", "unfiltered"]) | ((frac == "") & (par == "TN"))
    okspec = spec.isin(["", "as p"]) if par == "TP" else spec.isin(["", "as n"])
    d = d[keep & okfrac & okspec].copy()
    if d.empty:
        return None
    u = d["ResultMeasure/MeasureUnitCode"].str.strip().str.lower()
    ul = d["DetectionQuantitationLimitMeasure/MeasureUnitCode"].str.strip().str.lower() \
        if "DetectionQuantitationLimitMeasure/MeasureUnitCode" in d else pd.Series("", index=d.index)
    val = pd.to_numeric(d.ResultMeasureValue, errors="coerce") * u.map(UNITS)
    lim = pd.to_numeric(d.get("DetectionQuantitationLimitMeasure/MeasureValue", pd.Series("", index=d.index)),
                        errors="coerce") * ul.map(UNITS)
    cond = d.ResultDetectionConditionText.str.lower()
    cens = cond.apply(lambda s: any(w in s for w in CENS_WORDS))
    d["value"] = np.where(cens, lim, val)
    d["censored"] = cens.to_numpy()
    d["date"] = pd.to_datetime(d.ActivityStartDate, errors="coerce")
    d = d[d.date.notna() & np.isfinite(d.value) & (d.value > 0)]
    if d.empty:
        return None
    rows = []
    for day, g in d.groupby("date"):
        unc = g[~g.censored]
        rows.append((day, float(unc.value.median()), False) if len(unc) else (day, float(g.value.min()), True))
    out = pd.DataFrame(rows, columns=["date", "value", "censored"])
    return out[(out.date >= dc.WY0) & (out.date <= dc.WY1)].reset_index(drop=True)


def flow_scaled(cache, gauge, ratio):
    q = dc.flow(cache, gauge)
    q = q.copy()
    q["q"] = q.q * ratio
    return q


# ============================================================================ selection
def select(work: Path, cache: Path, sums: Path, threads: int = 4):
    series = dc.load_monthly(work)
    E = events(series)
    print(f"effluent events: TN {int((E.par == 'TN').sum())}, TP {int((E.par == 'TP').sum())}", flush=True)
    O = pd.read_csv(work / "outfalls.csv", dtype=str)
    O["lat"] = pd.to_numeric(O.LATITUDE83, errors="coerce")
    O["lon"] = pd.to_numeric(O.LONGITUDE83, errors="coerce")
    O = O.dropna(subset=["lat", "lon"]).drop_duplicates(["EXTERNAL_PERMIT_NMBR", "lat", "lon"])
    has = {par: {pid for (pid, p) in series if p == par} for par in ("TN", "TP")}
    Opar = {par: O[O.EXTERNAL_PERMIT_NMBR.isin(has[par])].reset_index(drop=True) for par in ("TN", "TP")}
    S = summaries(sums).set_index(["MonitoringLocationIdentifier", "par"]).sort_index()

    def nav(i):
        e = E.loc[i]
        locs = O[O.EXTERNAL_PERMIT_NMBR == e.permit][["lon", "lat"]].to_numpy()
        comids = sorted({c for lon, lat in locs if (c := dc.comid_at(cache, lon, lat))})
        st = sorted({s for c in comids for s in nav_wqp(cache, c) if not s[0].startswith("USGS-")})
        return i, [s for s in st if catalogue_ok(S, s[0], e.par, e.month)]
    with ThreadPoolExecutor(threads) as ex:
        cand = dict(ex.map(nav, range(len(E))))
    stations = sorted({s for v in cand.values() for s in v})
    print(f"stations passing the catalogue screen: {len(stations)}", flush=True)

    def pair(sc):
        st, comid = sc
        paths, a = station_basin(cache, st, comid)
        return st, comid, paths, a, near_gauges(cache, comid)
    with ThreadPoolExecutor(threads) as ex:
        P = {r[0]: r for r in ex.map(pair, stations)}
    info = dc.site_info(cache, sorted({g for r in P.values() for g in r[4]}))
    gauge = {}
    for st, comid, paths, a, gs in P.values():
        best = None
        for g in gs:
            if g in info and np.isfinite(info[g]) and np.isfinite(a):
                ratio = a / (info[g] * 2.58999)
                if RATIO_LO <= ratio <= RATIO_HI and (best is None or abs(np.log(ratio)) < abs(np.log(best[1]))):
                    best = (g, ratio)
        gauge[st] = best
    pd.DataFrame([dict(station=st, comid=P[st][1], area_km2=P[st][3], gauge=(gauge[st] or ("", np.nan))[0],
                       ratio=(gauge[st] or ("", np.nan))[1]) for st in P]).to_csv(work / "stations.csv", index=False)
    print(f"with a gauge (ratio {RATIO_LO}-{RATIO_HI}): {sum(v is not None for v in gauge.values())}", flush=True)

    memo, locks, glock = {}, defaultdict(threading.Lock), threading.Lock()
    ev_index = {(r.permit, r.par) for r in E.itertuples()}

    def station_case(st, par, ev_month):
        key = (st, par, ev_month)
        with glock:
            lk = locks[st]
        with lk:
            if key not in memo:
                try:
                    memo[key] = _station_case(st, par)
                except Exception as e:                       # noqa: BLE001 (logged, station excluded)
                    memo[key] = ("error: " + repr(e)[:150], {})
            return memo[key]

    def _station_case(st, par):
        if gauge[st] is None:
            return "no gauge", {}
        g, ratio = gauge[st]
        q = flow_scaled(cache, g, ratio)
        days = pd.date_range(dc.WY0, dc.WY1, freq="D")
        if not AMEND and q.date.isin(days).sum() / len(days) < 0.9:
            return "discharge < 90%", {"gauge": g}
        paths = P[st][2]
        if paths is None:
            return "no basin", {}
        Op = Opar[par]
        permits = sorted(set(Op.EXTERNAL_PERMIT_NMBR[dc.in_basin(paths, Op.lon.to_numpy(), Op.lat.to_numpy())]))
        T, spans = dc.total_upstream(series, permits, par)
        r = event_complete(T, spans, dc.THRESH[par]) if AMEND else dc.event_rule(T, dc.THRESH[par])
        if r is None or not (r[2] - r[3] >= dc.THRESH[par]):
            return "no station-level event", {"permits": len(permits)}
        i, ratio_ev, pre, post, _ = r
        t0 = dc.MONTHS[i]
        share_bad = gap_share(spans, i)
        if share_bad >= 0.10:
            return "gap in a large permit", {"t0": str(t0)}
        wq = river(cache, st, par)
        if wq is None:
            return "no samples", {"t0": str(t0)}
        if not dc.record_ok(wq.date, t0):
            return "record too short around t0", {"t0": str(t0)}
        if AMEND:
            span = pd.date_range(wq.date.min(), wq.date.max(), freq="D")
            if q.date.isin(span).sum() / len(span) < 0.9:
                return "discharge < 90%", {"gauge": g, "t0": str(t0)}
        pre_s = wq[wq.date < t0.to_timestamp()].merge(q, on="date")
        pre_s = pre_s[(pre_s.q > 0) & (pre_s.value > 0)]
        if len(pre_s) == 0:
            return "no discharge on sample days", {"t0": str(t0)}
        dL = post - pre
        Lbar = 86.4 * float(np.mean(pre_s.q * dc.CFS * pre_s.value))
        rr = dL / (86.4 * pre_s.q.to_numpy() * dc.CFS * pre_s.value.to_numpy())
        P1 = float(np.mean(np.log10(np.maximum(1 + rr, 0.05))))
        det = dict(t0=str(t0), gauge=g, ratio=gauge[st][1], pre=pre, post=post, dL=dL, Lbar=Lbar, P1=P1,
                   n_pre=int(len(pre_s)), permits=len(permits), share_gap=share_bad,
                   event_permits=";".join(p for p in permits if (p, par) in ev_index))
        if 1 + dL / Lbar <= 0:
            return "cut exceeds river load", det
        det["P"] = float(np.log10(1 + dL / Lbar))
        if abs(det["P"]) < P_MIN:
            return "|P| < 0.05", det
        return "kept", det

    def screen(i):
        e = E.loc[i]
        cs = sorted(cand[i], key=lambda sc: (np.nan_to_num(P[sc[0]][3], nan=1e12), sc[0]))
        lg, case = [], None
        for st, _ in cs:
            status, det = station_case(st, e.par, e.month)
            lg.append(dict(permit=e.permit, par=e.par, station=st, area_km2=P[st][3], status=status, **det))
            if status == "kept" and case is None:
                case = dict(event_permit=e.permit, par=e.par, station=st, area_km2=P[st][3], **det)
        return i, lg, case, len(cs)

    log, cases = [], []
    with ThreadPoolExecutor(threads) as ex:
        for k, (i, lg, case, nc) in enumerate(ex.map(screen, range(len(E)))):
            log += lg
            if case:
                cases.append(case)
            print(f"{k + 1}/{len(E)} {E.permit[i]} {E.par[i]}: {nc} stations, {int(case is not None)} kept", flush=True)
    pd.DataFrame(log).to_csv(work / "select_log.csv", index=False)
    C = pd.DataFrame(cases)
    if C.empty:
        print("no cases")
        return
    C = C.sort_values(["station", "par", "area_km2"]).drop_duplicates(["station", "par"]).reset_index(drop=True)
    C.to_csv(work / "cases.csv", index=False)
    L = pd.DataFrame(log).drop_duplicates(["station", "par", "status"])
    print("exclusions (unique station x constituent):\n" + L.status.value_counts().to_string())
    print(f"cases: {len(C)} (TN {int((C.par == 'TN').sum())}, TP {int((C.par == 'TP').sum())})")


# ============================================================================ the test
def one(args):
    work, cache, st, par, t0, g, ratio = args
    out = work / "runs" / f"case_{st}_{par}.json"
    if out.exists():
        return out.name
    import fgta_wq as fw
    from fgta_wq.changes import step_column
    from fgta_wq.design import flow_features, harmonics, trend_column
    t0p = pd.Period(t0, "M")
    wq = river(cache, st, par)
    q = flow_scaled(cache, g, ratio)
    wq = wq[(wq.date < t0p.to_timestamp()) | (wq.date >= (t0p + 6).to_timestamp())]
    wq = wq.merge(q, on="date")
    wq = wq[(wq.q > 0) & (wq.value > 0)].sort_values("date").reset_index(drop=True)
    t = ((wq.date - dc.ud.EPOCH).dt.days).to_numpy()
    y = np.log10(wq.value.to_numpy())
    cens = wq.censored.to_numpy(bool)
    qd = ((q.date - dc.ud.EPOCH).dt.days).to_numpy()
    f = flow_features(qd, q.q.to_numpy(), t)
    tr = trend_column(t)
    x1 = step_column(t, float((t0p.to_timestamp() - dc.ud.EPOCH).days))
    X0 = np.column_stack([np.ones(len(t)), harmonics(t, 2), f["flow"], tr])
    X0n = np.column_stack([np.ones(len(t)), harmonics(t, 2), f["flow"]])
    seed = zlib.crc32(f"dated wqp {st} {par}".encode())
    res = dict(station=st, par=par, t0=t0, n=int(len(t)), n_cens=int(cens.sum()), n_pre=int((x1 == 0).sum()),
               n_post=int((x1 == 1).sum()))
    for lab, X in (("trend", X0), ("notrend", X0n)):
        if cens.any():
            from fgta_wq.report import default_limits
            r = fw.censored_signal_test(t, y, cens, default_limits(t, y, cens), X, x1, B=dc.B, rng=seed)
        else:
            r = fw.signal_test(t, y, X, x1, B=dc.B, rng=seed)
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
            res["scan_date"] = str((dc.ud.EPOCH + pd.Timedelta(days=float(sc.day))).date())
            res["scan_p"] = float(sc.p_boot)
    except Exception as e:                                       # noqa: BLE001
        res["scan_error"] = repr(e)[:200]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res))
    return out.name


def run(work: Path, cache: Path, workers: int = 4):
    C = pd.read_csv(work / "cases.csv", dtype={"gauge": str})
    jobs = [(work, cache, r.station, r.par, r.t0, r.gauge, r.ratio) for r in C.itertuples()]
    with ProcessPoolExecutor(workers) as ex:
        for k, name in enumerate(ex.map(one, jobs)):
            print(k, name, flush=True)


# ============================================================================ scoring
def clusters(plants: list[set]) -> np.ndarray:
    """Connected components of cases that share an event plant."""
    n = len(plants)
    lab = list(range(n))

    def find(a):
        while lab[a] != a:
            lab[a] = lab[lab[a]]
            a = lab[a]
        return a
    for a in range(n):
        for b in range(a + 1, n):
            if plants[a] & plants[b]:
                lab[find(a)] = find(b)
    return np.array([find(a) for a in range(n)])


def score(work: Path, first_cases: Path):
    from scipy.stats import binom
    print(__doc__.split("Usage")[0].strip())
    C = pd.read_csv(work / "cases.csv", dtype={"gauge": str})
    rows = []
    for r in C.itertuples():
        f = work / "runs" / f"case_{r.station}_{r.par}.json"
        if not f.exists():
            continue
        j = json.loads(f.read_text())
        g = {float(k): v for k, v in j["power_grid"].items()}
        ks = sorted(g)
        pw = lambda th: float(np.interp(th, ks, [g[k] for k in ks]))   # noqa: E731
        rows.append(dict(station=r.station, par=r.par, t0=r.t0, gauge=r.gauge, plants=str(r.event_permits),
                         dL=r.dL, Lbar=r.Lbar, P=r.P, P1=r.P1, n=j["n"], n_cens=j["n_cens"], b=j["trend"]["b"],
                         se=j["trend"]["se"], p=j["trend"]["p"], beta=j["trend"]["beta"], power1=pw(r.P),
                         power05=pw(0.5 * r.P), b_nt=j["notrend"]["b"], p_nt=j["notrend"]["p"],
                         scan=j.get("scan_date")))
    D = pd.DataFrame(rows)
    N = len(D)
    pd.set_option("display.width", 250)
    print(f"\nCases: {N} (TN {int((D.par == 'TN').sum())}, TP {int((D.par == 'TP').sum())}) of {len(C)} selected")
    print(D.drop(columns=["plants"]).round(3).to_string(index=False))
    if N == 0:
        return
    D["cl"] = clusters([set(p.split(";")) - {"", "nan"} for p in D.plants])

    def delta(d, Pc="P", bc="b"):
        w = 1 / d.se.to_numpy() ** 2
        return float(np.sum(w * d[bc] * d[Pc]) / np.sum(w * d[Pc] ** 2))

    def boot(d, Pc="P", bc="b", B=2000):
        rng = np.random.default_rng(20261222)
        cl = d.cl.unique()
        idx = {c: np.flatnonzero(d.cl.to_numpy() == c) for c in cl}
        bs = []
        for _ in range(B):
            take = np.concatenate([idx[c] for c in rng.choice(cl, cl.size)])
            bs.append(delta(d.iloc[take], Pc, bc))
        return np.percentile(bs, [2.5, 97.5])

    se_d = float(1 / np.sqrt(np.sum(D.P ** 2 / D.se ** 2)))
    k0 = N >= 15 and se_d <= 0.20
    wrong = int(((D.p < 0.05) & (np.sign(D.b) == -np.sign(D.P))).sum())
    lim = int(binom.ppf(0.95, N, 0.025))
    dh = delta(D)
    lo, hi = boot(D)
    k1 = wrong <= lim
    k2 = bool(lo > 0 and hi >= 0.5 and lo <= 1.0)
    print(f"\nClusters (cases sharing an event plant): {D.cl.nunique()}")
    print(f"K0 power gate: N = {N}, se(delta) = {se_d:.3f} -> {'pass' if k0 else 'NO VERDICT (underpowered)'}")
    print(f"K1 significant wrong-direction steps: {wrong} (limit {lim}) -> {'pass' if k1 else 'FAIL'}")
    print(f"K2 pooled delivery delta = {dh:.2f} [{lo:.2f}, {hi:.2f}] -> {'pass' if k2 else 'FAIL'}")
    if not k0:
        print("Verdict: none (K0)")
    else:
        print(f"Verdict: {'PASS' if k1 and k2 else 'FAIL'}")
    det = int(((D.p < 0.05) & (np.sign(D.b) == np.sign(D.P))).sum())
    print(f"\nDetected changes in the predicted direction: {det} of {N}; expected from power(P): "
          f"{D.power1.sum():.1f} at delta = 1, {D.power05.sum():.1f} at delta = 0.5")
    z = (D.b - dh * D.P) / D.se
    print(f"Standardised residuals beyond +-1.96: {int((z.abs() > 1.96).sum())} of {N}")
    for par in ("TN", "TP"):
        d = D[D.par == par]
        if len(d) >= 2:
            a, b_ = boot(d)
            print(f"{par}: {len(d)} cases, delta = {delta(d):.2f} [{a:.2f}, {b_:.2f}], "
                  f"detected {int(((d.p < 0.05) & (np.sign(d.b) == np.sign(d.P))).sum())}")
    a, b_ = boot(D, bc="b_nt")
    print(f"Without the trend term: delta = {delta(D, bc='b_nt'):.2f} [{a:.2f}, {b_:.2f}]")
    d1 = D[D.P1.abs() > 0]
    a, b_ = boot(d1, Pc="P1")
    print(f"First test's per-sample prediction P1: delta = {delta(d1, Pc='P1'):.2f} [{a:.2f}, {b_:.2f}]")
    F = pd.read_csv(first_cases, dtype={"site": str})
    first = {(str(r.site).zfill(8), r.par, p) for r in F.itertuples() for p in str(r.event_permits).split(";")}
    D["overlap"] = [any((str(g).zfill(8), par, p) in first for p in pl.split(";"))
                    for g, par, pl in zip(D.gauge, D.par, D.plants)]
    print(f"Cases overlapping the first test (same plant and paired gauge): {int(D.overlap.sum())}")
    if D.overlap.any() and (~D.overlap).sum() >= 2:
        d = D[~D.overlap]
        a, b_ = boot(d)
        print(f"Without them: N = {len(d)}, delta = {delta(d):.2f} [{a:.2f}, {b_:.2f}], wrong-direction "
              f"{int(((d.p < 0.05) & (np.sign(d.b) == -np.sign(d.P))).sum())}")
    D.to_csv(work / "dated_changes_wqp_rows.csv", index=False)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "select":
        select(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), int(sys.argv[5]) if len(sys.argv) > 5 else 4)
    elif cmd == "run":
        run(Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 4)
    elif cmd == "score":
        score(Path(sys.argv[2]), Path(sys.argv[3]))
