"""Predicted change of river phosphate trends from sewage effluent (validation/nz/EFFLUENT_PROTOCOL.md). No observed river
concentration is read here: only sample dates, flows and where the sites are.

Usage, in this order (flow_misses_data.py england RAW first; then pairs RAW OUT 2 0.05)
    python effluent_data.py works    RAW OUT          works and river points; which works are upstream of which river point
    python effluent_data.py effluent RAW OUT          effluent samples of the upstream works
    python effluent_data.py register RAW OUT          size of the works and phosphorus limits (needs mdbtools)
    python effluent_data.py predict  RAW OUT [SUFFIX KEY=VALUE ...]     OUT/effluent_x_rows<SUFFIX>.csv
RAW/effluent holds the downloads; two are made by hand:
    open_rivers.gpkg   OS Open Rivers, GeoPackage (https://osdatahub.os.uk/downloads/open/OpenRivers)
    register.accdb     Consented Discharges to Controlled Waters with Conditions (data.gov.uk; conditional licence)
Sources: Environment Agency (water quality archive, Open Government Licence v3.0; permit register, Environment Agency Conditional
Licence); OS Open Rivers (contains OS data, Crown copyright and database right); National River Flow Archive, UKCEH.
"""
from __future__ import annotations

import collections
import csv
import io
import json
import pickle
import re
import sqlite3
import subprocess
import sys
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import flow_misses_data as fd  # noqa: I001  (sets the paths)
import numpy as np
import pandas as pd

ORTHO, TOTAL = "0180", "0348"
LIMITS = ("0348", "0180", "0192", "0191")    # register codes of phosphorus and phosphate concentration limits
REGISTER_REGION = {"MD": "MI"}               # the archive and the register name the Midlands differently
BACKWARDS = "in opposite direction"          # OS Open Rivers: flow against the order of the nodes
DEFAULTS = dict(background=0.03,             # mg/l
                share=None,                  # orthophosphate share of total phosphorus; None: median of the paired samples
                sampled=0.8,                 # least share of the upstream dry weather flow with effluent data
                snap=500.0,                  # m, works to river link
                min_samples=2, min_years=3,  # samples for a yearly median; years for a works to count as sampled
                network=3.0)                 # largest factor between river length per catchment area and its median
SPLIT = pd.Timestamp("2010-01-01")           # start of the second decade
END = pd.Timestamp("2020-01-01")


def rows_file(out, suffix=""):
    return Path(out) / f"effluent_x_rows{suffix}.csv"


def read_rows(out, suffix=""):
    return pd.read_csv(rows_file(out, suffix), keep_default_na=False, na_values=["", "nan", "NaN"], dtype={"site": str, "region": str})


def pairs(out):
    return [p for p in pickle.loads((Path(out) / "flow_pairs.pkl").read_bytes()) if p["country"] == "en"]


def phosphate_sites(out):
    return sorted({p["site"] for p in pairs(out) if p["indicator"] == "Orthophosphate"})


def point(m):
    return tuple(map(float, re.search(r"POINT\(([\d.]+) ([\d.]+)\)", m["geometry"]["asWKT"]).groups()))


# ---------------------------------------------------------------- where the works are
def links(gpkg):
    """River links: geometries, and for each link its start node in the direction of flow and the links that flow into a node."""
    import shapely

    def wkb(b):                                                     # a GeoPackage header, then ordinary WKB
        return b[8 + {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}[(b[3] >> 1) & 7]:]
    with sqlite3.connect(gpkg) as c:
        L = c.execute("select geometry, flow_direction, length, start_node, end_node from watercourse_link").fetchall()
    forward = np.array([r[1] != BACKWARDS for r in L])
    into = collections.defaultdict(list)
    for i, r in enumerate(L):
        into[r[4] if forward[i] else r[3]].append(i)
    start = [r[3] if f else r[4] for r, f in zip(L, forward)]
    return shapely.from_wkb([wkb(r[0]) for r in L]), forward, start, into


def upstream(G, forward, start, into, xy, on, where, i):
    """(works upstream of a point on link i, km of river upstream, m to the link). on: works on each link; where: their
    position along it."""
    import shapely
    pt = shapely.Point(*xy)
    at = G.lines[i].project(pt)
    works = [w for w in on[i] if (where[w] <= at if forward[i] else where[w] >= at)]
    km, seen, todo = at if forward[i] else G.lines[i].length - at, {i}, list(into[start[i]])
    while todo:
        j = todo.pop()
        if j in seen:
            continue
        seen.add(j)
        km += G.lines[j].length
        works += on[j]
        todo += into[start[j]]
    return works, km / 1000, float(G.lines[i].distance(pt))


def stage_works(raw, out, snap=DEFAULTS["snap"]):
    import shapely
    from shapely.strtree import STRtree
    d = raw / "effluent"
    f = d / "works.json"
    if not f.exists():
        n = fd.ea("/sampling-point", limit=1, samplingPointType="SA")["totalItems"]
        with ThreadPoolExecutor(6) as ex:
            M = [m for r in ex.map(lambda k: fd.ea("/sampling-point", limit=250, skip=k, samplingPointType="SA")["member"], range(0, n, 250))
                 for m in r]
        f.write_text(json.dumps({m["notation"]: [m["prefLabel"], *point(m)] for m in M}))
    W = json.loads(f.read_text())
    gauge = {s: Path(ff).stem for s, _, _, ff, _ in fd.records_en(raw, fd.MAX_RADIUS)}
    sites, f = sorted({p["site"] for p in pairs(out)}), d / "river_points.json"
    if not f.exists():
        M = [m for i in range(0, len(sites), 50)
             for m in fd.ea("/sampling-point", limit=250, pointNotation=",".join(sites[i: i + 50]))["member"]]
        f.write_text(json.dumps({m["notation"]: [m["prefLabel"], *point(m)] for m in M}))
    X, f = json.loads(f.read_text()), d / "gauge_area.csv"
    if not f.exists():
        f.write_text(fd.curl(f"{fd.NRFA}/station-info?station=*&format=csv&fields=id,catchment-area", ok=lambda r: r.startswith("id,")))
    area = {r["id"]: float(r["catchment-area"] or "nan") for r in csv.DictReader(io.StringIO(f.read_text()))}

    lines, forward, start, into = links(d / "open_rivers.gpkg")
    G = type("G", (), dict(lines=lines, tree=STRtree(lines)))
    names = list(W)
    P = shapely.points([W[w][1] for w in names], [W[w][2] for w in names])
    (k, l), dist = G.tree.query_nearest(P, return_distance=True, all_matches=False)
    on, where = collections.defaultdict(list), {}
    for a, b, m in zip(k, l, dist):
        if m <= snap:
            on[b].append(names[a])
            where[names[a]] = lines[b].project(P[a])

    def at(s, i):
        return upstream(G, forward, start, into, X[s][1:], on, where, i)
    near = {s: int(G.tree.query_nearest(shapely.Point(*X[s][1:]), all_matches=False)[0]) for s in sites}
    usual = np.nanmedian([at(s, near[s])[1] / area.get(gauge[s], np.nan) for s in sites])
    R = {}
    for s in sites:                                                 # the nearest link can be a side channel: take the link whose
        a = area.get(gauge[s], np.nan)                              # length of river upstream fits the catchment area of the gauge best
        if a > 0:
            c = {near[s], *map(int, G.tree.query(shapely.Point(*X[s][1:]), predicate="dwithin", distance=snap))}
            near[s] = min(sorted(c), key=lambda i: abs(np.log(max(at(s, i)[1], 1e-3) / a / usual)))
        w, km, off = at(s, near[s])
        R[s] = dict(works=sorted(w), km=round(km, 2), off=round(off, 1), gauge=gauge[s], area=area.get(gauge[s], float("nan")), xy=X[s][1:])
    (out / "upstream.json").write_text(json.dumps(R))
    print(len(W), "works,", len(where), f"within {snap:g} m of a river link;", len(R), "river points, largest distance to a link",
          max(r["off"] for r in R.values()), "m")


def stage_effluent(raw, out):
    U, d = json.loads((out / "upstream.json").read_text()), raw / "effluent" / "samples"
    d.mkdir(exist_ok=True)

    def one(a):
        f = d / f"{a[0].replace('/', '_')}_{a[1]}.json"
        if f.exists():
            return
        rows, k, n = [], 0, 1
        while k < n:
            r = fd.ea(f"/sampling-point/{urllib.parse.quote(a[0])}/observation", limit=250, skip=k, determinand=a[1], dateFrom="2000-01-01",
                      dateTo="2019-12-31")
            rows += [[x["phenomenonTime"], str(x["hasSimpleResult"]), str(x.get("hasUnit")), x["hasSample"]["sampleMaterialType"]["notation"]]
                     for x in r["member"]]
            k, n = k + 250, r["totalItems"]
        f.write_text(json.dumps(rows))
    todo = [(w, c) for w in sorted({w for s in phosphate_sites(out) for w in U[s]["works"]}) for c in (ORTHO, TOTAL)]
    with ThreadPoolExecutor(6) as ex:
        list(ex.map(one, todo))
    print(len(todo) // 2, "works upstream of a phosphate record")


def stage_register(raw, out):
    d, T = raw / "effluent", {}
    for t in ("consents_all", "Effluents", "Determinands"):
        f = d / f"{t}.csv"
        if not f.exists():
            with open(f, "w") as h:
                subprocess.run(["mdb-export", "-D", "%Y-%m-%d", "-T", "%Y-%m-%d", str(d / "register.accdb"), t], stdout=h, check=True)
        T[t] = pd.read_csv(f, dtype=str, keep_default_na=False)
    k = ["EA_REGION", "PERMIT_REF", "VERSION", "OUTLET_NUMBER", "EFFLUENT_NUMBER"]
    C = T["consents_all"].rename(columns={"PERMIT_NUMBER": "PERMIT_REF", "PERMIT_VERSION": "VERSION"}).drop_duplicates(k)
    D = T["Determinands"]
    D = D[D.DETE_CODE.isin(LIMITS) & (D.CODE_1 != "MINIMUM VALUE")].drop_duplicates(k)
    M = T["Effluents"].merge(C[[*k, "EFFECTIVE_DATE"]], on=k).merge(D[[*k, "VAL_1"]], on=k, how="left")
    M["date"] = pd.to_datetime(M.EFFECTIVE_DATE.str[:10], errors="coerce")
    M["dwf"] = pd.to_numeric(M["DWF (m3_d)"], errors="coerce")
    by = {key: g for key, g in M.groupby(["EA_REGION", M.EFF_SAMPLE_POINT.str.strip()])}
    U, R = json.loads((out / "upstream.json").read_text()), {}
    for w in sorted({w for s in phosphate_sites(out) for w in U[s]["works"]}):
        r, code = w.split("-", 1)
        g = by.get((REGISTER_REGION.get(r, r), code))
        if g is None:
            continue
        v = g[g.dwf > 0].sort_values("date", na_position="first")
        R[w] = dict(dwf=float(v.dwf[v.date == v.date.max()].max()) if v.date.notna().any() else float("nan"),
                    limits=sorted({str(x.date()) for x in g.date[g.VAL_1.notna()].dropna()}))
    f = raw / "effluent" / "register.json"                                  # not for the repository (licence)
    f.write_text(json.dumps((json.loads(f.read_text()) if f.exists() else {}) | R))          # other studies add their works
    n = len({w for s in phosphate_sites(out) for w in U[s]["works"]})
    print(n, "works upstream,", len(R), "in the register,", sum(r["dwf"] > 0 for r in R.values()), "with a dry weather flow,",
          sum(bool(r["limits"]) for r in R.values()), "with a phosphorus limit")


# ---------------------------------------------------------------- the prediction
def samples(raw, w, code):
    """Final effluent, mg/l: times (days since 1970) and values; non-detects at half their limit."""
    f = raw / "effluent" / "samples" / f"{w.replace('/', '_')}_{code}.json"
    R = [r for r in (json.loads(f.read_text()) if f.exists() else []) if r[3].startswith("4") and r[2] == "mg/l"]
    d = pd.DataFrame(R, columns=["time", "text", "unit", "material"])
    v = pd.to_numeric(d.text.str.lstrip("<>"), errors="coerce") * np.where(d.text.str.startswith("<"), 0.5, 1.0)
    d = pd.DataFrame(dict(time=pd.to_datetime(d.time), v=v.astype(float)))
    return d[d.v > 0].sort_values("time").reset_index(drop=True)


def paired_share(E):
    """Median ratio of orthophosphate to total phosphorus in samples with both."""
    r = pd.concat([a.merge(b, on="time") for a, b in E.values() if len(a) and len(b)])
    return float((r.v_x / r.v_y).median()), len(r)


class Works:
    """One works: yearly medians, and the concentration at any time by interpolation in logarithms."""

    def __init__(self, ortho, total, share, min_samples=DEFAULTS["min_samples"]):
        self.parts, years = [], {}                                  # (year, log values) with total phosphorus already scaled
        for d, k in ((ortho, 1.0), (total, share)):
            for y, g in d.groupby(d.time.dt.year):
                if len(g) >= min_samples and y not in years:
                    years[y] = np.log(k * g.v.to_numpy())
        self.years = np.array(sorted(years))
        self.logs = [years[y] for y in self.years]
        self.medians = np.array([np.median(v) for v in self.logs])

    def at(self, year, medians=None):
        """Concentration, mg/l, at decimal years (times, or times x draws if medians is years x draws)."""
        m = self.medians if medians is None else medians
        x = self.years + 0.5
        k = np.clip(np.searchsorted(x, year) - 1, 0, max(len(x) - 2, 0))
        if len(x) == 1:
            return np.exp(np.broadcast_to(m[:1], (len(year), *m.shape[1:])))
        f = np.clip((year - x[k]) / (x[k + 1] - x[k]), 0, 1)
        f = f if m.ndim == 1 else f[:, None]
        return np.exp(m[k] * (1 - f) + m[k + 1] * f)

    def resample(self, rng, n):
        """n sets of yearly medians: each year's samples drawn again around the year's median."""
        return np.array([np.median(rng.choice(v, (n, len(v))), 1) for v in self.logs])


def slopes(t, logc):
    """Least-squares slope, log10 units a year."""
    y = (t - t.mean()) / 365.25
    return (y @ (logc - logc.mean(0))) / (y @ y)


def decimal_year(t):
    return 1970 + np.asarray(t) / 365.25


def load_works(raw, out, par):
    U, reg = json.loads((out / "upstream.json").read_text()), json.loads((raw / "effluent" / "register.json").read_text())
    names = sorted({w for s in phosphate_sites(out) for w in U[s]["works"]})
    E = {w: (samples(raw, w, ORTHO), samples(raw, w, TOTAL)) for w in names}
    share, n = paired_share(E)
    if par["share"] is not None:
        share = par["share"]
    W = {}
    for w in names:
        r = reg.get(w, dict(dwf=float("nan"), limits=[]))
        k = Works(*E[w], share, par["min_samples"])
        late = any(SPLIT <= pd.Timestamp(x) < END for x in r["limits"])
        k.sampled = len(k.years) >= par["min_years"] and (k.years[-1] >= SPLIT.year or not late)
        k.dwf, k.known = r["dwf"], w in reg
        W[w] = k
    return U, W, share, n


def predict(p, works, par, draws=None):
    """Predicted trends of the two decades of a river record. works: (Works, yearly medians or None) with a size and data."""
    q, out = np.median(window_flow(p)) * 86400, []
    for t in p["t"]:
        y = decimal_year(t)
        c = np.full(len(t) if draws is None else (len(t), draws), par["background"])
        for w, m in works:
            c = c + w.dwf / q * w.at(y, m)
        out.append(slopes(np.asarray(t), np.log10(c)))
    return np.array(out)


def window_flow(p):
    d, q = p["q"]
    return q[(d >= p["t"][0][0]) & (d <= p["t"][1][-1])]


def stage_predict(raw, out, suffix="", **more):
    par = DEFAULTS | more
    U, W, share, n = load_works(raw, out, par)
    old = set(pd.read_csv(fd.HERE / "flow_misses" / "flow_misses_real_rows.csv.gz", usecols=["record"]).record)
    print(f"orthophosphate share {share:.3f} ({n} paired samples);", sum(w.sampled for w in W.values()), "of", len(W), "works sampled;",
          sum(w.sampled and not w.dwf > 0 for w in W.values()), "of those without a size")
    rows = []
    for p in pairs(out):
        if p["indicator"] != "Orthophosphate":
            continue
        u = U[p["site"]]
        ws = [W[w] for w in u["works"]]
        size = np.array([w.dwf if w.dwf > 0 else 0.0 for w in ws])
        ok = np.array([w.sampled for w in ws], bool)
        nosize = sum(w.sampled and not w.dwf > 0 for w in ws)
        x = predict(p, [(w, None) for w in ws if w.sampled and w.dwf > 0], par)
        rows.append(dict(record=p["record"], site=p["site"], ea=p["site"].split("-")[0], region=p["region"], fresh=p["record"] not in old,
                         east=u["xy"][0], north=u["xy"][1], works=len(ws), nosize=nosize, sampled=size[ok].sum() / size.sum() if size.sum() else np.nan,
                         km=u["km"], area=u["area"], x1=x[0], x2=x[1], x=x[1] - x[0]))
    D = pd.DataFrame(rows)
    r = D.km / D.area
    D["network"] = r / r.median()
    D["in_network"] = D.network.between(1 / par["network"], par["network"])
    D["use"] = D.in_network & ((D.works == 0) | ((D.sampled >= par["sampled"]) & (D.nosize == 0)))
    D.to_csv(rows_file(out, suffix), index=False, float_format="%.6g")
    print(len(D), "phosphate records;", int((~D.in_network).sum()), "left out by the network check;", int(D.use.sum()), "used:",
          int((D.use & D.fresh).sum()), "fresh,", int((D.use & ~D.fresh).sum()), "scored before;", int((D.use & (D.works == 0)).sum()),
          "without works;", D.region[D.use & D.fresh].nunique(), "hydrometric areas in the fresh ones")
    print("by region, used and fresh:", D[D.use & D.fresh].ea.value_counts().to_dict())
    print(D[D.use & (D.works > 0)][["x1", "x2", "x"]].describe().round(4).to_string())


def main():
    stage, raw, out, more = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4:]
    (raw / "effluent").mkdir(exist_ok=True)
    if stage == "predict":
        par = dict(a.split("=") for a in more if "=" in a)
        stage_predict(raw, out, next((a for a in more if "=" not in a), ""), **{k: float(v) for k, v in par.items()})
    else:
        dict(works=stage_works, effluent=stage_effluent, register=stage_register)[stage](raw, out)


if __name__ == "__main__":
    main()
