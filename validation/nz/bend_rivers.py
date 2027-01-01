"""Is a trend with a bend more useful than a straight one? Stage 2: English rivers (validation/nz/BEND_PROTOCOL.md)

Usage, in this order. PREV is the OUT of the sewage works study (effluent_data.py); RAW is the same as there.
    python bend_rivers.py sites RAW PREV OUT         fresh river sites that share no works with the sites of PREV
    python bend_rivers.py river RAW PREV OUT         their orthophosphate samples; the records that pass the river rules
    python effluent_data.py effluent RAW OUT         effluent of their works
    python effluent_data.py register RAW OUT
    python bend_rivers.py predict RAW PREV OUT       predicted slopes; one site for each separate set of works
    python bend_rivers.py sim OUT [workers]          simulated rivers on the real dates
    python bend_rivers.py gate OUT [workers]         may R1 and R2 be used?
    python bend_rivers.py real OUT [workers]         the real rivers; only after the gate is committed
    python bend_rivers.py score OUT                  R1 to R3
"""
from __future__ import annotations

import collections
import csv
import json
import pickle
import sys
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import flow_misses_data as fd  # noqa: I001  (sets the paths)
import effluent_data as ed
import numpy as np
import pandas as pd

MIN_SAMPLES = 70                             # orthophosphate samples in each decade, for the count of candidates
MAX_ND = 0.05                                # share of months with a non-detect in each decade
OFF, NEAR, RIVAL = 200.0, 500.0, 3.0         # m to the river link; m around the site; times more river upstream on another link
N_GAUGES = 3                                 # nearest gauges, for the median flow per km of river
MIN_BIG = 20                                 # sites with a large predicted bend that R2 needs
BIG, LITTLE = 0.03, 0.01                     # abs(x), log10 units a year


def network(raw):
    """River links with the works on them, as in effluent_data.stage_works."""
    import shapely
    from shapely.strtree import STRtree
    W = json.loads((raw / "effluent" / "works.json").read_text())
    lines, forward, start, into = ed.links(raw / "effluent" / "open_rivers.gpkg")
    G = type("G", (), dict(lines=lines, tree=STRtree(lines)))
    names = list(W)
    P = shapely.points([W[w][1:] for w in names])
    (k, l), dist = G.tree.query_nearest(P, return_distance=True, all_matches=False)
    on, where = collections.defaultdict(list), {}
    for a, b, m in zip(k, l, dist):
        if m <= ed.DEFAULTS["snap"]:
            on[b].append(names[a])
            where[names[a]] = lines[b].project(P[a])
    return G, forward, start, into, on, where


def below_works(G, forward, start, into, on):
    """Links that have a works somewhere upstream or on them."""
    outof, end = collections.defaultdict(list), {}
    for i, s in enumerate(start):
        outof[s].append(i)
    for node, ls in into.items():
        for i in ls:
            end[i] = node
    have = set(on)
    todo = list(have)
    while todo:
        for j in outof[end[todo.pop()]]:
            if j not in have:
                have.add(j)
                todo.append(j)
    return have


def stage_sites(raw, prev, out):
    import shapely
    d = raw / "bend"
    (d / "samples").mkdir(parents=True, exist_ok=True)
    f = d / "points.json"
    if not f.exists():
        n = fd.ea("/sampling-point", limit=1, samplingPointType="F6")["totalItems"]
        with ThreadPoolExecutor(6) as ex:
            M = [m for r in ex.map(lambda k: fd.ea("/sampling-point", limit=250, skip=k, samplingPointType="F6")["member"], range(0, n, 250))
                 for m in r]
        f.write_text(json.dumps({m["notation"]: [m["prefLabel"], *ed.point(m)] for m in M}))
    X = json.loads(f.read_text())
    G, *net, on, where = network(raw)
    have, names = below_works(G, *net, on), list(X)
    (k, l), off = G.tree.query_nearest(shapely.points([X[p][1:] for p in names]), return_distance=True, all_matches=False)
    C = {names[a]: int(b) for a, b, m in zip(k, l, off) if m <= OFF and int(b) in have}
    print(len(X), "river points,", len(C), "below a works")

    def count(a):
        p, y = a
        return fd.ea(f"/sampling-point/{urllib.parse.quote(p)}/observation", limit=1, determinand=ed.ORTHO, dateFrom=f"{y}-01-01",
                     dateTo=f"{y + 9}-12-31")["totalItems"]
    f = d / "counts.json"
    if not f.exists():
        with ThreadPoolExecutor(6) as ex:
            A = dict(zip(C, ex.map(count, [(p, 2000) for p in C])))
            keep = [p for p in C if A[p] >= MIN_SAMPLES]
            f.write_text(json.dumps({p: [A[p], b] for p, b in zip(keep, ex.map(count, [(p, 2010) for p in keep]))}))
    N = {p: v for p, v in json.loads(f.read_text()).items() if min(v) >= MIN_SAMPLES}
    known = ed.phosphate_sites(prev)
    old = {w for s in known for w in json.loads((prev / "upstream.json").read_text())[s]["works"]}
    U, unclear, fresh = {}, 0, 0
    for p in N:
        if p in known:
            continue
        xy = X[p][1:]
        w, km, m = ed.upstream(G, *net, xy, on, where, C[p])
        if not w:
            continue
        fresh += 1
        if set(w) & old:
            continue
        near = G.tree.query(shapely.Point(*xy), predicate="dwithin", distance=NEAR)
        other = max(ed.upstream(G, *net, xy, on, where, int(i))[1] for i in near)
        if other > RIVAL * km:
            unclear += 1
            continue
        U[p] = dict(works=sorted(w), km=round(km, 2), off=round(m, 1), xy=xy)
    (out / "upstream.json").write_text(json.dumps(U))
    print(len(N), f"with {MIN_SAMPLES} samples in both decades; {fresh} not used before, with works upstream;", len(U) + unclear,
          "share no works with a known site;", unclear, "left out because a larger river is near;", len(U), "left")


def gauges(prev):
    """Gauges of the last study with a river length that fits their catchment area: place, m3/s per km."""
    D = ed.read_rows(prev)
    P = {p["record"]: p for p in ed.pairs(prev)}
    D = D[D.in_network]
    return D[["east", "north"]].to_numpy(), np.array([np.median(ed.window_flow(P[r])) for r in D.record]) / D.km.to_numpy()


def stage_river(raw, prev, out):
    import decade_misses as dm
    U, d = json.loads((out / "upstream.json").read_text()), raw / "bend" / "samples"

    def fetch(p):
        f = d / f"{p.replace('/', '_')}.json"
        if f.exists():
            return
        rows, k, n = [], 0, 1
        while k < n:
            r = fd.ea(f"/sampling-point/{urllib.parse.quote(p)}/observation", limit=250, skip=k, determinand=ed.ORTHO, dateFrom="2000-01-01",
                      dateTo="2019-12-31")
            rows += [[x["phenomenonTime"], str(x["hasSimpleResult"]), str(x.get("hasUnit")), x["hasSample"]["sampleMaterialType"]["notation"]]
                     for x in r["member"]]
            k, n = k + 250, r["totalItems"]
        f.write_text(json.dumps(rows))
    with ThreadPoolExecutor(6) as ex:
        list(ex.map(fetch, U))
    xy, per_km = gauges(prev)
    S = list(csv.DictReader(open(raw / "nrfa_stations.csv")))
    sxy = np.array([[float(s["easting"] or "nan"), float(s["northing"] or "nan")] for s in S])
    P, why = [], collections.Counter()
    for p, u in U.items():
        R = [r for r in json.loads((d / f"{p.replace('/', '_')}.json").read_text()) if r[3] == "2AZZ" and r[2] == "mg/l"]
        R = pd.DataFrame(R, columns=["time", "text", "unit", "material"])
        R["censored"] = ~R.text.str.match(r"^[\d.]")
        R["value"] = pd.to_numeric(R.text.str.lstrip("<>"), errors="coerce")
        R["time"] = pd.to_datetime(R.time)
        w = fd.windows(R[R.value.notna()], "en", MAX_ND)
        if isinstance(w, str):
            why[w] += 1
            continue
        area = S[int(np.nanargmin(np.hypot(*(sxy - u["xy"]).T)))]["hydrometric-area"]
        q = u["km"] * np.exp(np.log(per_km[np.argsort(np.hypot(*(xy - u["xy"]).T))[:N_GAUGES]]).mean())
        v = dm.pair("en", f"en_{p}_Orthophosphate", p, "Orthophosphate", f"en{area}", *w[0])
        v.update(code=ed.ORTHO, nd=w[1], q=(np.array([v["t"][0][0], v["t"][1][-1]]), np.full(2, q)))          # an estimate, constant
        P.append(v)
    (out / "flow_pairs.pkl").write_bytes(pickle.dumps(P))
    print(len(P), "records pass the river rules; left out:", dict(why))


def stage_predict(raw, prev, out, suffix="", **more):
    par = ed.DEFAULTS | more
    U, W, share, n = ed.load_works(raw, out, par)
    rows = []
    for p in ed.pairs(out):
        u = U[p["site"]]
        ws = [W[w] for w in u["works"]]
        size = np.array([w.dwf if w.dwf > 0 else 0.0 for w in ws])
        ok = np.array([w.sampled for w in ws], bool)
        x = ed.predict(p, [(w, None) for w in ws if w.sampled and w.dwf > 0], par)
        rows.append(dict(record=p["record"], site=p["site"], ea=p["site"].split("-")[0], region=p["region"], east=u["xy"][0], north=u["xy"][1],
                         works=len(ws), nosize=sum(w.sampled and not w.dwf > 0 for w in ws),
                         sampled=size[ok].sum() / size.sum() if size.sum() else np.nan, km=u["km"], months=p["t"][0].size + p["t"][1].size,
                         x1=x[0], x2=x[1], x=x[1] - x[0]))
    D = pd.DataFrame(rows)
    D["passes"] = (D.sampled >= par["sampled"]) & (D.nosize == 0)
    D["use"], taken = False, set()
    for i in D[D.passes].sort_values(["months", "site"], ascending=[False, True]).index:          # most months first
        w = set(U[D.site[i]]["works"])
        if not w & taken:
            D.loc[i, "use"] = True
            taken |= w
    D.to_csv(out / f"bend_x_rows{suffix}.csv", index=False, float_format="%.6g")
    for name, q in (("pass the works rules", D[D.passes]), ("used, one for each set of works", D[D.use])):
        print(len(q), name + ";", q.region.nunique(), "hydrometric areas; large predicted bend", int((q.x.abs() > BIG).sum()), "(up",
              f"{int((q.x > BIG).sum())}), little", int((q.x.abs() < LITTLE).sum()), q.ea.value_counts().to_dict())
    print(f"orthophosphate share {share:.3f} ({n} paired samples)\n" + D[D.use][["x1", "x2", "x"]].describe().round(4).to_string())


def main():
    stage, a = sys.argv[1], sys.argv[2:]
    if stage in ("sites", "river", "predict"):
        raw, prev, out = map(Path, a[:3])
        out.mkdir(parents=True, exist_ok=True)
        if stage == "predict":
            stage_predict(raw, prev, out, next((v for v in a[3:] if "=" not in v), ""),
                          **{k: float(v) for k, v in (b.split("=") for b in a[3:] if "=" in b)})
        else:
            dict(sites=stage_sites, river=stage_river)[stage](raw, prev, out)
        return
    import bend_rivers_score as bs
    bs.main(stage, Path(a[0]), int(a[1]) if len(a) > 1 else 4)


if __name__ == "__main__":
    main()
