"""Is a trend with a bend more useful than a straight one? Stage 2: English rivers (validation/nz/BEND_PROTOCOL.md)

Usage, in this order. PREV is the OUT of the sewage works study (effluent_data.py); RAW is the same as there.
    python bend_rivers.py sites RAW PREV OUT         fresh river sites that share no works with the sites of PREV
    python bend_rivers.py river RAW PREV OUT         their orthophosphate samples; the records that pass the river rules
    python effluent_data.py effluent RAW OUT         effluent of their works
    python effluent_data.py register RAW OUT
    python bend_rivers.py predict RAW PREV OUT       predicted slopes; one site for each separate set of works
    python bend_rivers.py sim PREV OUT [workers]     simulated rivers on the real dates, with the noise of the sites of PREV
    python bend_rivers.py gate OUT [workers]         may R1 and R2 be used?
    python bend_rivers.py real OUT [workers]         the real rivers; only after the gate is committed
    python bend_rivers.py score OUT                  R1 to R3 (reads OUT/bend_gate.json)
    python bend_rivers.py also PREV OUT [workers]    not deciding: the sites of the last study, and searched dates; after the score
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

import bend  # noqa: I001  (sets the thread limits and the paths first)
import decade_misses as dm
import effluent_data as ed
import effluent_misses as em
import fgta_wq as fw
import flow_misses_data as fd
import numpy as np
import pandas as pd

MIN_SAMPLES = 70                             # orthophosphate samples in each decade, for the count of candidates
MAX_ND = 0.05                                # share of months with a non-detect in each decade
OFF, NEAR, RIVAL = 200.0, 500.0, 3.0         # m to the river link; m around the site; times more river upstream on another link
N_GAUGES = 3                                 # nearest gauges, for the median flow per km of river
MIN_BIG = 20                                 # sites with a large predicted bend that R2 needs
BIG, LITTLE = 0.03, 0.01                     # abs(x), log10 units a year
OTHER_BIG = (0.02, 0.04)                     # also reported
N_STUDIES, GATE = 1000, 0.10
WAYS = ("straight", "recent", "last")        # the recent slope from the straight line, the bend, the last decade only
TRUTHS = {"no bend": (0.0, False, False), "no bend, other changes": (0.0, True, False), "no bend, shared changes": (0.0, True, True),
          "response 0.7": (0.7, True, False), "response 1": (1.0, True, False)}            # response, other changes, shared changes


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


def curve(p, works, par):
    """Predicted log10 concentration at the sample dates of both decades."""
    t = np.concatenate(p["t"])
    q = np.median(ed.window_flow(p)) * 86400
    return np.log10(par["background"] + sum(w.dwf / q * w.at(ed.decimal_year(t), m) for w, m in works) + np.zeros(t.size))


def stage_predict(raw, prev, out, suffix="", **more):
    par = ed.DEFAULTS | more
    U, W, share, n = ed.load_works(raw, out, par)
    rows, curves = [], {}
    for p in ed.pairs(out):
        u = U[p["site"]]
        ws = [W[w] for w in u["works"]]
        size = np.array([w.dwf if w.dwf > 0 else 0.0 for w in ws])
        ok = np.array([w.sampled for w in ws], bool)
        use = [(w, None) for w in ws if w.sampled and w.dwf > 0]
        x = ed.predict(p, use, par)
        curves[p["record"]] = curve(p, use, par)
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
    if not suffix:
        np.savez_compressed(out / "bend_curves.npz", **curves)
    for name, q in (("pass the works rules", D[D.passes]), ("used, one for each set of works", D[D.use])):
        print(len(q), name + ";", q.region.nunique(), "hydrometric areas; large predicted bend", int((q.x.abs() > BIG).sum()), "(up",
              f"{int((q.x > BIG).sum())}), little", int((q.x.abs() < LITTLE).sum()), q.ea.value_counts().to_dict())
    print(f"orthophosphate share {share:.3f} ({n} paired samples)\n" + D[D.use][["x1", "x2", "x"]].describe().round(4).to_string())


# ---------------------------------------------------------------- the rivers
def four(t, Y, flow=None):
    """The bend, and the recent slope in three ways, with their SD, for each column of Y."""
    E, late = bend.engines(t, (bend.MIDDLE,), flow), bend.years(t) >= bend.MIDDLE
    e = dict(bend=E["bend", bend.MIDDLE], straight=E["straight"], recent=E["recent", bend.MIDDLE], last=E["last"])
    return {k: np.array(bend.estimates(v, Y[late] if k == "last" else Y)) for k, v in e.items()}


def used(out, suffix=""):
    """The sites of the test: one for each set of works, or all that pass if too few of those have a large predicted bend."""
    D = pd.read_csv(out / f"bend_x_rows{suffix}.csv", dtype={"site": str, "region": str}, keep_default_na=False, na_values=["", "nan"])
    one = D[D.use]
    D = one if (one.x.abs() > BIG).sum() >= MIN_BIG else D[D.passes]
    D = D.reset_index(drop=True)
    U = json.loads((out / "upstream.json").read_text())
    D["other"] = em.wrong_works(D, U)
    D["xw"] = np.where(D.other >= 0, D.x.to_numpy()[D.other], 0.0)
    group = {r: r for r in D.region}                                 # hydrometric areas that share works are drawn together
    first = {}
    for site, r in zip(D.site, D.region):
        for w in U[site]["works"]:
            a, b = group[first.setdefault(w, r)], group[r]
            group = {k: a if v == b else v for k, v in group.items()}
    return D.assign(region=D.region.map(group))


def noise_of(p):
    """Persistence, nugget and size of the noise of a river's first decade, with a season and a trend."""
    t, y = p["t"][0], p["y"][0]
    u = bend.years(t)
    e = fw.FractalEngine(t, y, np.column_stack([np.ones(u.size), bend.harmonics(t, 2)]), u)
    f = e.fit(True)
    return f.beta, f.eta, f.sigma2, e.sc[f.bi]


def sim_site(a):
    p, r, logc, pool = a
    from fgta_wq.covariance import acf_row, lag_matrix
    t = np.concatenate(p["t"]).astype(float)
    y, L = bend.years(t), lag_matrix(t)
    rng = np.random.default_rng(bend.seed("rivers", p["record"]))
    k = rng.integers(len(pool), size=N_STUDIES)
    Z = np.empty((t.size, N_STUDIES))
    for j in np.unique(k):
        beta, eta, s2, sc = pool[j]
        c = np.flatnonzero(k == j)
        C = s2 * (acf_row(float(beta))[L] / sc + (eta + 1e-9) * np.eye(t.size))
        Z[:, c] = np.linalg.cholesky(C) @ rng.standard_normal((t.size, c.size))
    own = rng.normal(0, em.TAU_OTHER, N_STUDIES)
    common = np.array([np.random.default_rng(bend.seed("shared", g, v)).normal(0, sd, N_STUDIES)
                       for g, v, sd in (("ea", r["ea"], em.SHARED_EA), ("area", r["region"], em.SHARED_AREA))]).sum(0)
    out = {}
    for name, (b, other, shared) in TRUTHS.items():
        mean = b * logc if b else TRUTHS["response 0.7"][0] * (r["x1"] + r["x2"]) / 2 * y
        o = four(t, Z + mean[:, None] + np.outer(np.maximum(y, 0), own * other + common * shared))
        out[name] = np.array([o["bend"][0], o["bend"][1], *(o[w][0] for w in WAYS)], dtype=np.float32)
    return out


def stage_sim(prev, out, w):
    D, P = used(out), {p["record"]: p for p in ed.pairs(out)}
    pool = dm.run(noise_of, [p for p in ed.pairs(prev) if p["indicator"] == "Orthophosphate"], w)
    print("persistence in the pool, quartiles", np.quantile([v[0] for v in pool], [0.25, 0.5, 0.75]).round(2))
    C = np.load(out / "bend_curves.npz")
    R = dm.run(sim_site, [(P[r["record"]], r, C[r["record"]], pool) for r in D.to_dict("records")], w, 1)
    np.savez_compressed(out / "bend_rivers_sim.npz", **{k: np.array([r[k] for r in R]) for k in TRUTHS})
    print("simulated", len(D), "sites,", N_STUDIES, "studies")


# ---------------------------------------------------------------- the tests
def gains(T, x2):
    """How much closer to the prediction the bend's recent slope is than the other two."""
    e = {w: np.abs(T[w] - x2) for w in WAYS}
    return e["straight"] - e["recent"], e["last"] - e["recent"]


def mean_ci(v, region, C, w=1.0):
    W = C[np.asarray(region)].to_numpy() * np.asarray(w)
    with np.errstate(invalid="ignore"):
        m = W @ np.asarray(v) / W.sum(1)
    return float(m[0]), *map(float, np.nanquantile(m[1:], [(1 - bend.LEVEL) / 2, (1 + bend.LEVEL) / 2]))


def judge(T, rng):
    """T: the sites with bend, sd, the three recent slopes, x, xw, x2, ea, region."""
    C = em.draws(sorted(set(T.region)), rng)
    b, tau2 = em.slopes(T.bend.to_numpy(), T.sd.to_numpy() ** 2, T.x.to_numpy(), T.ea, T.region, C)
    w, _ = em.slopes(T.bend.to_numpy(), T.sd.to_numpy() ** 2, np.vstack([T.x, T.xw]), T.ea, T.region, C)
    out = dict(slope=em.ci(b[:, 0]), own=em.ci(w[:, 0]), wrong=em.ci(w[:, 1]), other_sd=float(np.sqrt(tau2)))
    g, h = gains(T, T.x2)
    big = (T.x.abs() > BIG).to_numpy()
    w = out["w"] = 1 / (T.sd.to_numpy() ** 2 + tau2)                                        # the weights of R1 (amendment 12)
    out["big"], out["big_last"] = (mean_ci(v[big], T.region[big], C, w[big]) for v in (g, h))
    out["plain"] = mean_ci(g[big], T.region[big], C)
    return out | dict(R1=out["slope"][1] > 0 and out["own"][1] > 0, R2=out["big"][1] > 0)


def gate_studies(a):
    out, truth, ks = a
    D, Z = used(out), np.load(out / "bend_rivers_sim.npz")[truth]
    R = []
    for k in ks:
        T = D.assign(bend=Z[:, 0, k].astype(float), sd=Z[:, 1, k].astype(float), **{w: Z[:, 2 + i, k].astype(float) for i, w in enumerate(WAYS)})
        o = judge(T, np.random.default_rng(bend.seed("gate", truth, k)))
        R.append(dict(truth=truth, study=k, slope=o["slope"][0], gain=o["big"][0], R1=o["R1"], R2=o["R2"], R2_first_version=o["plain"][1] > 0, worse=o["big"][2] < 0,
                      beats_last=o["big_last"][1] > 0))
    return R


def stage_gate(out, w):
    work = [(out, t, range(a, min(a + 25, N_STUDIES))) for t in TRUTHS for a in range(0, N_STUDIES, 25)]
    R = pd.DataFrame([r for q in dm.run(gate_studies, work, w, 1) for r in q])
    R.to_csv(out / "bend_gate_rows.csv.gz", index=False, float_format="%.5g")
    T = R.groupby("truth", sort=False)[["R1", "R2", "R2_first_version", "worse", "beats_last", "slope", "gain"]].mean()
    D = used(out)
    print(f"{N_STUDIES} simulated studies for each truth, {len(D)} sites, {(D.x.abs() > BIG).sum()} with a predicted bend above {BIG:g}\n"
          + T.round(4).to_string())
    none = [k for k, v in TRUTHS.items() if not v[0]]
    ok = {k: bool((T.loc[none, k] <= GATE).all()) for k in ("R1", "R2")}
    (out / "bend_gate.json").write_text(json.dumps(ok))
    print("may be used:", ok)


def real_site(p):
    o = four(np.concatenate(p["t"]).astype(float), np.concatenate(p["y"])[:, None])
    return dict(record=p["record"], site=p["site"]) | {k + e: v[i][0] for k, v in o.items() for i, e in enumerate(("", "_sd"))}


def stage_real(out, w):
    D, P = used(out), {p["record"]: p for p in ed.pairs(out)}
    pd.DataFrame(dm.run(real_site, [P[r] for r in D.record], w)).to_csv(out / "bend_rivers_rows.csv", index=False, float_format="%.6g")


def observed(out, rows, suffix=""):
    D = used(out, suffix)
    R = pd.read_csv(rows, dtype={"site": str}).drop(columns="site")
    return D.merge(R.rename(columns={"bend_sd": "sd"}), on="record", validate="one_to_one")


def report(T, name, may):
    o = judge(T, np.random.default_rng(bend.seed("score", name)))
    f = lambda c, d=4: f"{c[0]:+.{d}f} [{c[1]:+.{d}f}, {c[2]:+.{d}f}]"  # noqa: E731
    yes = lambda k: ("yes" if o[k] else "NO") if may[k] else "not used (gate)"  # noqa: E731
    print(f"\n{name}: {len(T)} sites in {T.region.nunique()} groups of hydrometric areas, {100 * bend.LEVEL:g}% intervals")
    print(f"  R1 estimated bend on predicted bend, slope {f(o['slope'], 2)}; own works with the wrong works beside {f(o['own'], 2)}, wrong works "
          f"{f(o['wrong'], 2)}: {yes('R1')}\n     SD of other real bends {o['other_sd']:.4f}")
    C = em.draws(sorted(set(T.region)), np.random.default_rng(bend.seed("score", name, "gains")))
    g, h = gains(T, T.x2)
    w = o["w"]
    groups = [(f"abs(x) > {c:g}", T.x.abs() > c) for c in (BIG, *OTHER_BIG)] + [(f"abs(x) < {LITTLE:g}", T.x.abs() < LITTLE), ("all", T.x.abs() >= 0)]
    for k, (n, m) in enumerate(groups):
        m = m.to_numpy()
        if not m.any():
            continue
        err = ", ".join(f"{a} {np.average(np.abs(T[a] - T.x2)[m], weights=w[m]):.4f}" for a in WAYS)
        ci = o["big"] if k == 0 else mean_ci(g[m], T.region[m], C, w[m])
        print(f"  {'R2' if k == 0 else '  '} {n}: {m.sum()} sites; mean error {err}\n     gain over the straight line {f(ci)}"
              + (f": {yes('R2')}" if k == 0 else "") + f"; over the last decade only {f(mean_ci(h[m], T.region[m], C, w[m]))}"
              f"\n     without weights: {', '.join(f'{a} {np.abs(T[a] - T.x2)[m].mean():.4f}' for a in WAYS)}; gain over the straight line "
              f"{f(mean_ci(g[m], T.region[m], C))}")
    return o


def stage_score(out):
    may = json.loads((out / "bend_gate.json").read_text())
    T = observed(out, out / "bend_rivers_rows.csv")
    report(T, "THE TEST", may)
    for f in sorted(out.glob("bend_x_rows_*.csv")):
        V = pd.read_csv(f, dtype={"site": str}).set_index("record").reindex(T.record)
        m = V.passes.fillna(False).to_numpy(bool)
        Q = T.assign(x1=V.x1.to_numpy(), x2=V.x2.to_numpy(), x=V.x.to_numpy())[m].reset_index(drop=True)
        Q["other"] = em.wrong_works(Q, json.loads((out / "upstream.json").read_text()))
        Q["xw"] = np.where(Q.other >= 0, Q.x.to_numpy()[Q.other], 0.0)
        report(Q, "Not deciding, prediction with " + f.stem[len("bend_x_rows_"):], dict(R1=True, R2=True))


# ---------------------------------------------------------------- not deciding
def old_site(p):
    F = em.fm.designs(p)
    o = {}
    for m in ("raw", "drift"):
        r = four(np.concatenate(p["t"]).astype(float), np.concatenate(p["y"])[:, None], None if F[m] is None else np.vstack(F[m]))
        o[m] = dict(record=p["record"]) | {k + e: v[i][0] for k, v in r.items() for i, e in enumerate(("", "_sd"))}
    return o


def best_date(y, f):
    """Date of the bend that fits a predicted curve best."""
    c = bend.candidates(y * 365.25 + bend.SPLIT)
    s = []
    for d in c:
        X = np.column_stack([np.ones(y.size), y, np.maximum(y - d, 0)])
        s.append(((f - X @ np.linalg.lstsq(X, f, rcond=None)[0]) ** 2).sum())
    return c[int(np.argmin(s))]


def search_site(a):
    p, f = a
    t = np.concatenate(p["t"]).astype(float)
    y = bend.years(t)
    e = fw.FractalEngine(t, y, np.column_stack([np.ones(y.size), bend.harmonics(t, 2)]), y)
    s = bend.Scan(e, t)(np.concatenate(p["y"]), np.random.default_rng(bend.seed("search", p["record"])))
    return dict(record=p["record"], predicted_date=best_date(y, f), **{k: s[k] for k in ("date", "p", "bend", "recent")}, lo=s["date_ci"][0], hi=s["date_ci"][1])


def stage_also(prev, out, w):
    D, _ = em.tables(prev)
    P = {p["record"]: p for p in ed.pairs(prev)}
    R = dm.run(old_site, [P[r] for r in D.record], w)
    both = dict(R1=True, R2=True)
    for m, name in (("raw", "as measured"), ("drift", "flow-adjusted")):
        Q = pd.DataFrame([r[m] for r in R])
        Q.to_csv(out / f"bend_old_sites_{m}_rows.csv", index=False, float_format="%.6g")
        report(D.merge(Q.rename(columns={"bend_sd": "sd"}), on="record"), f"Not deciding, sites of the last study, {name}", both)
    D, P, C = used(out), {p["record"]: p for p in ed.pairs(out)}, np.load(out / "bend_curves.npz")
    S = D.merge(pd.DataFrame(dm.run(search_site, [(P[r], C[r]) for r in D.record], w)), on="record")
    S.drop(columns=["other", "xw"]).to_csv(out / "bend_search_rows.csv", index=False, float_format="%.6g")
    big = S[S.x.abs() > BIG]
    d = np.abs(big.date.to_numpy()[:, None] - big.predicted_date.to_numpy())
    print(f"\nNot deciding, searched date: {(S.p <= bend.ALPHA).sum()} of {len(S)} sites have a bend at p <= {bend.ALPHA:g}, "
          f"{(big.p <= bend.ALPHA).sum()} of the {len(big)} with a large predicted bend")
    print(f"  years between the date found and that of the predicted curve: median {np.median(np.diag(d)):.1f}; between the dates of different "
          f"sites {np.median(d[~np.eye(len(big), dtype=bool)]):.1f}; rank correlation {big.date.corr(big.predicted_date, method='spearman'):+.2f}")
    print(f"  {100 * bend.LEVEL:g}% interval of the date contains it at {100 * ((big.lo <= big.predicted_date) & (big.predicted_date <= big.hi)).mean():.0f}%"
          f"; median width {np.median(big.hi - big.lo):.1f} years")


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
    w = int(a.pop()) if a[-1].isdigit() else 4
    if stage == "sim":
        stage_sim(Path(a[0]), Path(a[1]), w)
    elif stage == "also":
        stage_also(Path(a[0]), Path(a[1]), w)
    elif stage == "score":
        stage_score(Path(a[0]))
    else:
        dict(gate=stage_gate, real=stage_real)[stage](Path(a[0]), w)


if __name__ == "__main__":
    main()
