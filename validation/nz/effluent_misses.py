"""Do measured changes at sewage works explain the change in river phosphate trends? (validation/nz/EFFLUENT_PROTOCOL.md)

Usage, after effluent_data.py and the noise, same and spread stages of flow_misses.py on the same OUT
    python effluent_misses.py sim   RAW OUT [workers]    simulated noise of the river records, and resampled effluent
    python effluent_misses.py gate  OUT [workers]        stage 0: simulated studies with a known slope
    python effluent_misses.py real  OUT [workers]        the observed changes; only after stage 0 is committed
    python effluent_misses.py score OUT                  the decision and the other reports (reads OUT/effluent_gate.json)
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import decade_misses as dm  # noqa: I001  (sets the thread limits and the paths first)
import effluent_data as ed
import flow_misses as fm
import numpy as np
import pandas as pd

LEVEL = 0.95                                 # of the intervals
N_STUDIES, N_BOOT = 1000, 2000
GATE_FALSE, GATE_POWER = 0.10, 0.80
SMALL = 0.5                                  # "not supported": the upper end of the slope is below this
MIN_NITRATE = 30                             # fewer fresh records than this with nitrate: use all
TAU_OTHER = 0.0096                           # SD of real changes for other reasons, log10 units a year (last study)
SHARED_EA, SHARED_AREA = 0.02, 0.01          # SD of a change shared by an Environment Agency region, and by a hydrometric area
TRUTHS = {"b0": (0.0, False), "b0_shared": (0.0, True), "b05": (0.5, False), "b1": (1.0, False)}
MODELS = ("drift", "raw")                    # flow-adjusted (decides), as measured
CASES = ("fresh", "all")


def seed(*a):
    return fm.seed("effluent", *a)


# ---------------------------------------------------------------- river records
def censor(Y, n1, nd):
    """The lowest nd values of each decade and column entered at half a limit: half of the next lowest value."""
    Y = Y.copy()
    for part, k in ((Y[:n1], nd[0]), (Y[n1:], nd[1])):
        if k:
            o = np.argsort(part, 0)
            low = np.take_along_axis(part, o[k: k + 1], 0) - np.log10(2)
            np.put_along_axis(part, o[:k], np.broadcast_to(low, (k, part.shape[1])), 0)
    return Y


def changes(s, Y):
    """Change of trend with its SD and z, and the first decade's trend with its SD, for each column of Y."""
    n = s.n1
    ll, s2 = s.loglik(Y[:n])
    ns, ne, m = ll.shape
    i, j = np.unravel_index(ll.reshape(ns * ne, m).argmax(0), (ns, ne))
    out = {k: np.empty(m) for k in ("d", "sd", "d1", "sd1")}
    for a, b in set(zip(i.tolist(), j.tolist())):
        c = np.flatnonzero((i == a) & (j == b))
        g, sd = s.contrast(a, b)
        r = np.sqrt(s2[a, b, c])
        out["d"][c], out["sd"][c] = g @ Y[:, c], sd * r
        out["d1"][c] = -g[:n] @ Y[:n, c]
        out["sd1"][c] = r * np.sqrt(g[:n] @ s.cov(a, b)[:n, :n] @ g[:n])
    return out


def sim_record(a):
    """Noise only: fitted level, season and flow terms of the first decade, no trend in either decade."""
    p, shape = a
    s = fm.Scorer(p, fm.designs(p)["drift"])
    i, j, s2 = s.at(shape)
    c, rng = s.coefficients(i, j), np.random.default_rng(seed(p["record"], "noise"))
    mean = np.concatenate([X[:, :-1] @ c[:-1] for X in s.X])[:, None]
    Y = mean + np.sqrt(s2) * (np.linalg.cholesky(s.cov(i, j)) @ rng.standard_normal((s.y.size, N_STUDIES)))
    o = changes(s, censor(Y, s.n1, p["nd"]))
    return o["d"].astype(np.float32), o["sd"].astype(np.float32)


def real_record(p):
    row = {k: p[k] for k in ("record", "site", "indicator", "region")} | dict(nd1=p["nd"][0], nd2=p["nd"][1])
    D = fm.designs(p)
    for k in MODELS:
        s = fm.Scorer(p, D[k])
        row |= {f"{k}_{v}": x[0] for v, x in changes(s, s.y).items()}
    return row


# ---------------------------------------------------------------- the regression
def extra_variance(d, v, X):
    """Variance of other real changes: the one at which the weighted residuals have their expected size (Paule and Mandel)."""
    def excess(t):
        w = 1 / (v + t)
        r = np.sqrt(w)
        b = np.linalg.lstsq(X * r[:, None], d * r, rcond=None)[0]
        return (w * (d - X @ b) ** 2).sum() - (len(d) - np.linalg.matrix_rank(X))
    lo, hi = 0.0, 1e-6
    if excess(lo) <= 0:
        return 0.0
    while excess(hi) > 0:
        hi *= 4
    for _ in range(30):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if excess(mid) > 0 else (lo, mid)
    return (lo + hi) / 2


def draws(areas, rng, n=N_BOOT):
    """How often each hydrometric area is drawn; the first row is the sample itself."""
    k = len(areas)
    return pd.DataFrame(np.vstack([np.ones(k), rng.multinomial(k, np.full(k, 1 / k), n)]), columns=areas)


def slopes(d, v, xs, ea, area, C):
    """Coefficients of xs (regressors x records), with one intercept per region: (1 + draws) x regressors, and the extra variance."""
    G = (np.asarray(ea)[:, None] == np.unique(ea)).astype(float)
    xs = np.atleast_2d(xs)
    t = extra_variance(d, v, np.column_stack([G, *xs]))
    W = C[np.asarray(area)].to_numpy() / (v + t)
    Z = np.vstack([xs, d])
    with np.errstate(invalid="ignore", divide="ignore"):
        M = np.array([np.nan_to_num((W * z) @ G / (W @ G)) for z in Z])                         # weighted mean of each region
    # cross products about the regional means
    k, R = len(xs), W @ G
    S = np.array([[(W * (Z[a] * Z[b])).sum(1) - (R * M[a] * M[b]).sum(1) for b in range(k + 1)] for a in range(k + 1)])
    A, y = np.moveaxis(S[:k, :k], 2, 0), S[:k, k].T
    A = A + np.eye(k) * 1e-12 * np.trace(A, axis1=1, axis2=2)[:, None, None]
    return np.linalg.solve(A, y[:, :, None])[:, :, 0], t


def ci(b):
    return float(b[0]), *map(float, np.quantile(b[1:], [(1 - LEVEL) / 2, (1 + LEVEL) / 2]))


def verdict(slope, wrong, nitrate):
    if slope[1] > 0:
        return "supported" if wrong[1] > 0 and nitrate[1] > 0 else "not decided: a control fails"
    return "not supported" if slope[2] < SMALL else "not decided"


def decide(P, N, rng):
    """P, N: phosphate and nitrate tables with d, sd, x, ea, region, and for P the wrong works xw."""
    C = draws(sorted({*P.region, *N.region}), rng)
    b, tau2 = slopes(P.d.to_numpy(), P.sd.to_numpy() ** 2, P.x.to_numpy(), P.ea, P.region, C)
    w, _ = slopes(P.d.to_numpy(), P.sd.to_numpy() ** 2, np.vstack([P.x, P.xw]), P.ea, P.region, C)
    n, _ = slopes(N.d.to_numpy(), N.sd.to_numpy() ** 2, N.x.to_numpy(), N.ea, N.region, C)
    out = dict(slope=ci(b[:, 0]), own=ci(w[:, 0]), wrong=ci(w[:, 1]), nitrate=ci(n[:, 0]), less_nitrate=ci(b[:, 0] - n[:, 0]),
               other_sd=float(np.sqrt(tau2)))
    return out | {"verdict": verdict(out["slope"], out["own"], out["less_nitrate"])}


# ---------------------------------------------------------------- tables
def wrong_works(D, U):
    """For each record, the row of the nearest one in its region that shares no works with it."""
    own = [set(U[s]["works"]) for s in D.site]
    out = []
    for i, r in enumerate(D.itertuples()):
        ok = [j for j, q in enumerate(D.itertuples()) if j != i and q.ea == r.ea and not own[i] & own[j]]
        out.append(min(ok, key=lambda j: np.hypot(D.east.iloc[j] - r.east, D.north.iloc[j] - r.north)) if ok else -1)
    return np.array(out)


def tables(out):
    """Used phosphate records, and the nitrate records at the same sites (columns x and fresh from the phosphate record)."""
    D = ed.read_rows(out)
    D = D[D.use].reset_index(drop=True)
    D["other"] = wrong_works(D, json.loads((out / "upstream.json").read_text()))
    D["xw"] = np.where(D.other >= 0, D.x.to_numpy()[D.other], 0.0)
    nit = {p["site"]: p["record"] for p in ed.pairs(out) if p["indicator"] == "Oxidised nitrogen"}
    N = D[D.site.isin(nit)].copy()
    N["phosphate_row"] = N.index
    N["record"] = N.site.map(nit)
    return D, N.reset_index(drop=True)


def choose(D, N, case):
    """(phosphate records, nitrate records) of a case, as row numbers."""
    p = np.flatnonzero(D.fresh) if case == "fresh" else np.arange(len(D))
    n = np.flatnonzero(N.fresh) if case == "fresh" and N.fresh.sum() >= MIN_NITRATE else np.arange(len(N))
    return p, n


# ---------------------------------------------------------------- stages
def stage_sim(raw, out, w):
    D, N = tables(out)
    P = {p["record"]: p for p in ed.pairs(out)}
    every = [p["record"] for p in pickle.loads((out / "flow_pairs.pkl").read_bytes())]           # the shapes are in this order
    shapes = dict(zip(every, pd.read_csv(out / "flow_misses_shapes.csv").drift, strict=True))
    rec = [*D.record, *N.record]
    R = dm.run(sim_record, [(P[r], shapes[r]) for r in rec], w)
    U, W, _, _ = ed.load_works(raw, out, ed.DEFAULTS)
    rng = np.random.default_rng(seed("effluent"))
    used = sorted({k for s in D.site for k in U[s]["works"] if W[k].sampled and W[k].dwf > 0})
    M = {k: W[k].resample(rng, N_STUDIES) for k in used}
    X = np.empty((len(D), N_STUDIES))
    for i, r in enumerate(D.itertuples()):
        ws = [(W[k], M[k]) for k in U[r.site]["works"] if k in M]
        x = ed.predict(P[r.record], ws, ed.DEFAULTS, N_STUDIES)
        X[i] = x[1] - x[0]
    np.savez_compressed(out / "effluent_sim.npz", d=np.array([r[0] for r in R]), sd=np.array([r[1] for r in R]), x=X.astype(np.float32))
    print("simulated", len(D), "phosphate and", len(N), "nitrate records; error of x from effluent samples, median SD",
          f"{np.median((X - D.x.to_numpy()[:, None]).std(1)[D.works > 0]):.4f}, spread of x {D.x.std():.4f}")


def gate_studies(a):
    out, truth, ks = a
    (b, shared), (D, N), Z = TRUTHS[truth], tables(out), np.load(out / "effluent_sim.npz")
    d, sd, x = Z["d"], Z["sd"], Z["x"]
    m, res = len(D), []
    eas, areas = np.unique(D.ea), np.unique(D.region)
    for k in ks:
        rng = np.random.default_rng(seed("gate", truth, k))
        p, n = D.copy(), N.copy()
        common = np.zeros((2, m))
        if shared:
            for c in common:
                c += rng.normal(0, SHARED_EA, len(eas))[np.searchsorted(eas, D.ea)]
                c += rng.normal(0, SHARED_AREA, len(areas))[np.searchsorted(areas, D.region)]
        p["d"] = d[:m, k] + b * D.x + rng.normal(0, TAU_OTHER, m) + common[0]
        n["d"] = d[m:, k] + rng.normal(0, TAU_OTHER, len(N)) + common[1][N.phosphate_row]
        p["sd"], n["sd"], p["x"] = sd[:m, k], sd[m:, k], x[:, k]
        p["xw"] = np.where(D.other >= 0, x[D.other, k], 0.0)
        n["x"] = x[N.phosphate_row, k]
        for case in CASES:
            i, j = choose(D, N, case)
            o = decide(p.iloc[i], n.iloc[j], rng)
            res.append(dict(truth=truth, study=k, case=case, b=o["slope"][0], lo=o["slope"][1], hi=o["slope"][2], own=o["own"][1],
                            less_nitrate=o["less_nitrate"][1], supported=o["verdict"] == "supported",
                            rejected=o["verdict"] == "not supported", above=o["slope"][1] > 0))
    return res


def stage_gate(out, w):
    work = [(out, t, range(a, min(a + 25, N_STUDIES))) for t in TRUTHS for a in range(0, N_STUDIES, 25)]
    R = pd.DataFrame([r for q in dm.run(gate_studies, work, w, 1) for r in q])
    R.to_csv(out / "effluent_gate_rows.csv.gz", index=False, float_format="%.5g")
    T = R.groupby(["case", "truth"]).agg(above0=("above", "mean"), supported=("supported", "mean"), not_supported=("rejected", "mean"),
                                         mean_b=("b", "mean"), sd_b=("b", "std"))
    print(f"Stage 0: {N_STUDIES} simulated studies for each truth\n" + T.round(3).to_string())
    G = {}
    for c in CASES:
        ok = dict(b0=T.supported[c, "b0"] <= GATE_FALSE, b0_shared=T.supported[c, "b0_shared"] <= GATE_FALSE,
                  b05=T.above0[c, "b05"] >= GATE_POWER, b1=T.above0[c, "b1"] >= GATE_POWER)
        G[c] = {k: bool(v) for k, v in ok.items()}
    f = G["fresh"]
    use = None if not (f["b0"] and f["b0_shared"]) else "fresh" if f["b1"] else "all" if all(G["all"].values()) else None
    (out / "effluent_gate.json").write_text(json.dumps(dict(passes=G, decides=use), indent=1))
    print("passes:", G, "\ndecides:", use)


def stage_real(out, w):
    _, N = tables(out)
    R = dm.run(real_record, [p for p in ed.pairs(out) if p["indicator"] == "Orthophosphate" or p["record"] in set(N.record)], w)
    pd.DataFrame(R).to_csv(out / "effluent_real_rows.csv.gz", index=False, float_format="%.6g")


def observed(T, R, model="drift", first=False):
    r = R.set_index("record").loc[T.record]
    k = "1" if first else ""
    return T.assign(d=r[f"{model}_d{k}"].to_numpy(), sd=r[f"{model}_sd{k}"].to_numpy())


def show(name, c, n):
    print(f"  {name:46s} {c[0]:+.2f} [{c[1]:+.2f}, {c[2]:+.2f}]   {n} records")


def miss_shares(D, Z, rng, name):
    """Misses in phosphate records as observed and after subtracting the predicted change, against the benchmark."""
    C = draws(sorted(set(D.region)), rng)[D.region].to_numpy()
    sim = (np.abs(Z["d"][D.index] / Z["sd"][D.index]) > dm.Z_MISS).mean(1)
    m = lambda x: 100 * (C @ np.asarray(x, float)) / C.sum(1)  # noqa: E731
    a, b = np.abs(D.d / D.sd) > dm.Z_MISS, np.abs((D.d - D.x) / D.sd) > dm.Z_MISS
    print(f"  {name}: {len(D)} records, expected {m(sim)[0]:.1f}%, observed {m(a)[0]:.1f}%, after subtracting x {m(b)[0]:.1f}%")
    for k, v in (("excess as observed", m(a) - m(sim)), ("excess after subtracting x", m(b) - m(sim)), ("fall", m(a) - m(b))):
        print("    {:28s}{:+.1f} [{:+.1f}, {:+.1f}] points".format(k, *ci(v)))


def stage_score(out):
    use = json.loads((out / "effluent_gate.json").read_text())["decides"]
    if use is None:
        print("stage 0 failed: nothing is scored")
        return
    D, N = tables(out)
    R = pd.read_csv(out / "effluent_real_rows.csv.gz", keep_default_na=False, na_values=["", "nan", "NaN"], dtype={"site": str})
    P, Q = observed(D, R), observed(N, R)
    i, j = choose(D, N, use)
    o = decide(P.iloc[i], Q.iloc[j], np.random.default_rng(seed("score", use)))
    print(f"THE DECISION ({use} records, {100 * LEVEL:g}% intervals, {N_BOOT} draws of hydrometric areas)")
    show("slope b", o["slope"], len(i))
    show("control, own works with the wrong works beside", o["own"], len(i))
    show("  the wrong works", o["wrong"], len(i))
    show("control, nitrate slope", o["nitrate"], len(j))
    show("  phosphate slope less nitrate slope", o["less_nitrate"], len(i))
    print(f"  SD of other real changes {o['other_sd']:.4f} log10 units a year\n  VERDICT: {o['verdict']}")

    def line(name, T, **k):
        T = T.reset_index(drop=True)
        b, _ = slopes(T.d.to_numpy(), T.sd.to_numpy() ** 2, T.x.to_numpy(), T.ea, T.region,
                      draws(sorted(set(T.region)), np.random.default_rng(seed("score", name))))
        show(name, ci(b[:, 0]), len(T))
    print("\nNOT DECIDING\n Flow-adjusted change on predicted change")
    groups = dict(fresh=P.fresh, scored_before=~P.fresh, all=P.fresh | True)
    for g, m in groups.items():
        line(f"{g}", P[m])
    print(" Same, trends as measured (no flow adjustment)")
    for g, m in groups.items():
        line(f"{g}, as measured", observed(D, R, "raw")[m])
    print(" First decade alone: trend on predicted trend")
    for g, m in groups.items():
        line(f"{g}, first decade", observed(D, R, first=True).assign(x=D.x1)[m])
    print(" Records with works upstream only")
    for g, m in groups.items():
        line(f"{g}, with works", P[m & (P.works > 0)])
    print(" Other choices for the prediction (flow-adjusted change)")
    for f in sorted(out.glob("effluent_x_rows_*.csv")):
        V = ed.read_rows(out, f.stem[len("effluent_x_rows"):])
        V = V[V.use].reset_index(drop=True)
        V = V[V.record.isin(R.record)]
        for g, m in (("fresh", V.fresh), ("all", V.fresh | True)):
            line(f"{g}, {f.stem[len('effluent_x_rows_'):]}", observed(V, R)[m])
    print(" Misses in phosphate records")
    Z = np.load(out / "effluent_sim.npz")
    for g, m in groups.items():
        miss_shares(P[m], Z, np.random.default_rng(seed("misses", g)), g)


def main():
    stage, a = sys.argv[1], sys.argv[2:]
    w = int(a.pop()) if a[-1].isdigit() else 4
    if stage == "sim":
        stage_sim(Path(a[0]), Path(a[1]), w)
    elif stage == "score":
        stage_score(Path(a[0]))
    else:
        dict(gate=stage_gate, real=stage_real)[stage](Path(a[0]), w)


if __name__ == "__main__":
    main()
