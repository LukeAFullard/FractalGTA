"""Descriptive checks decided after the results of flow_misses.py were seen. They enter no decision.

1. The excess of every flow model in 200 simulated studies with no change, and with real changes of the size that gives the
   observed excess: does the observed pattern across models look like either?
2. Typical size of the change (median |z|) and direction, real and simulated: a few records, or all of them?
3. Trends of both decades, and the misses left when each country and variable's shared shift of z is taken out.

Usage: python flow_misses_posthoc.py run PAIRS ROWS [workers]; python flow_misses_posthoc.py show ROWS
       python flow_misses_posthoc.py trends PAIRS ROWS [workers]
(PAIRS: folder of flow_pairs.pkl; ROWS: folder of the row files)
"""
import pickle
import sys
from pathlib import Path

import decade_misses as dm  # noqa: I001
import flow_misses as fm
import flow_misses_score as sc
import numpy as np
import pandas as pd

from fgta_wq.design import trend_column

from decade_misses_score import MAIN_US as MAIN  # noqa: E402

WHAT = ("raw", "curve", "storage", "full", "own")
LABEL = dict(drift="default flow terms", raw="as measured", curve="+ curve and season", storage="+ storage", full="+ both (T2)",
             own="own noise level (T3)")


def one(a):
    p, shape, tau = a
    D, rng = fm.designs(p), np.random.default_rng(fm.seed(p["record"], "posthoc"))
    S = {k: fm.Scorer(p, D[k]) for k in fm.MODELS}
    s = S["drift"]
    E, (i, j, _) = s.noise(shape, rng)
    c = s.coefficients(i, j)
    Y0, out = np.concatenate([X[:, :-1] @ c[:-1] for X in s.X])[:, None] + E, {}
    for truth, t in (("nothing", 0.0), ("F1", tau)):
        Y = Y0.copy()
        Y[s.n1:] += trend_column(p["t"][1])[:, None] * rng.normal(0, 1, fm.B) * t
        for k, m in S.items():
            o = m.score(Y)
            out[truth, k] = np.abs(o["z"]) > dm.Z_MISS
            if k == "drift":
                out[truth, "own"] = np.abs(o["own"]) > dm.Z_MISS
                out[truth, "z"] = o["z"].astype(np.float32)
    return out


def run(pairs, rows, workers):
    P = pickle.loads((pairs / "flow_pairs.pkl").read_bytes())
    shape = pd.read_csv(rows / "flow_misses_shapes.csv").drift
    curve, real = np.load(rows / "flow_misses_curves.npz")["drift"].mean(0), fm.read(rows, "real")
    tau = float(np.interp((real.drift_z.abs() > dm.Z_MISS).mean(), curve, fm.TAU_GRID))
    R = dm.run(one, [(p, float(shape[i]), tau) for i, p in enumerate(P)], workers)
    np.savez_compressed(rows / "flow_misses_posthoc.npz", tau=tau, **{f"{t}_{k}": np.array([r[t, k] for r in R]) for t, k in R[0]})


def show(rows):
    D, _ = sc.load(rows)
    R, Z = fm.read(rows, "real"), np.load(rows / "flow_misses_posthoc.npz")
    q = [(1 - sc.LEVEL) / 2, (1 + sc.LEVEL) / 2]
    bench = {k: D[f"{k}_corrected_miss"].mean() for k in fm.MODELS} | {"own": D.drift_corrected_own.mean()}
    real = {k: (R[f"{k}_z"].abs() > dm.Z_MISS).mean() - bench[k] for k in fm.MODELS} | {"own": (R.drift_own.abs() > dm.Z_MISS).mean() - bench["own"]}
    print(f"1. Excess in points; simulated studies: mean and middle {sc.LEVEL:.0%}. Real changes of {float(Z['tau']):.4f} log10 units a year (SD)")
    for k in ("drift", *WHAT):
        e = {t: 100 * (Z[f"{t}_{k}"].mean(0) - bench[k]) for t in ("nothing", "F1")}
        print(f"   {LABEL[k]:22s} observed {100 * real[k]:+.1f}; " + "; ".join(
            f"{'real changes' if t == 'F1' else 'no change'} {v.mean():+.1f} [{np.quantile(v, q[0]):+.1f}, {np.quantile(v, q[1]):+.1f}]" for t, v in e.items()))
    print("2. Typical change: median |z|, and the share of misses, by group")
    z = R.drift_z.to_numpy()
    groups = {"all": np.ones(len(D), bool), "US": D.country == "us", "England": D.country == "en"} | {
        f"{c} {i}": (D.country == c) & (D.indicator == i) for c, i in (("en", "Orthophosphate"), ("en", "Oxidised nitrogen"), ("us", "Nitrate"),
                                                                     ("us", "Total Phosphorus"), ("us", "Total Nitrogen"))}
    for nm, g in groups.items():
        g = np.asarray(g)
        s0, s1 = (np.median(np.abs(Z[f"{t}_z"][g]), axis=0) for t in ("nothing", "F1"))
        m = np.abs(z[g]) > dm.Z_MISS
        print(f"   {nm:22s} n {g.sum():3d}: median |z| {np.median(np.abs(z[g])):.2f}; no change {s0.mean():.2f} [{np.quantile(s0, q[0]):.2f}, "
              f"{np.quantile(s0, q[1]):.2f}]; real changes {s1.mean():.2f} [{np.quantile(s1, q[0]):.2f}, {np.quantile(s1, q[1]):.2f}]; "
              f"mean z {z[g].mean():+.2f}; misses up {int((m & (z[g] > 0)).sum())}, down {int((m & (z[g] < 0)).sum())}")
    b = sc.Boot(D, sc.N_BOOT, "posthoc mean z")
    print("   mean z, all: {:+.2f} [{:+.2f}, {:+.2f}]".format(*sc.ci(b.mean(z))))


def slopes(p):
    out = {}
    D = fm.designs(p)
    for k in ("raw", "drift"):
        s = fm.Scorer(p, D[k])
        o = s.score(s.y)
        i, j = (int(np.flatnonzero(g == o[v][0])[0]) for g, v in zip(s.grid, ("shape", "nug")))
        g = s.contrast(i, j)[0]
        out |= {f"{k}_b1": -(g[: s.n1] @ s.y[: s.n1, 0]), f"{k}_b2": g[s.n1:] @ s.y[s.n1:, 0]}
    return out


def trends(pairs, rows, workers):
    P = pickle.loads((pairs / "flow_pairs.pkl").read_bytes())
    T = pd.DataFrame(dm.run(slopes, P, workers))
    D, _ = sc.load(rows)
    R = fm.read(rows, "real")
    T.insert(0, "record", D.record)
    T.to_csv(rows / "flow_misses_trends_rows.csv.gz", index=False, float_format="%.6g")
    pct = lambda b: 100 * (10 ** (10 * np.median(b)) - 1)  # noqa: E731
    print("3. Median trend per decade, first -> second decade; misses up and down")
    for (c, v), g in D.groupby(["country", "indicator"]):
        i = g.index
        print(f"   {c} {v:32s} n {len(i):3d}: " + "; ".join(
            f"{'flow-adjusted' if k == 'drift' else 'as measured'} {pct(T[f'{k}_b1'][i]):+.0f}% -> {pct(T[f'{k}_b2'][i]):+.0f}%, misses "
            f"{int((R[f'{k}_z'][i] > dm.Z_MISS).sum())} up {int((R[f'{k}_z'][i] < -dm.Z_MISS).sum())} down" for k in ("drift", "raw")))
    key = [D.country, D.indicator]
    for k in ("drift", "raw"):
        z = R[f"{k}_z"]
        left = z - z.groupby(key).transform("median")
        b = sc.Boot(D, sc.N_BOOT, "posthoc shift" + k)
        bench = D[f"{k}_corrected_miss"]
        print(f"   {'flow-adjusted' if k == 'drift' else 'as measured'}: mean z {'{:+.2f} [{:+.2f}, {:+.2f}]'.format(*sc.ci(b.mean(z)))}; excess "
              f"{sc.pts(b.mean((z.abs() > dm.Z_MISS) - bench))}; without the median shift of each country and variable "
              f"{sc.pts(b.mean((left.abs() > dm.Z_MISS) - bench))}")
    for st in ("us", "nz", "nzf"):
        F = dm.read(rows.parent / "decade_misses", st, "fit")
        for k in ("Ff", "F"):
            if f"{k}_z" in F and st != "us" or st == "us":
                z = F[f"{k}_z"][F.indicator.isin(MAIN) | (st != "us")].dropna()
                if len(z):
                    print(f"   last study {st} {'flow-adjusted' if k == 'Ff' else 'as measured'}: {len(z)} pairs, mean z {z.mean():+.2f}, misses "
                          f"{int((z > dm.Z_MISS).sum())} up {int((z < -dm.Z_MISS).sum())} down")


if __name__ == "__main__":
    if sys.argv[1] == "trends":
        trends(Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 4)
    elif sys.argv[1] == "run":
        run(Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 4)
    else:
        show(Path(sys.argv[2]))
