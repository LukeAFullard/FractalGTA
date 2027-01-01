"""Checks made AFTER the climate-index results were seen; they explain the results and decide nothing.

Usage: python climate_index_posthoc.py ROWS CSVDIR INDEX [workers] > lawa/climate_index_posthoc_output.txt
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import climate_index as ci  # noqa: E402
import climate_index_score as sc  # noqa: E402
from fgta_wq.design import harmonics, trend_column  # noqa: E402

N_SUB = 2000


def trend_t(a):
    """Window 2 of a set C record: plug-in t of the trend without an index, with the SOI and with each shifted SOI, all
    under the noise model fitted without an index."""
    import trend_continuation as tc
    import trend_continuation_stage2 as s2
    f, folder = Path(a[0]), a[1]
    d = tc.nz_raw(f)
    t, y, _ = s2.arrays(tc.monthly(d, *tc.NZ_WINDOWS[2]), True)
    X0, tr = np.column_stack([np.ones(t.size), harmonics(t, 2)]), trend_column(t)
    soi, _ = ci.indices(folder)
    Z = np.column_stack([ci.column(soi, t)] + [ci.column(soi, t, s) for s in ci.SHIFTS])
    m = ci.Whitened(t, y, np.column_stack([X0, tr]))
    xw, trw, zw, yw = m._w(X0), m._w(tr), m._w(Z), m.y
    Q, _ = np.linalg.qr(xw)

    def off(v):
        return v - Q @ (Q.T @ v)
    trw, zw, yw = off(trw), off(zw), off(yw)
    zz, zt, zy = (zw ** 2).sum(0), zw.T @ trw, zw.T @ yw
    den = trw @ trw - zt ** 2 / zz
    tt = (trw @ yw - zt * zy / zz) / np.sqrt(den * m.s2)
    r = np.array([np.corrcoef(Z[:, k], t)[0, 1] for k in range(Z.shape[1])])
    return np.concatenate([[(trw @ yw) / np.sqrt(trw @ trw * m.s2)], tt]), r


def main():
    rows, csvdir, folder = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    sh = [f"s{s}" for s in ci.SHIFTS]
    A, B = (x[x.design == "raw"] for x in (sc.read(rows, "link_A"), sc.read(rows, "link_B")))

    print("1. Could set B have confirmed the link? Random groups of set A gauges as small as set B, as measured")
    g = (A[["t_soi"] + sh] ** 2).groupby(A.site).mean()
    rng = np.random.default_rng(ci.seed("posthoc subsets"))
    k = B.site.nunique()
    hit = []
    for _ in range(N_SUB):
        m = g.iloc[rng.choice(len(g), k, replace=False)].mean()
        hit.append((1 + (m[sh] >= m.t_soi).sum()) / (1 + len(sh)) <= sc.ALPHA)
    print(f"   {np.mean(hit):.0%} of {N_SUB} groups of {k} gauges would have passed p <= {sc.ALPHA:g}")

    print("2. Direction of the link by indicator: share of records with a positive SOI t")
    for s in sorted(set(A.species) | set(B.species)):
        a, b = A[A.species == s].t_soi, B[B.species == s].t_soi
        print(f"   {s:6s} set A {(a > 0).mean():4.0%} of {len(a):3d}, mean t {a.mean():+.2f};   set B "
              + (f"{(b > 0).mean():4.0%} of {len(b):3d}, mean t {b.mean():+.2f}" if len(b) else "-"))

    d = sc.read(rows, "decades").merge(sc.read(rows, "recent"), on="record")
    a, b = d.p_none <= sc.ALPHA, d.p_soi <= sc.ALPHA
    print("3. July 2015 - June 2025, trends with p <= %g: falling / rising" % sc.ALPHA)
    for nm, q, e in (("without", a, d.est_none), ("with the SOI", b, d.est_soi)):
        print(f"   {nm}: {(q & (e < 0)).sum()} / {(q & (e > 0)).sum()} of {len(d)}")
    print(f"   median trend: {d.est_none.median():+.4f} without, {d.est_soi.median():+.4f} with (log10 per year)")
    with ProcessPoolExecutor(workers) as ex:
        R = list(ex.map(trend_t, [(str(csvdir / f"{r}.csv"), folder) for r in d.record], chunksize=8))
    T, r = np.array([x[0] for x in R]), np.median([x[1] for x in R], axis=0)
    c = stats.norm.ppf(1 - sc.ALPHA / 2)
    f = (np.abs(T) > c).mean(0)
    s = f[2:]
    print(f"   the same count under one fixed noise model, |t| > {c:.2f}: without {f[0]:.1%}, SOI {f[1]:.1%}; shifted SOIs "
          f"median {np.median(s):.1%}, largest {s.max():.1%}; {(s >= f[1]).sum()} of {s.size} reach the SOI's")
    near = np.abs(r[1:]) >= abs(r[0])
    print(f"   shifted SOIs at least as correlated with time as the SOI (|r| >= {abs(r[0]):.2f}): {near.sum()}, median "
          f"{np.median(s[near]):.1%}, {(s[near] >= f[1]).sum()} reach the SOI's")

    x = sc.read(rows, "sim")
    x = x[x.cell.isin(["C1", "C2", "C3", "C4"])]
    print("4. Simulation cells with no SOI effect, pooled (C1 to C4)")
    for nm in ("without", "with"):
        n = int((x[f"p_{nm}"] <= sc.ALPHA).sum())
        lo, hi = stats.binomtest(n, len(x)).proportion_ci(sc.LEVEL)
        print(f"   {nm} the SOI: {n / len(x):.1%} ({sc.LEVEL:.0%} CI {lo:.1%} to {hi:.1%})")
    n1, n2 = ((x.p_with <= sc.ALPHA) & (x.p_without > sc.ALPHA)).sum(), ((x.p_with > sc.ALPHA) & (x.p_without <= sc.ALPHA)).sum()
    print(f"   paired: {n1} false trends only with it, {n2} only without (McNemar p = {stats.binomtest(int(n1), int(n1 + n2)).pvalue:.2f})")


if __name__ == "__main__":
    main()
