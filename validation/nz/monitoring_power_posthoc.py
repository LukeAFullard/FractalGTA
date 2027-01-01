"""Post-hoc check of monitoring_power.py (decided after its results were seen; it enters no decision).

One record estimates beta poorly. Here every record gets the median beta of its indicator (set A: of the 603 fits;
set C: of the first-decade fits), and only the size of the noise and the nugget are estimated from the record itself.

Usage: python monitoring_power_posthoc.py CACHE CSVDIR OUT [workers]        (FGTA_SITES=lawa; after monitoring_power.py)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import monitoring_power as mp
import monitoring_power_score as sc
import fgta_wq as fw
from fgta_wq.covariance import BETA_GRID_DEFAULT, lag_matrix
from fgta_wq.design import harmonics, trend_column

PLANS = ((20, 12), (20, 52), (5, 12), (5, 52))


def fit_group(t, y, X, beta):
    b = np.array([beta])
    eng = fw.FractalEngine(t, y, X[:, :-1], X[:, -1:], betas=b)
    a, nug = fw.NoiseModel.from_fit(eng.fit(True), t, X[:, :-1], betas=b).scales()
    return beta, a, nug


def set_a(a):
    import trend_designs as td
    (w, q, lab, sp), cache, beta = a
    d = td.load(w, q, sp, cache)
    if d is None:
        return []
    t, y, X, _ = d
    p, out = fit_group(t, y, np.column_stack([X["raw"], trend_column(t)]), beta), []
    for years, freq in PLANS:
        v = mp.variances("F", p, years, freq)
        out.append(dict(site=lab, species=sp, years=years, freq=freq, gls=v[2],
                        best=mp.powers(v, years * freq, 6)["best"]))
    return out


def set_c(a):
    import trend_continuation as tc
    import trend_continuation_stage2 as s2
    f, beta = a
    d = tc.nz_raw(Path(f))
    (t1, y1, _), (t2, y2, _) = (s2.arrays(tc.monthly(d, *tc.NZ_WINDOWS[w]), True) for w in (1, 2))
    X1, X2 = (np.column_stack([np.ones(t.size), harmonics(t, 2), trend_column(t)]) for t in (t1, t2))
    S = mp.noise_cov("F", fit_group(t1, y1, X1, beta), lag_matrix(np.concatenate([t1, t2])))
    S[np.diag_indices(len(S))] *= 1 + mp.JITTER
    n, w = t1.size, []
    for X, V in ((X1, S[:n, :n]), (X2, S[n:, n:])):
        SiX = np.linalg.solve(V, X)
        w.append((SiX @ np.linalg.inv(X.T @ SiX))[:, -1])
    g = np.concatenate([-w[0], w[1]])
    return dict(record=Path(f).stem, z=g @ np.concatenate([y1, y2]) / np.sqrt(g @ S @ g))


def grid(b):
    """The nearest value of the package's beta grid."""
    return float(BETA_GRID_DEFAULT[np.abs(BETA_GRID_DEFAULT - b).argmin()])


def main():
    import usgs_data as ud
    cache, csv, out = (Path(x) for x in sys.argv[1:4])
    w = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    F = mp.read(out, "fit")
    bA = F[F.design == "raw"].groupby("species").F_shape.median().map(grid)
    js = [(x, y, lab, sp) for x, y, lab in ud.SITES for sp in ud.SPECIES if not ud.left_out(lab, sp, "placebo")]
    A = pd.DataFrame(mp.run(set_a, [(j, cache, bA[j[3]]) for j in js], w))
    P = mp.read(out, "power")
    c = P[(P.design == "raw") & (P.noise == "I") & (P.years == 20) & (P.freq == 12)].set_index(sc.KEY)["actual"]
    print("Common beta by indicator, set A:", bA.to_dict())
    k = A[(A.years == 20) & (A.freq == 12)].set_index(sc.KEY)
    keep = k.index.isin(c.index[c >= mp.POWER])
    lo, hi = sc.interval(k.best[keep], k.index[keep].get_level_values(0), np.median, "posthoc1")
    print(f"PART 1: best power among the {keep.sum()} records claimed to reach {mp.POWER:.0%}: median {k.best[keep].median():.2f} "
          f"[{lo:.2f}, {hi:.2f}]; all records {k.best.median():.2f}; best >= {mp.POWER:.0%} at {(k.best >= mp.POWER).mean():.0%}")
    for y in mp.YEARS:
        g = A[A.years == y].pivot(index=sc.KEY, columns="freq", values="gls")
        r = g[52] / g[12]
        lo, hi = sc.interval(r, r.index.get_level_values(0), np.median, f"posthoc2{y}")
        print(f"PART 2, {y} years: detectable fall, weekly over monthly: median {r.median():.2f} [{lo:.2f}, {hi:.2f}]")
    D = mp.read(out, "decades")
    bC = D.groupby("indicator").F_shape.median().map(grid)
    Z = pd.DataFrame(mp.run(set_c, [(str(csv / f"{r.record}.csv"), bC[r.indicator]) for r in D.itertuples()], w))
    reg = pd.read_csv(csv / "sites.csv", keep_default_na=False, na_values=["", "nan", "NaN"])
    reg = reg.drop_duplicates("LAWASiteID").set_index("LAWASiteID")["Region"]
    over = Z.z.abs() > stats.norm.ppf(1 - sc.Z_ALPHA / 2)
    lo, hi = sc.interval(over.astype(float), D.site.map(reg).astype(str), np.mean, "posthoc3")
    print("Common beta by indicator, set C:", bC.to_dict())
    print(f"PART 3: too-large differences {over.mean():.1%} [{lo:.1%}, {hi:.1%}]; SD of z {Z.z.std():.2f}")


if __name__ == "__main__":
    main()
