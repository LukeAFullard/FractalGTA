"""Checks chosen after the result of the sewage works study (validation/nz/EFFLUENT_RESULTS.md). They decide nothing.

Usage: python effluent_posthoc.py OUT
"""
from __future__ import annotations

import sys
from pathlib import Path

import effluent_misses as em  # noqa: I001  (sets the paths)
import numpy as np
import pandas as pd
from scipy import stats

N_SHUFFLE = 5000


def slope(T, x=None):
    one = pd.DataFrame(np.ones((1, T.region.nunique())), columns=sorted(set(T.region)))
    b, _ = em.slopes(T.d.to_numpy(), T.sd.to_numpy() ** 2, (T.x if x is None else x).to_numpy(), T.ea, T.region, one)
    return float(b[0, 0])


def main():
    out = Path(sys.argv[1])
    D, _ = em.tables(out)
    R = pd.read_csv(out / "effluent_real_rows.csv.gz", keep_default_na=False, na_values=["", "nan", "NaN"], dtype={"site": str})
    P = em.observed(D, R)
    for name, T in (("fresh", P[P.fresh]), ("all", P)):
        T = T.reset_index(drop=True)
        print(f"{name}: {len(T)} records, slope {slope(T):+.2f}")
        for what, key in (("record", T.record), ("hydrometric area", T.region)):
            v = {k: slope(T[key != k].reset_index(drop=True)) for k in key.unique()}
            a, b = min(v, key=v.get), max(v, key=v.get)
            print(f"  without one {what}: {v[a]:+.2f} (without {a}) to {v[b]:+.2f} (without {b})")
        rng = np.random.default_rng(em.seed("shuffle", name))
        g = [np.flatnonzero(T.ea == e) for e in T.ea.unique()]
        s = np.empty(N_SHUFFLE)
        for i in range(N_SHUFFLE):
            x = T.x.to_numpy().copy()
            for j in g:
                x[j] = x[rng.permutation(j)]
            s[i] = slope(T, pd.Series(x))
        p = (1 + (s >= slope(T)).sum()) / (N_SHUFFLE + 1)
        print(f"  predictions shuffled within regions: {100 * LEVELS[0]:g}% to {100 * LEVELS[1]:g}% of the slopes "
              f"{np.quantile(s, LEVELS[0]):+.2f} to {np.quantile(s, LEVELS[1]):+.2f}, one-sided p = {p:.4f}")
        r = stats.spearmanr(T.x - T.groupby("ea").x.transform("mean"), T.d - T.groupby("ea").d.transform("mean"))
        print(f"  rank correlation about the regional means {r.statistic:+.2f} (p = {r.pvalue:.4f}, neighbours taken as independent)")
        for lab, m in (("predicted to slow or turn up (x > 0.02)", T.x > 0.02), ("little change predicted", T.x.abs() <= 0.02),
                       ("predicted to turn down (x < -0.02)", T.x < -0.02)):
            q = T[m]
            print(f"    {lab:42s}{len(q):3d} records, mean x {q.x.mean():+.3f}, mean observed {q.d.mean():+.3f}, misses "
                  f"{int((np.abs(q.d / q.sd) > em.dm.Z_MISS).sum())}")
        print(f"  mean change, log10 units a year: predicted {T.x.mean():+.4f}, observed {T.d.mean():+.4f}")


LEVELS = ((1 - em.LEVEL) / 2, (1 + em.LEVEL) / 2)

if __name__ == "__main__":
    main()
