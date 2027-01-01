"""Post-hoc check of decade_misses.py (decided after its results were seen; it enters no decision).

The score compares real misses by fitted beta with each record's own expected misses, which averages over the betas
that the simulated records were fitted with. The fair comparison sorts the simulated records by *their* fitted beta too.
Same seeds as the "corrected" benchmark, so the same simulated records.

`flow` gives the excess of the flow-adjusted model with its interval, which the score printed without one.

Usage: python decade_misses_posthoc.py PAIRS ROWS SET [workers]     (PAIRS: folder of the pickles; ROWS: of the row tables)
       python decade_misses_posthoc.py flow ROWS
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import decade_misses as dm
import decade_misses_score as sc

EDGES = [-1, 0.3, 0.7, 1.1, 2.1]


def one(a):
    p, shape = a
    s = dm.Scorer(p, "F")
    Y, _ = s.simulate(shape, np.random.default_rng(dm.seed(p["country"], p["record"], "F", "corrected")))
    z, i, _ = s.score(Y)
    return pd.DataFrame(dict(beta=s.grid[0][i], miss=np.abs(z) > dm.Z_MISS))


def flow(rows):
    for st, nm, main_group in (("us", "US nutrients, carbon and sediment", True), ("us", "US major ions and conductance", False),
                               ("nzf", "New Zealand", None)):
        D = sc.load(rows, st)[0]
        if main_group is not None:
            D = D[D.indicator.isin(sc.MAIN_US) == main_group]
        D = D[D.Ff_z.notna()].reset_index(drop=True)
        cols = ["region", "indicator", "F_miss", "F_corrected_miss", "Ff_miss", "Ff_corrected_miss"]
        for k, lab in (("F", "as measured"), ("Ff", "flow-adjusted")):
            print(f"{nm}, {len(D)} pairs, {lab}: real {D[f'{k}_miss'].mean():.1%}, benchmark {D[f'{k}_corrected_miss'].mean():.1%}, "
                  f"excess {sc.line(sc.boot(D[cols], sc.excess(k), nm + k + 'posthoc'))}; median beta {D[f'{k}_shape'].median():.2f}")
        print("   flow-adjusted by indicator (n, real, benchmark):", "; ".join(
            f"{i}: {len(g)}, {g.Ff_miss.mean():.0%}, {g.Ff_corrected_miss.mean():.0%}" for i, g in D.groupby("indicator")))


def main():
    if sys.argv[1] == "flow":
        return flow(Path(sys.argv[2]))
    pairs, rows, st = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    P = pickle.loads((pairs / f"{st}_pairs.pkl").read_bytes())
    F = dm.read(rows, st, "fit")
    shape = dm.spread_shapes(F, dm.read(rows, st, "same"))[0]["F", "corrected"]
    keep = [i for i, p in enumerate(P) if st != "us" or p["indicator"] in sc.MAIN_US]
    R = pd.concat(dm.run(one, [(P[i], float(shape[i])) for i in keep], int(sys.argv[4]) if len(sys.argv) > 4 else 4))
    F = F.iloc[keep]
    real = (F.F_z.abs() > dm.Z_MISS).groupby(pd.cut(F.F_shape, EDGES)).agg(["size", "mean"])
    sim = R.miss.groupby(pd.cut(R.beta, EDGES)).agg(["size", "mean"])
    print(f"{st}: misses by fitted beta (share of records in the class, share outside)")
    for c in real.index:
        print(f"  beta {c}: real {real['size'][c] / len(F):.0%} of records, {real['mean'][c]:.1%} outside; "
              f"simulated {sim['size'][c] / len(R):.0%}, {sim['mean'][c]:.1%}")
    print(f"  all: real {(F.F_z.abs() > dm.Z_MISS).mean():.1%}, simulated {R.miss.mean():.1%}")


if __name__ == "__main__":
    main()
