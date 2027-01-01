"""Bend study: checks added after the result (validation/nz/BEND_RESULTS.md). They decide nothing.

Usage: python bend_posthoc.py OUT [workers]
"""
import sys
from pathlib import Path

import bend  # noqa: I001  (sets the thread limits and the paths first)
import bend_rivers as br
import decade_misses as dm
import effluent_data as ed
import effluent_misses as em
import numpy as np
import pandas as pd


def one(p):
    t, y = np.concatenate(p["t"]).astype(float), np.concatenate(p["y"])
    E, rng = bend.engines(t, (bend.MIDDLE,)), np.random.default_rng(bend.seed("posthoc", p["record"]))
    o = dict(record=p["record"])
    for k, e in (("bend", E["bend", bend.MIDDLE]), ("recent", E["recent", bend.MIDDLE]), ("straight", E["straight"])):
        r = bend.test(e, y, rng)
        o[f"p_{k}"], (o[f"lo_{k}"], o[f"hi_{k}"]) = r.p_boot, r.ci(bend.LEVEL)
    r = bend.test(E["last"], y[bend.years(t) >= bend.MIDDLE], rng)
    o["p_last"], (o["lo_last"], o["hi_last"]) = r.p_boot, r.ci(bend.LEVEL)
    return o


def main():
    out, w = Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 4
    T, P = br.observed(out, out / "bend_rivers_rows.csv"), {p["record"]: p for p in ed.pairs(out)}
    o = br.judge(T, np.random.default_rng(bend.seed("posthoc")))
    R = []
    for a in sorted(set(T.region)):
        q = br.judge(T[T.region != a].reset_index(drop=True), np.random.default_rng(bend.seed("posthoc")))
        R.append((q["slope"][0], q["slope"][1], q["big"][0], q["big"][1]))
    lo, hi = np.min(R, 0), np.max(R, 0)
    print(f"One hydrometric area left out at a time: R1 slope {lo[0]:.2f} to {hi[0]:.2f}, lowest lower end {lo[1]:.2f}; "
          f"R2 gain {lo[2]:.4f} to {hi[2]:.4f}, lowest lower end {lo[3]:.4f}")
    g, h = br.gains(T, T.x2)
    C = em.draws(sorted(set(T.region)), np.random.default_rng(bend.seed("posthoc", "groups")))
    for n, m in (("upwards", T.x > br.BIG), ("downwards", T.x < -br.BIG)):
        m = m.to_numpy()
        print(f"Large predicted bend {n}: {m.sum()} rivers, gain over the straight line {'{:+.4f} [{:+.4f}, {:+.4f}]'.format(*br.mean_ci(g[m], T.region[m], C, o['w'][m]))}")
    big = (T.x.abs() > br.BIG).to_numpy()
    print(f"Rivers where the bend is closer to the prediction: than the straight line {(g[big] > 0).sum()} of {big.sum()}, "
          f"than the last decade only {(h[big] > 0).sum()}")
    Q = T.merge(pd.DataFrame(dm.run(one, [P[r] for r in T.record], w)), on="record")
    Q[["record", *(c for c in Q if c[:2] in ("p_", "lo", "hi"))]].to_csv(out / "bend_single_rows.csv", index=False, float_format="%.5g")
    print(f"Single rivers, tests at p <= {bend.ALPHA:g}")
    for n, m in (("all", big | True), (f"abs(x) > {br.BIG:g}", big)):
        q = Q[m]
        print(f"  {n}: {len(q)} rivers; bend {(q.p_bend <= bend.ALPHA).sum()}; recent slope from the bend {(q.p_recent <= bend.ALPHA).sum()}, "
              f"from the last decade {(q.p_last <= bend.ALPHA).sum()}; straight trend {(q.p_straight <= bend.ALPHA).sum()}")
    print(f"  median width of the {100 * bend.LEVEL:g}% interval of the recent slope: bend {(Q.hi_recent - Q.lo_recent).median():.4f}, last decade only "
          f"{(Q.hi_last - Q.lo_last).median():.4f}; narrower with the bend in {((Q.hi_recent - Q.lo_recent) < (Q.hi_last - Q.lo_last)).sum()} of {len(Q)} rivers")


if __name__ == "__main__":
    main()
