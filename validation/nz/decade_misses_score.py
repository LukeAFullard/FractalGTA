"""Scores of decade_misses.py (validation/nz/DECADE_MISSES_PROTOCOL.md).

Usage: python decade_misses_score.py OUT SITES        (SITES: the LAWA sites.csv)
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import decade_misses as dm

LEVEL = 0.95                                 # intervals
N_BOOT = 4000
KNOWN_TOL = 0.01
MARGIN = 0.05                                # excess called small; also "contradicted" above the benchmark
S1_MIN, S2_SHARE, S3_SHARE, S4_MIN = 0.05, 0.5, 0.5, 1.10
US_MIN_PAIRS, US_MIN_STATES = 300, 15
PUBLISHED = {"I": 0.297, "C": 0.147, "F": 0.107}
MAIN_US = ("Ammonia", "Nitrate", "Total Nitrogen", "Orthophosphate, filtered", "Total Phosphorus", "Total organic carbon",
           "Dissolved organic carbon", "Suspended sediment concentration", "Total suspended solids")
NAMES = {"I": "independent", "C": "AR(1)", "F": "1/f"}
VERSION = {"I": "same", "C": "corrected", "F": "corrected", "Ff": "corrected"}


def boot(D, stat, name):
    """(value, lower, upper) of stat(table), resampling whole regions."""
    parts = [g for _, g in D.groupby("region")]
    rng = np.random.default_rng(dm.seed("score", name))
    b = [stat(pd.concat([parts[i] for i in rng.integers(len(parts), size=len(parts))], keys=range(len(parts)),
                        names=["draw"]).reset_index("draw")) for _ in range(N_BOOT)]
    return stat(D), *np.nanquantile(b, [(1 - LEVEL) / 2, (1 + LEVEL) / 2])


def load(out, st, sites):
    F, S, C = (dm.read(out, st, k) for k in ("fit", "same", "spread"))
    D = pd.concat([F, S.filter(regex="_same_"), C.filter(regex="_(corrected|fitted)_|own_p|scatter_sim")], axis=1)
    if st == "nzf":
        reg = pd.read_csv(sites, dtype=str).drop_duplicates("LAWASiteID").set_index("LAWASiteID")["Region"]
        short = {re.sub(r"[^A-Za-z0-9]", "", k): v for k, v in reg.items()}
        D["region"] = [next(short[k] for k in sorted(short, key=len, reverse=True) if k in s.split("_")[0]) for s in D.site]
    z = np.load(out / f"decade_misses_{st}_z.npz")
    for k in ("F", "C", "I", "Ff", "Fb"):
        if f"{k}_z" in D:
            D[f"{k}_miss"] = (D[f"{k}_z"].abs() > dm.Z_MISS).astype(float).where(D[f"{k}_z"].notna())
    return D, {k: z[k] / 100 for k in z.files}


def excess(k, v=None):
    col = f"{k}_{v or VERSION[k]}_miss"
    return lambda d: (d[f"{k}_miss"] - d[col]).mean()


def line(x, pct=True):
    return "{:+.1f} [{:+.1f}, {:+.1f}] points".format(*(100 * v for v in x)) if pct else "{:.2f} [{:.2f}, {:.2f}]".format(*x)


def stage1(D, label):
    print(f"\nSTAGE 1, {label}: {len(D)} pairs, {D.site.nunique()} sites, {D.region.nunique()} regions")
    res = {}
    for k in "ICF":
        v = VERSION[k]
        e = boot(D, excess(k), f"{label}{k}")
        bench = "; ".join(f"{u} {D[f'{k}_{u}_miss'].mean():.1%}" for u in ("same", "corrected", "fitted") if f"{k}_{u}_miss" in D)
        print(f"  {NAMES[k]:11s} real {D[f'{k}_miss'].mean():.1%}; benchmark {D[f'{k}_{v}_miss'].mean():.1%} (versions: {bench}); "
              f"excess {line(e)} -> {'CONTRADICTED' if e[1] > MARGIN else 'not contradicted'}")
        res[k] = e
    lo, hi = res["F"][1:]
    print("  VERDICT for 1/f:", {(1, 1): "a real but small excess", (1, 0): "REAL EXCESS", (0, 1): "EXPLAINED BY ESTIMATION",
                                 (0, 0): "UNDECIDED"}[int(lo > 0), int(hi <= MARGIN)])
    own = (D.F_own_p <= dm.LEVEL).astype(float)
    print(f"  the package's own way (each record's own simulated range): {line(boot(D.assign(o=own), lambda d: d.o.mean(), label + 'own'))}"
          f" outside, nominal {100 * dm.LEVEL:.0f}")
    print(f"  backwards: real {D.Fb_miss.mean():.1%}, benchmark (same) {D.Fb_same_miss.mean():.1%}, excess "
          f"{line(boot(D, excess('Fb', 'same'), label + 'b'))}")
    print(f"  |log10 scatter ratio| between decades: real {D.scatter.abs().mean():.3f}, simulated {D.scatter_sim.mean():.3f}")
    c = pd.cut(D.F_shape, [-1, 0.3, 0.7, 1.1, 2.1])
    print("  by fitted beta (n, real, benchmark):", "; ".join(
        f"{i}: {len(g)}, {g.F_miss.mean():.0%}, {g.F_corrected_miss.mean():.0%}" for i, g in D.groupby(c, observed=True)))
    print("  by indicator (n, real, benchmark):", "; ".join(
        f"{i}: {len(g)}, {g.F_miss.mean():.0%}, {g.F_corrected_miss.mean():.0%}" for i, g in D.groupby("indicator")))
    return res["F"]


def s1(d):
    """Excess in records whose recording changed minus the others, within indicators, weighted by the changed records."""
    e, c = d.F_miss - d.F_corrected_miss, d.dec1 != d.dec2
    num = den = 0.0
    for _, i in d.groupby("indicator").groups.items():
        a, b = e.loc[i][c.loc[i]], e.loc[i][~c.loc[i]]
        if len(a) and len(b):
            num, den = num + len(a) * (a.mean() - b.mean()), den + len(a)
    return num / den if den else np.nan


def shared(d, by=()):
    """Mean product of z over pairs of different sites with the same indicator, region and decades."""
    cell = [c for c in ("draw", "region", "indicator", "which") if c in d]
    g = d.groupby([*cell, "site"]).F_z.agg(["sum", "size"])
    h = g.groupby(level=list(range(len(cell))))
    num = (h["sum"].sum() ** 2 - h["sum"].apply(lambda x: (x ** 2).sum())).sum()
    den = (h["size"].sum() ** 2 - h["size"].apply(lambda x: (x ** 2).sum())).sum()
    return num / den if den else np.nan


def stage2(D, zsim, flow, label):
    print(f"\nSTAGE 2, {label}")
    out = {}
    changed = D.dec1 != D.dec2
    x = boot(D, s1, label + "s1")
    out["S1"] = x[0] >= S1_MIN and x[1] > 0
    print(f"  S1 recording changed in {changed.sum()} of {len(D)}: difference in excess {line(x)} -> {'PASS' if out['S1'] else 'fail'}")
    by = [(i, int((g.dec1 != g.dec2).sum()), s1(g)) for i, g in D.groupby("indicator")]
    print("     by indicator (changed, difference):", "; ".join(f"{i}: {n}, {100 * v:+.0f}" for i, n, v in by if n))
    f = flow[flow.Ff_z.notna()]
    r, q = excess("F")(f), excess("Ff")(f)
    x = boot(f, lambda d: excess("F")(d) - excess("Ff")(d), label + "s2")
    out["S2"] = r > 0 and x[0] >= S2_SHARE * r and x[1] > 0
    print(f"  S2 flow, {len(f)} pairs: real {f.F_miss.mean():.1%} -> {f.Ff_miss.mean():.1%}; benchmark {f.F_corrected_miss.mean():.1%} -> "
          f"{f.Ff_corrected_miss.mean():.1%}; excess {100 * r:+.1f} -> {100 * q:+.1f}; reduction {line(x)} -> {'PASS' if out['S2'] else 'fail'}")
    x = boot(D, shared, label + "s3")
    ev = (D.F_z ** 2).mean() - D.F_corrected_z2.mean()
    out["S3"] = ev > 0 and x[0] >= S3_SHARE * ev and x[1] > 0
    print(f"  S3 shared covariance of z {line(x, False)}; variance of z real {(D.F_z ** 2).mean():.2f}, simulated "
          f"{D.F_corrected_z2.mean():.2f}, excess {ev:.2f} -> {'PASS' if out['S3'] else 'fail'}")
    m = np.median(np.abs(zsim))
    x = boot(D, lambda d: d.F_z.abs().median() / m, label + "s4")
    out["S4"] = x[0] >= S4_MIN and x[1] > 1
    print(f"  S4 typical |z|, real over simulated {line(x, False)} (simulated median {m:.2f}) -> {'PASS' if out['S4'] else 'fail'}")
    return out


def main(out: Path, sites: Path):
    N, zN = load(out, "nz", sites)
    Nf, _ = load(out, "nzf", sites)
    U, zU = load(out, "us", sites)
    for st, D in (("nz", N), ("nzf", Nf), ("us", U)):
        kn = D.filter(like="_known").mean()
        ok = (kn - dm.LEVEL).abs().max() <= KNOWN_TOL
        print(f"CHECK {st}: misses with the noise known {kn.min():.1%} to {kn.max():.1%} -> {'PASSED' if ok else 'FAILED'}")
    print("CHECK published New Zealand shares:", {k: (round(float(N[f"{k}_miss"].mean()), 3), v) for k, v in PUBLISHED.items()})
    main_us = U.indicator.isin(MAIN_US).to_numpy()
    M = U[main_us].reset_index(drop=True)
    powered = len(M) >= US_MIN_PAIRS and M.region.nunique() >= US_MIN_STATES
    print(f"US main group: {len(M)} pairs in {M.region.nunique()} states ->", "enough" if powered else "UNDERPOWERED, no verdict")
    stage1(M, "US nutrients, carbon and sediment (decides)")
    stage1(N, "New Zealand")
    stage1(U[~main_us].reset_index(drop=True), "US major ions and conductance (reported only)")
    a = stage2(M, zU["F"][main_us], M, "US nutrients, carbon and sediment")
    b = stage2(N, zN["F"], Nf, "New Zealand")
    print("\nDECISION (supported only if both pass)")
    for k, nm in (("S1", "recording change"), ("S2", "flow"), ("S3", "shared"), ("S4", "everywhere")):
        print(f"  {k} {nm}: US {'pass' if a[k] else 'fail'}, New Zealand {'pass' if b[k] else 'fail'} -> "
              f"{'SUPPORTED' if a[k] and b[k] else 'lead only' if a[k] or b[k] else 'not supported'}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
