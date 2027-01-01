"""Scores the climate-index study by the rules of CLIMATE_INDEX_PROTOCOL.md.

Usage: python climate_index_score.py ROWS SITES > lawa/climate_index_output.txt
    ROWS: the folder with climate_index_*_rows.csv.gz;  SITES: the LAWA sites.csv (region of each site)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import climate_index as ci  # noqa: E402
import fgta_wq as fw  # noqa: E402

ALPHA = 0.05
P_CELL = 0.005                       # part 1: one-sided binomial
FPR_MAX = 0.075                      # part 2
MDT_RATIO_MAX = 0.90                 # U1
GAIN_MIN = 0.05                      # U2
SHIFT_SHARE = 0.95                   # U2
LEVEL = 0.95
N_BOOT = 4000
JUDGED = ("raw", "flow")
NAMES = {"raw": "as measured", "flow": "flow-adjusted", "sponge": "flow- and storage-adjusted"}
DECIDING_CELLS = ("C1", "C2", "C3", "C4", "C5", "C6", "C7")
EARLY_END = 1936.0                   # shifted windows wholly before this year are "early"
RECORD_END = 2024.25


def boot(d, cluster, fn, seed=1):
    """Percentile interval of fn, resampling whole clusters."""
    rng = np.random.default_rng(seed)
    g = [x for _, x in d.groupby(cluster)]
    v = [fn(pd.concat([g[i] for i in rng.integers(len(g), size=len(g))])) for _ in range(N_BOOT)]
    return np.quantile(v, [(1 - LEVEL) / 2, (1 + LEVEL) / 2])


def yes(b):
    return "PASS" if b else "FAIL"


def read(rows, name):
    f = rows / f"climate_index_{name}_rows.csv.gz"
    return pd.read_csv(f, keep_default_na=False, na_values=["", "nan", "NaN"]) if f.exists() else None


def part1(rows):
    d = read(rows, "sim")
    print("PART 1. Simulation: false trends at alpha = %g" % ALPHA)
    print("cell window beta  R2   SOI acts   N     n    with SOI  (p)        without SOI")
    ok = True
    for c, (w, b, r2, how) in ci.CELLS.items():
        x = d[d.cell == c]
        k = int((x.p_with <= ALPHA).sum())
        p = stats.binom.sf(k - 1, len(x), ALPHA)
        bad = p < P_CELL
        if c in DECIDING_CELLS:
            ok &= not bad
        mark = ("fails" if bad else "ok") + ("" if c in DECIDING_CELLS else " (limit, does not decide)")
        print(f"{c:4s} {w:6s} {b:.1f}  {r2:.2f}  {how:8s} {len(x):5d} {x.n.median():5.0f}   {k / len(x):6.1%}  ({p:.4f})   "
              f"{(x.p_without <= ALPHA).mean():6.1%}   {mark}")
    print(f"Part 1: {yes(ok)}\n")
    return ok


def part2(rows):
    print(f"PART 2. Placebo test on real rivers, SOI in the model (limit {FPR_MAX:.1%})")
    ok = {}
    for s in "AB":
        d = read(rows, f"placebo_{s}")
        for nm in NAMES:
            x = d[d.design == nm]
            f = (x.p_boot <= ALPHA).mean()
            lo, hi = boot(x.assign(r=x.p_boot <= ALPHA)[["site", "r"]], "site", lambda z: z.r.mean())
            v = f <= FPR_MAX and lo <= ALPHA
            if s == "A":
                ok[nm] = v
            print(f"  set {s} {NAMES[nm]:27s} {len(x):6d} tests, {x.site.nunique()} gauges: {f:.1%} "
                  f"({LEVEL:.0%} CI {lo:.1%} to {hi:.1%})  {yes(v) if s == 'A' and nm in JUDGED else '-'}")
    print()
    return ok


def D_of(x, cols):
    """Mean over gauges of the mean squared t over a gauge's records."""
    return (x[cols] ** 2).groupby(x.site).mean().mean()


def part3(rows):
    print("PART 3. Is the SOI linked with the records? D = mean squared t, against the SOI moved back "
          f"{min(ci.SHIFTS)} to {max(ci.SHIFTS)} years")
    sh = [f"s{s}" for s in ci.SHIFTS]
    P = {}
    for s in "AB":
        d = read(rows, f"link_{s}")
        for nm in NAMES:
            x = d[d.design == nm]
            D = D_of(x, ["t_soi", "t_unsmoothed", "t_tpi"])
            N = D_of(x, sh)
            p = (1 + (N >= D.t_soi).sum()) / (1 + len(sh))
            P[s, nm] = p
            early = N[[f"s{k}" for k in ci.SHIFTS if RECORD_END - k < EARLY_END]]
            late = N.drop(early.index)
            print(f"  set {s} {NAMES[nm]:27s} {len(x)} records, {x.site.nunique()} gauges: D = {D.t_soi:.2f}; shifted: median "
                  f"{N.median():.2f}, {SHIFT_SHARE:.0%} below {N.quantile(SHIFT_SHARE):.2f}, largest {N.max():.2f} ({N.idxmax()[1:]} years); "
                  f"p = {p:.3f}")
            print(f"      shifted into before {EARLY_END:.0f}: median {early.median():.2f}; later: {late.median():.2f}.  "
                  f"Reported: unsmoothed SOI D = {D.t_unsmoothed:.2f}, Tripole Index D = {D.t_tpi:.2f}")
    a, b = sorted(JUDGED, key=lambda nm: P["A", nm])
    linked = {a: 2 * P["A", a] <= ALPHA}
    linked[b] = linked[a] and P["A", b] <= ALPHA
    conf = {nm: linked[nm] and P["B", nm] <= ALPHA for nm in JUDGED}
    for nm in JUDGED:
        print(f"  {NAMES[nm]}: linked in set A (Holm): {yes(linked[nm])}; confirmed in set B: "
              f"{yes(conf[nm]) if linked[nm] else 'not applicable'}")
    print()
    return linked, conf


def u1(rows):
    print(f"PART 4, U1. Detectable trend ({ci.POWER:.0%} power, alpha {ci.ALPHA:g}) with the SOI divided by without")
    ok = {}
    for s in "AB":
        d = read(rows, f"precise_{s}")
        for nm in NAMES:
            x = d[d.design == nm].copy()
            for c in ("soi", "unsmoothed", "tpi"):
                x[f"r_{c}"] = x[f"mdt_{c}"] / x.mdt_none
            x = x.replace([np.inf, -np.inf], np.nan)
            m = x.r_soi.median()
            lo, hi = boot(x[["site", "r_soi"]], "site", lambda z: z.r_soi.median())
            v = m <= MDT_RATIO_MAX and hi < 1
            if s == "A":
                ok[nm] = v
            ses = (x.se_soi / x.se_none).median()
            print(f"  set {s} {NAMES[nm]:27s} median {m:.3f} ({LEVEL:.0%} CI {lo:.3f} to {hi:.3f}), middle half "
                  f"{x.r_soi.quantile(.25):.3f} to {x.r_soi.quantile(.75):.3f}; SE ratio {ses:.3f}; unsmoothed "
                  f"{x.r_unsmoothed.median():.3f}, Tripole {x.r_tpi.median():.3f}  "
                  f"{yes(v) if s == 'A' and nm in JUDGED else '-'}")
    print()
    return ok


def u2(rows, sites):
    print("PART 4, U2. Share of records whose trend keeps its sign from 2005-2015 to 2015-2025, as measured")
    d = read(rows, "decades")
    reg = pd.read_csv(sites, dtype=str).drop_duplicates("LAWASiteID").set_index("LAWASiteID").Region
    d["region"] = d.site.str.upper().map(reg.rename(index=str.upper))
    print(f"  {len(d)} records, {d.site.nunique()} sites; region missing for {int(d.region.isna().sum())}")

    def keep(x, c):
        a, b = (f"{c}1", f"{c}2") if c in ("none", "soi", "refit") else (f"{c}_1", f"{c}_2")
        return np.sign(x[a]) == np.sign(x[b])
    for c in ("none", "soi", "refit"):
        d[f"k_{c}"] = keep(d, c).astype(float)

    def gain(z):
        return (z.k_soi - z.k_none).mean()
    for nm, x in (("C1", d[d.set == "C1"]), ("C2", d[d.set == "C2"]), ("C1 and C2", d)):
        lo, hi = boot(x[["region", "k_soi", "k_none"]], "region", gain)
        sh = np.array([keep(x, f"s{s}").mean() for s in ci.SHIFTS]) - x.k_none.mean()
        share = (sh < gain(x)).mean()
        print(f"  {nm:10s} {len(x):5d} records: without {x.k_none.mean():.1%}, with {x.k_soi.mean():.1%} (noise model "
              f"refitted {x.k_refit.mean():.1%}); gain {100 * gain(x):+.1f} points ({LEVEL:.0%} CI {100 * lo:+.1f} to "
              f"{100 * hi:+.1f}); shifted SOIs: median {100 * np.median(sh):+.1f}, {SHIFT_SHARE:.0%} below {100 * np.quantile(sh, SHIFT_SHARE):+.1f}; "
              f"better than {share:.0%} of them")
    c2 = gain(d[d.set == "C2"])
    ok = gain(d) >= GAIN_MIN and lo > 0 and share >= SHIFT_SHARE and c2 > 0
    print(f"  U2: {yes(ok)}")
    mv = [(d[f"soi{w}"] - d[f"none{w}"]).abs().median() for w in (1, 2)]
    sz = [d[f"none{w}"].abs().median() for w in (1, 2)]
    print(f"  median movement of a trend: window 1 {mv[0]:.4f}, window 2 {mv[1]:.4f} log10 per year (median size "
          f"{sz[0]:.4f}, {sz[1]:.4f})\n")
    return ok


def moves(x, label):
    w = {c: np.array([fw.confidence_category(v) for v in x[f"C_{c}"]]) for c in ("none", "soi")}
    sg = np.sign(x.est_none) != np.sign(x.est_soi)
    a, b = x.p_none <= ALPHA, x.p_soi <= ALPHA
    print(f"  {label}: median |change| / SE {((x.est_soi - x.est_none).abs() / x.se_none).median():.2f}; direction "
          f"changes {sg.mean():.1%}; confidence category changes {(w['none'] != w['soi']).mean():.1%}; p <= {ALPHA:g}: "
          f"{a.mean():.1%} without, {b.mean():.1%} with ({(a & ~b).sum()} lost, {(b & ~a).sum()} gained of {len(x)})")


def reported(rows):
    print("REPORTED, without a criterion")
    d = read(rows, "precise_A")
    for nm in NAMES:
        moves(d[d.design == nm], f"2004-2024, {NAMES[nm]}")
    moves(read(rows, "recent"), "July 2015 - June 2025, as measured")
    for nm in NAMES:
        x = d[d.design == nm]
        r2 = (x.gamma / x.gamma_se) ** 2
        r2 = r2 / (r2 + x.n)
        print(f"  {NAMES[nm]}: partial R2 of the SOI median {r2.median():.3f} (90% of records below {r2.quantile(.9):.3f}); "
              f"beta {x.beta_none.median():.2f} -> {x.beta_soi.median():.2f}, nugget {x.nugget_none.median():.2f} -> "
              f"{x.nugget_soi.median():.2f}")
    inv = pd.read_csv(HERE / "lawa" / "inventory.csv", dtype=str)
    reg = inv[inv.selected == "1"].drop_duplicates("label").set_index("label").region
    x = d[d.design == "raw"].assign(region=lambda z: z.site.map(reg))
    for by in ("species", "region"):
        print(f"  SOI coefficient as measured, by {by} (positive: higher in La Nina):")
        for k, z in x.groupby(by):
            print(f"    {k:22s} {len(z):4d} records, {(z.gamma > 0).mean():5.0%} positive, median {z.gamma.median():+.3f} per SD, "
                  f"median |t| {(z.gamma / z.gamma_se).abs().median():.2f}")
    print()


def main():
    rows, sites = Path(sys.argv[1]), Path(sys.argv[2])
    h1 = part1(rows)
    h2 = part2(rows)
    linked, conf = part3(rows)
    o1 = u1(rows)
    o2 = u2(rows, sites)
    reported(rows)
    print("DECISIONS (protocol, 'Decisions, fixed now')")
    for nm in JUDGED:
        useful = o1[nm] or (nm == "raw" and o2)
        if not (h1 and h2[nm]):
            d = "4: not honest; a warning goes in the guides"
        elif not conf[nm]:
            d = "3: " + ("linked in set A but not confirmed" if linked[nm] else "not linked") + "; reported as such"
        elif not useful:
            d = "2: linked and confirmed, but not useful; not recommended"
        else:
            d = "1: an optional second analysis in the guides"
        print(f"  {NAMES[nm]}: decision {d}")


if __name__ == "__main__":
    main()
