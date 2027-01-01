"""Scores of monitoring_power.py: the gate, parts 1 to 3 and the tables of MONITORING_POWER_PROTOCOL.md."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import monitoring_power as mp

LEVEL = 0.95                                 # intervals
N_BOOT = 4000
GATE_TOL, GATE_MIN_N, CHECK_TOL = 0.03, 10, 0.02
PART1_MAX = 0.70
PART2_MIN, PART2_LOW = 0.75, 0.60
Z_ALPHA = 0.05                               # part 3, two-sided
CONTRADICTED, TOO_CAUTIOUS = 0.10, 0.025
NOISE = {"I": "independent", "C": "AR(1)", "F": "1/f"}
KEY = ["site", "species"]


def interval(v, groups, stat, name):
    """Percentile interval at LEVEL, resampling whole groups."""
    v, groups = np.asarray(v, float), np.asarray(groups)
    parts = [v[groups == g] for g in np.unique(groups)]
    rng = np.random.default_rng(mp.seed("score", name))
    b = [stat(np.concatenate([parts[i] for i in rng.integers(len(parts), size=len(parts))])) for _ in range(N_BOOT)]
    return np.quantile(b, [(1 - LEVEL) / 2, (1 + LEVEL) / 2])


def wide(P, design, years, freq, col):
    """One row per record: `col` under each noise model."""
    d = P[(P.design == design) & (P.years == years) & (P.freq == freq)]
    return d.pivot(index=KEY, columns="noise", values=col)


def needed(P, design, noise, years, col):
    """Smallest tested number of samples a year with the target power, per record (inf: not reached)."""
    d = P[(P.design == design) & (P.noise == noise) & (P.years == years)].pivot(index=KEY, columns="freq", values=col)
    ok = d.to_numpy() >= mp.POWER
    return pd.Series(np.where(ok.any(1), d.columns.to_numpy(float)[ok.argmax(1)], np.inf), index=d.index)


def show(x):
    return ">364" if np.isinf(x) else f"{x:.0f}"


def main(out: Path, sites: Path):
    G = mp.read(out, "gate")
    g = G[G.years * G.freq >= GATE_MIN_N]
    d = (g.package - g.formula).abs()
    print(f"GATE. gw-detect-power against the formula, {len(g)} scenarios: largest difference {100 * d.max():.1f} points; "
          f"{'PASSED' if d.max() <= GATE_TOL else 'FAILED'} (limit {100 * GATE_TOL:.0f})")
    K = mp.read(out, "check")
    for (y, k), q in K.groupby(["years", "noise"]):
        print(f"CHECK {y} yr {NOISE[k]}: simulation minus formula, mean: false {100 * (q.sim_false - q.false).mean():+.1f}, "
              f"actual {100 * (q.sim_actual - q.actual).mean():+.1f} points (limit {100 * CHECK_TOL:.0f})")

    P = mp.read(out, "power")
    for design in ("raw", "flow"):
        tag = "" if design == "raw" else " (reported only)"
        c, best, act, false = (wide(P, design, 20, 12, x) for x in ("actual", "best", "actual", "false"))
        hon = wide(P, design, 20, 12, "honest")
        print(f"\n===== design {design}{tag}: {len(c)} records at {c.index.get_level_values(0).nunique()} gauges =====")
        keep = c["I"] >= mp.POWER
        print(f"PART 1. 20 years monthly, {mp.FALL:.0%} fall. Claimed power: median {c['I'].median():.2f}; "
              f"at least {mp.POWER:.0%} at {keep.sum()} records")
        for k in "CF":
            lo, hi = interval(best.loc[keep, k], best.index[keep].get_level_values(0), np.median, f"p1{design}{k}")
            m = best.loc[keep, k].median()
            verdict = "HOLDS" if m <= PART1_MAX and hi < mp.POWER else "does not hold"
            print(f"  {NOISE[k]:6s} best among these: median {m:.2f} [{lo:.2f}, {hi:.2f}] -> {verdict}; all records: best "
                  f"{best[k].median():.2f}, honest {hon[k].median():.2f}, actual {act[k].median():.2f}, false alarms "
                  f"median {false[k].median():.1%}, mean {false[k].mean():.1%}; best >= {mp.POWER:.0%} at "
                  f"{(best[k] >= mp.POWER).mean():.0%} of records")
        print("PART 2. Detectable fall, weekly over monthly (independence: "
              f"{np.sqrt(12 / 52):.2f})")
        for y in mp.YEARS:
            a, b = wide(P, design, y, 52, "gls"), wide(P, design, y, 12, "gls")
            for k in "CF":
                r = b[k] * 0 + a[k] / b[k]
                lo, hi = interval(r, r.index.get_level_values(0), np.median, f"p2{design}{k}{y}")
                v = ("HOLDS" if r.median() >= PART2_MIN and lo > PART2_LOW else "does not hold") if y == 20 else "reported"
                print(f"  {y:2d} yr {NOISE[k]:6s} median {r.median():.2f} [{lo:.2f}, {hi:.2f}], middle half "
                      f"{r.quantile(.25):.2f}-{r.quantile(.75):.2f} -> {v}; best >= {mp.POWER:.0%}: monthly "
                      f"{(wide(P, design, y, 12, 'best')[k] >= mp.POWER).mean():.0%}, weekly "
                      f"{(wide(P, design, y, 52, 'best')[k] >= mp.POWER).mean():.0%}")
        print("TABLE. Median samples a year needed (I claimed, C best, F best), and share of records not reached by daily")
        for y in mp.YEARS:
            N = {k: needed(P, design, k, y, "best" if k != "I" else "actual") for k in "ICF"}
            for sp in [*sorted(P.species.unique()), "all"]:
                s = {k: (v if sp == "all" else v[v.index.get_level_values(1) == sp]) for k, v in N.items()}
                print(f"  {y:2d} yr {sp:6s} n={len(s['I']):3d}  " + "  ".join(
                    f"{k} {show(np.median(v)):>4s} ({np.isinf(v).mean():.0%})" for k, v in s.items()))
        print("YEARS of monthly sampling needed for a fall of the same size (median over records; best)")
        for k in "CF":
            q = P[(P.design == design) & (P.noise == k) & (P.freq == 12)].pivot(index=KEY, columns="years", values="best")
            ok = q.to_numpy() >= mp.POWER
            yr = np.where(ok.any(1), q.columns.to_numpy(float)[ok.argmax(1)], np.inf)
            print(f"  {NOISE[k]:6s} median {np.median(yr):.0f}; not within {max(mp.MORE_YEARS)} years: {np.isinf(yr).mean():.0%}")

    F = mp.read(out, "fit")
    r = F[F.design == "raw"]
    print("\nNOISE. Record SD (natural log) against Table S5:", {sp: round(float(np.sqrt(v.I_nug.median()) * np.log(10)), 2)
                                                                for sp, v in r.groupby("species")})
    print(f"  beta median {r.F_shape.median():.2f}, white share median {r.white_share.median():.2f}; "
          f"AR(1) days median {r.C_shape.median():.0f}")
    A = mp.read(out, "package")
    b = P[(P.design == "raw") & (P.noise == "F")][KEY + ["years", "freq", "best", "honest"]]
    c = P[(P.design == "raw") & (P.noise == "I")][KEY + ["years", "freq", "actual"]].rename(columns={"actual": "claimed"})
    A = A.merge(b, on=KEY + ["years", "freq"]).merge(c, on=KEY + ["years", "freq"])
    print("\nFGTA_WQ's own test under 1/f noise")
    for (y, f), q in A.groupby(["years", "freq"]):
        print(f"  {y} yr, {f} a year, {len(q)} records: median power {q.power.median():.2f} (best {q.best.median():.2f}, honest "
              f"{q.honest.median():.2f}, claimed {q.claimed.median():.2f}); false alarms mean {q.false.mean():.1%}")

    D = mp.read(out, "decades")
    reg = pd.read_csv(sites, keep_default_na=False, na_values=["", "nan", "NaN"])
    reg = reg.drop_duplicates("LAWASiteID").set_index("LAWASiteID")["Region"]
    D["region"] = D.site.map(reg)
    zc = stats.norm.ppf(1 - Z_ALPHA / 2)
    print(f"\nPART 3. {len(D)} record-pairs, {D.site.nunique()} sites, {D.region.nunique()} regions "
          f"({D.region.isna().sum()} without a region)")
    for k in "ICF":
        z = D[f"{k}_diff"] / D[f"{k}_sd"]
        lo, hi = interval((z.abs() > zc).astype(float), D.region.astype(str), np.mean, f"p3{k}")
        v = "CONTRADICTED" if lo > CONTRADICTED else "TOO CAUTIOUS" if hi < TOO_CAUTIOUS else "neither"
        print(f"  {NOISE[k]:11s} |z| > {zc:.2f}: {(z.abs() > zc).mean():.1%} [{lo:.1%}, {hi:.1%}] -> {v}; "
              f"SD of z {z.std():.2f}, middle half of z {z.quantile(.25):+.2f} to {z.quantile(.75):+.2f} (0.67 expected)")
        by = (z.abs() > zc).groupby(D.indicator).mean()
        print("              by indicator:", "  ".join(f"{i} {x:.0%}" for i, x in by.items()))
