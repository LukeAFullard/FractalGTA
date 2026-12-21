"""Tables for TWOSLOPE_STUDY.md from the per-record diagnostics (twoslope_diagnose.py) and block means
(twoslope_aggregate.py). Exploratory, after the failed calibration.
Usage: python twoslope_study.py twoslope_diagnose_records.csv twoslope_aggregate_records.csv
       twoslope_bergerboos_records.csv
"""
import sys

import numpy as np
import pandas as pd
from scipy.stats import binomtest

TRUE = {"pl10": (1.0, 1.0, None), "pl15": (1.5, 1.5, None), "ts_typical": (1.0, 2.5, 14), "ts_flat": (0.5, 2.0, 30),
        "ts_offgrid": (1.2, 2.2, 20), "ts_steep": (1.5, 2.5, 7), "steep0": (1.5, 2.5, 7), "smooth": (1.0, 2.5, 14)}


def rate(p):
    x = int((p < 0.05).sum())
    ci = binomtest(x, len(p)).proportion_ci(method="wilson")
    return f"{x / len(p):5.1%} ({ci.low:4.1%}-{ci.high:5.1%})"


def main(diag, agg, bbf):
    d = pd.read_csv(diag)
    d["d2"] = 2 * (d.ll_ts - d.ll_pl)
    lm = np.log(d.m)
    fl = d.frac_lo.clip(1e-9, 1 - 1e-9)
    thr = {"AIC": 4.0 + 0 * lm, "BIC": 2 * lm, "mBIC": 3 * lm + np.log(fl) + np.log(1 - fl)}
    groups = list(d.groupby(["noise", "variant", "years"], sort=False))

    print("1. Per noise: false positives (two-slope and default), SE ratio, and what the two-slope fit finds")
    print(f"{'noise':11s} {'var':6s} {'yrs':>4s} {'n':>3s}  {'two-slope FP':20s} {'default FP':20s} "
          f"{'SE ratio':>8s} {'b_lo':>9s} {'b_hi':>9s} {'break':>11s} {'w_ts':>5s}")
    for (noise, var, yrs), g in groups:
        bl, bh, per = TRUE[noise]
        print(f"{noise:11s} {var:6s} {yrs:4.1f} {len(g):3d}  {rate(g.p):20s} {rate(g.p_default):20s} "
              f"{g.se_ratio.median():8.2f} {g.b_lo.median():4.2f}/{bl:<4.2f} {g.b_hi.median():4.2f}/{bh:<4.2f} "
              f"{10 ** g.log10_break.median():5.0f}/{per if per else '-':<5} {g.w_twoslope.median():5.2f}")
    print("   SE ratio: median over records of the true SD of the trend estimate over the reported SE (above 1: claims"
          " too much).\n   b_lo, b_hi, break: median posterior mean over the two-slope shapes / true value.")

    print("\n2. What goes with an overconfident record (correlations across records)")
    print(f"{'noise':11s} {'var':6s} {'yrs':>4s}  {'SEr~b_lo':>8s} {'SEr~2dl':>8s} {'b_lo~2dl':>8s} {'SEr~|t|':>8s}")
    for (noise, var, yrs), g in groups:
        c = lambda a, b: np.corrcoef(g[a], g[b])[0, 1]  # noqa: E731
        print(f"{noise:11s} {var:6s} {yrs:4.1f}  {c('se_ratio', 'b_lo'):8.2f} {c('se_ratio', 'd2'):8.2f} "
              f"{c('b_lo', 'd2'):8.2f} {c('se_ratio', 't'):8.2f}")

    print("\n3. Selection rules: share choosing two slopes; false positives of the two-slope test among the records it"
          " chooses;\n   false positives of the gated procedure (two-slope p if chosen, else default p)")
    nul = d[(d.noise.isin(["pl10", "pl15"])) & (d.variant == "base") & (d.years == 3.0)]
    if len(nul):
        thr["emp"] = float(nul.d2.quantile(0.95)) + 0 * lm
        print(f"   emp: 95% quantile of 2*dlogL under single power laws (pl10, pl15; n={len(nul)}) = {thr['emp'].iloc[0]:.1f}")
    print(f"{'noise':11s} {'var':6s} {'yrs':>4s} " + " ".join(f"{r:>24s}" for r in thr))
    for (noise, var, yrs), g in groups:
        cells = []
        for r, th in thr.items():
            s = g.d2 > th.loc[g.index]
            fs = f"{(g.p[s] < .05).mean():4.0%}" if s.any() else "  - "
            pg = np.where(s, g.p, g.p_default)
            cells.append(f"{s.mean():4.0%} sel {fs} | {(pg < .05).mean():4.1%}")
        print(f"{noise:11s} {var:6s} {yrs:4.1f} " + " ".join(f"{c:>24s}" for c in cells))
    print("   cell: chosen | FP among chosen | gated FP")

    print("\n4. By quartile of 2*dlogL, failing noises (3-year): false positives, SE ratio and posterior b_lo")
    for noise in ["ts_offgrid", "ts_steep"]:
        g = d[(d.noise == noise) & (d.variant == "base") & (d.years == 3.0)]
        if len(g) < 20:
            continue
        q = pd.qcut(g.d2, 4)
        t = g.groupby(q, observed=True).agg(n=("p", "size"), fp=("p", lambda x: (x < .05).mean()),
                                             se_ratio=("se_ratio", "median"), b_lo=("b_lo", "median"),
                                             b_hi=("b_hi", "median"))
        print(noise)
        print(t.round(2).to_string())

    print("\n4b. Can a record flag the failure? All 3-year records pooled (8 noises, 460 records), by a quantity the")
    print("    record itself gives: two-slope false positives, share with SE ratio > 1.2, median SE ratio")
    g3 = d[(d.years == 3.0) & (d.variant == "base")].assign(fp=lambda x: x.p < .05, over=lambda x: x.se_ratio > 1.2)
    for v, bins in (("b_lo", [0, 0.6, 0.9, 1.1, 1.3, 2.1]), ("beta_default", [0, 1.2, 1.4, 1.6, 2.1]),
                    ("d2", [-5, 2, 6, 14, 100]), ("log10_break", [0, 1.2, 1.5, 1.8, 3]),
                    ("w_twoslope", [0, .3, .6, .9, 1.01])):
        t = g3.groupby(pd.cut(g3[v], bins), observed=True).agg(n=("fp", "size"), fp=("fp", "mean"),
                                                               se_ratio_over_1_2=("over", "mean"),
                                                               se_ratio=("se_ratio", "median"))
        print(v)
        print(t.round(2).to_string())

    a = pd.read_csv(agg)
    a["trend"] = a.get("trend", 0.0)
    a["trend"] = a.trend.fillna(0.0)
    a0 = a[a.trend == 0]
    print("\n5. Block means tested with the default single power law (same records as section 1, no trend)")
    print(f"{'noise':11s} {'n':>3s}  " + "  ".join(f"{s + ' FP':>20s} {'beta':>5s}" for s in ["daily", "weekly", "monthly"]))
    for noise, g in a0.groupby("noise", sort=False):
        print(f"{noise:11s} {len(g):3d}  " + "  ".join(f"{rate(g['p_' + s]):>20s} {g['beta_' + s].median():5.2f}"
                                                     for s in ["daily", "weekly", "monthly"]))

    print("\n6. Power (share p < 0.05) and median 95% interval width ratio to the daily default, with a trend")
    print(f"{'noise':11s} {'trend':>5s} {'n':>3s}  {'daily':>6s} {'weekly':>6s} {'monthly':>7s}   {'weekly/daily':>12s} {'monthly/daily':>13s}")
    for (noise, tr), g in a[a.trend > 0].groupby(["noise", "trend"], sort=False):
        pw = {s: (g["p_" + s] < .05).mean() if "p_" + s in g and g["p_" + s].notna().all() else np.nan
              for s in ["daily", "weekly", "monthly"]}
        wr = {s: (g["width_" + s] / g.width_daily).median() if pw["daily"] == pw["daily"] else np.nan
              for s in ["weekly", "monthly"]}
        pc = lambda v, w: f"{'-':>{w}s}" if v != v else f"{v:{w}.0%}"  # noqa: E731
        pr = lambda v, w: f"{'-':>{w}s}" if v != v else f"{v:{w}.2f}"  # noqa: E731
        print(f"{noise:11s} {tr:5.1f} {len(g):3d}  {pc(pw['daily'], 6)} {pc(pw['weekly'], 6)} {pc(pw['monthly'], 7)}   "
              f"{pr(wr['weekly'], 12)} {pr(wr['monthly'], 13)}")
    print("   trend 0.5: no daily test here; twoslope_calibration_output.txt has the daily default and two-slope power "
          "on the same records.")

    b = pd.read_csv(bbf)
    print("\n7. Berger-Boos p-value over a confidence set of noise shapes (no trend): false positives and median "
          "interval width / default")
    cols = [c[2:] for c in b.columns if c.startswith("p_") and c != "p_default"]
    print(f"{'noise':11s} {'n':>3s} {'default':>8s} " + " ".join(f"{c:>16s}" for c in cols))
    for noise, g in b.groupby("noise", sort=False):
        print(f"{noise:11s} {len(g):3d} {(g.p_default < .05).mean():8.0%} " + " ".join(
            f"{(g['p_' + c] < .05).mean():5.0%} w {(g['width_' + c] / g.width_default).median():5.2f}x" for c in cols))
    print("   pl: single power laws only; ts: with the 238 two-slope shapes; number: gamma.")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
