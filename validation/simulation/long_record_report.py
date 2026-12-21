"""Report of stage 1 of LONG_RECORD_PROTOCOL.md: criteria C1 and C2, the minimum length L*, and the summaries the
protocol reports without a criterion. Usage: python long_record_report.py long_record_records.csv long_record_grid.csv
"""
import sys

import numpy as np
import pandas as pd

from long_record import CRITERION_NOISES, GRID_N, LENGTHS, NOISES, NULL_N, POWER_N, POWER_NOISES

C1_MAX = 45


def null_table(nul, v):
    rows = []
    for n in NOISES:
        for y in LENGTHS:
            d = nul[(nul.noise == n) & (nul.years == y)]
            if d.empty:
                continue
            k = int((d[f"{v}_p"] < 0.05).sum())
            rows.append(dict(noise=n, years=y, records=len(d), fp=k, rate=k / len(d),
                             width_over_oracle=float(np.median(d[f"{v}_width"] / d[f"{v}_owidth"])),
                             beta=float(np.median(d[f"{v}_beta"])), b_lo=float(d.b_lo.iloc[0]),
                             months=float(np.median(d[f"{v}_n"])),
                             c1=("" if n not in CRITERION_NOISES else ("pass" if k <= C1_MAX and len(d) == NULL_N
                                                                       else "FAIL" if k > C1_MAX else "incomplete"))))
    return pd.DataFrame(rows)


def l_star(tab):
    ok = {y: all(tab[(tab.noise == n) & (tab.years == y)].c1.eq("pass").any() for n in CRITERION_NOISES)
          for y in LENGTHS}
    star = None
    for y in sorted(LENGTHS, reverse=True):
        if not ok[y]:
            break
        star = y
    return star, ok


def main(rec_csv, grid_csv):
    pd.set_option("display.width", 200)
    rec = pd.read_csv(rec_csv)
    nul = rec[rec.trend == 0.0]
    pw = rec[rec.trend == 1.0]
    print("STAGE 1, NULL ROWS: false positives (p < 0.05) of", NULL_N, "records; C1: at most", C1_MAX)
    print("width_over_oracle: median ratio of the test's 95% interval width to the oracle's; beta: median fitted beta;"
          " b_lo: true long-period slope; months: median monthly values per record")
    stars = {}
    for v, name in (("L1", "L1, point subsample (15th of the month)"), ("L2", "L2, monthly means modelled exactly"),
                    ("L1r", "L1 with a random day per month (sensitivity, no criterion)")):
        tab = null_table(nul, v)
        print(f"\n--- {name}")
        print(tab.drop(columns=["records"] if (tab.records == NULL_N).all() else []).to_string(
            index=False, float_format=lambda x: f"{x:.3f}"))
        if v != "L1r":
            stars[v], ok = l_star(tab)
            print(f"all eight criterion noises pass, by length: {ok}")
            print(f"L* ({v}) = {stars[v]} years" if stars[v] else f"L* ({v}): none up to {max(LENGTHS)} years")

    print("\nPOWER ROWS (trend of 1 noise SD over the record, 15 years,", POWER_N, "records; no criterion)")
    pooled = {}
    for v in ("L1", "L2", "L1r"):
        for n in POWER_NOISES:
            d = pw[pw.noise == n]
            if d.empty:
                continue
            print(f"  {v:4s} {n:11s} records {len(d):4d}  power {np.mean(d[f'{v}_p'] < 0.05):.3f}  "
                  f"width/oracle {np.median(d[f'{v}_width'] / d[f'{v}_owidth']):.3f}")
        pooled[v] = float(np.median(pw[f"{v}_width"] / pw[f"{v}_owidth"])) if len(pw) else np.nan
    print("  pooled median width/oracle over the four power rows: " +
          ", ".join(f"{v} {pooled[v]:.3f}" for v in ("L1", "L2")))

    print("\nDECISION (as the protocol states it)")
    q = {v: s for v, s in stars.items() if s is not None}
    if not q:
        print("  No version qualifies: the design is reported as failed; stage 2 is not run.")
        chosen = None
    else:
        smin = min(q.values())
        cands = [v for v, s in q.items() if s == smin]
        if len(cands) == 2:
            a, b = round(pooled["L1"], 2), round(pooled["L2"], 2)
            chosen = "L1" if a <= b else "L2"
        else:
            chosen = cands[0]
        print(f"  chosen version: {chosen}, L* = {q[chosen]} years")
        if q[chosen] > 12:
            print("  L* is longer than 12 years: stage 2 cannot be run (fewer than 8 real records). The design passes in"
                  " simulation only; experimental, not recommended.")
        else:
            print("  L* is at most 12 years: stage 2 follows.")

    if grid_csv is None:
        return
    g = pd.read_csv(grid_csv)
    bil = g[g.b_hi.notna()].copy()
    ctl = g[g.b_hi.isna()].copy()
    print("\nACCURACY GRID (10-year records,", GRID_N, "per cell)")
    for L in (180, 90, 360):
        bil[f"e{L}"] = (bil[f"blk{L}_b_hi"] - bil.b_hi).abs()
        bil[f"f{L}"] = np.abs(np.log(bil[f"blk{L}_brk"] / bil.brk)) <= np.log(2.0)
    cell = ["b_lo", "b_hi", "brk", "white"]
    agg = bil.groupby(cell).agg(n=("i", "size"),
                                L1_beta_err=("L1_beta", "median"), L2_beta_err=("L2_beta", "median"),
                                L1_fp=("L1_p", lambda p: int((p < 0.05).sum())),
                                L2_fp=("L2_p", lambda p: int((p < 0.05).sum())),
                                bhi_err180=("e180", "median"), brk2_180=("f180", "mean"),
                                bhi_err90=("e90", "median"), brk2_90=("f90", "mean"),
                                bhi_err360=("e360", "median"), brk2_360=("f360", "mean")).reset_index()
    agg["L1_beta_err"] -= agg.b_lo
    agg["L2_beta_err"] -= agg.b_lo
    claim = agg[(agg.brk <= 30) & (agg.white <= 0.10)]
    good = (claim.bhi_err180 <= 0.25) & (claim.brk2_180 >= 0.75)
    print(f"C2: cells with break 3-30 d and white share <= 10%: {len(claim)} (72 expected); "
          f"cells meeting both conditions: {int(good.sum())} ({good.mean():.1%}); C2 "
          f"{'PASSES' if len(claim) == 72 and good.mean() >= 0.90 else 'FAILS' if len(claim) == 72 else 'incomplete'}"
          " (needs at least 90%)")
    for L in (90, 360):
        gL = (claim[f"bhi_err{L}"] <= 0.25) & (claim[f"brk2_{L}"] >= 0.75)
        print(f"  sensitivity, {L}-day blocks: {int(gL.sum())} of {len(claim)} cells ({gL.mean():.1%})")
    print("\nPer cell: beta errors are median fitted beta minus b_lo; fp of 50; bhi_err: median |b_hi error| of the"
          " block fit; brk2: share of records with the break within a factor 2")
    print(agg.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print("\nBy break and white share (medians over the cells' records, all b_lo and b_hi):")
    by = bil.groupby(["brk", "white"]).agg(L1_fp=("L1_p", lambda p: np.mean(p < 0.05)),
                                           L2_fp=("L2_p", lambda p: np.mean(p < 0.05)),
                                           bhi_err180=("e180", "median"), brk2_180=("f180", "mean")).reset_index()
    print(by.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\nNEGATIVE CONTROLS (single slope): spurious break = |b_hi - b_beyond| > 0.5 with the break more than 2% (log"
          " period) inside [3, 60] d")
    lo, hi = np.log(3.0), np.log(60.0)
    for L in (180, 90, 360):
        lb = np.log(ctl[f"blk{L}_brk"])
        inside = (lb > lo + 0.02 * (hi - lo)) & (lb < hi - 0.02 * (hi - lo))
        ctl[f"sp{L}"] = inside & ((ctl[f"blk{L}_b_hi"] - ctl[f"blk{L}_b_be"]).abs() > 0.5)
    ca = ctl.groupby(["b_lo", "white"]).agg(n=("i", "size"), L1_beta=("L1_beta", "median"),
                                            L2_beta=("L2_beta", "median"),
                                            L1_fp=("L1_p", lambda p: int((p < 0.05).sum())),
                                            L2_fp=("L2_p", lambda p: int((p < 0.05).sum())),
                                            spurious180=("sp180", "mean"), spurious90=("sp90", "mean"),
                                            spurious360=("sp360", "mean")).reset_index()
    print(ca.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print(f"pooled spurious-break rate, 180-day blocks: {ctl.sp180.mean():.3f}")
    print(f"\nGrid trend tests pooled over all {len(g)} records: L1 false positives {np.mean(g.L1_p < 0.05):.3f}, "
          f"L2 {np.mean(g.L2_p < 0.05):.3f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
