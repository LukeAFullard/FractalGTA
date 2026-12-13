"""Summary of common_mode.py (and, if given, common_mode2.py) results.

Usage: python common_mode_summary.py MAIN.csv [TWOBAND.csv] OUT.txt
Rejection rates at 5% with the Monte Carlo p-values (p_decision, p_boot, p_boot_null; only p_boot
for runs made before the nugget fix) and with the GLS test at the true beta (@true, the
beta-known ceiling for that covariate set); var_* is the median of
(SE_with / SE_alone)^2 at the true beta: the fraction of trend-masking variance the controls leave.
"""
import sys

import numpy as np
import pandas as pd

from common_mode import cells

THEORY = {}
for c in cells():
    sy, sc = c["sy"], c["sc"]
    if c["filt"]:
        continue
    # long-timescale coherence of the target's wandering with one control / the mean of four / h itself
    THEORY[c["name"]] = (1 - sy * sc, 1 - sy * sc / (sc + (1 - sc) / 4), 1 - sy)


def main(args):
    outp = args[-1]
    d = pd.read_csv(args[0])
    methods = ["alone", "c1", "c4", "oracle"]
    if len(args) == 3:
        d2 = pd.read_csv(args[1]).drop(columns=["cell"])
        d = d.merge(d2, on="seed", how="left")
        methods += ["c1_2band", "c4_2band"]
    ptypes = [k for k in ("p_decision", "p_boot", "p_boot_null") if f"alone_{k}" in d]
    rows = []
    for c, g in d.groupby("cell", sort=False):
        r = {"cell": c, "n": len(g)}
        for k in ptypes:
            for m in methods:
                v = g[f"{m}_{k}"].dropna()
                r[f"{m}|{k}"] = float((v < 0.05).mean()) if len(v) else np.nan
        for m in methods:
            v = g[f"{m}_p_true"].dropna()
            r[f"{m}@true"] = float((v < 0.05).mean()) if len(v) else np.nan
        for m in methods[1:]:
            v = (g[f"{m}_se_true"] / g["alone_se_true"]).dropna() ** 2
            r[f"var_{m}"] = float(v.median()) if len(v) else np.nan
        th = THEORY.get(c)
        r["theory_c1/c4/oracle"] = "" if th is None else "/".join(f"{x:.2f}" for x in th)
        rows.append(r)
    t = pd.DataFrame(rows)
    pd.set_option("display.width", 300)
    ff = lambda v: f"{v:.3f}"
    txt = ""
    for k in ptypes:
        cols = ["cell", "n"] + [f"{m}|{k}" for m in methods]
        txt += (f"Rejection rate at 5%, {k}\n"
                + t[cols].rename(columns=lambda c: c.split("|")[0]).to_string(index=False, float_format=ff) + "\n\n")
    tcols = ["cell"] + [f"{m}@true" for m in methods]
    vcols = ["cell"] + [f"var_{m}" for m in methods[1:]] + ["theory_c1/c4/oracle"]
    txt += ("Rejection rate, GLS at the true beta (beta-known ceiling)\n" + t[tcols].to_string(index=False, float_format=ff)
            + "\n\nVariance left (median (SE_with/SE_alone)^2 at true beta); theory = 1 - s_y x coherence\n"
            + t[vcols].to_string(index=False, float_format=ff) + "\n")
    print(txt)
    with open(outp, "w") as f:
        f.write(__doc__ + "\n" + txt)


if __name__ == "__main__":
    main(sys.argv[1:])
