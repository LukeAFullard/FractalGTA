"""Rejection rates (alpha = 0.05) per cell from trend_power.py output. Usage: python trend_power_analyze.py OUT.csv [--markdown]"""
import sys

import numpy as np
import pandas as pd

TESTS = ["sk", "ols", "plugin", "marginal", "robust", "oracle"]


def table(d, alpha=0.05):
    rows = []
    for c, g in d.groupby("cell", sort=False):
        r = dict(cell=c, n=len(g), beta=g.beta.iloc[0], delta=g.delta.iloc[0])
        for k in TESTS:
            r[k] = float((g[f"p_{k}"] < alpha).mean())
        r["set_open_hi"] = float((g.set_hi >= 2.9 - 1e-9).mean())
        rows.append(r)
    out = pd.DataFrame(rows)
    out["_m"] = out.cell.str.startswith("m30")
    out = out.sort_values(["_m", "beta", "delta"]).drop(columns="_m")
    return out


if __name__ == "__main__":
    d = pd.read_csv(sys.argv[1])
    t = table(d)
    if "--markdown" in sys.argv:
        cols = ["cell", "n", "beta", "delta", *TESTS, "set_open_hi"]
        print("| " + " | ".join(cols) + " |")
        print("|" + "---|" * len(cols))
        for _, r in t.iterrows():
            vals = [r.cell, str(int(r.n)), f"{r.beta:g}", f"{r.delta:g}"] + [f"{100 * r[k]:.1f}%" for k in TESTS] + [f"{100 * r.set_open_hi:.0f}%"]
            print("| " + " | ".join(vals) + " |")
    else:
        print(t.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        print(f"MCSE at 5%: {np.sqrt(0.05 * 0.95 / t.n.min()):.3f}")
