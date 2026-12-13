"""Summarise validate_estimate_beta.py output: coverage, widths, bias and status per cell.

Usage: python analyze_estimate_beta.py OUT.csv [--markdown]
"""
import sys

import numpy as np
import pandas as pd


def summarise(path):
    d = pd.read_csv(path)
    rows = []
    for cell, g in d.groupby("cell", sort=False):
        b = g.beta.iloc[0]
        n = len(g)
        cov = lambda lo, hi: float(((g[lo] <= b + 1e-9) & (b - 1e-9 <= g[hi])).mean())
        rows.append(dict(
            cell=cell, n=n, N=int(g.n.median()), beta=b,
            lr95=cov("lr95_lo", "lr95_hi"), lr68=cov("lr68_lo", "lr68_hi"),
            cr95=cov("cr95_lo", "cr95_hi"), cr68=cov("cr68_lo", "cr68_hi"),
            w_lr95=float((g.lr95_hi - g.lr95_lo).median()), w_cr95=float((g.cr95_hi - g.cr95_lo).median()),
            bias_mle=float((g.mle - b).mean()), sd_mle=float(g.mle.std()),
            bias_med=float((g["median"] - b).mean()),
            resolved=float((g.status == "resolved").mean()), unresolved=float((g.status == "unresolved").mean()),
            lr95_given_resolved=float(((g.lr95_lo <= b) & (b <= g.lr95_hi))[g.status == "resolved"].mean())
            if (g.status == "resolved").any() else np.nan,
            mle_given_resolved_sd=float(g.mle[g.status == "resolved"].std()) if (g.status == "resolved").sum() > 2 else np.nan,
            runtime=float(g.runtime.mean()),
        ))
    out = pd.DataFrame(rows)
    out["mcse95"] = np.sqrt(0.95 * 0.05 / out.n)
    return out


if __name__ == "__main__":
    s = summarise(sys.argv[1])
    if "--markdown" in sys.argv:
        print("| cell | N | beta | LR95 cov | LR68 cov | CrI95 cov | CrI68 cov | LR95 width | CrI95 width | MLE bias (SD) | median bias | resolved / unresolved | LR95 cov given resolved |")
        print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for r in s.itertuples():
            print(f"| {r.cell} | {r.N} | {r.beta} | {100*r.lr95:.1f}% | {100*r.lr68:.1f}% | {100*r.cr95:.1f}% | {100*r.cr68:.1f}% | "
                  f"{r.w_lr95:.2f} | {r.w_cr95:.2f} | {r.bias_mle:+.2f} ({r.sd_mle:.2f}) | {r.bias_med:+.2f} | "
                  f"{100*r.resolved:.0f}% / {100*r.unresolved:.0f}% | "
                  f"{'' if np.isnan(r.lr95_given_resolved) else f'{100*r.lr95_given_resolved:.1f}%'} |")
    else:
        pd.set_option("display.width", 250)
        print(s.round(3).to_string(index=False))
