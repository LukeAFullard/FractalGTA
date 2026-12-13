"""Summary table of usgs_controls.py output.

Usage: python -I usgs_controls_summary.py IN.csv OUT.txt
Columns per site:
  beta0 [lo, hi]   beta of log NO3 (no controls) and its 95% set
  trend0 %/yr, p0  NO3 trend without controls (Monte Carlo p: p_decision when the CSV has it, else p_boot;
                   "*" marks fits where white noise dominates and p_decision is the null-restricted version)
  left_<set>       fraction of trend-masking variance left with that control set, (SE_with/SE_alone)^2
                   at the no-control beta (main subset; silica and discharge on their own sub-sample)
  trend_<set>, p   NO3 trend with that control set
  <ctrl>_trend     the control's own trend (%/yr) and its Monte Carlo p
  r_ann_<ctrl>     correlation of detrended annual means of NO3 and the control
"""
import sys

import numpy as np
import pandas as pd


def pct(slope):  # log10 units per year -> % per year
    return 100.0 * (10.0 ** slope - 1.0)


def _p(r):
    if "p_decision" in r and not pd.isna(r["p_decision"]):
        return f"{r['p_decision']:.3f}{'*' if bool(r['noise_dom']) else ''}"
    return f"{r['p_boot']:.3f}"


def main(inp, outp):
    d = pd.read_csv(inp)
    pcol = "p_decision" if "p_decision" in d else "p_boot"
    lines = []
    for site, g in d.groupby("site", sort=False):
        m = g[g.subset == "main"].set_index("controls")
        r0 = m.loc["none"]
        lines.append(f"\n{site}: {int(r0.n)} months, {r0.years:.1f} yr from {r0.start}; "
                     f"NO3 beta {r0.beta:.2f} [{r0.beta_lo:.2f}, {r0.beta_hi:.2f}], "
                     f"trend {pct(r0.slope):+.2f} %/yr (p {_p(r0)})")
        for sub, gg in g.groupby("subset", sort=False):
            s = gg.set_index("controls")
            base = s.loc["none"]
            if sub != "main":
                lines.append(f"  [{sub}: {int(base.n)} months; NO3 alone beta {base.beta:.2f}, "
                             f"trend {pct(base.slope):+.2f} %/yr p {_p(base)}]")
            for c, r in s.iterrows():
                if c == "none":
                    continue
                if c.startswith("trend_of_"):
                    k = c.replace("trend_of_", "")
                    if sub != "main" and k in ("cl", "sc"):
                        continue
                    lines.append(f"    control {k:>3} own trend {pct(r.slope):+6.2f} %/yr  p {_p(r)}  "
                                 f"beta {r.beta:.2f} [{r.beta_lo:.2f}, {r.beta_hi:.2f}]")
                else:
                    ra = "" if np.isnan(r.r_ann) else f"  r_annual {r.r_ann:+.2f}"
                    lines.append(f"    NO3 | {c:<10} variance left {r.var_left_b0:5.2f} (own-beta {r.var_left_own:5.2f})  "
                                 f"trend {pct(r.slope):+6.2f} %/yr  p {_p(r)}  beta {r.beta:.2f}{ra}")
    # compact cross-site table
    rows = []
    for site, g in d.groupby("site", sort=False):
        row = {"site": site.replace("USGS-", "")}
        for sub, gg in g.groupby("subset", sort=False):
            s = gg.set_index("controls")
            if sub == "main":
                row.update(beta0=s.loc["none", "beta"], tr0=pct(s.loc["none", "slope"]), p0=s.loc["none", pcol])
            for c in s.index:
                if c in ("none",) or c.startswith("trend_of_"):
                    continue
                row[f"left_{c}"] = s.loc[c, "var_left_b0"]
            for k in ("cl", "sc", "si", "q"):
                if f"trend_of_{k}" in s.index and f"{k}_p" not in row:
                    row[f"{k}_tr"] = pct(s.loc[f"trend_of_{k}", "slope"])
                    row[f"{k}_p"] = s.loc[f"trend_of_{k}", pcol]
        rows.append(row)
    t = pd.DataFrame(rows)
    left = [c for c in t if c.startswith("left_")]
    one_band = [c for c in left if not c.endswith("_2band")]
    two_band = [c for c in left if c.endswith("_2band")]
    ctr = [c for c in ["cl_tr", "cl_p", "sc_tr", "sc_p", "si_tr", "si_p", "q_tr", "q_p"] if c in t]
    ff = lambda v: f"{v:.2f}"
    lines.append("\n=== Cross-site: variance left by controls entered as measured (left_*) ===")
    lines.append(t[["site", "beta0", "tr0", "p0"] + one_band].to_string(index=False, float_format=ff))
    if two_band:
        lines.append("\n=== Cross-site: variance left by two-band controls (measured + 12-month running mean) ===")
        lines.append(t[["site"] + two_band].to_string(index=False, float_format=ff))
    lines.append("\n=== Controls' own trends (%/yr) and Monte Carlo p ===")
    lines.append(t[["site"] + ctr].to_string(index=False, float_format=ff))
    cols = left
    lines.append("\nMedians: " + ", ".join(f"{c} {t[c].median():.2f}" for c in cols if c.startswith("left_")))
    txt = "\n".join(lines) + "\n"
    print(txt)
    with open(outp, "w") as f:
        f.write((__doc__ or "") + txt)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
