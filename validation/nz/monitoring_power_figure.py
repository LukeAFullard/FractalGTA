"""Figure of MONITORING_POWER_RESULTS.md, from the committed rows: python monitoring_power_figure.py"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import monitoring_power as mp
import monitoring_power_score as sc

HERE = Path(__file__).resolve().parent / "lawa"
INK, MUTED = "#191919", "#666666"
STYLE = {"I": ("#257de0", "Independent samples\n(the usual calculation)"), "C": ("#f47230", "Short memory, AR(1)"),
         "F": ("#00b894", "Long memory, 1/f")}


def main(regions=HERE / "trend_continuation_stage2_rows.csv"):
    P, D = mp.read(HERE, "power"), mp.read(HERE, "decades")
    P = P[(P.design == "raw") & (P.years == 20)]
    reg = pd.read_csv(regions).drop_duplicates("site").set_index("site")["region"]
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.edgecolor": "#cccccc"})
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.6), dpi=200, gridspec_kw={"width_ratios": [1.45, 1]})
    for k, (c, lab) in STYLE.items():
        q = P[P.noise == k].groupby("freq")["actual" if k == "I" else "best"].apply(lambda v: 100 * (v >= mp.POWER).mean())
        a.plot(q.index, q, color=c, lw=2, marker="o", ms=6)
        a.annotate(lab, (q.index[-1], q.iloc[-1]), xytext=(9, 0), textcoords="offset points", va="center", fontsize=9)
    a.set_xscale("log")
    a.set_xticks(mp.FREQS, mp.FREQS)
    a.minorticks_off()
    a.set(ylim=(0, 104), xlim=(3.6, 1500), xlabel="Samples a year, for 20 years",
          ylabel=f"Records with at least {mp.POWER:.0%} power, %")
    a.set_title(f"How many records could show a {mp.FALL:.0%} fall?", loc="left", fontsize=11, weight="bold")
    a.grid(axis="y", color="#eeeeee")
    zc = stats.norm.ppf(1 - sc.Z_ALPHA / 2)
    for i, k in enumerate("ICF"):
        v = ((D[f"{k}_diff"] / D[f"{k}_sd"]).abs() > zc).astype(float)
        lo, hi = sc.interval(v, D.site.map(reg).astype(str), np.mean, f"p3{k}")
        b.plot([100 * lo, 100 * hi], [i, i], color=STYLE[k][0], lw=2)
        b.plot(100 * v.mean(), i, "o", color=STYLE[k][0], ms=9)
        b.annotate(f"{100 * v.mean():.0f}%", (100 * v.mean(), i), xytext=(0, 9), textcoords="offset points", ha="center")
    N = pd.read_csv(HERE.parent / "decade_misses" / "decade_misses_nz_same_rows.csv.gz"), \
        pd.read_csv(HERE.parent / "decade_misses" / "decade_misses_nz_spread_rows.csv.gz")
    for i, e in enumerate((N[0].I_same_miss, N[1].C_corrected_miss, N[1].F_corrected_miss)):
        b.plot([100 * e.mean()] * 2, [i - 0.2, i + 0.2], color=INK, lw=2)
    b.annotate("expected if the noise\nmodel is right", (100 * e.mean(), 2.2), xytext=(100 * e.mean() + 4, 2.62), fontsize=8.5,
               color=MUTED, va="center", arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    b.set_yticks(range(3), ["Independent", "AR(1)", "1/f"])
    b.set(ylim=(2.9, -0.6), xlim=(0, 42), xlabel="Record-pairs whose trend changed more\nthan the model allows, %")
    b.set_title("Which noise model do real rivers support?", loc="left", fontsize=11, weight="bold")
    for x in (a, b):
        x.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(w_pad=2)
    out = Path(__file__).resolve().parents[1] / "figures" / "monitoring_power.png"
    fig.savefig(out)
    print(out)


if __name__ == "__main__":
    main()
