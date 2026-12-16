"""Figure for roadmap C1: daily concentration, slow component and annual loads with posterior bands.

Usage: python c1_plot.py WORK SERIES [SERIES ...]     (SERIES like Potomac_TP; writes ../figures/c1_loads_SERIES.png)
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"   # validated categorical slots 1-3
BLUE_FILL, ORANGE_FILL = "#b6d5f8", "#fbd0b9"
OBS = "#9c9c9c"
EPOCH = np.datetime64("1970-01-01")
HERE = Path(__file__).resolve().parent

plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                     "axes.spines.top": False, "axes.spines.right": False, "text.color": INK,
                     "axes.titlesize": 9, "axes.titlelocation": "left", "axes.titleweight": "bold",
                     "legend.frameon": False, "legend.fontsize": 8})


def dates(days):
    return EPOCH + np.asarray(days).astype("timedelta64[D]")


def figure(sdir: Path, out: Path):
    d = np.load(sdir / "c1_daily.npz")
    probs = list(d["probs"])
    i5, i50, i95 = probs.index(0.05), probs.index(0.5), probs.index(0.95)
    day = dates(d["day"])
    lab, sp = sdir.name.rsplit("_", 1)
    fig, axes = plt.subplots(4, 1, figsize=(9, 10.6), gridspec_kw={"height_ratios": [1.2, 1, 1.1, 1.1]})

    ax = axes[0]
    c = d["conc"]
    z = (d["day"] >= d["day"][-1] - 3 * 365) & (d["day"] <= d["day"][-1])      # last 3 years: readable days
    ts = dates(d["t"])
    zt = ts >= day[z][0]
    ax.fill_between(day[z], c[i5][z], c[i95][z], color=BLUE_FILL, lw=0, label="latent daily, 90% band")
    ax.plot(day[z], c[i50][z], color=BLUE, lw=0.8, label="posterior median")
    ax.scatter(ts[zt], d["y"][zt], s=12, color=INK, lw=0, zorder=3, label="grab samples")
    ax.set_title(f"{lab} {sp}: log10 conc (mg/L), last 3 yr")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=3)
    ax.set_xlim(day[z][0], day[z][-1])

    ax = axes[1]
    s, tr = d["slow"], d["trend"]
    ax.fill_between(day, s[i5], s[i95], color=BLUE_FILL, lw=0, label="trend + slow 1/f (periods > 1 yr), 90% band")
    ax.plot(day, s[i50], color=BLUE, lw=1.0)
    ax.fill_between(day, tr[i5], tr[i95], color=ORANGE_FILL, lw=0, alpha=0.9, label="linear trend, 90% band")
    ax.plot(day, tr[i50], color=ORANGE, lw=1.4)
    ax.axhline(0, color=INK2, lw=0.6)
    ax.set_title("Slow, non-flow part of the record (log10 units, centred)")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2)
    ax.set_xlim(day[0], day[-1])

    ax = axes[2]
    a = pd.read_csv(sdir / "c1_bands.csv").merge(pd.read_csv(sdir / "egret_flux.csv"), on="water_year",
                                                 suffixes=("", "_eg"))
    a = a[(a.n_days >= 365) & (a.n_days_eg >= 365)]
    x = a.water_year.to_numpy()
    ax.vlines(x, a.load_lo, a.load_hi, color=BLUE, lw=2.0, label="fgta_wq 90% band")
    ax.scatter(x, a.load_med, s=22, color=BLUE, zorder=3, label="fgta_wq median")
    ax.scatter(x + 0.22, a.wrtdsk_flux, s=22, marker="D", color=AQUA, zorder=3, label="WRTDS-K")
    ax.scatter(x - 0.22, a.wrtds_flux, s=22, marker="s", color=ORANGE, zorder=3, label="WRTDS")
    ax.set_yscale("log")
    ax.set_title("Water-year mean flux (kg/day, log scale)")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=4)
    ax.set_xlabel("water year")

    ax = axes[3]
    fn = pd.read_csv(sdir / "c1_fn.csv").merge(pd.read_csv(sdir / "egret_flux.csv"), on="water_year")
    ch = pd.read_csv(sdir / "c1_fn_change.csv").iloc[0]
    x = fn.water_year.to_numpy()
    ax.fill_between(x, fn.fn_flux_lo, fn.fn_flux_hi, color=BLUE_FILL, lw=0, label="fgta_wq FN flux, 90% band")
    ax.plot(x, fn.fn_flux_med, color=BLUE, lw=1.4, marker="o", ms=3, label="fgta_wq median")
    ax.plot(x, fn.wrtds_fnflux, color=ORANGE, lw=1.4, marker="s", ms=3, label="WRTDS FNFlux")
    ax.set_title(f"Flow-normalised flux (kg/day). Change {int(ch.year0)}-{int(ch.year1)} (trend + C-Q drift): "
                 f"{ch.flux_change_med:+.0f}% [90%: {ch.flux_change_lo:+.0f}, {ch.flux_change_hi:+.0f}]")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.08), ncol=3)
    ax.set_xlabel("water year")
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    work = Path(sys.argv[1])
    for s in sys.argv[2:]:
        figure(work / s, HERE.parent / "figures" / f"c1_loads_{s}.png")
        print(s)
