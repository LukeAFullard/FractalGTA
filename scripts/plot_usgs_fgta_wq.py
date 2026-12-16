"""Figures for the USGS fgta_wq trial.

  decomposition_<site>_<species>.png : small multiples, one component per panel (shared time axis)
  beta_summary.png                    : per-series beta under raw / flow / sponge models

Usage: python plot_usgs_fgta_wq.py RESULTS_DIR FIG_DIR site:species [site:species ...]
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
OBS = "#9c9c9c"
EPOCH = np.datetime64("1970-01-01")

plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                     "axes.spines.top": False, "axes.spines.right": False, "text.color": INK,
                     "axes.titlesize": 9, "axes.titlelocation": "left", "axes.titleweight": "bold"})


def to_dates(days):
    return EPOCH + np.asarray(days).astype("timedelta64[D]")


def decomposition_figure(npz: Path, row: pd.Series, out: Path):
    d = np.load(npz)
    t, y, storm = to_dates(d["t"]), d["y"], d["storm"].astype(bool)
    day = to_dates(d["d_day"])
    names = [("seasonal", "Seasonal"), ("flow", "Same-day flow (climatic, WRTDS-like)"),
             ("sponge", "Sponge: antecedent storage (S90 + S1095)"), ("trend", "Linear trend"),
             ("fractal_slow", "Multi-year 1/f persistence not explained above (periods > 1 yr, kriged)")]
    fig, axes = plt.subplots(len(names) + 2, 1, figsize=(9, 11), sharex=True,
                             gridspec_kw={"height_ratios": [2.2] + [1] * (len(names) + 1)})
    recon = sum(d[f"d_{k}"] for k in ["level", "seasonal", "flow", "sponge", "trend", "fractal_slow", "fractal_fast"])
    ax = axes[0]
    ax.scatter(t[~storm], y[~storm], s=9, color=OBS, label="routine grab", zorder=2, linewidths=0)
    ax.scatter(t[storm], y[storm], s=12, facecolors="none", edgecolors=INK2, linewidths=0.7, label="storm-targeted grab", zorder=2)
    ax.plot(day, recon, color=BLUE, lw=1.0, label="daily reconstruction", zorder=3)
    unit = "log10 concentration" if bool(d["use_log"]) else "concentration"
    ax.set_ylabel(unit)
    ax.set_title(f"{row.site} {row.species}: observed and reconstructed  "
                 f"(beta {row.beta_sponge:.2f} [{row.beta_lo_sponge:.2f}-{row.beta_hi_sponge:.2f}], "
                 f"nugget fraction {row.nug_sponge:.2f})")
    ax.legend(loc="upper left", frameon=False, fontsize=8, ncol=3)
    for ax, (k, lab) in zip(axes[1:], names):
        share = row.get(f"share_{k}", np.nan)
        ax.axhline(0, color=INK2, lw=0.6)
        ax.plot(day, d[f"d_{k}"], color=BLUE, lw=1.4 if k in ("trend", "sponge") else 1.0)
        ax.set_title(f"{lab}   var share {share:.0%}")
    ax = axes[-1]
    ax.axhline(0, color=INK2, lw=0.6)
    ax.scatter(t, d["c_fractal_fast"] + d["c_noise"], s=6, color=OBS, linewidths=0)
    sh = row.get("share_fractal_fast", np.nan) + row.get("share_noise", 0.0)
    ax.set_title(f"Short-term residual: sub-annual 1/f + nugget (what is left)   var share {sh:.0%}")
    for ax in axes[1:]:
        lim = np.nanmax(np.abs(ax.get_ylim()))
        ax.set_ylim(-lim, lim)
    pd_sp = row.get("pdir_sponge", np.nan)
    fig.text(0.01, 0.005, f"Trend (sponge-normalised): {row.slope_sponge:+.4f}/yr, p_boot={row.p_sponge:.3f}, "
             f"{row.cat_sponge} {'increasing' if row.inc_sponge else 'decreasing'} (P={pd_sp:.2f}).  "
             f"Flow-adjusted: p_boot={row.p_flow:.3f}.  Components are joint GLS estimates; slow parts "
             f"(sponge, trend, 1/f) trade variance and should be read together.", fontsize=7, color=INK2, wrap=True)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(out, dpi=150)
    plt.close(fig)


def beta_summary(df: pd.DataFrame, out: Path):
    df = df.dropna(subset=["beta_flow"]).sort_values(["species", "site"]).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.5, 0.18 * len(df) + 1.2))
    yy = np.arange(len(df))[::-1]
    ax.hlines(yy, df.beta_lo_flow, df.beta_hi_flow, color=GRID, lw=3, zorder=1)
    ax.scatter(df.beta_raw, yy, s=14, color=ORANGE, label="raw (season only)", zorder=3)
    ax.scatter(df.beta_flow, yy, s=18, color=BLUE, label="flow-adjusted (95% CI bar)", zorder=4)
    ax.scatter(df.beta_sponge, yy, s=14, color=AQUA, label="sponge-normalised", zorder=3, marker="D")
    if "beta_routine" in df:
        ax.scatter(df.beta_routine, yy, s=16, facecolors="none", edgecolors=INK, lw=0.8,
                   label="flow-adjusted, routine grabs only", zorder=5)
    ax.set_yticks(yy)
    ax.set_yticklabels([f"{s} {p}" for s, p in zip(df.species, df.site)], fontsize=6.5)
    ax.axvline(1.0, color=INK2, lw=0.6)
    ax.set_xlabel("beta (posterior median)")
    ax.set_title("Alias-exact beta per USGS series under three mean models")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False, fontsize=7.5)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    res, figd = Path(sys.argv[1]), Path(sys.argv[2])
    figd.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(res / "usgs_fgta_wq_results.csv")
    beta_summary(df, figd / "beta_summary.png")
    for spec in sys.argv[3:]:
        site, sp = spec.split(":")
        row = df[(df.site == site) & (df.species == sp)].iloc[0]
        decomposition_figure(res / f"dec_{site}_{sp}.npz", row, figd / f"decomposition_{site}_{sp}.png")
