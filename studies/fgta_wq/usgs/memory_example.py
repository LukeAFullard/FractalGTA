"""Worked example of fgta_wq.memory on one USGS series: what each tool says, in plain words, and a 4-panel figure.

  A  flow memory      how long a wet or dry spell keeps acting on concentration (flow_memory)
  B  point vs diffuse flow-independent vs flow-dependent share of concentration (load_apportionment)
  C  why pool         the site's own tau0 profile vs the species pooled over the 10 catchments (ttd_profile, pool_ttd)
  D  washout          zero-input thought experiment: concentration remaining after all inputs stop, with and
                      without the flow-independent share removed at once (washout_envelope)

Needs the per-series cache of memory_usgs.py (for the pooled species profile).
Usage: python memory_example.py [site] [species]      default: Patuxent NO3
"""
import json
import os
import sys
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "1")
warnings.filterwarnings("ignore")
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import memory_usgs as mu  # noqa: E402
import run_usgs_fgta_wq as ru  # noqa: E402
from fgta_wq import memory as mm  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
BLUE_F, ORANGE_F = "#b6d5f8", "#fbd0b9"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
UNITS = {"NO3": "mg/L as N", "NH4": "mg/L as N", "TP": "mg/L", "SRP": "mg/L as P", "DOC": "mg/L", "SSC": "mg/L",
         "TURB": "FNU", "DO": "mg/L"}


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8.5)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def main(site="Patuxent", sp="NO3"):
    w, q, lab = [s for s in ru.SITES if s[2] == site][0]
    g, t, y, feats, qday, qv = mu.load(w, q, sp)
    rng = np.random.default_rng(11)
    log10 = ru.SPECIES[sp][1]
    fm = mm.flow_memory(t, y, qday, qv, B=199, rng=rng, log10=log10)
    qs = pd.Series(qv, index=qday)
    qsamp = qs.reindex(t.astype(int)).to_numpy()
    span = qs.loc[int(t.min()):int(t.max())].to_numpy()
    c = 10 ** y if log10 else y
    la = mm.load_apportionment(t, c, qsamp, q_daily=span, B=199, rng=rng) if sp in mu.NUTRIENTS else None
    rows = [json.loads(f.read_text()) for f in sorted(mu.OUT.glob(f"*_{sp}.json"))]
    site_row = [r for r in rows if r["site"] == site][0]
    p_site = mu.profile_obj(site_row, "flow")
    p_pool = mm.pool_ttd([mu.profile_obj(r, "flow") for r in rows])
    p_pool_tr = mm.pool_ttd([mu.profile_obj(r, "trend") for r in rows])
    tyr = np.linspace(0, 30, 601)
    env0 = mm.washout_envelope(p_pool, tyr)
    env1 = mm.washout_envelope(p_pool, tyr, point_share=la.conc_share_tuple) if la is not None else None
    env_site = mm.washout_envelope(p_site, tyr)
    env_tr = mm.washout_envelope(p_pool_tr, tyr)

    # ------------------------------------------------------------------ the plain-words report
    print(f"# {site} {sp}: {t.size} samples, {pd.to_datetime(g.date).dt.year.min()}-{pd.to_datetime(g.date).dt.year.max()}")
    print("\n1. Flow memory:", fm.statement(sp))
    if la is not None:
        print("\n2. Sources:", la.statement(sp))
    print(f"\n3. Washout timescale. This site alone: {p_site.summary()}")
    print(f"   Pooled over {p_pool.n_sites} catchments: {p_pool.summary()}")
    print(f"   Pooled, allowing a linear trend: {p_pool_tr.summary()}")
    print("\n4. Zero-input thought experiment (pooled tau0, this species):")
    print("   diffuse only:", env0.statement(sp))
    if env1 is not None:
        print("   two-speed:   ", env1.statement(sp))
    print("   allowing a linear trend:", env_tr.statement(sp))
    print("   this site alone (no pooling):", env_site.statement(sp))

    # ------------------------------------------------------------------ figure
    fig, axs = plt.subplots(2, 2, figsize=(11.5, 8.2))
    fig.subplots_adjust(hspace=0.42, wspace=0.26, left=0.07, right=0.97, top=0.9, bottom=0.08)
    fig.suptitle(f"{site} {sp}: catchment memory from concentration and flow alone", color=INK, fontsize=13,
                 x=0.07, ha="left")

    # A flow memory
    ax = axs[0, 0]
    style(ax)
    d = np.linspace(0, 365, 366)
    ax.fill_between(d, 100 * np.exp(-d / fm.tau_ci[0]), 100 * np.exp(-d / fm.tau_ci[1]), color=BLUE_F, lw=0)
    ax.plot(d, 100 * fm.remaining(d), color=BLUE, lw=2)
    ax.annotate(f"fast memory: half-life {fm.half_life:.0f} d", (fm.half_life, 50), xytext=(fm.half_life + 25, 62),
                color=INK, fontsize=9, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    if fm.slow is not None and fm.slow.detected:
        ax.plot(d, 100 * fm.slow.remaining(d), color=ORANGE, lw=2, ls=(0, (5, 2)))
        x = min(fm.slow.half_life, 330)
        ax.annotate(f"slow memory: half-life {fm.slow.half_life / 30.44:.0f} mo", (x, 100 * fm.slow.remaining(x)),
                    xytext=(x - 40 if x > 200 else x + 20, 85), color=INK, fontsize=9,
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    ax.axhline(50, color=INK2, lw=0.8, ls=":")
    ax.set_xlim(0, 365)
    ax.set_ylim(0, 102)
    ax.set_xlabel("days after a wet or dry spell ends", color=INK2, fontsize=9.5)
    ax.set_ylabel("effect on concentration still present (%)", color=INK2, fontsize=9.5)
    ax.set_title("A  How long a wet or dry spell keeps acting", color=INK, fontsize=10.5, loc="left")

    # B point vs diffuse
    ax = axs[0, 1]
    style(ax)
    if la is not None:
        ax.scatter(qsamp, c, s=9, color=INK2, alpha=0.35, lw=0)
        qq = np.geomspace(np.quantile(span, 0.005), np.quantile(span, 0.995), 200)
        pc, dc = la.components(qq)
        ax.plot(qq, pc, color=ORANGE, lw=2)
        ax.plot(qq, dc, color=BLUE, lw=2)
        ax.plot(qq, pc + dc, color=INK, lw=1.4)
        ax.set_xscale("log")
        ax.set_yscale("log")
        k = 110
        ax.text(qq[k] * 1.15, pc[k], "flow-independent: effluent, septic or\nsteady groundwater (diluted by flow)",
                color=INK, fontsize=8.5, va="bottom", ha="left")
        ax.text(qq[-45], dc[-45] * 0.6, "flow-dependent\n(wash-off)", color=INK, fontsize=8.5, va="top")
        ax.text(qq[-1] * 1.1, (pc + dc)[-1], "total", color=INK, fontsize=8.5, va="center")
        lo, hi = la.conc_share_ci
        ax.set_title(f"B  Where it comes from: {100 * la.conc_share:.0f}% flow-independent (95% range "
                     f"{100 * lo:.0f}-{100 * hi:.0f}%)", color=INK, fontsize=10.5, loc="left")
        ax.set_xlabel("discharge on the sample day (cfs, log scale)", color=INK2, fontsize=9.5)
        ax.set_ylabel(f"{sp} ({UNITS[sp]}, log scale)", color=INK2, fontsize=9.5)
    if la is None:
        ax.set_title("B  Where it comes from (nutrients only)", color=INK, fontsize=10.5, loc="left")

    # C why pool
    ax = axs[1, 0]
    style(ax)
    tau = mm.TAU0_YEARS_DEFAULT
    ax.plot(tau, np.maximum(p_site.profile, -12), color=ORANGE, lw=2, marker="o", ms=4)
    ax.plot(tau, np.maximum(p_pool.profile, -12), color=BLUE, lw=2, marker="o", ms=4)
    ax.axhline(-mm.CUT95, color=INK2, lw=0.8, ls=":")
    ax.text(tau[0], -mm.CUT95 + 0.25, "95% cut: values above are compatible with the data", color=INK2, fontsize=8)
    ax.text(tau[-1], p_site.profile[-1] + 0.6, f"{site} alone", color=INK, fontsize=9, ha="right")
    jp = int(np.argmin(np.abs(p_pool.profile + 7)))
    ax.text(tau[jp], max(p_pool.profile[jp], -12) - 1.3, f"all {p_pool.n_sites} catchments pooled", color=INK,
            fontsize=9, ha="center")
    ax.set_xscale("log")
    ax.set_ylim(-12.5, 1)
    ax.set_xlabel("travel-time scale tau0 (years, log scale)", color=INK2, fontsize=9.5)
    ax.set_ylabel("log-likelihood relative to best (floor -12)", color=INK2, fontsize=9.5)
    ax.set_title("C  One site cannot pin the slow tail; pooling can", color=INK, fontsize=10.5, loc="left")

    # D washout
    ax = axs[1, 1]
    style(ax)
    ax.fill_between(tyr, 100 * env0.fast, 100 * env0.slow, color=BLUE_F, lw=0, alpha=0.9)
    ax.plot(tyr, 100 * env0.best, color=BLUE, lw=2)
    k0 = int(np.searchsorted(tyr, 7))
    ax.text(tyr[k0], 100 * env0.slow[k0] + 3, "all sources drain slowly", color=INK, fontsize=9)
    if env1 is not None:
        ax.fill_between(tyr[1:], 100 * env1.fast[1:], 100 * env1.slow[1:], color=ORANGE_F, lw=0, alpha=0.8)
        ax.plot(tyr, 100 * env1.best, color=ORANGE, lw=2)
        k1 = int(np.searchsorted(tyr, 11))
        ax.text(tyr[k1], 100 * env1.best[k1] - 4, "if the flow-independent share is effluent\nand stops at once",
                color=INK, fontsize=9, va="top")
    if env_tr.open_slow and env_tr.times["t50"][1] < env0.times["t50"][1]:
        ax.plot(tyr, 100 * env_tr.fast, color=INK2, lw=1.2, ls=(0, (2, 2)))
        k = int(np.searchsorted(tyr, 1.2))
        ax.annotate("fastest if the slow drift is a trend,\nnot memory", (tyr[k], 100 * env_tr.fast[k]),
                    xytext=(3.0, 12), color=INK2, fontsize=8, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.7))
    for lev, lbl in ((50, "half"), (10, "10% left")):
        ax.axhline(lev, color=INK2, lw=0.8, ls=":")
        ax.text(29.6, lev - 1.5, lbl, color=INK2, fontsize=8, ha="right", va="top")
    if env0.open_slow:
        ax.text(0.98, 0.97, "slow edge is a lower limit:\nthe tail could be longer", transform=ax.transAxes,
                ha="right", va="top", color=INK2, fontsize=8)
    ax.set_xlim(0, 30)
    ax.set_ylim(0, 102)
    ax.set_xlabel("years after all inputs stop (thought experiment)", color=INK2, fontsize=9.5)
    ax.set_ylabel("concentration remaining (% of today)", color=INK2, fontsize=9.5)
    ax.set_title("D  If all inputs stopped today", color=INK, fontsize=10.5, loc="left")

    out = HERE.parent / "figures" / f"memory_example_{site}_{sp}.png"
    fig.savefig(out, dpi=200)
    print(f"\nfigure: {out}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
