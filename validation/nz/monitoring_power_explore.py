"""The data-free part of the monitoring power study: McDowell et al.'s (2024) published table recomputed from their
published standard deviations, and the same plan with and without persistence for any settings.

    from monitoring_power_explore import published_table, what_if, plot
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import fgta_wq as fw
import monitoring_power as mp

REFERENCE = (20, 12)          # the record (years, samples a year) in which the noise has the standard deviation given


def published_table(alpha=mp.ALPHA, power=mp.POWER, fall=mp.FALL, freqs=mp.FREQS):
    """Samples a year needed, independent noise: the published medians and the formula at the published median SD."""
    rows = []
    for nm, (sd, *pub) in mp.PUBLISHED.items():
        for years, p in zip(mp.YEARS, pub):
            ok = [f for f in freqs if mp.claimed_power(sd, years * f, fall, alpha) >= power]
            rows.append({"indicator": nm, "years": years, "published": p, "recomputed": ok[0] if ok else np.inf})
    d = pd.DataFrame(rows).pivot(index="indicator", columns="years", values=["published", "recomputed"])
    return d.reindex(list(mp.PUBLISHED))


def noise(sd, beta, white_share):
    """1/f^beta noise plus a white share, scaled so that regression on the reference record leaves a residual SD of
    `sd` (natural-log units)."""
    a, nug = fw.NoiseModel(beta, white_share, 1.0).scales()
    t, X = mp.plan_design(*REFERENCE)
    _, reported, _ = mp.variances("F", (beta, a, nug), *REFERENCE)
    s2 = reported ** 2 / np.linalg.inv(X.T @ X)[-1, -1]
    k = (sd / np.log(10)) ** 2 / s2
    return beta, a * k, nug * k


def what_if(sd=0.5, beta=0.8, white_share=0.2, fall=mp.FALL, years=20, freqs=mp.FREQS, alpha=mp.ALPHA):
    """Power to detect a steady fall with the same noise SD, treated as independent and as persistent."""
    p, rows = noise(sd, beta, white_share), []
    for f in freqs:
        n, k = years * f, mp.plan_design(years, min(f, 52))[1].shape[1]
        r = mp.powers(mp.variances("F", p, years, f), n, k, fall, alpha)
        rows.append({"samples a year": f, "independent noise (claimed)": mp.claimed_power(sd, n, fall, alpha, k),
                     "persistent noise, best possible test": r["best"],
                     "persistent noise, ordinary regression": r["actual"],
                     "false alarms of ordinary regression": r["false"]})
    return pd.DataFrame(rows).set_index("samples a year")


def plot(d, power=mp.POWER, title=""):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=120)
    for (name, y), c, ls in zip(d.items(), ("#257de0", "#00b894", "#f47230", "#f47230"), ("-", "-", "-", ":")):
        ax.plot(d.index, 100 * y, ls, color=c, lw=2, marker="o", ms=5, label=name)
    ax.axhline(100 * power, color="0.6", lw=1, zorder=0)
    ax.set_xscale("log")
    ax.set_xticks(d.index, d.index)
    ax.minorticks_off()
    ax.set(ylim=(0, 102), xlabel="Samples a year", ylabel="Chance of a significant fall, %", title=title)
    ax.grid(axis="y", color="0.93")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1, 1))
    fig.tight_layout()
    return fig
