"""Figure of EFFLUENT_RESULTS.md: python effluent_figure.py OUT"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import effluent_misses as em

INK, MUTED, OLD, NEW = "#191919", "#666666", "#257de0", "#f47230"


def main(out):
    D, _ = em.tables(out)
    R = pd.read_csv(out / "effluent_real_rows.csv.gz", keep_default_na=False, na_values=["", "nan", "NaN"], dtype={"site": str})
    P, Z = em.observed(D, R), np.load(out / "effluent_sim.npz")
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.edgecolor": "#cccccc"})
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 5), dpi=200, gridspec_kw={"width_ratios": [1.5, 1]})
    a.axhline(0, color="#dddddd", lw=1, zorder=0)
    a.axvline(0, color="#dddddd", lw=1, zorder=0)
    lim = np.array([-0.9, 1.8])
    a.plot(lim, lim, color=INK, lw=1, ls=(0, (4, 3)), zorder=1)
    a.annotate("observed = predicted", (1.45, 1.45), xytext=(-8, 4), textcoords="offset points", ha="right", fontsize=9, color=MUTED)
    for m, c, mk, lab in ((~P.fresh, OLD, "o", "scored before"), (P.fresh, NEW, "D", "fresh (these decide)")):
        q = P[m]
        a.errorbar(10 * q.x, 10 * q.d, yerr=10 * q.sd, fmt="none", ecolor=c, alpha=0.25, lw=1, zorder=2)
        a.scatter(10 * q.x, 10 * q.d, s=34, color=c, marker=mk, edgecolor="white", lw=0.8, zorder=3, label=f"{lab}, {len(q)} sites")
    hidden = int((~(10 * P.d).between(*lim)).sum())
    a.set(xlim=lim, ylim=lim, xlabel="Predicted from the sewage works upstream (vertical lines: ±1 SD of the noise)", ylabel="Observed in the river, adjusted for flow")
    a.set_title("Change of the phosphate trend from the 2000s to the 2010s,\nlog10 units a decade", loc="left", fontsize=11, weight="bold")
    a.legend(frameon=False, loc="lower right", fontsize=9)
    sim = 100 * (np.abs(Z["d"][: len(P)] / Z["sd"][: len(P)]) > em.dm.Z_MISS).mean()
    v = [100 * (np.abs(y / P.sd) > em.dm.Z_MISS).mean() for y in (P.d, P.d - P.x)]
    b.bar([0, 1], v, width=0.5, color=OLD)
    for i, y in enumerate(v):
        b.annotate(f"{y:.0f}%", (i, y), xytext=(0, 5), textcoords="offset points", ha="center")
    b.axhline(sim, color=INK, lw=1.5)
    b.annotate(f"{sim:.0f}% expected if the\nmodel is right", (1.33, sim), xytext=(0, 5), textcoords="offset points", fontsize=9, color=MUTED)
    b.set_xticks([0, 1], ["As observed", "After taking out the\npredicted change"])
    b.set(xlim=(-0.5, 2.1), ylim=(0, 30), ylabel="Sites outside the model's 95% range, %")
    b.set_title(f"Extra misses at all {len(P)} river sites", loc="left", fontsize=11, weight="bold")
    for x in (a, b):
        x.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(w_pad=2)
    f = Path(__file__).resolve().parents[1] / "figures" / "effluent_misses.png"
    fig.savefig(f)
    print(f, "points outside the axes:", hidden)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
