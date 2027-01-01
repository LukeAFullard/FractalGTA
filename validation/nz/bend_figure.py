"""Figure of BEND_RESULTS.md: python bend_figure.py OUT"""
import sys
from pathlib import Path

import bend  # noqa: I001  (sets the thread limits and the paths first)
import bend_rivers as br
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INK, MUTED, BLUE, ORANGE, GREY = "#191919", "#666666", "#257de0", "#f47230", "#9a9a9a"


def main(out):
    T = br.observed(out, out / "bend_rivers_rows.csv")
    o = br.judge(T, np.random.default_rng(bend.seed("figure")))
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": "#cccccc"})
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 5), dpi=200, gridspec_kw={"width_ratios": [1.25, 1]})
    lim = np.array([-1.0, 1.8])
    for f in (a.axhline, a.axvline):
        f(0, color="#dddddd", lw=1, zorder=0)
    a.plot(lim, lim, color=INK, lw=1, ls=(0, (4, 3)))
    a.annotate("estimated = predicted", (1.5, 1.5), xytext=(-8, 4), textcoords="offset points", ha="right", fontsize=9, color=MUTED)
    w = o["w"] / o["w"].max()
    a.scatter(10 * T.x, 10 * T.bend, s=12 + 90 * w, color=BLUE, alpha=0.75, edgecolor="white", lw=0.8, zorder=3)
    hidden = int((~(10 * T.bend).between(*lim) | ~(10 * T.x).between(*lim)).sum())
    a.set(xlim=lim, ylim=lim, xlabel="Change predicted from the sewage works upstream", ylabel="Bend estimated in the river")
    a.set_title(f"Estimated bends follow the effluent ({len(T)} rivers):\nchange of trend in 2010, log10 units a decade", loc="left", fontsize=11, weight="bold")
    a.annotate("larger dots: less noisy rivers", (0.02, 0.96), xycoords="axes fraction", fontsize=9, color=MUTED)
    groups = [(f"Large bend expected\n({(T.x.abs() > br.BIG).sum()} rivers)", T.x.abs() > br.BIG), (f"Hardly any expected\n({(T.x.abs() < br.LITTLE).sum()} rivers)", T.x.abs() < br.LITTLE)]
    for i, (c, k, lab) in enumerate(((GREY, "straight", "straight line"), (ORANGE, "recent", "bend in 2010"), (BLUE, "last", "last decade only"))):
        v = [10 * np.average(np.abs(T[k] - T.x2)[m], weights=o["w"][m.to_numpy()]) for _, m in groups]
        b.bar(np.arange(2) + (i - 1) * 0.27, v, width=0.24, color=c, label=lab)
        for j, y in enumerate(v):
            b.annotate(f"{y:.2f}", (j + (i - 1) * 0.27, y), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=9)
    b.set_xticks(range(2), [n for n, _ in groups])
    b.set(ylim=(0, 0.42), ylabel="Mean distance from the predicted 2010s trend")
    b.set_title("A bend beats a straight line where one is expected:\nerror of the recent trend, log10 units a decade", loc="left", fontsize=11, weight="bold")
    b.legend(frameon=False, fontsize=9, loc="upper right")
    for x in (a, b):
        x.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(w_pad=2)
    f = Path(__file__).resolve().parents[1] / "figures" / "bend_rivers.png"
    fig.savefig(f)
    print(f, "points outside the axes:", hidden)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
