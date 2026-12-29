"""The standard site-report figure (SiteReport.figure): nine panels, each titled with the question it answers and
with the answer, computed from the results, written under the title.

Row 1, is it changing?   A the samples and the flow-normalised annual mean; B the trend in the data with season and
                         flow removed; C the three adjustments side by side, with the smallest detectable change.
Row 2, more on change:   D flow-normalised flux; E a sudden shift at an unknown date; F the key numbers in words.
Row 3, catchment memory: G how long a wet or dry spell keeps acting; H the zero-input thought experiment;
                         I the flow-independent share (nutrients).
"""
from __future__ import annotations

import numpy as np

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
BLUE_F, ORANGE_F = "#b6d5f8", "#fbd0b9"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
MODEL_ROW = {"raw": "as measured", "flow": "flow-adjusted", "sponge": "flow + storage\nadjusted"}
VERDICT = {"decrease": "decrease", "increase": "increase", "no change > margin": "no change larger than the margin",
           "inconclusive": "inconclusive"}


def _span(v):
    """Years -> short duration text."""
    if v < 1.5 / 365.25:
        return "1 day"
    if v < 1 / 12:
        return f"{v * 365.25:.0f} days"
    if v < 1:
        m = round(v * 12)
        return f"{m} month{'s' if m != 1 else ''}"
    return f"{v:.1f} yr" if v < 10 else f"{v:.0f} yr"


def draw(rep, path=None, dpi=200):
    import matplotlib
    if path is not None:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.transforms import blended_transform_factory as blend
    from .report import BETA_MODERATE, BETA_STRONG

    from .memory import washout_envelope

    P = rep._plot
    off = (np.datetime64(rep.epoch, "D") - np.datetime64("1970-01-01", "D")).astype(int)
    yr = lambda d: 1970 + (np.asarray(d, float) + off) / 365.25
    nat = (lambda v: 10 ** np.asarray(v, float)) if rep.log10 else (lambda v: np.asarray(v, float))
    pct = rep.log10
    tu = "%/decade" if pct else f"{rep.units} per decade"
    fmt = (lambda v: f"{v:+.0f}%") if pct else (lambda v: f"{v:+.2g} {rep.units}")
    num = (lambda v: f"{v:+.0f}%") if pct else (lambda v: f"{v:+.2g}")          # bounds: no repeated units
    unit_lab = f"{rep.what} ({rep.units})" if rep.units else rep.what

    fig, axs = plt.subplots(3, 3, figsize=(17, 14.5))
    fig.subplots_adjust(hspace=0.62, wspace=0.3, left=0.055, right=0.975, top=0.895, bottom=0.05)
    fig.suptitle(f"{rep.name} {rep.what}: standard site report", color=INK, fontsize=15, x=0.055, ha="left",
                 y=0.988)
    fig.text(0.055, 0.958, f"{rep.n} samples, {rep.years:.0f} years ({_year(rep.first_day, rep.epoch)}-"
             f"{_year(rep.last_day, rep.epoch)}).  Each panel asks a question; the line under its title is the "
             f"answer from this record.", color=INK2, fontsize=10)

    def head(ax, letter, question, answer, xlabel=None, ylabel=None):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(INK2)
        ax.tick_params(colors=INK2, labelsize=8.5)
        ax.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_title(f"{letter}  {question}", color=INK, fontsize=11, loc="left", pad=36,
                     fontweight="bold")
        import textwrap
        ax.text(0, 1.03, textwrap.fill(answer, 80), transform=ax.transAxes, color=INK, fontsize=9, va="bottom")
        if xlabel:
            ax.set_xlabel(xlabel, color=INK2, fontsize=9)
        if ylabel:
            ax.set_ylabel(ylabel, color=INK2, fontsize=9)

    def off_panel(ax, letter, question, why):
        head(ax, letter, question, why)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.grid(False)

    def plain_log(ax):
        from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
        ax.set_yscale("log")
        lo_, hi_ = ax.get_ylim()
        r_ = hi_ / lo_
        subs = (1.0, 2.0, 3.0, 5.0, 7.0) if r_ < 10 else (1.0, 2.0, 5.0) if r_ < 1e3 else (1.0,)
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=subs))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())

    def month(day):
        d = str(np.datetime64(rep.epoch, "D") + np.timedelta64(int(round(day)), "D"))
        return ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"][int(d[5:7]) - 1] \
            + " " + d[:4]

    def yearly(t, v):
        y = np.floor(yr(t))
        u = np.unique(y)
        return u + 0.5, np.array([np.median(v[y == k]) for k in u])

    t, cens = P["t"], P["cens"]
    adj = P.get("adj", P["y"])
    have_fn = rep.fn is not None
    q = rep.fn_probs if have_fn else None
    if have_fn:
        from .report import _band_idx
        i_lo, i_md, i_hi = _band_idx(q, rep.band_level)
    bl, lv = f"{100 * rep.band_level:g}%", f"{100 * rep.level:g}%"

    # ---------------------------------------------------------------- A samples + flow-normalised mean
    ax = axs[0, 0]
    if have_fn:
        ch = rep.fn["conc_change_pct"]
        ans = (f"Flow-normalised mean changed {ch[i_md]:+.0f}% from {rep.fn['year'][0]} to "
               f"{rep.fn['year'][-1]} ({bl} band {ch[i_lo]:+.0f} to {ch[i_hi]:+.0f}%)"
               if pct else
               f"Flow-normalised mean, {rep.fn['year'][0]} to {rep.fn['year'][-1]}")
    else:
        ans = ("Flow-normalised mean: log-scale species only" if not rep.log10 else
               "Flow-normalised mean not computed (needs daily flow)")
    head(ax, "A", "What was measured?", ans, ylabel=unit_lab)
    v = nat(P["y"])
    ax.scatter(yr(t[~cens]), v[~cens], s=9, color=INK2, alpha=0.35, lw=0)
    if cens.any():
        ax.scatter(yr(t[cens]), v[cens], s=14, marker="v", facecolor="none", edgecolor=ORANGE, lw=0.9)
    if have_fn:
        x = np.asarray(rep.fn["year"], float) - 0.25
        cc = rep.fn["conc"]
        ax.fill_between(x, cc[i_lo], cc[i_hi], color=BLUE_F, lw=0, alpha=0.9)
        ax.plot(x, cc[i_md], color=BLUE, lw=2.2)
    if rep.log10:
        plain_log(ax)
    key = ["grey dots: samples"]
    if cens.any():
        key.append("orange triangles: below the reporting limit (at the limit)")
    if have_fn:
        key.append(f"blue: flow-normalised annual mean, {bl} band")
    ax.text(0.01, 0.99, "\n".join(key), transform=ax.transAxes, va="top", color=INK2, fontsize=8,
            bbox=dict(fc="white", ec="none", alpha=0.8, pad=1))

    # ---------------------------------------------------------------- B trend in the adjusted data
    ax = axs[0, 1]
    k = "flow" if "flow" in rep.trends else "raw"
    r = rep.trends[k]
    lev = 1 - rep.alpha                               # the interval that agrees with the verdict
    lo, hi = r.ci(lev)
    verdict = VERDICT[rep.category(k)]
    head(ax, "B", "Is there a trend once season and flow are removed?",
         f"{MODEL_ROW[k].replace(chr(10), ' ').capitalize()}: {fmt(rep.scale(r.estimate))} per decade "
         f"({lev:.0%} CI {num(rep.scale(lo))} to {num(rep.scale(hi))}), p = {r.p_boot:.3f}: {verdict}",
         ylabel=f"{rep.what}, {P.get('adj_label', 'adjusted')}")
    av = nat(adj)
    ax.scatter(yr(t), av, s=8, color=INK2, alpha=0.25, lw=0)
    xm, ym = yearly(t, np.asarray(adj, float))
    ax.plot(xm, nat(ym), "o", color=INK, ms=4.5, alpha=0.8)
    tr = P.get("tr")
    if tr is not None:
        order = np.argsort(t)
        tt, trs = yr(t[order]), np.asarray(tr, float)[order]
        c0 = float(np.mean(adj))
        ax.fill_between(tt, nat(c0 + lo * trs), nat(c0 + hi * trs), color=BLUE_F, lw=0, alpha=0.8)
        ax.plot(tt, nat(c0 + r.estimate * trs), color=BLUE, lw=2.2)
    a_lo, a_hi = np.quantile(np.asarray(adj, float), [0.01, 0.99])  # level-ok: axis limits
    padv = 0.15 * (a_hi - a_lo)
    ax.set_ylim(nat(a_lo - padv), nat(a_hi + 2.5 * padv))
    if rep.log10:
        plain_log(ax)
    ax.text(0.01, 0.99, "faint dots: samples;  black dots: annual medians\nblue: fitted trend, fan = its " + f"{lev:.0%} CI",
            transform=ax.transAxes, va="top", color=INK2, fontsize=8, bbox=dict(fc="white", ec="none", alpha=0.8,
                                                                                pad=1))

    # ---------------------------------------------------------------- C three adjustments, detectability
    ax = axs[0, 2]
    names = list(rep.trends)
    cats = {rep.category(m) for m in names}
    if len(cats) == 1:
        ans = f"All {len(names)} adjustments agree: {VERDICT[cats.pop()]}"
    else:
        groups = {}
        for m in names[::-1]:
            groups.setdefault(rep.category(m), []).append(MODEL_ROW[m].replace("\n", " "))
        ans = "; ".join(f"{c}: {', '.join(v)}" for c, v in groups.items())
    head(ax, "C", "Do the adjustments agree, and what could be detected?", ans, xlabel=f"trend ({tu})")
    mg = abs(rep.scale(rep.margin)) if rep.margin is not None else 0.0
    ests = [abs(rep.scale(rep.trends[m].estimate)) for m in names]
    lev = 1 - rep.alpha                               # the interval that agrees with the verdicts
    spans = [abs(rep.scale(v)) for m in names for v in (*rep.trends[m].ci(lev), rep.trends[m].mdt(rep.power, rep.alpha))]
    cap = 1.1 * max(min(max(spans + [1.5 * mg]), max(4 * mg, 1.3 * max(ests))), 1e-12)
    xlo = max(-cap, -100.0) if pct else -cap
    clip = lambda z: float(np.clip(z, xlo, cap))
    tf = blend(ax.transAxes, ax.transData)
    for i, m in enumerate(names):
        rr = rep.trends[m]
        lo_, hi_ = rr.ci(lev)
        e, (a, b) = rep.scale(rr.estimate), (rep.scale(lo_), rep.scale(hi_))
        d = rr.mdt(rep.power, rep.alpha)
        ax.barh(i, clip(rep.scale(d)) - clip(rep.scale(-d)), left=clip(rep.scale(-d)), height=0.42, color=GRID,
                lw=0)
        col = BLUE if rr.p_boot <= rep.alpha else INK2
        ax.plot([clip(a), clip(b)], [i, i], color=col, lw=2.2)
        ax.plot([clip(e)], [i], "o", color=col, ms=7)
        if b > cap:
            ax.plot([cap], [i], ">", color=col, ms=6)
        if a < xlo:
            ax.plot([xlo], [i], "<", color=col, ms=6)
        ax.text(0.99, i + 0.27, f"{num(e)}  [{num(a)}, {num(b)}]   p = {rr.p_boot:.3f}", transform=tf, ha="right",
                va="bottom", color=INK, fontsize=8, bbox=dict(fc="white", ec="none", pad=0.5))
        ax.text(0.01, i + 0.27, rep.category(m), transform=tf, ha="left", va="bottom",
                color=BLUE if rr.p_boot <= rep.alpha else INK2, fontsize=8, fontweight="bold",
                bbox=dict(fc="white", ec="none", pad=0.5))
    if rep.margin is not None:
        for s in (-1, 1):
            xm_ = rep.scale(s * rep.margin)
            ax.axvline(xm_, color=ORANGE, lw=1, ls=(0, (4, 2)))
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(range(len(names)))
    prim = getattr(rep, "primary", None)
    ax.set_yticklabels([MODEL_ROW[m] + ("\n(primary)" if m == prim else "") for m in names], color=INK, fontsize=9)
    for lab, m in zip(ax.get_yticklabels(), names):
        if m == prim:
            lab.set_fontweight("bold")
    ax.set_ylim(-0.55, len(names) + 0.55)
    pad = 0.04 * (cap - xlo)
    ax.set_xlim(xlo - pad, cap + pad)
    leg = [f"dot, line: estimate, {lev:.0%} CI (blue if p <= {rep.alpha:g})", f"grey bar: too small to detect ({100 * rep.power:g}% power)"]
    if rep.margin is not None:
        leg.append(f"orange dashes: 'no change' margin {fmt(rep.scale(-rep.margin))} / {fmt(rep.scale(rep.margin))}")
    ax.text(0.5, len(names) + 0.5, "\n".join(leg), transform=tf, ha="center", va="top", color=INK2,
            fontsize=7.8, bbox=dict(fc="white", ec="none", alpha=0.9, pad=1))

    # ---------------------------------------------------------------- D flow-normalised flux
    ax = axs[1, 0]
    if have_fn:
        ch = rep.fn["flux_change_pct"]
        head(ax, "D", "Is the load changing, at average flows?",
             f"Flow-normalised flux changed {ch[i_md]:+.0f}% ({bl} band {ch[i_lo]:+.0f} to "
             f"{ch[i_hi]:+.0f}%); P(decrease) = {rep.fn['p_flux_decrease']:.2f}",
             xlabel="water year", ylabel=P.get("flux_units", "flux"))
        x = np.asarray(rep.fn["year"], float)
        ff = rep.fn["flux"]
        ax.fill_between(x, ff[i_lo], ff[i_hi], color=BLUE_F, lw=0)
        ax.plot(x, ff[i_md], color=BLUE, lw=2.2)
        ax.text(0.01, 0.99, "the load expected each year if that year's\nflows had been typical (median, " + bl + " band)",
                transform=ax.transAxes, va="top", color=INK2, fontsize=8)
    else:
        off_panel(ax, "D", "Is the load changing, at average flows?",
                  "Not computed: needs a daily flow record and a log-scale species")

    # ---------------------------------------------------------------- E sudden shift
    ax = axs[1, 1]
    if "step" in rep.steps:
        s = rep.steps["step"]
        sb = rep.steps.get("beyond_trend")
        when = yr(0.5 * (s.prev_day + s.day))
        size = f"{100 * (10 ** s.size - 1):+.0f}%" if rep.log10 else f"{s.size:+.2g} {rep.units}"
        if s.p_boot < rep.alpha:
            m0, m1 = month(s.prev_day), month(s.day)
            when_txt = f"in {m1}" if m0 == m1 else f"between {m0} and {m1}"
            ans = f"Yes: {size} {when_txt} (p = {s.p_boot:.2f}); check method or limit changes then"
        else:
            ans = f"No step beyond what the noise produces (p = {s.p_boot:.2f})"
        if sb is not None:
            ans += f";  beyond the trend: p = {sb.p_boot:.2f}"
        head(ax, "E", "Was there a sudden shift at some date?", ans,
             ylabel=f"{rep.what}, {P.get('adj_label', 'adjusted')}")
        ax.scatter(yr(t), nat(adj), s=8, color=INK2, alpha=0.25, lw=0)
        ax.plot(xm, nat(ym), "o", color=INK, ms=4.5, alpha=0.8)
        before, after = t < s.day, t >= s.day
        col, ls = (ORANGE, "-") if s.p_boot < rep.alpha else (INK2, (0, (4, 2)))
        lb, la = float(np.mean(adj[before])), float(np.mean(adj[after]))
        x0, x1 = yr(t.min()), yr(t.max())
        ax.plot([x0, when], [nat(lb)] * 2, color=col, lw=2.2, ls=ls)
        ax.plot([when, x1], [nat(la)] * 2, color=col, lw=2.2, ls=ls)
        if s.p_boot < rep.alpha:
            ax.axvspan(yr(s.day_ci[0]), yr(s.day_ci[1]), color=ORANGE_F, alpha=0.5, lw=0)
        a_lo, a_hi = np.quantile(np.asarray(adj, float), [0.01, 0.99])  # level-ok: axis limits
        padv = 0.15 * (a_hi - a_lo)
        ax.set_ylim(nat(a_lo - padv), nat(a_hi + 2.5 * padv))
        if rep.log10:
            plain_log(ax)
        note = (f"orange: mean level before / after the step;\nshading: nominal {100 * s.level:g}% range for its date\n(too narrow: the 90% range covered 64-82% in tests)" if s.p_boot < rep.alpha
                else "grey dashes: the best-fitting step, which is\nno larger than noise alone often produces")
        ax.text(0.01, 0.99, note, transform=ax.transAxes, va="top", color=INK2, fontsize=8,
                bbox=dict(fc="white", ec="none", alpha=0.8, pad=1))
    else:
        off_panel(ax, "E", "Was there a sudden shift at some date?", "Step scan not run")

    # ---------------------------------------------------------------- F key numbers
    ax = axs[1, 2]
    off_panel(ax, "F", "Key numbers, in words", "")
    b = rep.beta
    kind = ("strongly persistent" if b.beta >= BETA_STRONG else "moderately persistent" if b.beta >= BETA_MODERATE else
            "close to white noise")
    m = "sponge" if "sponge" in rep.trends else names[-1]
    md = rep.trends[m].mdt(rep.power, rep.alpha)
    lines = [
        ("Record", f"{rep.n} samples over {rep.years:.0f} years"
                   + (f"; {max(100 * rep.cens_frac, 1):.0f}%{'' if rep.cens_frac >= 0.005 else ' or less'} below the "  # level-ok: display rounding
                      f"reporting limit" if rep.cens_frac > 0 else "")
                   + (f"; {100 * rep.storm_frac:.0f}% storm-targeted" if rep.storm_frac > 0 else "")),
        ("Persistence", f"beta = {b.beta:.2f} ({lv} CI {b.beta_ci(rep.level)[0]:.2f} to {b.beta_ci(rep.level)[1]:.2f}): {kind}. "
                        + ("Slow wanders look like trends; the p-values here are calibrated for that, ordinary "
                           "trend tests are not." if b.beta >= BETA_MODERATE else
                           "Little memory, so ordinary trend tests would be close to right here.")),
        ("Detectable", f"a change of {fmt(rep.scale(-md))} / {fmt(rep.scale(md))} per decade would be "
                       f"found {100 * rep.power:g}% of the time ({MODEL_ROW[m].replace(chr(10), ' ')})."),
    ]
    if rep.margin is not None:
        lines.append(("'No change'", f"means the {1 - 2 * rep.alpha:.0%} CI lies inside {fmt(rep.scale(-rep.margin))} / "
                                     f"{fmt(rep.scale(rep.margin))} per decade."))
    if rep.memory is not None and rep.memory.detected:
        lines.append(("Wet spells", f"+1 SD wetter antecedent conditions shift {rep.what} by "
                                    f"{rep.memory.effect()}."))
    if rep.censoring_aware:
        lines.append(("Non-detects", "handled by kriging imputation; tests are censoring-aware."))
    import textwrap
    lines = [(lab, "\n".join(textwrap.fill(par, 52) for par in txt.replace("\n", " ").split("  ")))
             for lab, txt in lines]
    y0 = 0.97
    for lab, txt in lines:
        ax.text(0.0, y0, lab, transform=ax.transAxes, va="top", color=INK, fontsize=9.2, fontweight="bold")
        ax.text(0.22, y0, txt, transform=ax.transAxes, va="top", color=INK, fontsize=9.2, linespacing=1.35)
        y0 -= 0.062 * (txt.count("\n") + 1) + 0.045

    # ---------------------------------------------------------------- G wet / dry spell memory
    ax = axs[2, 0]
    fm = rep.memory
    if fm is not None and fm.detected:
        lo_, hi_ = fm.half_life_ci
        ans = (f"Half of a spell's effect is gone after {_span(fm.half_life / 365.25)} "
               f"({lv} range {_span(max(lo_, 1) / 365.25)} to {_span(hi_ / 365.25)})")
        slow = fm.slow is not None and fm.slow.detected
        if slow:
            ans += f"; a slower part, {_span(fm.slow.half_life / 365.25)}"
        head(ax, "G", "How long does a wet or dry spell keep acting?", ans,
             xlabel="days after the spell ends", ylabel="effect still present (%)")
        xmax = 365.0 if slow else float(min(365.0, max(30.0, 4 * fm.tau_ci[1])))
        d = np.linspace(0, xmax, 400)
        ax.fill_between(d, 100 * np.exp(-d / fm.tau_ci[0]), 100 * np.exp(-d / fm.tau_ci[1]), color=BLUE_F, lw=0)
        ax.plot(d, 100 * fm.remaining(d), color=BLUE, lw=2.2)
        ax.plot([fm.half_life], [50], "o", color=BLUE, ms=7, mec="white", mew=1.5)
        slow_ = fm.slow is not None and fm.slow.detected
        ax.annotate(f"half gone after {_span(fm.half_life / 365.25)}", (fm.half_life, 50),
                    xytext=(0.12, 0.1) if slow_ else (14, 22), textcoords="axes fraction" if slow_ else "offset points",
                    color=INK, fontsize=8.5, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
        if slow:
            ax.plot(d, 100 * fm.slow.remaining(d), color=ORANGE, lw=2, ls=(0, (5, 2)))
            ax.annotate(f"slower part: half gone after {_span(fm.slow.half_life / 365.25)}",
                        (fm.slow.half_life, 50), xytext=(0.45, 0.42), textcoords="axes fraction", color=INK,
                        fontsize=8.5, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
            ax.plot([fm.slow.half_life], [50], "o", color=ORANGE, ms=7, mec="white", mew=1.5)
        ax.set_xlim(0, xmax)
        ax.set_ylim(0, 103)
        ax.text(0.99, 0.97, f"blue band: {lv} range", transform=ax.transAxes, ha="right", va="top", color=INK2,
                fontsize=8)
    elif fm is not None:
        off_panel(ax, "G", "How long does a wet or dry spell keep acting?",
                  f"No lasting effect: {rep.what} follows the flow on the day (p = {fm.p_value:.2f})")
    else:
        off_panel(ax, "G", "How long does a wet or dry spell keep acting?", "Not computed (needs daily flow)")

    # ---------------------------------------------------------------- H zero-input thought experiment
    ax = axs[2, 1]
    if "flow" in rep.washout and "flow" in rep.ttd:
        tt = np.geomspace(1 / 365.25, 30, 300)
        e = washout_envelope(rep.ttd["flow"], t_years=tt)
        t50 = e.times["t50"]
        if e.open_slow and t50[1] < 1 / 365.25:
            ans = "This record cannot bound it: from almost at once to very long"
        elif e.open_slow:
            ans = f"Half gone after at least {_span(t50[1])}; this record cannot rule out much longer"
        elif e.open_fast:
            ans = f"Half gone within at most {_span(t50[2])}"
        else:
            ans = f"Half gone after about {_span(t50[0])} ({lv} range {_span(t50[1])} to {_span(t50[2])})"
        head(ax, "H", f"If all inputs stopped today, how fast would {rep.what} fall?", ans,
             xlabel="time after all inputs stop (log scale)", ylabel=f"{rep.what} left (% of today)")
        ax.fill_between(tt, 100 * e.fast, 100 * e.slow, color=BLUE_F, lw=0)
        ax.plot(tt, 100 * e.fast, color=BLUE, lw=1.6)
        if e.fast[0] > 0.55:  # level-ok: label placement
            k5, xy, ha = int(np.argmin(np.abs(e.fast - 0.5))), (14, -28), "left"
        else:
            k5, xy, ha = int(0.12 * tt.size), (14, 22), "left"
        ax.annotate("fastest the\nrecord allows", (tt[k5], 100 * e.fast[k5]), xytext=xy,
                    textcoords="offset points", ha=ha, color=INK, fontsize=8,
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
        if "two_speed" in rep.washout and rep.sources is not None:
            e2 = washout_envelope(rep.ttd["flow"], t_years=tt, point_share=rep.sources.conc_share_tuple)
            ax.plot(tt, 100 * e2.fast, color=ORANGE, lw=1.6, ls=(0, (4, 2)))
        ax.axhline(50, color=INK2, lw=0.8, ls=":")
        ax.set_xscale("log")
        ticks = [1 / 365.25, 7 / 365.25, 1 / 12, 0.5, 1, 5, 30]
        ax.set_xticks(ticks)
        ax.set_xticklabels(["1 d", "1 wk", "1 mo", "6 mo", "1 yr", "5 yr", "30 yr"])
        ax.set_xlim(tt[0], tt[-1])
        ax.set_ylim(0, 103)
        key = ["blue band: compatible with this record", "(Kirchner gamma travel times; no tracer)"]
        if "two_speed" in rep.washout and rep.sources is not None:
            key.insert(1, "orange dashes: fastest, if the flow-independent\nshare (panel I) is effluent and stops at once")
        lower_left = e.fast[0] > 0.6                       # band hugs the top at short times (level-ok: layout)
        y_key = 0.03
        if "two_speed" in rep.washout and rep.sources is not None:   # keep clear of the orange line
            y_key = float(np.clip(1.0 - rep.sources.conc_share_ci[1] + 0.06, 0.03, 0.45)) / 1.03
        ax.text(0.01 if lower_left else 0.99, y_key if lower_left else 0.97, "\n".join(key), transform=ax.transAxes,
                ha="left" if lower_left else "right", va="bottom" if lower_left else "top", color=INK2, fontsize=8,
                bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5))
    else:
        off_panel(ax, "H", "If all inputs stopped today, how fast would it fall?",
                  "Not computed" + (" (not an input-driven quantity)" if not rep.washout else ""))

    # ---------------------------------------------------------------- I flow-independent share
    ax = axs[2, 2]
    src = rep.sources
    if src is not None:
        lo_, hi_ = src.conc_share_ci
        head(ax, "I", "How much comes from sources that don't rise with flow?",
             f"About {100 * src.conc_share:.0f}% of mean {rep.what} ({lv} range {100 * lo_:.0f} to {100 * hi_:.0f}%) "
             f"and {100 * src.load_share:.0f}% of the load",
             xlabel="share (%)")
        rows = [("share of mean\nconcentration", src.conc_share, src.conc_share_ci),
                ("share of the load", src.load_share, src.load_share_ci)]
        for i, (lab, v, (a, b2)) in enumerate(rows[::-1]):
            ax.barh(i, 100 * v, height=0.45, color=BLUE, lw=0)
            ax.plot([100 * a, 100 * b2], [i, i], color=INK, lw=1.6)
            ax.text(min(100 * b2 + 2, 72), i + 0.28, f"{100 * v:.0f}%  ({100 * a:.0f}-{100 * b2:.0f})",
                    color=INK, fontsize=8.5, va="center")
        ax.set_yticks([0, 1])
        ax.set_yticklabels([r_[0] for r_ in rows[::-1]], color=INK, fontsize=9)
        ax.set_xlim(0, 100)
        ax.set_ylim(-0.6, 2.1)
        ax.text(0.0, 1.85, "Effluent, septic or steady groundwater: C and Q alone cannot tell which.\n"
                "The rest rises with flow (wash-off). Bars: estimate; lines: " + lv + " range.",
                color=INK2, fontsize=8, va="top")
    else:
        off_panel(ax, "I", "How much comes from sources that don't rise with flow?",
                  "Not estimated (nutrients with daily flow only)")

    if path is not None:
        fig.savefig(path, dpi=dpi, facecolor="white")
        plt.close(fig)
    return fig


def _year(day, epoch):
    return str(np.datetime64(epoch, "D") + np.timedelta64(int(day), "D"))[:4]
