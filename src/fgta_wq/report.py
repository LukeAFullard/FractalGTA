"""One standard report per site: every validated fgta_wq tool on one record, with a plain-English summary, a flat
table row and a figure.

    rep = fgta_wq.site_report(t, y, q_day, q, censored=cens, dl=dl, name="Patuxent", what="SRP", units="mg/L")
    print(rep.summary())          # plain words, with the caveats that apply to this record
    rep.row()                     # one flat dict per site, for a results table
    rep.figure("patuxent_srp.png")

What it runs (each part can be switched off; flow-based parts need daily discharge):
  persistence      beta with its 95% interval (flow-adjusted model with trend), and on routine grabs only if a storm
                   mask is given
  trend            calibrated bootstrap trend test as measured (season only), flow-adjusted (same-day flow, WRTDS-like)
                   and flow- and storage-adjusted ('sponge'), each with its minimum detectable trend and a
                   detected / no-change-larger-than-the-margin / inconclusive category. With censored values the
                   tests are censoring-aware (kriging imputation, replicates censored at the same limits)
  abrupt change    unknown-date step scan, alone and beyond a linear trend
  flow-normalised  WRTDS-style flow-normalised concentration and flux by water year and their change (log species)
  memory           flow-memory half-life, zero-input washout "at least" times for this site (with and without a trend
                   term), and optionally the flow-independent share of concentration (nutrients)

Defaults follow the guide: the richer flow terms (rich=True) with a 90-day and a 3-year storage filter, B = 499 for
the trend tests, 199 for the scans and memory, 200 posterior draws for the flow-normalised bands. Censored values
enter the scans, flow normalisation and memory through their kriging imputation (approximate there).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np

from .bands import decompose_bands
from .censor import censored_signal_test, impute_censored
from .design import flow_features, harmonics, trend_column
from .engine import FitResult, FractalEngine
from .memory import (FlowMemory, LoadApportionment, TTDProfile, WashoutEnvelope, flow_memory, load_apportionment,
                     ttd_profile, washout_envelope)
from .scan import StepScan, step_scan
from .trend import SignalTest, pct_per_decade, signal_test

MODEL_LABEL = {"raw": "as measured", "flow": "flow-adjusted", "sponge": "flow- and storage-adjusted"}


def _date(day, epoch):
    return str(np.datetime64(epoch, "D") + np.timedelta64(int(round(day)), "D"))


def _year(day, epoch):
    return int(str(np.datetime64(epoch, "D") + np.timedelta64(int(round(day)), "D"))[:4])


def default_limits(t_days, y, censored):
    """Reporting limit at every sample when only the censored values carry it: the limit of the nearest censored
    sample in time, lowered to any reported value below it (as in the USGS studies)."""
    t, y, c = np.asarray(t_days, float), np.asarray(y, float), np.asarray(censored, bool)
    if not c.any():
        return np.full(y.shape, -np.inf)
    j = np.abs(t[:, None] - t[c][None, :]).argmin(axis=1)
    dl = y[c][j]
    return np.where(c, y, np.minimum(dl, y))


def washout_row(k, e):
    """Table columns for a washout envelope: time to half and to 10% (years), fastest and slowest compatible with
    the record; a slowest value of nan means the slow edge is open ('at least' the fastest)."""
    out = {}
    for q in ("t50", "t90"):
        best, fast, slow, _ = e.times[q]
        out[f"washout_{k}_{q}_fast"] = fast
        out[f"washout_{k}_{q}_slow"] = np.nan if e.open_slow else slow
    out[f"washout_{k}_open_slow"] = bool(e.open_slow)
    out[f"washout_{k}_open_fast"] = bool(e.open_fast)
    return out


@dataclass
class SiteReport:
    name: str
    what: str
    units: str
    log10: bool
    epoch: str
    n: int
    first_day: int
    last_day: int
    cens_frac: float
    storm_frac: float
    alpha: float
    margin: float | None                  # equivalence margin as a coefficient (per year)
    beta: FitResult                       # flow-adjusted (raw if no flow) model with trend
    trends: dict                          # model -> SignalTest
    censoring_aware: bool
    beta_routine: FitResult | None = None
    steps: dict = field(default_factory=dict)          # "step", "beyond_trend" -> StepScan
    fn: dict | None = None                             # flow-normalised series and change (decompose_bands .fn)
    fn_probs: tuple = ()
    memory: FlowMemory | None = None
    ttd: dict = field(default_factory=dict)            # "flow", "trend" -> TTDProfile (this site alone)
    washout: dict = field(default_factory=dict)        # "flow", "trend", "two_speed" -> WashoutEnvelope
    sources: LoadApportionment | None = None
    errors: dict = field(default_factory=dict)         # part -> message, for parts that failed
    _plot: dict = field(default_factory=dict, repr=False)

    # ------------------------------------------------------------------ helpers
    @property
    def years(self):
        return (self.last_day - self.first_day) / 365.25

    @property
    def trend_units(self):
        return "% per decade" if self.log10 else f"{self.units or 'units'} per decade"

    def scale(self, b):
        return pct_per_decade(b) if self.log10 else 10.0 * b

    def category(self, model):
        r = self.trends[model]
        if r.p_boot <= self.alpha:
            return "decrease" if r.estimate < 0 else "increase"
        if self.margin is not None and r.equivalence(self.margin, self.alpha):
            return "no change > margin"
        return "inconclusive"

    def _borderline(self, r):
        lo, hi = r.ci(1 - self.alpha)
        if (r.p_boot <= self.alpha) == (lo < 0 < hi):
            return (" Borderline: the p-value and the interval fall on opposite sides of the line (both are "
                    "bootstrap estimates); treat it as marginal.")
        return ""

    # ------------------------------------------------------------------ plain words
    def summary(self) -> str:
        L = [f"# {self.name}: {self.what}".rstrip(": ")]
        cf = f"{100 * self.cens_frac:.0f}%" if self.cens_frac >= 0.005 else "<1%"
        cens = (f"; {cf} below the reporting limit (censoring-aware tests)"
                if self.cens_frac > 0 else "")
        storm = f"; {100 * self.storm_frac:.0f}% storm-targeted" if self.storm_frac > 0 else ""
        L.append(f"{self.n} samples, {_date(self.first_day, self.epoch)} to {_date(self.last_day, self.epoch)} "
                 f"({self.years:.0f} yr){cens}{storm}.")
        b = self.beta
        kind = ("strongly persistent (1/f-like): standard trend tests would report false trends several times too "
                "often" if b.beta >= 0.7 else "moderately persistent" if b.beta >= 0.3 else "close to white noise")
        L.append(f"Persistence: beta = {b.beta:.2f} (95% CI {b.beta_ci95[0]:.2f} to {b.beta_ci95[1]:.2f}), {kind}.")
        if self.beta_routine is not None:
            L.append(f"  routine grabs only: beta = {self.beta_routine.beta:.2f}")
        m = self.margin
        mtxt = (f" Margin for 'no change': +-{self.scale(m):.3g} {self.trend_units}." if m is not None else "")
        L.append(f"\nTrend (calibrated bootstrap test, alpha = {self.alpha:g}; {self.trend_units}).{mtxt}")
        for k, r in self.trends.items():
            L.append(f"- {MODEL_LABEL[k]}: " + r.statement(margin=m, alpha=self.alpha, scale=self.scale,
                                                           units=self.trend_units)
                     + f" [p = {r.p_boot:.3f}, {r.category.lower()} {'increasing' if r.p_increase >= 0.5 else 'decreasing'}]"
                     + self._borderline(r))
        if self.fn is not None:
            F, P = self.fn, self.fn_probs
            i5, i50, i95 = P.index(0.05), P.index(0.5), P.index(0.95)
            L.append(f"\nFlow-normalised change, water years {F['year'][0]}-{F['year'][-1]} (90% bands):")
            for k, lab in (("conc", "concentration"), ("flux", "flux")):
                c = F[f"{k}_change_pct"]
                L.append(f"- {lab}: {c[i50]:+.0f}% [{c[i5]:+.0f}, {c[i95]:+.0f}]; P(decrease) = {F[f'p_{k}_decrease']:.2f}")
        if self.steps:
            L.append("\nAbrupt change at an unknown date (step scan):")
            for k, s in self.steps.items():
                lab = "a step" if k == "step" else "a step beyond a linear trend"
                if s.p_boot <= self.alpha:
                    sz = (f"{100 * (10 ** s.size - 1):+.0f}%" if self.log10 else f"{s.size:+.3g} {self.units}")
                    L.append(f"- {lab}: {sz} between {_date(s.prev_day, self.epoch)} and {_date(s.day, self.epoch)} "
                             f"(p = {s.p_boot:.3f}). Check method and reporting-limit changes near that date before "
                             f"reading it as a real change.")
                else:
                    L.append(f"- {lab}: none beyond chance (p = {s.p_boot:.2f}).")
        if self.memory is not None or self.ttd or self.sources is not None:
            L.append("\nCatchment memory:")
            if self.memory is not None:
                L.append("- " + self.memory.statement(self.what or "concentration"))
            if self.sources is not None:
                L.append("- " + self.sources.statement(self.what or "concentration"))
            for k, lab in (("flow", "this site alone"), ("trend", "if the slow drift is a trend"),
                           ("two_speed", "if the flow-independent share is effluent")):
                if k in self.washout:
                    L.append(f"- Thought experiment, {lab}: " + self.washout[k].statement(self.what or "concentration"))
            if self.washout:
                L.append("  (Single-site washout times are usually one-sided limits; pool catchments with fgta_wq.pool_ttd for "
                         "ranges.)")
        if self.errors:
            L.append("\nParts not run: " + "; ".join(f"{k}: {v}" for k, v in self.errors.items()))
        return "\n".join(L)

    # ------------------------------------------------------------------ table row
    def row(self) -> dict:
        b = self.beta
        r = dict(site=self.name, what=self.what, N=self.n, start=_date(self.first_day, self.epoch),
                 end=_date(self.last_day, self.epoch), years=round(self.years, 2), cens_frac=self.cens_frac,
                 storm_frac=self.storm_frac, censoring_aware=self.censoring_aware, beta=b.beta,
                 beta_lo=b.beta_ci95[0], beta_hi=b.beta_ci95[1], nugget_frac=b.nugget_fraction,
                 beta_routine=np.nan if self.beta_routine is None else self.beta_routine.beta,
                 trend_units=self.trend_units,
                 margin=np.nan if self.margin is None else self.scale(self.margin))
        for k, t in self.trends.items():
            lo, hi = t.ci95
            r.update({f"{k}_trend": self.scale(t.estimate), f"{k}_lo": self.scale(lo), f"{k}_hi": self.scale(hi),
                      f"{k}_p": t.p_boot, f"{k}_pdir": t.p_direction,
                      f"{k}_direction": "increasing" if t.p_increase >= 0.5 else "decreasing",
                      f"{k}_confidence": t.category, f"{k}_category": self.category(k),
                      f"{k}_mdt80": self.scale(t.mdt(0.8, self.alpha)), f"{k}_beta": t.fit_h1.beta})
        if self.fn is not None:
            P = self.fn_probs
            i5, i50, i95 = P.index(0.05), P.index(0.5), P.index(0.95)
            r.update(fn_year0=int(self.fn["year"][0]), fn_year1=int(self.fn["year"][-1]))
            for k in ("conc", "flux"):
                c = self.fn[f"{k}_change_pct"]
                r.update({f"fn_{k}_change": c[i50], f"fn_{k}_lo90": c[i5], f"fn_{k}_hi90": c[i95],
                          f"fn_{k}_pdecrease": self.fn[f"p_{k}_decrease"]})
        for k, s in self.steps.items():
            r.update({f"{k}_p": s.p_boot, f"{k}_day": _date(s.day, self.epoch),
                      f"{k}_size": (100 * (10 ** s.size - 1)) if self.log10 else s.size})
        if self.memory is not None:
            fm = self.memory
            r.update(mem_p=fm.p_value, mem_half_life_d=fm.half_life, mem_lo_d=fm.half_life_ci[0],
                     mem_hi_d=fm.half_life_ci[1], mem_effect=100 * (10 ** fm.coef - 1) if self.log10 else fm.coef,
                     mem_slow_p=np.nan if fm.slow is None else fm.slow.p_value,
                     mem_slow_half_life_d=np.nan if fm.slow is None else fm.slow.half_life)
        for k, p in self.ttd.items():
            r.update({f"tau0_{k}_lo": p.tau0_ci[0], f"tau0_{k}_hi": p.tau0_ci[1], f"tau0_{k}_hi_open": p.ci_open[1],
                      f"alpha_{k}": p.alpha})
        for k, e in self.washout.items():
            r.update(washout_row(k, e))
        if self.sources is not None:
            s = self.sources
            r.update(flow_indep_share=s.conc_share, flow_indep_lo=s.conc_share_ci[0], flow_indep_hi=s.conc_share_ci[1],
                     flow_indep_load_share=s.load_share)
        r["errors"] = "; ".join(f"{k}: {v}" for k, v in self.errors.items())
        return {k: (v.item() if isinstance(v, np.generic) else v) for k, v in r.items()}

    # ------------------------------------------------------------------ figure
    def figure(self, path=None, dpi=200):
        import matplotlib
        if path is not None:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.transforms import ScaledTranslation, blended_transform_factory
        BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
        BLUE_F, ORANGE_F = "#b6d5f8", "#fbd0b9"
        INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

        def style(ax, title):
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            for s in ("left", "bottom"):
                ax.spines[s].set_color(INK2)
            ax.tick_params(colors=INK2, labelsize=8.5)
            ax.grid(True, color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            ax.set_title(title, color=INK, fontsize=10.5, loc="left")

        fig, axs = plt.subplots(2, 3, figsize=(16, 8.6))
        fig.subplots_adjust(hspace=0.45, wspace=0.42, left=0.05, right=0.98, top=0.9, bottom=0.08)
        fig.suptitle(f"{self.name} {self.what}: standard report", color=INK, fontsize=13, x=0.06, ha="left")
        P = self._plot
        yr = lambda d: 1970 + (np.asarray(d, float) + (np.datetime64(self.epoch, "D") -
                                                         np.datetime64("1970-01-01", "D")).astype(int)) / 365.25

        # A data and flow-normalised concentration
        ax = axs[0, 0]
        style(ax, "A  Samples and flow-normalised concentration")
        v = 10 ** P["y"] if self.log10 else P["y"]
        c = P["cens"]
        ax.scatter(yr(P["t"][~c]), v[~c], s=8, color=INK2, alpha=0.35, lw=0)
        if c.any():
            ax.scatter(yr(P["t"][c]), v[c], s=12, marker="v", facecolor="none", edgecolor=ORANGE, lw=0.8)
            ax.text(0.01, 0.92, "orange triangles: below the reporting limit (plotted at the limit)",
                    transform=ax.transAxes, color=INK2, fontsize=8, va="top")
        if self.fn is not None:
            Pq = self.fn_probs
            x = np.asarray(self.fn["year"], float) - 0.25
            cc = self.fn["conc"]
            ax.fill_between(x, cc[Pq.index(0.05)], cc[Pq.index(0.95)], color=BLUE_F, lw=0, alpha=0.9)
            ax.plot(x, cc[Pq.index(0.5)], color=BLUE, lw=2)
            ax.text(0.01, 0.98, "blue: flow-normalised water-year mean (90% band)", transform=ax.transAxes,
                    color=INK, fontsize=8, va="top")
        if self.log10:
            ax.set_yscale("log")
        ax.set_ylabel(f"{self.what} ({self.units})" if self.units else self.what, color=INK2, fontsize=9.5)

        # B trends by model with MDT and margin
        ax = axs[0, 1]
        style(ax, f"B  Trend ({self.trend_units}) and what was detectable")
        names = list(self.trends)
        # clip the axis so one wide interval does not flatten the others; clipped ends get an arrow
        mg = abs(self.scale(self.margin)) if self.margin is not None else 0.0
        ests = [abs(self.scale(self.trends[k].estimate)) for k in names]
        spans = [abs(self.scale(v)) for k in names for v in (*self.trends[k].ci95, self.trends[k].mdt(0.8, self.alpha))]
        cap = 1.1 * max(min(max(spans + [1.5 * mg]), max(4 * mg, 1.3 * max(ests))), 1e-12)
        xlo = max(-cap, -100.0) if self.log10 else -cap
        clip = lambda v: float(np.clip(v, xlo, cap))
        for i, k in enumerate(names):
            r = self.trends[k]
            e, (lo, hi) = self.scale(r.estimate), (self.scale(r.ci95[0]), self.scale(r.ci95[1]))
            d = r.mdt(0.8, self.alpha)
            ax.barh(i, clip(self.scale(d)) - clip(self.scale(-d)), left=clip(self.scale(-d)), height=0.5,
                    color=GRID, lw=0)
            col = BLUE if r.p_boot <= self.alpha else INK2
            ax.plot([clip(lo), clip(hi)], [i, i], color=col, lw=2)
            ax.plot([clip(e)], [i], "o", color=col, ms=7)
            if hi > cap:
                ax.plot([cap], [i], ">", color=col, ms=6)
                ax.text(cap, i - 0.22, f"{hi:+.3g}", ha="right", va="top", color=INK2, fontsize=7.5)
            if lo < xlo:
                ax.plot([xlo], [i], "<", color=col, ms=6)
                ax.text(xlo, i - 0.22, f"{lo:+.3g}", ha="left", va="top", color=INK2, fontsize=7.5)
            ax.text(0.99, i + 0.3, f"p = {r.p_boot:.3f}: {self.category(k)}", color=INK, fontsize=8.5, va="bottom",
                    ha="right", transform=blended_transform_factory(ax.transAxes, ax.transData),
                    bbox=dict(fc="white", ec="none", pad=1))
        if self.margin is not None:
            for s in (-1, 1):
                ax.axvline(self.scale(s * self.margin), color=ORANGE, lw=1, ls=(0, (4, 2)))
        ax.axvline(0, color=INK2, lw=0.8)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels([MODEL_LABEL[k] for k in names], color=INK, fontsize=9)
        ax.set_ylim(-0.6, len(names) - 0.2)
        pad = 0.04 * (cap - xlo)
        ax.set_xlim(xlo - pad, cap + pad)
        ax.text(0.01, -0.22, "dot and line: estimate and 95% CI;  grey: smaller than detectable with 80% power;\n"
                "dashed: 'no change' margin;  arrow: interval runs off the axis", transform=ax.transAxes, color=INK2, fontsize=7.5)

        # C flow-normalised flux
        ax = axs[0, 2]
        if self.fn is not None:
            style(ax, "C  Flow-normalised flux by water year")
            Pq = self.fn_probs
            x = np.asarray(self.fn["year"], float)
            ff = self.fn["flux"]
            ax.fill_between(x, ff[Pq.index(0.05)], ff[Pq.index(0.95)], color=BLUE_F, lw=0)
            ax.plot(x, ff[Pq.index(0.5)], color=BLUE, lw=2)
            ch = self.fn["flux_change_pct"]
            ax.text(0.02, 0.04, f"change {self.fn['year'][0]}-{self.fn['year'][-1]}: {ch[Pq.index(0.5)]:+.0f}% "
                    f"[90%: {ch[Pq.index(0.05)]:+.0f}, {ch[Pq.index(0.95)]:+.0f}]", transform=ax.transAxes,
                    color=INK, fontsize=8.5)
            ax.set_ylabel(P.get("flux_units", "flux"), color=INK2, fontsize=9.5)
            ax.set_xlabel("water year", color=INK2, fontsize=9.5)
        else:
            style(ax, "C  Flow-normalised flux (needs daily flow, log species)")
            ax.set_axis_off()

        # D step scan
        ax = axs[1, 0]
        if "step" in self.steps:
            s = self.steps["step"]
            style(ax, f"D  Abrupt change at an unknown date (p = {s.p_boot:.2f})")
            ax.plot(yr(s.candidates), np.abs(s.t_profile), color=INK2, lw=1.2)
            ax.text(yr(s.candidates[-1]), np.abs(s.t_profile[-1]), " step", color=INK, fontsize=8, va="center")
            if "beyond_trend" in self.steps:
                s2 = self.steps["beyond_trend"]
                ax.plot(yr(s2.candidates), np.abs(s2.t_profile), color=ORANGE, lw=1.2)
                ax.text(yr(s2.candidates[-1]), np.abs(s2.t_profile[-1]), " beyond trend", color=INK, fontsize=8,
                        va="center")
            crit = float(np.sqrt(np.quantile(s.sup_null, 1 - self.alpha)))
            ax.axhline(crit, color=BLUE, lw=1, ls=(0, (4, 2)))
            ax.text(yr(s.candidates[0]), crit, f"{1 - self.alpha:.0%} critical value (pays for the search)",
                    color=INK2, fontsize=8, va="bottom",
                    transform=ax.transData + ScaledTranslation(0, 3 / 72, fig.dpi_scale_trans))
            ax.set_ylim(0, max(ax.get_ylim()[1], 1.12 * crit))
            ax.set_ylabel("|t| of a step at that date", color=INK2, fontsize=9.5)
        else:
            style(ax, "D  Step scan not run")
            ax.set_axis_off()

        # E flow memory
        ax = axs[1, 1]
        if self.memory is not None:
            fm = self.memory
            style(ax, "E  How long a wet or dry spell keeps acting")
            d = np.linspace(0, 365, 366)
            if fm.detected:
                ax.fill_between(d, 100 * np.exp(-d / fm.tau_ci[0]), 100 * np.exp(-d / fm.tau_ci[1]), color=BLUE_F, lw=0)
                ax.plot(d, 100 * fm.remaining(d), color=BLUE, lw=2)
                ax.text(0.98, 0.9, f"blue: half-life {fm.half_life:.0f} d (95%: {max(fm.half_life_ci[0], 1):.0f}-{fm.half_life_ci[1]:.0f})",
                        transform=ax.transAxes, ha="right", color=INK, fontsize=9)
                if fm.slow is not None and fm.slow.detected:
                    ax.plot(d, 100 * fm.slow.remaining(d), color=ORANGE, lw=2, ls=(0, (5, 2)))
                    ax.text(0.98, 0.8, f"orange dashed: slower memory, half-life {fm.slow.half_life / 30.44:.0f} months",
                            transform=ax.transAxes, ha="right", color=INK, fontsize=9)
            else:
                ax.text(0.5, 0.5, f"no memory beyond same-day flow\n(p = {fm.p_value:.2f})", transform=ax.transAxes,
                        ha="center", color=INK2, fontsize=10)
            ax.axhline(50, color=INK2, lw=0.8, ls=":")
            ax.set_xlim(0, 365)
            ax.set_ylim(0, 102)
            ax.set_xlabel("days after the spell ends", color=INK2, fontsize=9.5)
            ax.set_ylabel("effect still present (%)", color=INK2, fontsize=9.5)
        else:
            style(ax, "E  Flow memory (needs daily flow)")
            ax.set_axis_off()

        # F washout
        ax = axs[1, 2]
        if "flow" in self.washout:
            style(ax, "F  If all inputs stopped (this site alone)")
            e = self.washout["flow"]
            ax.fill_between(e.t_years, 100 * e.fast, 100 * e.slow, color=BLUE_F, lw=0)
            ax.plot(e.t_years, 100 * e.fast, color=BLUE, lw=2)
            k3 = int(np.searchsorted(e.t_years, 0.12 * e.t_years[-1]))
            ax.text(e.t_years[k3], 100 * e.fast[k3] + 3, "fastest compatible with the data", color=INK, fontsize=8.5)
            if "trend" in self.washout:
                e2 = self.washout["trend"]
                ax.plot(e2.t_years, 100 * e2.fast, color=INK2, lw=1.2, ls=(0, (2, 2)))
            if "two_speed" in self.washout:
                e3 = self.washout["two_speed"]
                ax.plot(e3.t_years[1:], 100 * e3.fast[1:], color=ORANGE, lw=1.6)
            for lev in (50, 10):
                ax.axhline(lev, color=INK2, lw=0.8, ls=":")
            note = ["band: compatible with this record"]
            if e.open_slow:
                note.append("slow edge open: the tail could be longer")
            if "trend" in self.washout:
                note.append("dotted grey: fastest if the slow drift is a trend")
            if "two_speed" in self.washout:
                note.append("orange: fastest if the flow-independent share is effluent")
            ax.text(0.98, 0.97, "\n".join(note), transform=ax.transAxes, ha="right", va="top", color=INK2,
                    fontsize=7.5)
            ax.set_xlim(0, e.t_years[-1])
            ax.set_ylim(0, 102)
            ax.set_xlabel("years after all inputs stop (thought experiment)", color=INK2, fontsize=9.5)
            ax.set_ylabel("remaining (% of today)", color=INK2, fontsize=9.5)
        else:
            style(ax, "F  Washout (needs daily flow)")
            ax.set_axis_off()
        if path is not None:
            fig.savefig(path, dpi=dpi)
            plt.close(fig)
        return fig


# ============================================================================ the one call
def site_report(t_days, y, q_day=None, q=None, censored=None, dl=None, storm=None, name: str = "", what: str = "",
                units: str = "", log10: bool = True, epoch: str = "1970-01-01", alpha: float = 0.05,
                margin_pct_per_decade: float | None = 25.0, margin_per_decade: float | None = None,
                rich: bool = True, taus=(90.0, 1095.0), B: int = 499, B_scan: int = 199, B_memory: int = 199,
                B_bands: int = 200, steps: bool = True, flow_normalised: bool | None = None, memory: bool = True,
                washout: bool = True,
                sources: bool = False, load_factor: float = 1.0, flux_units: str = "flux", rng=None,
                parts_fail_soft: bool = True) -> SiteReport:
    """Run the standard analysis on one record.

    t_days : integer sample days (days since `epoch`).  y : log10 concentration (log10=True) or natural units (DO).
    q_day, q : daily discharge record (integer days since `epoch`, values); start it several years before the first
        sample. Without it only the 'as measured' trend, beta and the step scan are run.
    censored, dl : True where the value is "< limit" (y holds the limit there) and the limit at every sample (same
        scale as y; default_limits() if omitted). Any censoring switches the trend tests to censored_signal_test.
    storm : optional mask of storm-targeted grabs (beta is also reported on routine grabs only).
    margin_pct_per_decade / margin_per_decade : the 'no change' margin for log10 / natural-unit series (None: no
        equivalence statements).
    memory : flow-memory half-life and the travel-time profiles; washout : the zero-input washout thought experiment
        (switch off for quantities not delivered as inputs, e.g. dissolved oxygen).
    sources : also fit the flow-independent share (load apportionment; nutrients).
    load_factor, flux_units : concentration x discharge -> flux units (e.g. 2.446576 for mg/L x cfs -> kg/day).
    parts_fail_soft : a part that fails is recorded in .errors instead of stopping the report.
    """
    rng = np.random.default_rng(rng)
    t = np.asarray(t_days, float)
    y = np.asarray(y, float)
    n = t.size
    cens = np.zeros(n, bool) if censored is None else np.asarray(censored, bool)
    has_flow = q_day is not None and q is not None
    if flow_normalised is None:
        flow_normalised = has_flow and log10
    one, H, tr = np.ones((n, 1)), harmonics(t, 2), trend_column(t)
    designs = {"raw": np.column_stack([one, H])}
    feats = None
    if has_flow:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            feats = flow_features(np.asarray(q_day), np.asarray(q, float), t.astype(int), taus=tuple(taus), rich=rich)
        designs["flow"] = np.column_stack([one, H, feats["flow"]])
        designs["sponge"] = np.column_stack([one, H, feats["flow"], feats["sponge"]])
    if margin_pct_per_decade is not None and log10:
        margin = float(np.log10(1 + margin_pct_per_decade / 100.0) / 10.0)
    elif margin_per_decade is not None and not log10:
        margin = float(margin_per_decade / 10.0)
    else:
        margin = None
    errors = {}

    def soft(part, fn):
        if not parts_fail_soft:
            return fn()
        try:
            return fn()
        except Exception as e:                                    # noqa: BLE001
            errors[part] = repr(e)[:200]
            return None

    # ---------------------------------------------------------------- trends (censoring-aware if needed)
    aware = bool(cens.any())
    if aware:
        dl_ = default_limits(t, y, cens) if dl is None else np.broadcast_to(np.asarray(dl, float), y.shape)
        Xfull = np.column_stack([designs.get("sponge", designs["raw"]), tr])
        yi, _ = impute_censored(t, y, cens, dl_, Xfull, method="kriging")
    else:
        yi = y
    trends = {}
    for k, X0 in designs.items():
        if aware:
            trends[k] = censored_signal_test(t, y, cens, dl_, X0, tr, B=B, rng=rng, method="kriging")
        else:
            trends[k] = signal_test(t, yi, X0, tr, B=B, rng=rng)
    beta = trends["flow" if has_flow else "raw"].fit_h1
    st = np.zeros(n, bool) if storm is None else np.asarray(storm, bool)
    beta_routine = None
    if storm is not None and (~st).sum() >= 80:
        Xb = np.column_stack([designs["flow" if has_flow else "raw"], tr])[~st]
        beta_routine = FractalEngine(t[~st], yi[~st], Xb).fit(False)
    rep = SiteReport(name=name, what=what, units=units, log10=log10, epoch=epoch, n=n, first_day=int(t.min()),
                     last_day=int(t.max()), cens_frac=float(cens.mean()), storm_frac=float(st.mean()), alpha=alpha,
                     margin=margin, beta=beta, trends=trends, censoring_aware=aware, beta_routine=beta_routine,
                     errors=errors)
    rep._plot = {"t": t, "y": yi, "cens": cens, "flux_units": flux_units}

    # ---------------------------------------------------------------- abrupt change
    if steps:
        X0s = designs["flow" if has_flow else "raw"]
        s1 = soft("step scan", lambda: step_scan(t, yi, X0s, B=B_scan, rng=rng))
        s2 = soft("step scan beyond trend", lambda: step_scan(t, yi, np.column_stack([X0s, tr]), B=B_scan, rng=rng))
        rep.steps = {k: v for k, v in (("step", s1), ("beyond_trend", s2)) if v is not None}

    # ---------------------------------------------------------------- flow-normalised concentration and flux
    if flow_normalised and has_flow:
        def fn_part():
            full = feats["day"]
            d0 = np.datetime64(epoch, "D") + np.timedelta64(int(t.min()), "D")
            yr0 = int(str(d0)[:4])
            mo0 = int(str(d0)[5:7])
            wy0 = np.datetime64(f"{yr0 - (0 if mo0 >= 10 else 1)}-10-01")
            a = max(int((wy0 - np.datetime64(epoch, "D")).astype(int)), int(full[0]))
            s = (full >= a) & (full <= int(t.max()))
            qd = np.interp(full[s], np.asarray(q_day, float), np.asarray(q, float))
            daily = {"day": full[s], "flow": feats["flow_daily"][s], "sponge": feats["sponge_daily"][s]}
            r = decompose_bands(t, yi, {"flow": feats["flow"], "sponge": feats["sponge"]}, daily, B=B_bands, rng=rng,
                                q=qd, log_base=10.0, load_factor=load_factor, epoch=epoch,
                                flow_normalise=("flow", "sponge"),
                                block_names={"flow": feats["flow_names"], "sponge": feats["sponge_names"]})
            return r
        r = soft("flow normalisation", fn_part)
        if r is not None and r.fn is not None:
            rep.fn, rep.fn_probs = r.fn, r.probs

    # ---------------------------------------------------------------- catchment memory
    if memory and has_flow:
        rep.memory = soft("flow memory", lambda: flow_memory(t, yi, q_day, q, B=B_memory, rng=rng, log10=log10))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fp = flow_features(np.asarray(q_day), np.asarray(q, float), t.astype(int), taus=(90.0,))
        X0m = np.column_stack([one, H, fp["flow"]])
        for k, X in (("flow", X0m), ("trend", np.column_stack([X0m, tr]))) if washout else ():
            p = soft(f"travel time ({k})", lambda X=X: ttd_profile(t, yi, X))
            if p is not None:
                rep.ttd[k] = p
                rep.washout[k] = washout_envelope(p)
        if sources:
            qs = np.interp(t, np.asarray(q_day, float), np.asarray(q, float))
            span = np.asarray(q, float)[(np.asarray(q_day) >= t.min()) & (np.asarray(q_day) <= t.max())]
            c = 10 ** yi if log10 else yi
            rep.sources = soft("flow-independent share",
                               lambda: load_apportionment(t, c, qs, q_daily=span, B=B_memory, rng=rng))
            if rep.sources is not None and "flow" in rep.ttd:
                rep.washout["two_speed"] = washout_envelope(rep.ttd["flow"], point_share=rep.sources.conc_share_tuple)
    return rep
