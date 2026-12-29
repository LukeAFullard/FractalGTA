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

Defaults (docs/user_guide.md): trend tests use log Q, (log Q)^2 and a drifting C-Q slope (trend_flow="drift"), with a
90-day and a 3-year storage filter; flow normalisation uses the richer flow terms (rich=True); B = 499 for
the trend tests, 199 for the scans and memory, 200 posterior draws for the flow-normalised bands. Censored values
enter the scans, flow normalisation and memory through their kriging imputation (approximate there).
"""

from __future__ import annotations

import warnings
import zlib
from dataclasses import dataclass, field

import numpy as np

from .bands import BAND_LEVELS, decompose_bands
from .censor import censored_signal_test, impute_censored
from .sen import censored_sen_slope, months, sen_slope
from .design import flow_features, harmonics, trend_column
from .engine import FitResult, FractalEngine
from .memory import (FlowMemory, LoadApportionment, TTDProfile, WashoutEnvelope, flow_memory, load_apportionment,
                     ttd_profile, washout_envelope)
from .scan import StepScan, step_scan
from .trend import CONFIDENCE_SCALES, SignalTest, confidence_category, pct_per_decade, signal_test

MODEL_LABEL = {"raw": "as measured", "flow": "flow-adjusted", "sponge": "flow- and storage-adjusted"}
PRIMARY = {"measured": "raw", "flow": "flow", "storage": "sponge"}   # site_report(primary=...) -> model key
# Above this share of values below the reporting limit, the trend tests over-reported on real placebo tests
# (validation §20: 19-21% false positives above 40% censored, up to 45% above 80%, against 5% stated).
HEAVY_CENSORING = 0.40
HEAVY_CENSORING_NOTE = ("More than 40% of values are below the reporting limit. On real placebo tests of such records "
                        "the trend tests gave 19-21% false positives against the 5% stated, and up to 45% when most "
                        "values were censored (validation §20). Do not rely on the p-values or confidence here.")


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


# Wording only (no test uses them): beta at or above BETA_STRONG is called strongly persistent, at or above
# BETA_MODERATE moderately persistent (beta = 1 is 1/f noise, beta = 0 white noise).
BETA_STRONG, BETA_MODERATE = 0.7, 0.3


def _pct(level):
    return f"{100 * level:g}%"


def _band_idx(P, level):
    """Indices (lower, median, upper) of the central band at `level` among stored quantile levels P."""
    a = round((1.0 - level) / 2.0, 6)
    lo, hi = a, round(1.0 - a, 6)
    if lo not in P or hi not in P:
        raise ValueError(f"no {level:g} band stored (stored quantiles: {P})")
    return P.index(lo), P.index(0.5), P.index(hi)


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
    sen_slopes: dict | None = None                     # descriptive Sen / seasonal Sen (and with non-detects ATS) slopes of y per year
    confidence_scale: str = "lwp"                      # wording of the confidence in direction (CONFIDENCE_SCALES)
    better: str | None = None                          # "increase" / "decrease": which direction is an improvement
    primary: str | None = None                         # model key of the primary trend ("raw", "flow", "sponge")
    level: float = 0.95                                # level of the beta, memory, travel-time and share intervals
    band_level: float = 0.9                            # level of the flow-normalised bands
    power: float = 0.8                                 # power of the minimum detectable trend (mdt columns)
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

    def direction(self, r):
        """Direction of a trend result in words: 'increasing' / 'decreasing', or 'improving' / 'degrading' when
        `better` is set."""
        up = r.p_increase >= 0.5
        if self.better is None:
            return "increasing" if up else "decreasing"
        return "improving" if up == (self.better == "increase") else "degrading"

    def confidence_text(self, r):
        """e.g. 'very likely decreasing (C = 0.98)': the confidence C that the true trend has the estimated direction,
        and its wording on the report's scale."""
        word = confidence_category(r.p_direction, self.confidence_scale)
        if word == "Indeterminate":          # the LAWA scale names no direction below 0.67
            return f"indeterminate (C = {r.p_direction:.2f})"
        return f"{word.lower()} {self.direction(r)} (C = {r.p_direction:.2f})"

    def _borderline(self, r):
        """Flag a p-value within two Monte Carlo standard errors of alpha: with B replicates its MC SE near alpha is
        sqrt(alpha (1 - alpha) / (B + 1)), so a rerun with other random numbers could land on the other side."""
        mc = np.sqrt(self.alpha * (1 - self.alpha) / (r.B + 1))
        if abs(r.p_boot - self.alpha) < 2 * mc:
            return (f" Within Monte Carlo error of the {self.alpha:g} line (MC SE {mc:.3f}): treat it as marginal, or "
                    f"rerun with a larger B.")
        return ""

    # ------------------------------------------------------------------ plain words
    def summary(self) -> str:
        L = [f"# {self.name}: {self.what}".rstrip(": ")]
        cf = f"{100 * self.cens_frac:.0f}%" if self.cens_frac >= 0.005 else "<1%"  # level-ok: display rounding
        cens = (f"; {cf} below the reporting limit (censoring-aware tests)"
                if self.cens_frac > 0 else "")
        storm = f"; {100 * self.storm_frac:.0f}% storm-targeted" if self.storm_frac > 0 else ""
        L.append(f"{self.n} samples, {_date(self.first_day, self.epoch)} to {_date(self.last_day, self.epoch)} "
                 f"({self.years:.0f} yr){cens}{storm}.")
        if self.cens_frac > HEAVY_CENSORING:
            L.append("WARNING: " + HEAVY_CENSORING_NOTE)
        b = self.beta
        kind = ("strongly persistent (1/f-like): standard trend tests would report false trends several times too "
                "often" if b.beta >= BETA_STRONG else "moderately persistent" if b.beta >= BETA_MODERATE else "close to white noise")
        blo, bhi = b.beta_ci(self.level)
        L.append(f"Persistence: beta = {b.beta:.2f} ({_pct(self.level)} CI {blo:.2f} to {bhi:.2f}), {kind}.")
        if self.beta_routine is not None:
            L.append(f"  routine grabs only: beta = {self.beta_routine.beta:.2f}")
        m = self.margin
        mtxt = (f" Margin for 'no change': {self.scale(-m):+.3g} to {self.scale(m):+.3g} {self.trend_units}."
                if m is not None else "")
        L.append(f"\nTrend (calibrated bootstrap test, alpha = {self.alpha:g}; {self.trend_units}).{mtxt}")
        if self.primary in self.trends:
            L.append(f"Primary model: {MODEL_LABEL[self.primary]} (set before the analysis with `primary`); the others "
                     "are secondary and answer different questions.")
        for k, r in self.trends.items():
            tag = " (primary)" if k == self.primary else ""
            L.append(f"- {MODEL_LABEL[k]}{tag}: " + r.statement(margin=m, alpha=self.alpha, scale=self.scale,
                                                           units=self.trend_units)
                     + f" [p = {r.p_boot:.3f}; {self.confidence_text(r)}]"
                     + self._borderline(r))
        if self.sen_slopes is not None:
            S = {k: self.scale(v) for k, v in self.sen_slopes.items()}
            if self.censoring_aware:
                L.append(f"  For comparison (no test), as measured: Sen slope {S['sen']:+.3g}, seasonal Sen slope "
                         f"{S['seasonal_sen']:+.3g} {self.trend_units} by the LWP-TRENDS rule for non-detects (half the "
                         f"limit; pairs the censoring leaves undetermined count as zero); Akritas-Theil-Sen slope "
                         f"{S['ats']:+.3g}, seasonal {S['seasonal_ats']:+.3g} (the estimator for censored data). The "
                         "p-values, intervals and confidence above are the GLS test's.")
            else:
                L.append(f"  For comparison (no test): Sen slope {S['sen']:+.3g}, seasonal Sen slope "
                         f"{S['seasonal_sen']:+.3g} {self.trend_units}, as measured (median of pairwise slopes, as "
                         "LWP-TRENDS / MannKS). The p-values, intervals and confidence above are the GLS test's.")
        if self.fn is not None:
            F, P = self.fn, self.fn_probs
            i5, i50, i95 = _band_idx(P, self.band_level)
            L.append(f"\nFlow-normalised change, water years {F['year'][0]}-{F['year'][-1]} ({_pct(self.band_level)} bands):")
            for k, lab in (("conc", "concentration"), ("flux", "flux")):
                c = F[f"{k}_change_pct"]
                L.append(f"- {lab}: {c[i50]:+.0f}% [{c[i5]:+.0f}, {c[i95]:+.0f}]; P(decrease) = {F[f'p_{k}_decrease']:.2f}")
        if self.steps:
            L.append("\nAbrupt change at an unknown date (step scan, experimental):")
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
                 heavily_censored=bool(self.cens_frac > HEAVY_CENSORING),
                 storm_frac=self.storm_frac, censoring_aware=self.censoring_aware, beta=b.beta,
                 beta_lo=b.beta_ci(self.level)[0], beta_hi=b.beta_ci(self.level)[1], nugget_frac=b.nugget_fraction,
                 beta_routine=np.nan if self.beta_routine is None else self.beta_routine.beta,
                 trend_units=self.trend_units,
                 sen_slope=np.nan if self.sen_slopes is None else self.scale(self.sen_slopes["sen"]),
                 seasonal_sen_slope=np.nan if self.sen_slopes is None else self.scale(self.sen_slopes["seasonal_sen"]),
                 ats_slope=np.nan if self.sen_slopes is None else self.scale(self.sen_slopes["ats"]),
                 seasonal_ats_slope=np.nan if self.sen_slopes is None else self.scale(self.sen_slopes["seasonal_ats"]),
                 margin=np.nan if self.margin is None else self.scale(self.margin))
        r["ci_level"] = 1 - self.alpha        # the trend intervals invert the test at alpha, so they agree with it
        r["level"] = self.level               # beta, memory, travel-time and share intervals
        r["band_level"] = self.band_level
        r["power"] = self.power
        pw = f"mdt{100 * self.power:g}".replace(".", "_")     # column names carry the power (mdt80 at 0.8)
        for k, t in self.trends.items():
            lo, hi = t.ci(1 - self.alpha)
            r.update({f"{k}_trend": self.scale(t.estimate), f"{k}_lo": self.scale(lo), f"{k}_hi": self.scale(hi),
                      f"{k}_p": t.p_boot, f"{k}_pdir": t.p_direction,
                      f"{k}_p_decrease": 1.0 - t.p_increase,
                      f"{k}_direction": "increasing" if t.p_increase >= 0.5 else "decreasing",
                      f"{k}_confidence": confidence_category(t.p_direction, self.confidence_scale),
                      f"{k}_category": self.category(k),
                      f"{k}_{pw}": self.scale(t.mdt(self.power, self.alpha)),
                      f"{k}_{pw}_fall": self.scale(-t.mdt(self.power, self.alpha)), f"{k}_beta": t.fit_h1.beta})
            if self.better is not None:
                r[f"{k}_p_improving"] = t.p_increase if self.better == "increase" else 1.0 - t.p_increase
        if self.primary in self.trends:
            k = self.primary
            r["primary_model"] = MODEL_LABEL[k]
            for c in ("trend", "lo", "hi", "p", "pdir", "confidence", "category", pw, f"{pw}_fall"):
                r[f"primary_{c}"] = r[f"{k}_{c}"]
        if self.fn is not None:
            P = self.fn_probs
            i5, i50, i95 = _band_idx(P, self.band_level)
            tag = f"{100 * self.band_level:g}".replace(".", "_")     # column names carry the band level (lo90 at 0.9)
            r.update(fn_year0=int(self.fn["year"][0]), fn_year1=int(self.fn["year"][-1]))
            for k in ("conc", "flux"):
                c = self.fn[f"{k}_change_pct"]
                r.update({f"fn_{k}_change": c[i50], f"fn_{k}_lo{tag}": c[i5], f"fn_{k}_hi{tag}": c[i95],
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
        """Nine panels, each titled with the question it answers and the answer from this record (report_figure)."""
        from .report_figure import draw
        return draw(self, path, dpi)


def _sen_slopes(tr, y, cens, mon, log10):
    """Descriptive slopes of y per year (no test): Sen and seasonal Sen (by the LWP-TRENDS rule if there are
    non-detects), and the Akritas-Theil-Sen equivalents (equal to the Sen slopes without non-detects)."""
    if not cens.any():
        s, ss = sen_slope(tr, y), sen_slope(tr, y, mon)
        return {"sen": s, "seasonal_sen": ss, "ats": s, "seasonal_ats": ss}
    return {"sen": censored_sen_slope(tr, y, cens, None, "lwp", log10),
            "seasonal_sen": censored_sen_slope(tr, y, cens, mon, "lwp", log10),
            "ats": censored_sen_slope(tr, y, cens, None, "ats"),
            "seasonal_ats": censored_sen_slope(tr, y, cens, mon, "ats")}


def site_report(t_days, y, q_day=None, q=None, censored=None, dl=None, storm=None, name: str = "", what: str = "",
                units: str = "", log10: bool = True, epoch: str = "1970-01-01", alpha: float = 0.05,
                margin_pct_per_decade: float | None = 25.0, margin_per_decade: float | None = None,
                rich: bool = True, trend_flow: str = "drift", taus=(90.0, 1095.0), B: int = 499, B_scan: int = 199, B_memory: int = 199,
                B_bands: int = 200, steps: bool = True, flow_normalised: bool | None = None, memory: bool = True,
                washout: bool = True,
                sources: bool = False, load_factor: float = 1.0, flux_units: str = "flux", rng=None,
                parts_fail_soft: bool = True, confidence_scale: str = "lwp",
                better: str | None = None, primary: str | None = None, level: float | None = None,
                band_level: float = 0.9, step_level: float = 0.90, power: float = 0.8) -> SiteReport:
    """Run the standard analysis on one record.

    t_days : integer sample days (days since `epoch`).  y : log10 concentration (log10=True) or natural units (DO).
    q_day, q : daily discharge record (integer days since `epoch`, values); start it several years before the first
        sample. Without it only the 'as measured' trend, beta and the step scan are run.
    censored, dl : True where the value is "< limit" (y holds the limit there) and the limit at every sample (same
        scale as y; default_limits() if omitted). Any censoring switches the trend tests to censored_signal_test.
    storm : optional mask of storm-targeted grabs (beta is also reported on routine grabs only).
    trend_flow : flow terms of the flow-adjusted and storage-adjusted trend tests (and the step scan): "drift"
        (default: log Q, (log Q)^2, log Q x time), "plain" (no drift) or "rich" (+ cubic and seasonal C-Q terms).
        All three are placebo-calibrated on real rivers (4.5-5.1%); "rich" raises beta and the detectable trend by
        about 12% in the flow-adjusted model (validation/usgs/trend_designs.py). rich : flow terms for flow normalisation.
    margin_pct_per_decade / margin_per_decade : the 'no change' margin for log10 / natural-unit series (None: no
        equivalence statements).
    memory : flow-memory half-life and the travel-time profiles; washout : the zero-input washout thought experiment
        (switch off for quantities not delivered as inputs, e.g. dissolved oxygen).
    sources : also fit the flow-independent share (load apportionment; nutrients).
    load_factor, flux_units : concentration x discharge -> flux units (e.g. 2.446576 for mg/L x cfs -> kg/day).
    parts_fail_soft : a part that fails is recorded in .errors instead of stopping the report.
    confidence_scale : wording of the confidence in the direction of each trend: "lwp" (default; Snelder et al.
        2022 and LWP-TRENDS: highly likely > 0.95, very likely > 0.90, likely > 0.67), "lawa" (LAWA's five
        categories: very likely > 0.90, likely > 0.67, otherwise indeterminate) or "ipcc" (Mastrandrea et al.
        2010). better : "increase" or "decrease" if one direction is an improvement (e.g. "decrease" for nutrients,
        "increase" for clarity or dissolved oxygen); the report then says improving / degrading.
    primary : the trend model that answers the question asked, chosen before looking at results: "storage" (flow-
        and storage-adjusted: changed beyond what wet and dry years explain; the default with flow), "flow" (flow-
        adjusted: changed at a given flow, the WRTDS question) or "measured" (as measured: changed for any reason,
        the question of LAWA's reporting; the default and the only choice without flow). All three are still run
        and reported; the summary and the row mark the primary one (row columns primary_*).
    level : level of the beta, flow-memory, travel-time / washout and flow-independent-share intervals (default
        1 - alpha, so that every interval in the report matches the test level; the trend intervals always invert the
        test at alpha). band_level : level of the flow-normalised bands (default 0.9). step_level : level of the step
        scan's date and size intervals (default 0.90; the 90% date interval covered 64-82% in tests, validation).
        power : power of the minimum detectable trend (row columns {model}_mdt80 at the default 0.8; the number in
        the column name follows the power).
    The report also gives the Sen and seasonal Sen slopes of y as measured (rep.sen_slopes; row columns sen_slope and
    seasonal_sen_slope), as descriptive numbers for comparison with Sen-based reporting (LWP-TRENDS, MannKS). With
    non-detects they follow the LWP-TRENDS rule, and the Akritas-Theil-Sen slopes are given as well (ats,
    seasonal_ats; row columns ats_slope, seasonal_ats_slope; equal to the Sen slopes without non-detects). They carry
    no test: the p-values, intervals and confidence are the GLS test's.
    """
    level = 1.0 - alpha if level is None else float(level)
    for nm, v in (("alpha", alpha), ("level", level), ("band_level", band_level), ("step_level", step_level),
                  ("power", power)):
        if not 0 < v < 1:
            raise ValueError(f"{nm} must be between 0 and 1")
    if confidence_scale not in CONFIDENCE_SCALES:
        raise ValueError(f"confidence_scale must be one of {sorted(CONFIDENCE_SCALES)}")
    if better not in (None, "increase", "decrease"):
        raise ValueError("better must be None, 'increase' or 'decrease'")
    if primary not in (None, *PRIMARY):
        raise ValueError(f"primary must be None or one of {sorted(PRIMARY)}")
    if primary in ("flow", "storage") and (q_day is None or q is None):
        raise ValueError(f"primary={primary!r} needs daily discharge (q_day, q); without it use primary='measured'")
    # one independent random stream per part, named, so that no part's numbers depend on which other parts ran or
    # on how many random numbers they used
    seed0 = int(np.random.default_rng(rng).integers(2 ** 63))
    stream = lambda name: np.random.default_rng([seed0, zlib.crc32(name.encode())])
    t = np.asarray(t_days, float)
    y = np.asarray(y, float)
    n = t.size
    cens = np.zeros(n, bool) if censored is None else np.asarray(censored, bool)
    if cens.mean() > HEAVY_CENSORING:
        warnings.warn(HEAVY_CENSORING_NOTE, UserWarning, stacklevel=2)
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
            tf = {"plain": {}, "drift": {"cq_drift": True}, "rich": {"rich": True}}[trend_flow]
            ft = flow_features(np.asarray(q_day), np.asarray(q, float), t.astype(int), taus=tuple(taus), **tf)
        designs["flow"] = np.column_stack([one, H, ft["flow"]])
        designs["sponge"] = np.column_stack([one, H, ft["flow"], ft["sponge"]])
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
        yi, _ = impute_censored(t, y, cens, dl_, Xfull)
    else:
        yi = y
    trends = {}
    k_steps = "flow" if has_flow else "raw"
    s1 = None
    for k, X0 in designs.items():
        if aware:
            trends[k] = censored_signal_test(t, y, cens, dl_, X0, tr, B=B, rng=stream(f"trend {k}"))
        else:
            # the step scan uses the same data and design, so it reuses this engine (identical results, one
            # eigendecomposition grid fewer); it runs here so that only one engine is held in memory at a time
            eng = FractalEngine(t, yi, X0, tr[:, None])
            trends[k] = signal_test(t, yi, X0, tr, B=B, rng=stream(f"trend {k}"), engine=eng)
            if steps and k == k_steps:
                s1 = soft("step scan", lambda: step_scan(t, yi, X0, B=B_scan, rng=stream("step scan"), engine=eng,
                                                                 level=step_level))
            del eng
    beta = trends["flow" if has_flow else "raw"].fit_h1
    st = np.zeros(n, bool) if storm is None else np.asarray(storm, bool)
    beta_routine = None
    if storm is not None and (~st).sum() >= 80:
        Xb = np.column_stack([designs["flow" if has_flow else "raw"], tr])[~st]
        beta_routine = FractalEngine(t[~st], yi[~st], Xb).fit(False)
    rep = SiteReport(name=name, what=what, units=units, log10=log10, epoch=epoch, n=n, first_day=int(t.min()),
                     last_day=int(t.max()), cens_frac=float(cens.mean()), storm_frac=float(st.mean()), alpha=alpha,
                     margin=margin, beta=beta, trends=trends, censoring_aware=aware, beta_routine=beta_routine,
                     errors=errors, confidence_scale=confidence_scale, better=better,
                     primary=PRIMARY[primary or ("storage" if has_flow else "measured")],
                     sen_slopes=_sen_slopes(tr, y, cens, months(t, epoch), log10), level=level,
                     band_level=band_level, power=power)
    # for display: concentration with season (and same-day flow) removed, keeping level and trend (OLS)
    Xa = designs["flow" if has_flow else "raw"]
    b_ = np.linalg.lstsq(np.column_stack([Xa, tr]), yi, rcond=None)[0]
    adj = yi - Xa[:, 1:] @ b_[1:Xa.shape[1]]
    rep._plot = {"t": t, "y": yi, "cens": cens, "flux_units": flux_units, "adj": adj,
                 "adj_label": "season and same-day flow removed" if has_flow else "season removed",
                 "tr": tr}

    # ---------------------------------------------------------------- abrupt change
    if steps:
        X0s = designs[k_steps]
        if aware:
            s1 = soft("step scan", lambda: step_scan(t, yi, X0s, B=B_scan, rng=stream("step scan"), level=step_level))
        s2 = soft("step scan beyond trend", lambda: step_scan(t, yi, np.column_stack([X0s, tr]), B=B_scan,
                                                                          rng=stream("step scan beyond trend"),
                                                                          level=step_level))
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
            r = decompose_bands(t, yi, {"flow": feats["flow"], "sponge": feats["sponge"]}, daily, B=B_bands,
                                rng=stream("bands"),
                                q=qd, log_base=10.0, load_factor=load_factor, epoch=epoch,
                                flow_normalise=("flow", "sponge"),
                                band_levels=tuple(sorted(set(BAND_LEVELS) | {band_level})),
                                block_names={"flow": feats["flow_names"], "sponge": feats["sponge_names"]})
            return r
        r = soft("flow normalisation", fn_part)
        if r is not None and r.fn is not None:
            rep.fn, rep.fn_probs = r.fn, r.probs

    # ---------------------------------------------------------------- catchment memory
    if memory and has_flow:
        rep.memory = soft("flow memory", lambda: flow_memory(t, yi, q_day, q, B=B_memory,
                                                                 rng=stream("flow memory"), log10=log10, alpha=alpha,
                                                                 level=level))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fp = flow_features(np.asarray(q_day), np.asarray(q, float), t.astype(int), taus=(90.0,))
        X0m = np.column_stack([one, H, fp["flow"]])
        for k, X in (("flow", X0m), ("trend", np.column_stack([X0m, tr]))) if washout else ():
            p = soft(f"travel time ({k})", lambda X=X: ttd_profile(t, yi, X, level=level))
            if p is not None:
                rep.ttd[k] = p
                rep.washout[k] = washout_envelope(p)
        if sources:
            qs = np.interp(t, np.asarray(q_day, float), np.asarray(q, float))
            span = np.asarray(q, float)[(np.asarray(q_day) >= t.min()) & (np.asarray(q_day) <= t.max())]
            c = 10 ** yi if log10 else yi
            rep.sources = soft("flow-independent share",
                               lambda: load_apportionment(t, c, qs, q_daily=span, B=B_memory, rng=stream("sources"),
                                                          level=level))
            if rep.sources is not None and "flow" in rep.ttd:
                rep.washout["two_speed"] = washout_envelope(rep.ttd["flow"], point_share=rep.sources.conc_share_tuple)
    return rep
