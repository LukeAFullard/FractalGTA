"""Pre-specified change tests: the way to look for a human-caused change under 1/f noise.

A generic linear trend competes with the river's own slow wander (power ~17% for a 1-SD, 25-yr change at beta ~ 1).
A change whose *shape and date are stated in advance* concentrates the evidence: a 1-SD step tested at its known date
was detected ~63% of the time in the same setting (validation/simulation/known_date_power.py).

Every helper returns a test column x1 (and, where the hypothesis needs them, extra nuisance columns for X0).
Pass them to `signal_test`, or run several at once with `change_tests`, which reuses the expensive per-beta
eigendecompositions across signals.

Signals
-------
step_column(t, t0)                 0 before t0, 1 after: coefficient = size of a step at t0
ramp_column(t, t0, t1=None)        0 before t0, years since t0 after (capped at t1): change per year after t0
driver_column(day, value, t, ...)  an external driver (fertiliser sales, population served, point-source load...)
                                   mapped to the sample dates, optionally lagged and smoothed
bend_test(t, y, X0, t0)            a trend whose slope changes at t0: the bend, and the slope since t0
cq_drift(t, logq)                  logQ x (t - mean)/yr: gradual change of the concentration-discharge slope
cq_step(t, logq, t0)               logQ x step(t0) with step(t0) returned as a nuisance column: C-Q slope change at t0
step_against_rivers(river, others, t0)   did the river change more at t0 than comparison rivers? (experimental)

Pre-specify. Choosing t0 (or the driver) after looking at the same data invalidates the p-value; use an
unknown-date scan (`step_scan`) for that question instead. Report every test that was planned, not only the
significant ones.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .design import DAYS_PER_YEAR, ewma, harmonics, trend_column
from .engine import FractalEngine
from .trend import SignalTest, signal_test


def _as_days(t0, t):
    """Accept a day number, or a numpy/pandas datetime (then t is assumed to be days since 1970-01-01)."""
    if isinstance(t0, (int, float, np.integer, np.floating)):
        return float(t0)
    return float((np.datetime64(t0, "D") - np.datetime64("1970-01-01", "D")).astype(int))


def step_column(t_days, t0) -> np.ndarray:
    t = np.asarray(t_days, float)
    return (t >= _as_days(t0, t)).astype(float)


def ramp_column(t_days, t0, t1=None) -> np.ndarray:
    t = np.asarray(t_days, float)
    a = _as_days(t0, t)
    r = np.clip(t - a, 0.0, None) / DAYS_PER_YEAR
    if t1 is not None:
        r = np.minimum(r, (_as_days(t1, t) - a) / DAYS_PER_YEAR)
    return r


def driver_column(driver_day, driver_value, t_days, lag_days: float = 0.0, smooth_days: float | None = None,
                  kind: str = "linear") -> np.ndarray:
    """Map an external driver series to the sample dates, standardised over the samples.

    driver_day/driver_value : the driver on its own time axis (e.g. one value per year at mid-year).
    lag_days : the response lags the driver by this many days.
    smooth_days : optional e-folding memory (days) applied on a daily grid, e.g. for a driver acting through
        a groundwater store.
    kind : 'linear' interpolation or 'previous' (piecewise constant, for annual totals).
    """
    d = np.asarray(driver_day, float)
    v = np.asarray(driver_value, float)
    o = np.argsort(d)
    d, v = d[o], v[o]
    t = np.asarray(t_days, float) - lag_days
    if smooth_days:
        grid = np.arange(np.floor(min(d[0], t.min())), np.ceil(max(d[-1], t.max())) + 1)
        g = _interp(d, v, grid, kind)
        x = np.interp(t, grid, ewma(g, smooth_days))
    else:
        x = _interp(d, v, t, kind)
    if t.min() < d[0] or t.max() > d[-1]:
        import warnings
        warnings.warn("driver_column: sample dates (after lag) extend beyond the driver record; end values are held.")
    return (x - x.mean()) / (x.std() + 1e-12)


def _interp(d, v, x, kind):
    if kind == "previous":
        i = np.clip(np.searchsorted(d, x, side="right") - 1, 0, len(d) - 1)
        return v[i]
    return np.interp(x, d, v)


def cq_drift(t_days, logq) -> np.ndarray:
    """Gradual change in the concentration-discharge slope: logQ x centred time (years).
    X0 must contain logQ and a trend (they are the main effects)."""
    t = np.asarray(t_days, float)
    q = np.asarray(logq, float)
    return (q - q.mean()) * (t - t.mean()) / DAYS_PER_YEAR


def cq_step(t_days, logq, t0):
    """C-Q slope change at a known date. Returns (x1, nuisance) where nuisance = step(t0) must be added to X0
    (a level step at t0 is the main effect; without it a level shift masquerades as a slope change).
    X0 must also contain logQ. To ask 'a change AT t0, beyond any gradual drift?', also add cq_drift to X0:
    a gradual drift is otherwise flagged as a dated step ~28% of the time."""
    q = np.asarray(logq, float)
    s = step_column(t_days, t0)
    return (q - q.mean()) * s, s[:, None]


@dataclass
class ChangeTable:
    names: list
    results: list            # SignalTest per signal, in the order of names

    def __getitem__(self, name: str) -> SignalTest:
        """The SignalTest of the signal called `name`."""
        return self.results[self.names.index(name)]

    def table(self, units: dict | None = None, level: float = 0.95) -> str:
        """One line per signal, with the `level` interval of each (the test inverted)."""
        lab = f"{level:.0%} CI"
        lines = [f"{'signal':24s} {'estimate':>10s} {lab:>22s} {'p_boot':>7s} {'P(dir)':>6s}  category"]
        for n, r in zip(self.names, self.results):
            lo, hi = r.ci(level)
            lines.append(f"{n:24s} {r.estimate:+10.4g} ({lo:+9.3g},{hi:+9.3g}) {r.p_boot:7.3f} "
                         f"{r.p_direction:6.2f}  {r.category} {'increase' if r.p_increase >= 0.5 else 'decrease'}")
        return "\n".join(lines)


def change_tests(t_days, y, X0, signals: dict, B: int = 499, rng=None, **engine_kw) -> ChangeTable:
    """Run several pre-specified single-column tests on one series with the same nuisance design X0.

    signals : {name: x1} or {name: (x1, extra_nuisance)}; signals with extra nuisance columns get their own
              engine (their X0 differs), the rest share one.
    Each test is the calibrated `signal_test`. No multiplicity correction is applied: pre-register the set and
    report all of them, or apply Holm across them yourself.
    """
    rng = np.random.default_rng(rng)
    X0 = np.asarray(X0, float)
    base = None
    names, res = [], []
    for name, sig in signals.items():
        if isinstance(sig, tuple) and sig[1] is None:
            sig = sig[0]
        if isinstance(sig, tuple):
            x1, extra = sig
            X0s = np.column_stack([X0, extra])
            eng = FractalEngine(t_days, y, X0s, np.asarray(x1)[:, None], **engine_kw)
        else:
            x1, X0s = sig, X0
            if base is None:
                base = FractalEngine(t_days, y, X0, np.asarray(x1)[:, None], **engine_kw)
            eng = base.with_signal(np.asarray(x1)[:, None])
        res.append(signal_test(t_days, y, X0s, x1, B=B, rng=rng, engine=eng))
        names.append(name)
    return ChangeTable(names, res)


MIN_SHARE = 0.25          # share of the record on each side of a bend in the tested records (docs/validation.md, section 20)


@dataclass
class BendTest:
    """Result of `bend_test`. Slopes are in the units of y per year; on log10 data 100 * (10 ** (10 * slope) - 1) is % per decade."""
    t0: float                # day number of the bend
    bend: SignalTest         # slope after t0 minus slope before t0
    recent: SignalTest       # slope after t0

    def summary(self, level: float = 0.95, units: str = "per year") -> str:
        """Both answers, with intervals at `level`."""
        def line(r):
            lo, hi = r.ci(level)
            return f"{r.estimate:+.4g} {units} ({100 * level:g}% CI {lo:+.4g} to {hi:+.4g}), p_boot={r.p_boot:.3f}"
        return (f"slope since the bend: {line(self.recent)}\nchange of slope at the bend: {line(self.bend)}\n"
                "describes the record only: it does not forecast")


def bend_test(t_days, y, X0, t0, B: int = 499, rng=None, min_share: float = MIN_SHARE, **engine_kw) -> BendTest:
    """A trend made of two straight lines that meet at t0: did the slope change, and what is it since t0?

    X0 : nuisance design with an intercept (season, flow terms), WITHOUT a trend column: both slopes are added here.
    t0 : date of the bend (day number, or a date if t_days counts from 1970-01-01). It must come from outside the record (an
         upgrade, a new rule) or be fixed before looking (the middle). A date chosen by looking at the record invalidates
         both p-values and intervals.
    min_share : a warning is given if t0 leaves less than this share of the record's length on either side.

    Report the slope since t0 whatever the p-value of the bend is. Going back to a straight line when the bend is not
    significant gives intervals that are much too narrow. A straight trend stays the better choice without a reason to expect a
    bend: the slope since t0 is about twice as uncertain as a straight trend (docs/validation.md, section 20).
    """
    t, X0 = np.asarray(t_days, float), np.asarray(X0, float)
    a = _as_days(t0, t)
    share = min(a - t.min(), t.max() - a) / (t.max() - t.min())
    if share <= 0:
        raise ValueError("t0 must lie inside the record")
    c = trend_column(t)
    if np.linalg.matrix_rank(np.column_stack([X0, c])) == np.linalg.matrix_rank(X0):
        raise ValueError("X0 must not contain a trend column: bend_test adds both slopes")
    if share < min_share:
        import warnings
        warnings.warn(f"t0 leaves {100 * share:.0f}% of the record on one side; bend_test was validated with at least "
                      f"{100 * min_share:g}%", stacklevel=2)
    rng = np.random.default_rng(rng)
    after = ramp_column(t, a)
    return BendTest(a, signal_test(t, y, np.column_stack([X0, c]), after, B=B, rng=rng, **engine_kw),
                    signal_test(t, y, np.column_stack([X0, c - after]), after, B=B, rng=rng, **engine_kw))


MIN_RIVERS = 19           # comparison rivers the method was tested with (docs/validation.md, section 6)
MIN_SIDE, MIN_SIDE_YEARS = 24, 3      # samples, and different years, on each side of t0 in the tested records
END_GAP_DAYS = DAYS_PER_YEAR          # how far short of the river's first and last sample a comparison may stop


@dataclass
class RiverComparison:
    """Result of `step_against_rivers`. Changes are in the units of y; on log10 data `percent` converts them."""
    change: float            # the river's step at t0 minus the comparison rivers' weighted mean step
    own_change: float        # the river's step at t0
    others_change: float     # the comparison rivers' weighted mean step
    p: float                 # share of the K + 1 rivers that stand out from the rest at least as much as this one
    phi: float               # scatter of the comparison rivers' steps relative to their bootstrap SDs (1: as expected)
    names: list              # the river first, then its comparisons
    steps: np.ndarray        # each river's step at t0
    sds: np.ndarray          # its bootstrap SD
    stand_out: np.ndarray    # |T| of each river judged against all the others
    own_test: SignalTest     # the known-date step test on the river alone
    alpha: float

    @property
    def percent(self) -> float:
        """`change` in %, for log10 data."""
        return 100.0 * (10.0 ** self.change - 1.0)

    def summary(self, log10: bool = True) -> str:
        """Plain-English result at the level `alpha` the test was run with."""
        f = (lambda b: f"{100.0 * (10.0 ** b - 1.0):+.0f}%") if log10 else (lambda b: f"{b:+.3g}")
        n = len(self.names)
        rank = int(round(self.p * n))
        verdict = ("changed more than comparable rivers did" if self.p <= self.alpha
                   else "no clear sign that it changed more than comparable rivers did")
        return (f"{self.names[0]}: {verdict} (p = {self.p:.3f}, level {self.alpha:g}; {rank} of {n} rivers stand out "
                f"at least this much).\n"
                f"  step at the date: this river {f(self.own_change)}, comparison rivers {f(self.others_change)}, "
                f"difference {f(self.change)} (no interval: see the documentation)\n"
                f"  this river alone: p = {self.own_test.p_boot:.3f}\n"
                f"  experimental; says nothing about the cause of a change")


def _against_rest(b, s):
    """(T, b_0 - c, c, phi) of the first river against the others: c is their mean weighted by 1/SD^2, phi their
    Birge ratio (not floored at 1)."""
    w = 1.0 / s[1:] ** 2
    c = float((w * b[1:]).sum() / w.sum())
    phi = float((w * (b[1:] - c) ** 2).sum() / (w.size - 1))
    return (b[0] - c) / np.sqrt(phi * (s[0] ** 2 + 1.0 / w.sum())), float(b[0] - c), c, phi


def _usable(t, a, b, t0, min_side, min_years, end_gap):
    if not t.size or t.min() > a + end_gap or t.max() < b - end_gap:
        return False
    return all(x.size >= min_side and np.unique(x // DAYS_PER_YEAR).size >= min_years for x in (t[t < t0], t[t >= t0]))


def step_against_rivers(river, others, t0, name: str = "river", alpha: float = 0.05, B: int = 199, rng=None,
                        min_rivers: int = MIN_RIVERS, min_side: int = MIN_SIDE, min_years: int = MIN_SIDE_YEARS,
                        end_gap: float = END_GAP_DAYS) -> RiverComparison:
    """Experimental. Did this river change more at the known date t0 than comparable rivers did?

    river : (t_days, y) or (t_days, y, flow columns), e.g. `flow_features(...)["flow"]` of that river.
    others : {name: the same kind of tuple}, the comparison rivers: same constituent and scale, not affected by what
        happened at t0, chosen without looking at their values after t0.
    alpha : level of the verdict. The smallest possible p is 1 / (number of comparisons + 1), so alpha needs at least
        1 / alpha - 1 comparisons.
    B : bootstrap replicates behind each river's SD.
    min_rivers : fewest comparisons accepted. The method was tested with 19 only.
    min_side, min_years, end_gap : what each record needs (as in the test): samples and different years on each side
        of t0, and samples reaching within end_gap days of the river's first and last one.

    Each record is cut to the river's years. Its step at t0 is the `signal_test` coefficient of `step_column`, with
    intercept, linear trend, two annual harmonics and the flow columns in X0; its SD is that of the bootstrap
    replicates. The river's step is compared with the weighted mean of the others, in units of their real scatter.
    Each river takes the river's role in turn, and p is the share that stands out at least as much.

    The null is "changed no more than comparable rivers do", not "no change". Its level rests on the river being
    like its comparisons. In simulation (5% expected) it rejected 15.8% when the comparisons shared weather that the
    river did not have, and 7.5% for a river sampled quarterly against monthly ones. Comparison rivers that also
    improved hide a real change. No interval is given: the version that would give one failed its test.
    docs/validation.md, section 6.
    """
    others = dict(others)
    K = len(others)
    need = int(np.ceil(1.0 / alpha - 1.0 - 1e-9))
    if K < max(min_rivers, need, 2):
        raise ValueError(f"{K} comparison rivers; at least {max(min_rivers, need, 2)} are needed (min_rivers = "
                         f"{min_rivers}; level {alpha:g} needs {need})")
    records = {name: river, **others}
    if len(records) != K + 1:
        raise ValueError(f"a comparison river has the same name as the river itself: {name!r}")
    first, last = float(np.min(river[0])), float(np.max(river[0]))
    day0 = _as_days(t0, None)
    cut, bad = [], []
    for nm, rec in records.items():
        t, y = np.asarray(rec[0], float), np.asarray(rec[1], float)
        m = (t >= first) & (t <= last)
        F = None if len(rec) < 3 or rec[2] is None else np.asarray(rec[2], float).reshape(t.size, -1)[m]
        cut.append((t[m], y[m], F))
        if not _usable(t[m], first, last, day0, min_side, min_years, end_gap):
            bad.append(nm)
    if bad:
        raise ValueError(f"too few samples around t0, or too short a record within the river's years: {bad}")
    rng = np.random.default_rng(rng)
    tests = []
    for t, y, F in cut:
        X0 = np.column_stack([np.ones(t.size), trend_column(t), harmonics(t, 2)] + ([] if F is None else [F]))
        tests.append(signal_test(t, y, X0, step_column(t, day0), B=B, rng=rng))
    b = np.array([r.estimate for r in tests])
    s = np.array([np.std(r.t_null * r.se_null, ddof=1) for r in tests])
    order = [[j] + [k for k in range(K + 1) if k != j] for j in range(K + 1)]
    T = np.array([abs(_against_rest(b[o], s[o])[0]) for o in order])
    _, d, c, phi = _against_rest(b, s)
    return RiverComparison(change=d, own_change=float(b[0]), others_change=c, p=float(np.mean(T >= T[0] * (1 - 1e-12))),
                           phi=phi, names=list(records), steps=b, sds=s, stand_out=T, own_test=tests[0], alpha=alpha)
