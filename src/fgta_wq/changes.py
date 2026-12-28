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
cq_drift(t, logq)                  logQ x (t - mean)/yr: gradual change of the concentration-discharge slope
cq_step(t, logq, t0)               logQ x step(t0) with step(t0) returned as a nuisance column: C-Q slope change at t0

Pre-specify. Choosing t0 (or the driver) after looking at the same data invalidates the p-value; use an
unknown-date scan (`step_scan`) for that question instead. Report every test that was planned, not only the
significant ones.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .design import DAYS_PER_YEAR, ewma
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
