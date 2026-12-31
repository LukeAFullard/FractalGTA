"""Flow coupling by timescale: how strongly concentration follows the part of flow that varies on each of a few
timescale bands (events, within a season, seasonal to annual, wet and dry years), with a persistence-aware p-value per
band. A complement to `flow_memory`, which fits an exponential-store response; this assumes no response shape.

Validated in validation/simulation/FLOW_TIMESCALES_PROTOCOL.md (simulation, including the steepening noise of
validation section 12, and placebo US flows on the LAWA North Island records), with the default bands, design,
lead-in and B. Other bands or designs are allowed but were not tested.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .design import harmonics, trend_column
from .trend import signal_test

BANDS_DEFAULT = (("events", 2, 30), ("within season", 30, 120), ("seasonal to annual", 120, 548),
                 ("wet and dry years", 548, 1826))          # (name, shortest period, longest period) in days
LEAD_DAYS_DEFAULT = 1461     # daily flow needed before the first sample (4 years), as validated
MIN_COVER_DEFAULT = 0.99     # share of the window's days with positive flow; the rest is interpolated (log scale)
N_HARM_FLOW = 2              # seasonal harmonics removed from log flow before splitting it into bands


@dataclass
class FlowTimescales:
    bands: tuple                     # (name, shortest period, longest period) in days
    coef: np.ndarray                 # change in y per SD of the band's flow (on the sample days)
    se: np.ndarray
    p_value: np.ndarray              # persistence-aware bootstrap p-value of each coefficient (signal_test, B)
    alpha: float                     # level of `significant`
    B: int
    log10: bool                      # y is log10 concentration: coefficients also reported as % change per SD
    tests: list = field(default=None, repr=False)   # the SignalTest of each band

    @property
    def significant(self):
        return self.p_value <= self.alpha

    @property
    def pct_per_sd(self):
        return 100.0 * (10.0 ** self.coef - 1.0) if self.log10 else None

    def summary(self) -> str:
        unit = "% change per SD of band flow" if self.log10 else "change in y per SD of band flow"
        lines = [f"Flow coupling by timescale (B = {self.B}; significant at p <= {self.alpha:g})",
                 f"{'band':20s} {'periods (days)':>15s} {unit:>32s} {'p':>7s}"]
        for i, (nm, lo, hi) in enumerate(self.bands):
            v = self.pct_per_sd[i] if self.log10 else self.coef[i]
            lines.append(f"{nm:20s} {f'{lo:g}-{hi:g}':>15s} {v:32.2f} {self.p_value[i]:7.3f}"
                         + ("  *" if self.significant[i] else ""))
        return "\n".join(lines)


def _anomaly_fft(q, day0):
    N = q.size
    d = np.arange(N, dtype=float) + day0
    H = np.column_stack([np.ones(N), harmonics(d, N_HARM_FLOW)])
    lq = np.log(q)
    a = lq - H @ np.linalg.lstsq(H, lq, rcond=None)[0]
    return np.fft.rfft(a), np.fft.rfftfreq(N), N


def band_flows(t_days, q_day, q, bands=BANDS_DEFAULT, lead_days: int = LEAD_DAYS_DEFAULT,
               min_cover: float = MIN_COVER_DEFAULT):
    """The band series of log flow read on the sample days, each standardised to mean 0 and SD 1 there (n x bands).

    Log flow, minus two seasonal harmonics, over the daily window from `lead_days` before the first sample to the last
    sample, is split into bands by keeping only the Fourier frequencies whose period lies in each band (the last band
    includes its longest period). Days without positive flow are filled by linear interpolation of log flow; fewer
    than `min_cover` of the window's days with positive flow raises an error.
    """
    t = np.asarray(t_days, float).astype(int)
    qd = np.asarray(q_day).astype(int)
    qv = np.asarray(q, float)
    day0, day1 = int(t.min()) - int(lead_days), int(t.max())
    keep = (qd >= day0) & (qd <= day1) & np.isfinite(qv) & (qv > 0)
    days = np.arange(day0, day1 + 1)
    if np.unique(qd[keep]).size < min_cover * days.size:
        raise ValueError(f"daily flow covers less than {min_cover:.0%} of the days from {lead_days} days before the "
                         "first sample to the last sample")
    uq, inv = np.unique(qd[keep], return_inverse=True)
    lq = np.bincount(inv, np.log(qv[keep])) / np.bincount(inv)
    A, f, N = _anomaly_fft(np.exp(np.interp(days, uq, lq)), day0)
    per = np.full(f.size, np.inf)
    per[1:] = 1.0 / f[1:]
    pos = t - day0
    out = []
    for j, (_, lo, hi) in enumerate(bands):
        m = (per >= lo) & ((per <= hi) if j == len(bands) - 1 else (per < hi))
        if not m.any():
            raise ValueError(f"band {lo}-{hi} days holds no Fourier frequency of a {N}-day window")
        x = np.fft.irfft(np.where(m, A, 0.0), n=N)[pos]
        out.append((x - x.mean()) / x.std())
    return np.column_stack(out)


def flow_timescales(t_days, y, q_day, q, X0=None, bands=BANDS_DEFAULT, B: int = 199, rng=None, log10: bool = True,
                    alpha: float = 0.05, lead_days: int = LEAD_DAYS_DEFAULT,
                    min_cover: float = MIN_COVER_DEFAULT, **engine_kw) -> FlowTimescales:
    """At which timescales does concentration follow flow?

    t_days, y : sample days and (log10) concentration. q_day, q : the daily flow record (integer days, values),
        starting at least `lead_days` before the first sample.
    X0 : base design; default intercept + trend + two seasonal harmonics (as validated).
    bands : (name, shortest period, longest period) in days; the default four bands were validated, others were not.
    B : bootstrap replicates of each band's test (signal_test, null "h1").
    alpha : level of `significant`.

    All bands enter the regression together; each band's coefficient is tested by `signal_test` with the other bands
    in the nuisance design. No interval is offered: none was validated.
    """
    t = np.asarray(t_days, float)
    y = np.asarray(y, float)
    F = band_flows(t, q_day, q, bands, lead_days, min_cover)
    if X0 is None:
        X0 = np.column_stack([np.ones(t.size), trend_column(t), harmonics(t, 2)])
    rng = np.random.default_rng(rng)
    tests = []
    for j in range(F.shape[1]):
        Xj = np.column_stack([X0, np.delete(F, j, axis=1)])
        tests.append(signal_test(t, y, Xj, F[:, j], B=B, rng=rng, **engine_kw))
    return FlowTimescales(tuple(bands), np.array([r.estimate for r in tests]), np.array([r.se for r in tests]),
                          np.array([r.p_boot for r in tests]), alpha, B, log10, tests)
