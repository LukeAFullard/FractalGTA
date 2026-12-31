"""Daily flow split into timescale bands (events, within a season, seasonal to annual, wet and dry years), as used by
bands_vs_memory.py and ../usgs/bands_vs_memory_real.py.

This was part of the package as `fw.flow_timescales` and `fw.band_flows` while it was under review. It was removed
because the bands showed nothing on real rivers that the package's flow model misses (BANDS_VS_MEMORY_PROTOCOL.md,
Result).
"""
from __future__ import annotations

import numpy as np

from fgta_wq.design import harmonics

BANDS_DEFAULT = (("events", 2, 30), ("within season", 30, 120), ("seasonal to annual", 120, 548),
                 ("wet and dry years", 548, 1826))          # (name, shortest period, longest period) in days
LEAD_DAYS_DEFAULT = 1461     # daily flow needed before the first sample (4 years), as validated
MIN_COVER_DEFAULT = 0.99     # share of the window's days with positive flow; the rest is interpolated (log scale)
N_HARM_FLOW = 2              # seasonal harmonics removed from log flow before splitting it into bands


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
