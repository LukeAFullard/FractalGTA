"""Alias-exact daily-bandlimited 1/f^beta covariance on exact irregular lags.

The covariance of a daily-resolution process with spectrum S(f) = f^-beta on
f in [1/M, 0.5] day^-1 is tabulated once by inverse FFT on an M-day grid and
looked up at the exact integer-day separation of every sample pair. Point
sampling of a continuous river therefore aliases exactly as in the model; no
spectral estimator or interpolation is involved.

M (the "outer scale", default 65,536 d ~ 179 yr) sets the lowest modelled
frequency. For beta < 1 it is irrelevant; for beta >= 1 it is a modelling
assumption about how far the power law extends below the record length, and it
matters for how much apparent trend persistence can produce.
"""

from __future__ import annotations

import numpy as np

M_DEFAULT = 65536
BETA_GRID_DEFAULT = np.round(np.arange(-0.2, 2.0001, 0.05), 3)

_CACHE: dict[tuple[float, int], np.ndarray] = {}


def acf_row(beta: float, M: int = M_DEFAULT) -> np.ndarray:
    """Autocovariance R(lag) for lag = 0..M-1 days (unnormalised, circular)."""
    key = (float(np.round(beta, 6)), int(M))
    if key not in _CACHE:
        f = np.fft.rfftfreq(M, d=1.0)
        S = np.zeros_like(f)
        S[1:] = f[1:] ** (-beta)
        _CACHE[key] = np.fft.irfft(S, n=M)
    return _CACHE[key]


def acf_row_band(beta: float, f_max: float, M: int = M_DEFAULT) -> np.ndarray:
    """Autocovariance of the low-frequency band f <= f_max (day^-1) of the same process.
    acf_row(beta) - acf_row_band(beta, f_max) is the covariance of the complementary high band."""
    key = (float(np.round(beta, 6)), int(M), float(f_max))
    if key not in _CACHE:
        f = np.fft.rfftfreq(M, d=1.0)
        S = np.zeros_like(f)
        sel = (f > 0) & (f <= f_max)
        S[sel] = f[sel] ** (-beta)
        _CACHE[key] = np.fft.irfft(S, n=M)
    return _CACHE[key]


def lag_matrix(t_days: np.ndarray, t2_days: np.ndarray | None = None) -> np.ndarray:
    """Integer-day absolute separations."""
    t_days = np.asarray(t_days, dtype=float)
    t2 = t_days if t2_days is None else np.asarray(t2_days, dtype=float)
    return np.rint(np.abs(t_days[:, None] - t2[None, :])).astype(np.int64)


def cov_matrix(beta: float, lags: np.ndarray, M: int = M_DEFAULT) -> np.ndarray:
    if lags.max() >= M // 2:
        raise ValueError(f"Record span {lags.max()} d exceeds half the outer scale M={M}; increase M.")
    return acf_row(beta, M)[lags]


def simulate_daily(beta: float, n_days: int, rng: np.random.Generator, M: int = M_DEFAULT) -> np.ndarray:
    """Draw a daily series with exactly the model covariance (window of a circular realisation).

    Returned on the model's own scale (not standardised), so that sampled values have
    covariance acf_row(beta)[lag] up to a common constant.
    """
    f = np.fft.rfftfreq(M, d=1.0)
    S = np.zeros_like(f)
    S[1:] = f[1:] ** (-beta)
    z = (rng.standard_normal(f.size) + 1j * rng.standard_normal(f.size)) * np.sqrt(S / 2.0)
    z[0] = 0.0
    x = np.fft.irfft(z, n=M) * np.sqrt(M)
    start = int(rng.integers(0, M - n_days))
    return x[start : start + n_days]


# ----------------------------------------------------------------------------- non-power-law noise shapes
def acf_row_spectrum(kind: str, params: tuple, M: int = M_DEFAULT) -> np.ndarray:
    """Autocovariance row (lag 0..M-1 days) of a daily process with a named spectral shape.

    kind="bpl"  broken power law: f^-b_hi above the break f_b, steeper or flatter f^-b_lo below it,
                params = (b_lo, b_hi, break_period_days). A 'bilinear' log-log spectrum.
    kind="ou2"  two Ornstein-Uhlenbeck storages, params = (tau_fast_days, tau_slow_days, fast_variance_share).
    """
    key = (kind, tuple(float(p) for p in params), int(M))
    if key not in _CACHE:
        f = np.fft.rfftfreq(M, d=1.0)
        S = np.zeros_like(f)
        g = f[1:]
        if kind == "bpl":
            b_lo, b_hi, per = params
            fb = 1.0 / per
            S[1:] = np.where(g >= fb, g ** (-b_hi), fb ** (-b_hi) * (g / fb) ** (-b_lo))
        elif kind == "ou2":
            t1, t2, a = params
            ou = lambda tau: 2.0 * tau / (1.0 + (2.0 * np.pi * g * tau) ** 2)
            S[1:] = a * ou(t1) + (1.0 - a) * ou(t2)
        else:
            raise ValueError(f"unknown spectral shape {kind!r}")
        _CACHE[key] = np.fft.irfft(S, n=M)
    return _CACHE[key]


# Shapes added to the power-law grid by noise="twoslope", for dense (daily or sub-daily) records. At daily resolution
# the spectrum of stream concentration is often bilinear on a log-log plot: steep (f^-1.5 to f^-3, storm recessions,
# as for discharge) at periods shorter than days to months, and close to 1/f beyond (Kirchner and Neal 2013; Aubert
# et al. 2014). One power law fitted to such a record is set by the many short periods and overstates long-period
# variance. The family is fixed: short-period exponents 1.5-3, long-period exponents 0-2 in steps of 0.25 (the slope
# the trend's uncertainty depends on most; it includes steeper-than-1/f, so the family can still represent
# long-period steepening), breaks from 3 days to a year. 238 shapes.
TWO_SLOPE_SHAPES = [("bpl", (b_lo, b_hi, float(per))) for b_hi in (1.5, 2.0, 2.5, 3.0)
                    for b_lo in np.round(np.arange(0.0, 2.001, 0.25), 2).tolist() if b_lo != b_hi  # equal: a power law
                    for per in (3, 7, 14, 30, 60, 120, 365)]
# The engine evaluates the family one shape at a time and keeps the shapes holding all but this share of the
# posterior weight, at most this many (heaviest first).
TWO_SLOPE_KEEP = (0.001, 40)

# Shapes added to the power-law grid by noise="robust": spectra a single 1/f^beta cannot follow over a 10-30 yr record.
# Low-frequency steepening (more multi-year power than the power law fitted at shorter scales implies) is the
# direction that inflates false trends, so most shapes steepen below the break.
ROBUST_SHAPES = (
    [("bpl", (b_lo, b_hi, per)) for b_lo, b_hi in [(1.5, 0.5), (2.0, 0.5), (2.0, 1.0), (1.5, 0.0)]
     for per in (365.25, 4 * 365.25, 10 * 365.25)]
    + [("ou2", (t1, t2, a)) for t1 in (30.0, 100.0) for t2 in (1000.0, 3000.0, 10000.0) for a in (0.3, 0.6)]
)
