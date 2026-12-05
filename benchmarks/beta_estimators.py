"""Non-FGTA estimators of the spectral exponent beta for irregular series (Amendment A12).

These are the comparison methods for the beta-recovery study:

* `lomb_scargle_slope`: log-log slope of the generalised (floating-mean) Lomb-Scargle periodogram.
  On irregularly sampled red noise this is known to be biased toward smaller beta by spectral
  leakage and aliasing (Kirchner 2005, Phys. Rev. E 71, 066110), so it is expected to under-estimate.
* `haar_fluctuation_slope`: Haar fluctuation analysis (Lovejoy & Schertzer 2012). The fluctuation at
  scale Delta is the mean of the second half of a window minus the mean of the first half.
  Its RMS scales as Delta^H with beta = 1 + 2H for -1 < H < 1. Window starts are spaced uniformly
  in TIME, so a sampling burst is not over-weighted.

Both work on deseasonalised data (`deseasonalize`). FGTA's own estimate is
`fgta_stage1.scaling.fit_scaling`.
"""

from __future__ import annotations

import numpy as np


def deseasonalize(t: np.ndarray, y: np.ndarray, harmonics: int = 2, period: float = 365.25) -> np.ndarray:
    """OLS residuals from [1, cos(2 pi k t / P), sin(2 pi k t / P)], k = 1..harmonics."""
    t = np.asarray(t, dtype=np.float64)
    cols = [np.ones_like(t)]
    for k in range(1, harmonics + 1):
        cols += [np.cos(2 * np.pi * k * t / period), np.sin(2 * np.pi * k * t / period)]
    X = np.column_stack(cols)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    return y - X @ coef


def ls_periodogram(t: np.ndarray, y: np.ndarray, freqs: np.ndarray) -> np.ndarray:
    """Generalised Lomb-Scargle power: reduction in RSS from fitting [1, cos, sin] at each frequency."""
    t = np.asarray(t, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64) - np.mean(y)
    rss0 = float(y @ y)
    p = np.empty(freqs.size, dtype=np.float64)
    for i, f in enumerate(freqs):
        w = 2.0 * np.pi * f * t
        X = np.column_stack([np.ones_like(t), np.cos(w), np.sin(w)])
        coef, res, *_ = np.linalg.lstsq(X, y, rcond=None)
        rss1 = float(res[0]) if res.size else float(np.sum((y - X @ coef) ** 2))
        p[i] = (rss0 - rss1) / t.size
    return p


def lomb_scargle_slope(
    t: np.ndarray,
    y: np.ndarray,
    f_lo: float | None = None,
    f_hi: float | None = None,
    n_freq: int = 120,
) -> dict[str, float]:
    """beta_hat = -slope of log P(f) on log f over [f_lo, f_hi] (cycles/day).

    Defaults: f_lo = 2 / span, f_hi = 1 / (2 x median sampling interval) (the pseudo-Nyquist).
    Frequencies near the annual cycle and its first harmonic are excluded (residual seasonality).
    """
    t = np.asarray(t, dtype=np.float64)
    span = float(t.max() - t.min())
    med = float(np.median(np.diff(np.sort(t))))
    f_lo = 2.0 / span if f_lo is None else f_lo
    f_hi = 0.5 / med if f_hi is None else f_hi
    freqs = np.logspace(np.log10(f_lo), np.log10(f_hi), n_freq)
    keep = np.ones(freqs.size, dtype=bool)
    for k in (1, 2):
        keep &= np.abs(np.log(freqs * 365.25 / k)) > 0.15
    freqs = freqs[keep]
    p = ls_periodogram(t, y, freqs)
    ok = p > 0
    slope, _ = np.polyfit(np.log(freqs[ok]), np.log(p[ok]), 1)
    return {"beta_hat": float(-slope), "f_lo": f_lo, "f_hi": f_hi}


def haar_fluctuations(
    t: np.ndarray, y: np.ndarray, lags: np.ndarray, starts_per_lag: int = 4
) -> tuple[np.ndarray, np.ndarray]:
    """RMS Haar fluctuation at each lag; windows start every lag / starts_per_lag days."""
    order = np.argsort(t)
    ts = np.asarray(t, dtype=np.float64)[order]
    ys = np.asarray(y, dtype=np.float64)[order]
    csum = np.concatenate([[0.0], np.cumsum(ys)])
    rms = np.full(lags.size, np.nan)
    nwin = np.zeros(lags.size, dtype=np.int64)
    for i, L in enumerate(lags):
        starts = np.arange(ts[0], ts[-1] - L, L / starts_per_lag)
        if starts.size == 0:
            continue
        a = np.searchsorted(ts, starts, side="left")
        b = np.searchsorted(ts, starts + 0.5 * L, side="left")
        c = np.searchsorted(ts, starts + L, side="left")
        n1, n2 = b - a, c - b
        ok = (n1 > 0) & (n2 > 0)
        if np.sum(ok) < 3:
            continue
        m1 = (csum[b[ok]] - csum[a[ok]]) / n1[ok]
        m2 = (csum[c[ok]] - csum[b[ok]]) / n2[ok]
        rms[i] = float(np.sqrt(np.mean((m2 - m1) ** 2)))
        nwin[i] = int(np.sum(ok))
    return rms, nwin


def haar_fluctuation_slope(
    t: np.ndarray,
    y: np.ndarray,
    lag_min: float | None = None,
    lag_max: float | None = None,
    n_lags: int = 20,
) -> dict[str, float]:
    """beta_hat = 1 + 2 H, where H is the log-log slope of the RMS Haar fluctuation vs lag.

    Defaults: lag_min = 4 x median sampling interval, lag_max = span / 4.
    """
    t = np.asarray(t, dtype=np.float64)
    span = float(t.max() - t.min())
    med = float(np.median(np.diff(np.sort(t))))
    lag_min = 4.0 * med if lag_min is None else lag_min
    lag_max = span / 4.0 if lag_max is None else lag_max
    lags = np.logspace(np.log10(lag_min), np.log10(lag_max), n_lags)
    rms, _ = haar_fluctuations(t, y, lags)
    ok = np.isfinite(rms) & (rms > 0)
    H, _ = np.polyfit(np.log(lags[ok]), np.log(rms[ok]), 1)
    return {"beta_hat": float(1.0 + 2.0 * H), "H": float(H), "lag_min": lag_min, "lag_max": lag_max}


def _fgn_acov(n: int, hurst: float) -> np.ndarray:
    k = np.arange(n, dtype=np.float64)
    return 0.5 * (np.abs(k + 1) ** (2 * hurst) - 2 * k ** (2 * hurst) + np.abs(k - 1) ** (2 * hurst))


def fgn_exact_ml_beta(y: np.ndarray, beta_above_one: bool) -> float:
    """Oracle beta: exact Gaussian ML for pure fGn (beta < 1) or fBm (beta > 1, via increments).

    Regular sampling only; unknown mean and scale profiled out; no seasonality, nugget or trend.
    It knows the true model family, so its spread is the information floor for the record length:
    no estimator that must also learn the seasonal cycle and a white-noise share can beat it.
    """
    from scipy import linalg, optimize

    x = np.diff(np.asarray(y, dtype=np.float64)) if beta_above_one else np.asarray(y, dtype=np.float64)
    n = x.size
    one = np.ones(n)

    def nll(h: float) -> float:
        c = linalg.cho_factor(linalg.toeplitz(_fgn_acov(n, h)))
        w = linalg.cho_solve(c, one)
        r = x - (w @ x) / (w @ one)
        s2 = r @ linalg.cho_solve(c, r) / n
        return 0.5 * (n * np.log(s2) + 2.0 * np.sum(np.log(np.diag(c[0]))))

    h = optimize.minimize_scalar(nll, bounds=(0.01, 0.99), method="bounded").x
    return float(2.0 * h + 1.0) if beta_above_one else float(2.0 * h - 1.0)
