"""Neutral data-generating processes and sampling masks for the Stage 1 benchmark (plan section 3.3).

Three generator families, none of which is the FGTA Box-Cox variogram:

1. `spectral_synthesis`: Gaussian process with an arbitrary power spectral density, synthesised by FFT
   on an extended regular grid (default 10 x the record span) and sliced to an interior window.
   This avoids circular periodicity and low-frequency loss (calibration DGP 1). The grid spacing
   `dt` is the high-frequency cutoff and must be recorded (Amendment A3).
2. `fractional_gaussian`: exact fractional Gaussian noise (beta < 1) or fractional Brownian
   motion (1 < beta < 3) by Davies-Harte circulant embedding on a regular grid with spacing `dt`
   (calibration DGP 2). Degenerate at beta = 1.
3. `ou_superposition`: exact simulation, directly at irregular times, of a sum of
   Ornstein-Uhlenbeck processes with log-spaced rates. Weights v(lambda) ~ lambda^(1 - beta) give
   S(omega) ~ omega^(-beta) across the rate band for 0 < beta < 2, including beta = 1 (the second
   neutral generator at beta = 1). Piecewise weights give a broken power law (Amendment A13).

All generators accept a power-law or broken-power-law spectrum so that scale-dependent beta can be
studied (Amendment A13). Times are in days; frequencies in cycles per day.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from fgta_stage1.scaling import ou_mixture_rates, ou_mixture_weights

SPAN_DAYS = 4530.0  # ~12.4 years, matching the Stage 0 burst mask


# --------------------------------------------------------------------------------------------
# Sampling masks (plan section 3.3: four core masks)
# --------------------------------------------------------------------------------------------

def mask_regular_monthly(n: int = 150) -> np.ndarray:
    """Regular monthly sampling (365.25 / 12 days), n samples."""
    return np.arange(n, dtype=np.float64) * (365.25 / 12.0)


def mask_jittered_monthly_gaps(
    n_months: int = 150, jitter_days: float = 7.0, n_gaps: int = 3, rng: np.random.Generator | None = None
) -> np.ndarray:
    """Monthly sampling with +-jitter and several multi-month gaps (3-8 months each)."""
    rng = np.random.default_rng() if rng is None else rng
    base = np.arange(n_months, dtype=np.float64) * (365.25 / 12.0)
    t = base + rng.uniform(-jitter_days, jitter_days, size=n_months)
    keep = np.ones(n_months, dtype=bool)
    for _ in range(n_gaps):
        length = int(rng.integers(3, 9))
        start = int(rng.integers(5, n_months - length - 5))
        keep[start : start + length] = False
    t = np.sort(t[keep])
    return t - t[0]


def mask_cadence_switch(span_days: float = SPAN_DAYS, switch_frac: float = 0.5) -> np.ndarray:
    """Quarterly sampling for the first part of the record, monthly afterwards."""
    month = 365.25 / 12.0
    t_switch = switch_frac * span_days
    quarterly = np.arange(0.0, t_switch, 3.0 * month)
    monthly = np.arange(quarterly[-1] + month, span_days, month)
    return np.concatenate([quarterly, monthly])


def mask_monthly_burst(
    span_days: float = SPAN_DAYS,
    burst_start: float = 2000.0,
    burst_days: float = 365.0,
    burst_step_hours: float = 7.0,
) -> np.ndarray:
    """Monthly record plus a one-year high-frequency burst (default 7-hourly, as at Plynlimon)."""
    monthly = np.arange(0.0, span_days, 30.0)
    burst = np.arange(burst_start, burst_start + burst_days, burst_step_hours / 24.0)
    return np.unique(np.concatenate([monthly, burst]))


MASKS: dict[str, Callable[..., np.ndarray]] = {
    "monthly": mask_regular_monthly,
    "jittered_gaps": mask_jittered_monthly_gaps,
    "cadence_switch": mask_cadence_switch,
    "burst": mask_monthly_burst,
    "burst_daily": lambda **kw: mask_monthly_burst(burst_step_hours=24.0, **kw),
}


def make_mask(name: str, rng: np.random.Generator | None = None, **kwargs) -> np.ndarray:
    """Build a named mask: 'monthly' (N=150), 'jittered_gaps', 'cadence_switch',
    'burst' (7-hourly burst, N~1400; slow) or 'burst_daily' (daily burst, N~515)."""
    if name not in MASKS:
        raise ValueError(f"Unknown mask '{name}'; choose from {tuple(MASKS)}")
    if name == "jittered_gaps":
        return MASKS[name](rng=rng, **kwargs)
    return MASKS[name](**kwargs)


# --------------------------------------------------------------------------------------------
# Spectra
# --------------------------------------------------------------------------------------------

def power_law_psd(beta: float) -> Callable[[np.ndarray], np.ndarray]:
    """S(f) = f^-beta (unnormalised)."""
    return lambda f: np.power(f, -float(beta))


def broken_power_law_psd(beta_hi: float, beta_lo: float, f_c: float) -> Callable[[np.ndarray], np.ndarray]:
    """Continuous broken power law: slope beta_hi above f_c (short time scales) and beta_lo below.

    beta_lo < beta_hi means the spectrum flattens at low frequency (loss of persistence at long
    time scales, e.g. below 1/yr). beta_lo > beta_hi means it steepens (extra low-frequency power).
    """
    b_hi, b_lo, fc = float(beta_hi), float(beta_lo), float(f_c)

    def psd(f: np.ndarray) -> np.ndarray:
        x = np.asarray(f, dtype=np.float64) / fc
        return np.where(x >= 1.0, np.power(x, -b_hi), np.power(x, -b_lo))

    return psd


# --------------------------------------------------------------------------------------------
# Generator 1: extended-domain spectral synthesis
# --------------------------------------------------------------------------------------------

def spectral_synthesis(
    times: np.ndarray,
    psd: Callable[[np.ndarray], np.ndarray],
    dt: float = 1.0 / 24.0,
    extend: float = 10.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Sample a stationary Gaussian process with spectrum `psd` at `times` (days).

    The process is synthesised on a regular grid of spacing `dt` covering `extend` x the record
    span, and an interior window is sampled at the nearest grid points. Frequencies below
    1 / (extend * span) are absent and the grid Nyquist 1 / (2 dt) is the high-frequency cutoff.
    Complex Gaussian Fourier coefficients (random amplitude and phase) make the output exactly
    Gaussian. Output is scaled to unit sample SD.
    """
    rng = np.random.default_rng() if rng is None else rng
    t = np.asarray(times, dtype=np.float64)
    t_rel = t - t.min()
    n_win = int(np.ceil(t_rel.max() / dt)) + 1
    n = int(np.ceil(extend * n_win))
    n += n % 2
    f = np.fft.rfftfreq(n, d=dt)
    coef = np.zeros(f.size, dtype=np.complex128)
    s = psd(f[1:])
    coef[1:] = np.sqrt(0.5 * s) * (rng.normal(size=f.size - 1) + 1j * rng.normal(size=f.size - 1))
    coef[-1] = coef[-1].real  # Nyquist term must be real for even n
    x = np.fft.irfft(coef, n=n)
    offset = (n - n_win) // 2
    idx = offset + np.rint(t_rel / dt).astype(np.int64)
    y = x[idx]
    return y / np.std(y)


# --------------------------------------------------------------------------------------------
# Generator 2: exact fGn / fBm (Davies-Harte)
# --------------------------------------------------------------------------------------------

def fgn_davies_harte(n: int, hurst: float, rng: np.random.Generator | None = None) -> np.ndarray:
    """Exact unit-variance fractional Gaussian noise of length n (Davies & Harte 1987)."""
    if not (0.0 < hurst < 1.0):
        raise ValueError("hurst must lie in (0, 1)")
    rng = np.random.default_rng() if rng is None else rng
    k = np.arange(n + 1, dtype=np.float64)
    h2 = 2.0 * hurst
    r = 0.5 * (np.abs(k + 1) ** h2 - 2.0 * k ** h2 + np.abs(k - 1) ** h2)
    row = np.concatenate([r, r[-2:0:-1]])  # length 2n circulant first row
    m = row.size
    lam = np.fft.fft(row).real
    if lam.min() < -1e-8 * lam.max():
        raise RuntimeError("Circulant embedding is not non-negative definite")
    lam = np.clip(lam, 0.0, None)
    w = np.sqrt(lam / m) * (rng.normal(size=m) + 1j * rng.normal(size=m))
    x = np.fft.fft(w)
    return x.real[:n]


def fractional_gaussian(
    times: np.ndarray,
    beta: float,
    dt: float = 1.0 / 24.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """fGn (0 < beta < 1, H = (beta + 1) / 2) or fBm (1 < beta < 3, H = (beta - 1) / 2) at `times`.

    Generated exactly on a regular grid of spacing `dt` (the high-frequency cutoff for fGn, A3) and
    sampled at the nearest grid points. Output is scaled to unit sample SD.
    """
    if abs(beta - 1.0) < 1e-9:
        raise ValueError("fGn/fBm are degenerate at beta = 1; use ou_superposition instead")
    t = np.asarray(times, dtype=np.float64)
    t_rel = t - t.min()
    n = int(np.ceil(t_rel.max() / dt)) + 1
    if beta < 1.0:
        x = fgn_davies_harte(n, (beta + 1.0) / 2.0, rng=rng)
    elif beta < 3.0:
        x = np.cumsum(fgn_davies_harte(n, (beta - 1.0) / 2.0, rng=rng))
    else:
        raise ValueError("beta must lie in (0, 3)")
    y = x[np.rint(t_rel / dt).astype(np.int64)]
    return y / np.std(y)


# --------------------------------------------------------------------------------------------
# Generator 3: exact OU superposition at irregular times
# --------------------------------------------------------------------------------------------

def ou_superposition(
    times: np.ndarray,
    beta_hi: float,
    beta_lo: float | None = None,
    tau_c: float | None = None,
    lam_min: float | None = None,
    lam_max: float = 2.0 * np.pi * 24.0,
    per_decade: int = 8,
    rng: np.random.Generator | None = None,
    normalize: bool = True,
) -> np.ndarray:
    """Exact sample of sum_k OU_k(t) at arbitrary (irregular) times.

    Rates lambda_k are log-spaced from `lam_min` (default 2 pi / (100 x span)) to `lam_max`
    (default 2 pi / 1 hour), with variances v_k from `fgta_stage1.scaling.ou_mixture_weights`:
    a pure power law (beta_lo None) or a broken power law with break at time scale `tau_c` days.
    The local spectral slope cannot exceed 2 (each OU is omega^-2 at high frequency), so use
    0 < beta < 2. Output is scaled to unit sample SD unless `normalize=False`, in which case its
    covariance is exactly sum_k v_k exp(-lambda_k |t - t'|) (known oracle). Input order is preserved.
    """
    rng = np.random.default_rng() if rng is None else rng
    t = np.asarray(times, dtype=np.float64)
    order = np.argsort(t)
    ts = t[order]
    span = float(ts[-1] - ts[0])
    if lam_min is None:
        lam_min = 2.0 * np.pi / (100.0 * span)
    lam = ou_mixture_rates(lam_min, lam_max, per_decade)
    v = ou_mixture_weights(lam, beta_hi, beta_lo, tau_c)
    x = rng.normal(size=lam.size) * np.sqrt(v)
    out = np.empty(ts.size, dtype=np.float64)
    out[0] = x.sum()
    for i in range(1, ts.size):
        a = np.exp(-lam * (ts[i] - ts[i - 1]))
        x = a * x + np.sqrt(v * (1.0 - a * a)) * rng.normal(size=lam.size)
        out[i] = x.sum()
    y = np.empty_like(out)
    y[order] = out
    return y / np.std(y) if normalize else y


def generate(
    dgp: str,
    times: np.ndarray,
    beta: float,
    rng: np.random.Generator | None = None,
    beta_lo: float | None = None,
    tau_c: float | None = None,
    dt: float = 1.0 / 24.0,
) -> np.ndarray:
    """Dispatch: dgp in {'spectral', 'fgn_fbm', 'ou'}; optional broken spectrum via beta_lo, tau_c."""
    if dgp == "spectral":
        psd = (
            power_law_psd(beta)
            if beta_lo is None
            else broken_power_law_psd(beta, beta_lo, 1.0 / float(tau_c))
        )
        return spectral_synthesis(times, psd, dt=dt, rng=rng)
    if dgp == "fgn_fbm":
        if beta_lo is not None:
            raise ValueError("fgn_fbm has no broken-spectrum variant")
        return fractional_gaussian(times, beta, dt=dt, rng=rng)
    if dgp == "ou":
        # Fastest rate = grid Nyquist (pi / dt rad/day), the same high-frequency cutoff convention
        # as the other generators (A3). Faster components would alias into white noise.
        return ou_superposition(times, beta, beta_lo=beta_lo, tau_c=tau_c, lam_max=np.pi / dt, rng=rng)
    raise ValueError(f"Unknown dgp '{dgp}'")
