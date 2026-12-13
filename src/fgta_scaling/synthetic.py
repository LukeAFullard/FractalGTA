"""Neutral continuous-time extended-domain FFT generator and irregular monthly masks."""

from __future__ import annotations

import numpy as np

from .psd_models import DEFAULT_CONVEX_KAPPA, F_REF_DAY, eval_psd
from .types import DAYS_PER_YEAR


def make_irregular_mask(kind: str, rng: np.random.Generator) -> np.ndarray:
    """Generate realistic irregular water-quality sample timestamps in days."""
    month = DAYS_PER_YEAR / 12.0

    if kind == "short_4yr":
        nominal = np.arange(48, dtype=np.float64) * month
        jitter = rng.uniform(-7.0, 7.0, size=nominal.size)
        t = np.rint(nominal + jitter)
    elif kind == "med_10yr_gapped":
        nominal = np.arange(120, dtype=np.float64) * month
        # Drop one random 6-month contiguous gap away from very ends
        gap_start = int(rng.integers(18, 96))
        keep = np.ones(120, dtype=bool)
        keep[gap_start : gap_start + 6] = False
        # Also drop 15% of remaining months at random
        rem_idx = np.flatnonzero(keep)
        drop_n = int(round(0.15 * rem_idx.size))
        drop_idx = rng.choice(rem_idx, size=drop_n, replace=False)
        keep[drop_idx] = False
        sel = nominal[keep]
        t = np.rint(sel + rng.uniform(-10.0, 10.0, size=sel.size))
    elif kind == "long_30yr_jitter":
        nominal = np.arange(360, dtype=np.float64) * month
        drop_idx = rng.choice(360, size=18, replace=False)  # 5% random missing
        keep = np.ones(360, dtype=bool)
        keep[drop_idx] = False
        sel = nominal[keep]
        t = np.rint(sel + rng.uniform(-10.0, 10.0, size=sel.size))
    elif kind == "cadence_switch_15yr":
        q_nom = np.arange(30, dtype=np.float64) * (DAYS_PER_YEAR / 4.0)
        q_t = q_nom + rng.uniform(-12.0, 12.0, size=q_nom.size)
        m_start = 7.5 * DAYS_PER_YEAR
        m_nom = m_start + np.arange(90, dtype=np.float64) * month
        m_t = m_nom + rng.uniform(-8.0, 8.0, size=m_nom.size)
        t = np.rint(np.concatenate([q_t, m_t]))
    else:
        raise ValueError(f"Unknown mask kind {kind!r}")

    t = np.sort(t)
    # Enforce >= 3 day separation to prevent accidental collisions from jitter
    for i in range(1, t.size):
        if t[i] <= t[i - 1] + 2.0:
            t[i] = t[i - 1] + 3.0
    t = t - t[0]
    return t.astype(np.float64)


def simulate_continuous_psd(
    times: np.ndarray,
    model: str,
    beta1: float,
    rng: np.random.Generator,
    beta2: float | None = None,
    f_break_yr: float | None = None,
    kappa: float = DEFAULT_CONVEX_KAPPA,
    nugget_30d_frac: float = 0.08,
    season_amp1: float = 1.0,
    season_amp2: float = 0.35,
    trend_slope_sd_per_yr: float = 0.05,
    outlier_frac: float = 0.0,
    outlier_scale_sd: float = 4.0,
    period: float = DAYS_PER_YEAR,
) -> dict[str, np.ndarray | float]:
    """Simulate continuous-time process via >=10xT extended daily FFT and sample at `times`.

    Zero interpolation is used: timestamps are sampled directly from the daily grid
    (dt_sim = 1.0 d, f_cut = 0.5 d^-1), preserving realistic physical sub-monthly aliasing.
    """
    t = np.asarray(times, dtype=np.float64)
    span = float(t[-1] - t[0])
    min_len = max(10.0 * span, 36525.0)  # >= 10x T and >= 100 years
    n_sim = 1 << int(np.ceil(np.log2(min_len)))

    freqs = np.fft.rfftfreq(n_sim, d=1.0)
    psd_vals = np.zeros_like(freqs)
    f_break_day = None if f_break_yr is None else float(f_break_yr) / float(period)
    psd_vals[1:] = eval_psd(
        freqs[1:],
        model=model,
        beta1=beta1,
        beta2=beta2,
        f_break_day=f_break_day,
        kappa=kappa,
        f_ref_day=F_REF_DAY,
    )

    # Timmer-Konig real Gaussian synthesis on daily grid
    # Parseval variance per mode: df = 1 / n_sim, rfft scaling puts N/2 in positive freqs
    df = 1.0 / n_sim
    amp = np.sqrt(0.5 * psd_vals * df) * n_sim
    amp[0] = 0.0
    amp[-1] *= np.sqrt(2.0)

    re = rng.normal(size=freqs.size)
    im = rng.normal(size=freqs.size)
    im[0] = 0.0
    im[-1] = 0.0
    spec = amp * (re + 1j * im)
    x_daily = np.fft.irfft(spec, n=n_sim)

    # Normalize using 30-day theoretical semi-variogram from the 100+ yr daily path
    gamma_30 = 0.5 * float(np.mean(np.square(x_daily[30:] - x_daily[:-30])))
    scale_norm = np.sqrt(max(2.0 * gamma_30, 1e-24))
    x_daily = x_daily / scale_norm
    gamma_30_norm = 0.5  # since 2*gamma_30 == 1.0 after scaling

    # Sample at an interior random offset on the daily grid
    idx_span = int(np.ceil(span))
    max_off = max(1, n_sim - idx_span - 2)
    offset = int(rng.integers(0, max_off))
    idx = offset + np.rint(t - t[0]).astype(np.int64)
    y_stoch = x_daily[idx]
    y_stoch = y_stoch - float(np.mean(y_stoch))

    sd_stoch = max(float(np.std(y_stoch)), 1e-6)
    f_nug = float(np.clip(nugget_30d_frac, 0.0, 0.98))
    sigma_meas = np.sqrt((f_nug / max(1.0 - f_nug, 1e-6)) * gamma_30_norm) if f_nug > 0.0 else 0.0
    noise = rng.normal(0.0, sigma_meas, size=t.size)

    # Deterministic trend + 2-harmonic seasonal cycle scaled to sd_stoch
    t_yr = (t - float(np.mean(t))) / float(period)
    phi1 = rng.uniform(0.0, 2.0 * np.pi)
    phi2 = rng.uniform(0.0, 2.0 * np.pi)
    season = (
        season_amp1 * sd_stoch * np.cos(2.0 * np.pi * t_yr + phi1)
        + season_amp2 * sd_stoch * np.cos(4.0 * np.pi * t_yr + phi2)
    )
    trend = trend_slope_sd_per_yr * sd_stoch * t_yr

    outliers = np.zeros_like(y_stoch)
    if outlier_frac > 0.0:
        n_out = max(1, int(round(outlier_frac * t.size)))
        out_idx = rng.choice(t.size, size=n_out, replace=False)
        signs = rng.choice([-1.0, 1.0], size=n_out)
        outliers[out_idx] = signs * outlier_scale_sd * sd_stoch

    y = y_stoch + noise + season + trend + outliers
    return {
        "times": t,
        "y": y,
        "y_stoch": y_stoch,
        "noise": noise,
        "outliers": outliers,
        "sigma_meas": float(sigma_meas),
        "sd_stoch": float(sd_stoch),
    }
