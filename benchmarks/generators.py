"""Neutral Stage 1 calibration DGPs and sampling masks (FGTA v5.5 §3.3, Amendments A3, A15, A19).

Calibration DGPs (strictly shared physical high-frequency cutoffs across all masks):
  1. `generate_spectral_fft`: 10x-extended-domain continuous 1/f^beta FFT synthesis
     with fixed physical cutoff delta_cut = 0.0625 d (1.5 h) and Catmull-Rom cubic
     interpolation onto arbitrary sample times (A19: eliminates 7-hour burst Nyquist attenuation).
  2. `generate_exact_fgn_fbm_ou`:
     - beta < 1: exact continuous-time fBm increments over fixed physical lag delta = 0.0625 d.
     - beta = 1: exact dense log-uniform multi-decade OU superposition (lambda_min <= 1e-3/T,
       physical lambda_max = 16.0 d^-1).
     - beta > 1: exact continuous-time fractional Brownian motion (H = (beta - 1) / 2).
  3. `generate_fgta_variogram`: exact draws from the decoupled FGTA intrinsic variogram.
"""

from __future__ import annotations

import numpy as np
from scipy import linalg

from fgta_stage1.reml import (
    build_contrast_space,
    build_nuisance_design,
    extract_cholesky_lower,
    factorize_intrinsic_cov,
)
from fgta_stage1.variograms import pairwise_lags

DEFAULT_PHYSICAL_CUTOFF_DAYS = 0.0625  # A15/A19: 1.5-hour physical cutoff shared across all masks
DEFAULT_OU_LAMBDA_MAX = 16.0  # 1 / 0.0625 d^-1


# ---------------------------------------------------------------------------
# Sampling Masks (§3.3)
# ---------------------------------------------------------------------------


def make_core_masks(burst_step_hours: float = 7.0, seed: int = 2026) -> dict[str, np.ndarray]:
    """Return the 4 Core Calibration Grid sampling masks in days."""
    rng = np.random.default_rng(seed)

    # 1. Regular monthly (N = 150, ~12.2 yr)
    t_regular = np.arange(150, dtype=np.float64) * 30.0

    # 2. Jittered monthly with two realistic multi-month gaps (~N = 140-150)
    base = np.arange(160, dtype=np.float64) * 30.0
    jitter = rng.uniform(-5.0, 5.0, size=base.size)
    t_jit = np.sort(np.maximum(base + jitter, 0.0))
    gap_mask = ~(((t_jit >= 1200.0) & (t_jit <= 1360.0)) | ((t_jit >= 3000.0) & (t_jit <= 3180.0)))
    t_jittered = np.unique(t_jit[gap_mask])[:150]

    # 3. Quarterly -> monthly cadence switch (6 yr quarterly + 6.2 yr monthly)
    t_q = np.arange(0.0, 2160.0, 90.0)
    t_m = np.arange(2160.0, 4440.0, 30.0)
    t_cadence = np.unique(np.concatenate([t_q, t_m]))

    # 4. Monthly + 1-year high-frequency burst around year 5.5
    t_mon = np.arange(0.0, 4530.0, 30.0)
    n_b = int(np.ceil(365.0 * 24.0 / burst_step_hours))
    t_b = 2000.0 + np.arange(n_b, dtype=np.float64) * (burst_step_hours / 24.0)
    t_b = t_b[t_b < 2365.0 - 1e-9]
    # Round to 1e-9 day (~86 microseconds) so exact overlaps like 2070.0 / 2280.0 deduplicate cleanly
    t_burst = np.unique(np.round(np.concatenate([t_mon, t_b]), 9))

    return {
        "regular_monthly": t_regular,
        "jittered_gaps": t_jittered,
        "cadence_switch": t_cadence,
        "burst": t_burst,
    }


# ---------------------------------------------------------------------------
# DGP 1: Extended-Domain 10xT Spectral Synthesis (A3, A15, A19)
# ---------------------------------------------------------------------------


def generate_spectral_fft(
    times: np.ndarray,
    beta: float,
    n_reps: int = 1,
    delta_cut: float = DEFAULT_PHYSICAL_CUTOFF_DAYS,
    extend_factor: float = 10.0,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """Generate `n_reps` realizations from a >=10xT extended-domain 1/f^beta spectrum.

    Uses a mask-invariant physical sub-grid spacing `delta_cut` (default 0.0625 d = 1.5 h)
    and 4-point Catmull-Rom cubic interpolation onto `times` inside the middle interior window.
    Returns `(Y, meta)` where `Y` has shape `(n_reps, N)`.
    """
    gen = np.random.default_rng() if rng is None else rng
    t = np.asarray(times, dtype=np.float64)
    t_rel = t - float(t.min())
    t_span = float(t_rel.max())
    min_ext_pts = int(np.ceil(max(extend_factor * t_span, 3650.0) / delta_cut))
    n_fft = 1 << int(np.ceil(np.log2(max(min_ext_pts, 1024))))
    t_ext = n_fft * delta_cut

    freqs = np.fft.rfftfreq(n_fft, d=delta_cut)
    amp = np.zeros_like(freqs)
    amp[1:] = np.power(freqs[1:], -0.5 * beta)

    # Interior slice starting at 1/4 of extended domain (safe margin for [i0-1, i0+2] cubic stencil)
    t_offset = 0.25 * t_ext
    sample_idx = (t_offset + t_rel) / delta_cut
    idx_lo = np.floor(sample_idx).astype(int)
    u = sample_idx - idx_lo
    u2 = u * u
    u3 = u2 * u
    # 4-point Catmull-Rom cubic interpolation weights (eliminates linear triangular low-pass attenuation)
    w_m1 = -0.5 * u + u2 - 0.5 * u3
    w_0 = 1.0 - 2.5 * u2 + 1.5 * u3
    w_p1 = 0.5 * u + 2.0 * u2 - 1.5 * u3
    w_p2 = -0.5 * u2 + 0.5 * u3

    # Normalize amplitude so 30-day increment variance is ~2 (unit semivariogram at 30 d)
    psd = amp * amp
    lag_30_steps = int(round(30.0 / delta_cut))
    acf = np.fft.irfft(psd, n=n_fft)
    gamma_30 = max(float(acf[0] - acf[lag_30_steps]), 1e-12)
    scale = 1.0 / np.sqrt(gamma_30)
    r30 = float(acf[lag_30_steps] / max(acf[0], 1e-30))

    Y = np.empty((n_reps, t.size), dtype=np.float64)
    n_freq = freqs.size
    inv_sqrt2 = 1.0 / np.sqrt(2.0)
    norm_factor = np.sqrt(n_fft) * scale
    # Small batch FFT for memory efficiency (~16 * 8 MB = 128 MB peak at n_fft = 2^20)
    fft_batch = 16 if n_fft <= (1 << 20) else 8
    for r0 in range(0, n_reps, fft_batch):
        bsz = min(fft_batch, n_reps - r0)
        z = np.empty((bsz, n_freq), dtype=np.complex128)
        z[:, 0] = 0.0
        z[:, 1:-1] = (
            gen.normal(size=(bsz, n_freq - 2)) + 1j * gen.normal(size=(bsz, n_freq - 2))
        ) * inv_sqrt2
        z[:, -1] = gen.normal(size=bsz)
        z *= amp[None, :]
        series = np.fft.irfft(z, n=n_fft, axis=1) * norm_factor
        Y[r0 : r0 + bsz] = (
            w_m1[None, :] * series[:, idx_lo - 1]
            + w_0[None, :] * series[:, idx_lo]
            + w_p1[None, :] * series[:, idx_lo + 1]
            + w_p2[None, :] * series[:, idx_lo + 2]
        )

    meta = {
        "dgp": 1.0,
        "beta": float(beta),
        "delta_cut_days": float(delta_cut),
        "n_fft": float(n_fft),
        "extend_ratio": float(t_ext / max(t_span, 1.0)),
        "lag30_autocorr": r30,
    }
    return Y, meta


# ---------------------------------------------------------------------------
# DGP 2: Exact Continuous-Time fGn / fBm + Dense Multi-Decade OU at beta = 1
# ---------------------------------------------------------------------------


def exact_fgn_fbm_ou_cov(
    times: np.ndarray,
    beta: float,
    delta_cut: float = DEFAULT_PHYSICAL_CUTOFF_DAYS,
    ou_lambda_max: float = DEFAULT_OU_LAMBDA_MAX,
    ou_n_modes: int = 120,
) -> tuple[np.ndarray, dict[str, float]]:
    """Construct the exact N x N continuous-time covariance matrix for DGP 2 at arbitrary `times`.

    - beta < 1: exact fBm increments over physical lag `delta_cut` (H = (beta + 1)/2).
    - beta == 1: exact dense log-uniform OU superposition with lambda_min <= 1e-3 / T
      and fixed physical lambda_max = 4.0 d^-1 (A15).
    - beta > 1: exact fBm with H = (beta - 1)/2 (shifted so t >= 1.0 for SPD covariance).
    """
    t = np.asarray(times, dtype=np.float64)
    t_rel = t - float(t.min())
    t_span = max(float(t_rel.max()), 365.0)
    lag = pairwise_lags(t_rel)

    if abs(beta - 1.0) < 1e-8:
        lam_min = min(1e-3 / t_span, 1e-7)
        lambdas = np.geomspace(lam_min, ou_lambda_max, ou_n_modes)
        # C(Delta) = mean_j exp(-lambda_j * Delta)
        C = np.mean(np.exp(-lag[:, :, None] * lambdas[None, None, :]), axis=2)
        c30 = float(np.mean(np.exp(-30.0 * lambdas)))
        gamma_30 = max(1.0 - c30, 1e-12)
        C /= gamma_30
        meta = {
            "beta": 1.0,
            "generator": "ou_superposition",
            "lambda_min": float(lam_min),
            "lambda_max": float(ou_lambda_max),
            "n_modes": float(ou_n_modes),
            "lag30_autocorr": c30,
        }
        return 0.5 * (C + C.T), meta

    if beta < 1.0:
        H = 0.5 * (beta + 1.0)
        two_H = 2.0 * H
        C = 0.5 * (
            np.power(np.abs(lag + delta_cut), two_H)
            + np.power(np.abs(lag - delta_cut), two_H)
            - 2.0 * np.power(lag, two_H)
        )
        c0 = float(delta_cut**two_H)
        c30 = 0.5 * ((30.0 + delta_cut) ** two_H + abs(30.0 - delta_cut) ** two_H - 2.0 * (30.0**two_H))
        gamma_30 = max(c0 - c30, 1e-12)
        C /= gamma_30
        meta = {
            "beta": float(beta),
            "generator": "exact_fgn_increments",
            "delta_cut_days": float(delta_cut),
            "lag30_autocorr": float(c30 / c0),
        }
        return 0.5 * (C + C.T), meta

    # beta > 1: exact fBm with H = (beta - 1)/2
    H = 0.5 * (beta - 1.0)
    two_H = 2.0 * H
    t_pos = t_rel + 1.0  # strictly positive origin so C_fBm is SPD
    C = 0.5 * (
        np.power(t_pos[:, None], two_H)
        + np.power(t_pos[None, :], two_H)
        - np.power(lag, two_H)
    )
    gamma_30 = 0.5 * (30.0**two_H)
    C /= max(gamma_30, 1e-12)
    meta = {
        "beta": float(beta),
        "generator": "exact_fbm",
        "H": float(H),
    }
    return 0.5 * (C + C.T), meta


def generate_exact_fgn_fbm_ou(
    times: np.ndarray,
    beta: float,
    n_reps: int = 1,
    delta_cut: float = DEFAULT_PHYSICAL_CUTOFF_DAYS,
    ou_lambda_max: float = DEFAULT_OU_LAMBDA_MAX,
    ou_n_modes: int = 120,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """Draw `n_reps` exact Gaussian realizations from DGP 2 via a single Cholesky factorization."""
    gen = np.random.default_rng() if rng is None else rng
    C, meta = exact_fgn_fbm_ou_cov(
        times, beta=beta, delta_cut=delta_cut, ou_lambda_max=ou_lambda_max, ou_n_modes=ou_n_modes
    )
    # Tiny numerical safety jitter ladder only if needed (e.g. near-duplicate lags or beta -> 2.9)
    L = None
    diag_scale = max(float(np.mean(np.diag(C))), 1e-12)
    for mult in (0.0, 1e-12, 1e-10, 1e-8):
        try:
            C_try = C if mult == 0.0 else (C + (mult * diag_scale) * np.eye(C.shape[0]))
            L = linalg.cholesky(C_try, lower=True, check_finite=False)
            break
        except linalg.LinAlgError:
            continue
    if L is None:
        eigvals, eigvecs = linalg.eigh(0.5 * (C + C.T), check_finite=False)
        eigvals = np.maximum(eigvals, 1e-12 * diag_scale)
        L = eigvecs * np.sqrt(eigvals)[None, :]
    Z = gen.normal(size=(C.shape[0], n_reps))
    Y = (L @ Z).T
    return Y, meta


# ---------------------------------------------------------------------------
# DGP 3: Decoupled FGTA Variogram (Correctly Specified Sanity DGP)
# ---------------------------------------------------------------------------


def generate_fgta_variogram(
    times: np.ndarray,
    beta: float,
    alpha_f: float = 1.0,
    zeta: float = -3.0,
    n_reps: int = 1,
    tau0: float = 1.0,
    delta_ref: float = 30.0,
    harmonics: int = 2,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """Draw `n_reps` exact realizations from the FGTA decoupled intrinsic variogram."""
    gen = np.random.default_rng() if rng is None else rng
    t = np.asarray(times, dtype=np.float64)
    lag = pairwise_lags(t)
    cs0 = build_contrast_space(build_nuisance_design(t, harmonics=harmonics))
    chol = factorize_intrinsic_cov(
        lag, cs0, beta=beta, alpha_f=alpha_f, zeta=zeta, tau0=tau0, delta_ref=delta_ref, audit_cond=False
    )
    L = extract_cholesky_lower(chol.cho_factor)
    Z = gen.normal(size=(cs0.m, n_reps))
    Y = (cs0.Q @ (L @ Z)).T
    meta = {"beta": float(beta), "alpha_f": float(alpha_f), "zeta": float(zeta), "tau0": float(tau0)}
    return Y, meta
