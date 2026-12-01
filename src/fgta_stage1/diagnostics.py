"""Layer 1 Geometry-Normalized Contrast Diagnostic for irregular time series (FGTA v5.3 §3.2).

Computes scale-resolved local Mexican-hat contrast amplitudes S_hat(tau) across log-spaced
window widths tau without interpolation or gap filling, using local polynomial + seasonal
nuisance projection and explicit correlated-variance geometry normalization.
"""

from __future__ import annotations

import numpy as np
from scipy import linalg

from .variograms import boxcox_variogram, pairwise_lags


def _local_projected_weights(
    t_win: np.ndarray,
    t_center: float,
    tau: float,
    period: float = 365.25,
    include_harmonics: bool = False,
) -> np.ndarray | None:
    """Compute unit-L2 Mexican-hat contrast weights orthogonal to local nuisance basis B_k."""
    u = (t_win - t_center) / (0.5 * tau)
    cols = [np.ones_like(u), u, u * u]
    if include_harmonics:
        ang = 2.0 * np.pi * t_win / period
        cols.append(np.cos(ang))
        cols.append(np.sin(ang))
    B = np.column_stack(cols)
    if t_win.size <= B.shape[1] + 2:
        return None

    # Orthonormal basis N_k for ker(B^T) via SVD for numerical safety on irregular windows
    U, svals, _ = linalg.svd(B, full_matrices=True)
    rank = int(np.sum(svals > 1e-10 * svals[0]))
    if rank >= t_win.size:
        return None
    N_k = U[:, rank:]

    # Centered Mexican-hat wavelet template on u in [-1, 1]
    psi = (1.0 - 4.0 * u * u) * np.exp(-2.0 * u * u)
    proj = N_k @ (N_k.T @ psi)
    norm_p = float(np.linalg.norm(proj))
    if norm_p <= 1e-12:
        return None
    return proj / norm_p


def layer1_contrast_diagnostic(
    times: np.ndarray,
    y: np.ndarray,
    taus: np.ndarray | None = None,
    beta_pilot: float = 1.0,
    alpha_f_pilot: float = 1.0,
    tau0: float = 1.0,
    period: float = 365.25,
    geometry_flag_tol: float = 0.25,
) -> dict[str, np.ndarray]:
    """Compute Layer 1 geometry-normalized Mexican-hat contrast diagnostic S_hat(tau) (§3.2).

    Parameters
    ----------
    times : (N,) array
        Sample times in days.
    y : (N,) array
        Observed series (e.g. log concentration).
    taus : (K,) array, optional
        Window widths in days. Defaults to 10 log-spaced widths spanning resolved scales up to 0.4*T.
    beta_pilot : float
        Pilot spectral exponent for correlated-variance geometry normalization (default 1.0).
    geometry_flag_tol : float
        Flag windows where |v_corr / v_unif - 1| > geometry_flag_tol (default 0.25).

    Returns
    -------
    dict with arrays over valid scales:
      - `taus`: window widths (days)
      - `s_hat`: centered MAD of geometry-normalized contrasts at each tau
      - `s_hat_raw`: centered MAD of unnormalized unit-L2 contrasts
      - `n_windows`: number of valid windows per tau
      - `frac_geometry_flagged`: fraction of windows departing >25% from uniform variance
      - `expected_slope_correlated`: theoretical log-log slope beta_pilot / 2 (white noise = 0)
    """
    t = np.asarray(times, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    order = np.argsort(t)
    t = t[order]
    y_arr = y_arr[order]
    t_span = float(t[-1] - t[0])
    dt_med = float(np.median(np.diff(np.unique(t))))

    if taus is None:
        tau_min = max(6.0 * dt_med, 90.0)
        tau_max = max(tau_min * 2.0, 0.40 * t_span)
        taus_arr = np.geomspace(tau_min, tau_max, 10)
    else:
        taus_arr = np.asarray(taus, dtype=np.float64)

    out_taus: list[float] = []
    out_shat: list[float] = []
    out_shat_raw: list[float] = []
    out_nwin: list[int] = []
    out_flag_frac: list[float] = []

    for tau in taus_arr:
        tau_f = float(tau)
        use_harm = tau_f >= period  # §3.2: harmonics only for tau >= 1.0 yr
        half = 0.5 * tau_f
        n_centers = max(6, int(round(2.0 * t_span / tau_f)))
        centers = np.linspace(float(t[0]) + half, float(t[-1]) - half, n_centers)
        if centers.size == 0 or float(t[-1]) - float(t[0]) < tau_f:
            continue

        # Nominal uniform reference grid on [-tau/2, tau/2] for geometry normalization
        n_ref = max(12, int(round(tau_f / max(dt_med, 1.0))))
        n_ref = min(n_ref, 250)
        t_unif = np.linspace(-half, half, n_ref)
        w_unif = _local_projected_weights(
            t_unif, 0.0, tau_f, period=period, include_harmonics=use_harm
        )
        if w_unif is None:
            continue
        G_unif = boxcox_variogram(
            pairwise_lags(t_unif), beta=beta_pilot, alpha_f=alpha_f_pilot, tau0=tau0
        )
        v_unif = float(-(w_unif @ (G_unif @ w_unif)))
        if v_unif <= 1e-15:
            continue

        c_norm: list[float] = []
        c_raw: list[float] = []
        n_flagged = 0
        for tc in centers:
            mask = (t >= tc - half) & (t <= tc + half)
            t_w = t[mask]
            y_w = y_arr[mask]
            # Cap extremely dense burst windows to <=250 local points (strided) for fast diagnostic
            if t_w.size > 250:
                idx_sub = np.linspace(0, t_w.size - 1, 250).astype(int)
                t_w = t_w[idx_sub]
                y_w = y_w[idx_sub]
            w_k = _local_projected_weights(
                t_w, float(tc), tau_f, period=period, include_harmonics=use_harm
            )
            if w_k is None:
                continue
            G_k = boxcox_variogram(
                pairwise_lags(t_w), beta=beta_pilot, alpha_f=alpha_f_pilot, tau0=tau0
            )
            v_corr = float(-(w_k @ (G_k @ w_k)))
            if v_corr <= 1e-15:
                continue
            ratio = v_corr / v_unif
            if abs(ratio - 1.0) > geometry_flag_tol:
                n_flagged += 1
            ck = float(w_k @ y_w)
            c_raw.append(ck)
            c_norm.append(ck / np.sqrt(ratio))

        if len(c_norm) >= 3:
            cn = np.asarray(c_norm, dtype=np.float64)
            cr = np.asarray(c_raw, dtype=np.float64)
            shat = float(1.4826 * np.median(np.abs(cn - float(np.median(cn)))))
            shat_r = float(1.4826 * np.median(np.abs(cr - float(np.median(cr)))))
            out_taus.append(tau_f)
            out_shat.append(shat)
            out_shat_raw.append(shat_r)
            out_nwin.append(len(c_norm))
            out_flag_frac.append(float(n_flagged / len(c_norm)))

    return {
        "taus": np.asarray(out_taus, dtype=np.float64),
        "s_hat": np.asarray(out_shat, dtype=np.float64),
        "s_hat_raw": np.asarray(out_shat_raw, dtype=np.float64),
        "n_windows": np.asarray(out_nwin, dtype=int),
        "frac_geometry_flagged": np.asarray(out_flag_frac, dtype=np.float64),
        "expected_slope_correlated": np.array([0.5 * beta_pilot], dtype=np.float64),
    }
