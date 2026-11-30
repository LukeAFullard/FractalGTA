"""Known-regressor covariates for the nuisance design (Amendment A6: flow adjustment)."""

from __future__ import annotations

import numpy as np


def flow_covariates(
    discharge: np.ndarray,
    times: np.ndarray | None = None,
    log_transform: bool = True,
    seasonal_interaction: bool = False,
    harmonics: int = 1,
    period: float = 365.25,
    floor: float | None = None,
) -> np.ndarray:
    """Build standardized log-discharge covariate columns for `build_nuisance_design(covariates=...)`.

    Parameters
    ----------
    discharge : (N,) array
        Discharge at the chemistry sample times (e.g. interpolated from the continuous gauge record).
    times : (N,) array, optional
        Sample times in days; required when `seasonal_interaction=True`.
    log_transform : bool
        Use log(Q) (default), giving the usual power-law concentration-discharge relation.
    seasonal_interaction : bool
        Also add lq * cos(2 pi k t / P) and lq * sin(2 pi k t / P), k = 1..harmonics, so the
        concentration-discharge slope can vary seasonally.
    floor : float, optional
        Lower bound applied to Q before the log (handles zero-flow records). If None, any Q <= 0
        raises an error.

    Returns
    -------
    (N, q) array. The first column is the centred and scaled log-discharge, which keeps X_0
    well conditioned.

    Notes
    -----
    The flow covariate changes the estimand: theta becomes a *flow-adjusted* trend or step. If
    discharge itself trends (for example climate-driven), that part of the concentration change
    is attributed to flow, not to theta. Report the estimand explicitly.
    """
    q = np.asarray(discharge, dtype=np.float64).ravel()
    if floor is not None:
        q = np.maximum(q, float(floor))
    if log_transform:
        if np.any(q <= 0.0) or not np.all(np.isfinite(q)):
            raise ValueError("discharge must be finite and > 0 for log transform (or pass `floor`)")
        x = np.log(q)
    else:
        if not np.all(np.isfinite(q)):
            raise ValueError("discharge contains non-finite values")
        x = q
    sd = float(np.std(x))
    if sd <= 0.0:
        raise ValueError("discharge covariate is constant; it cannot be used as a regressor")
    lq = (x - float(np.mean(x))) / sd
    cols = [lq]
    if seasonal_interaction:
        if times is None:
            raise ValueError("`times` is required when seasonal_interaction=True")
        t = np.asarray(times, dtype=np.float64).ravel()
        if t.shape != lq.shape:
            raise ValueError("`times` and `discharge` must have the same length")
        for k in range(1, harmonics + 1):
            ang = 2.0 * np.pi * k * t / period
            cols.append(lq * np.cos(ang))
            cols.append(lq * np.sin(ang))
    return np.column_stack(cols)
