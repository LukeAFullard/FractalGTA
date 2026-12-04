"""Known-regressor covariates for the nuisance design (Amendments A6 & A16: flow adjustment)."""

from __future__ import annotations

import numpy as np


def _causal_ewma_irregular(
    src_times: np.ndarray,
    src_values: np.ndarray,
    eval_times: np.ndarray,
    tau: float,
) -> np.ndarray:
    """Evaluate exact causal exponentially weighted moving average at `eval_times`.

    Uses O(N_src + N_eval) streaming recurrence on sorted timestamps:
        num(t) = sum_{t_j <= t} exp(-(t - t_j) / tau) * x_j
        den(t) = sum_{t_j <= t} exp(-(t - t_j) / tau)
    Strictly causal (only observations with t_j <= t contribute).
    """
    if tau <= 0.0:
        raise ValueError(f"antecedent timescale tau must be > 0, got {tau}")
    order_src = np.argsort(src_times, kind="mergesort")
    ts = src_times[order_src]
    xs = src_values[order_src]

    order_ev = np.argsort(eval_times, kind="mergesort")
    te = eval_times[order_ev]

    out_sorted = np.empty(te.size, dtype=np.float64)
    num = 0.0
    den = 0.0
    last_t = float(ts[0])
    j = 0
    n_src = ts.size

    for i in range(te.size):
        ti = float(te[i])
        while j < n_src and float(ts[j]) <= ti:
            tj = float(ts[j])
            dt = tj - last_t
            if dt > 0.0:
                decay = float(np.exp(-dt / tau))
                num *= decay
                den *= decay
                last_t = tj
            num += float(xs[j])
            den += 1.0
            j += 1
        if den <= 0.0:
            # Evaluation time precedes all source observations: use earliest observation
            out_sorted[i] = float(xs[0])
        else:
            dt = ti - last_t
            if dt > 0.0:
                decay = float(np.exp(-dt / tau))
                num_i = num * decay
                den_i = den * decay
            else:
                num_i, den_i = num, den
            out_sorted[i] = num_i / den_i

    out = np.empty_like(out_sorted)
    out[order_ev] = out_sorted
    return out


def _causal_slope_irregular(
    src_times: np.ndarray,
    src_values: np.ndarray,
    eval_times: np.ndarray,
) -> np.ndarray:
    """Compute causal backward finite-difference slope d(log Q)/dt at `eval_times`."""
    order_src = np.argsort(src_times, kind="mergesort")
    ts = src_times[order_src]
    xs = src_values[order_src]
    # Collapse duplicate timestamps by taking mean
    uniq_t, inv = np.unique(ts, return_inverse=True)
    if uniq_t.size < 2:
        return np.zeros(eval_times.size, dtype=np.float64)
    sums = np.bincount(inv, weights=xs)
    cnts = np.bincount(inv)
    ux = sums / cnts

    idx = np.searchsorted(uniq_t, eval_times, side="right") - 1
    slopes = np.zeros(eval_times.size, dtype=np.float64)
    valid = idx >= 1
    k = idx[valid]
    dt = uniq_t[k] - uniq_t[k - 1]
    slopes[valid] = (ux[k] - ux[k - 1]) / dt
    return slopes


def _standardize_col(v: np.ndarray) -> np.ndarray:
    c = v - float(np.mean(v))
    sd = float(np.std(c))
    if sd <= 1e-12:
        raise ValueError("Derived flow covariate column is constant/degenerate")
    return c / sd


def flow_covariates(
    discharge: np.ndarray,
    times: np.ndarray | None = None,
    log_transform: bool = True,
    seasonal_interaction: bool = False,
    harmonics: int = 1,
    period: float = 365.25,
    floor: float | None = None,
    nonlinear_degree: int = 1,
    antecedent_taus: tuple[float, ...] = (),
    continuous_times: np.ndarray | None = None,
    continuous_discharge: np.ndarray | None = None,
    include_rising_limb: bool = False,
) -> np.ndarray:
    """Build standardized log-discharge covariate columns for `build_nuisance_design(covariates=...)`.

    Parameters
    ----------
    discharge : (N,) array
        Discharge at the chemistry sample times (e.g. interpolated from the continuous gauge record).
    times : (N,) array, optional
        Sample times in days; required when `seasonal_interaction=True`, `antecedent_taus` is
        non-empty, or `include_rising_limb=True`.
    log_transform : bool
        Use log(Q) (default), giving the usual power-law concentration-discharge relation.
    seasonal_interaction : bool
        Also add lq * cos(2 pi k t / P) and lq * sin(2 pi k t / P), k = 1..harmonics, so the
        concentration-discharge slope can vary seasonally.
    floor : float, optional
        Lower bound applied to Q before the log (handles zero-flow records). If None, any Q <= 0
        raises an error.
    nonlinear_degree : int
        Polynomial degree in standardized log-discharge (default 1 = linear; 2 adds quadratic
        (lq)^2 orthogonalized against [1, lq]; 3 adds cubic, Amendment A16).
    antecedent_taus : tuple of float
        Optional causal EWMA timescales in days (e.g. (7.0, 30.0, 90.0, 365.0)) capturing
        antecedent wetness / catchment memory (Amendment A16). Uses `continuous_times` and
        `continuous_discharge` if provided, otherwise falls back to `(times, discharge)`.
    continuous_times, continuous_discharge : (M,) arrays, optional
        Continuous gauge record used to compute causal antecedent filters and rising/falling limb.
    include_rising_limb : bool
        If True, append standardized causal d(log Q)/dt capturing storm hysteresis (Amendment A16).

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
    if nonlinear_degree < 1:
        raise ValueError(f"nonlinear_degree must be >= 1, got {nonlinear_degree}")

    def _transform_q(arr: np.ndarray) -> np.ndarray:
        q_arr = np.asarray(arr, dtype=np.float64).ravel()
        if floor is not None:
            q_arr = np.maximum(q_arr, float(floor))
        if log_transform:
            if np.any(q_arr <= 0.0) or not np.all(np.isfinite(q_arr)):
                raise ValueError(
                    "discharge must be finite and > 0 for log transform (or pass `floor`)"
                )
            return np.log(q_arr)
        if not np.all(np.isfinite(q_arr)):
            raise ValueError("discharge contains non-finite values")
        return q_arr

    x = _transform_q(discharge)
    sd = float(np.std(x))
    if sd <= 0.0:
        raise ValueError("discharge covariate is constant; it cannot be used as a regressor")
    mean_x = float(np.mean(x))
    lq = (x - mean_x) / sd
    cols: list[np.ndarray] = [lq]

    # Nonlinear terms (orthogonalized against [1, lq, ...] for numerical conditioning, A16)
    if nonlinear_degree > 1:
        basis = [np.ones_like(lq), lq]
        for deg in range(2, nonlinear_degree + 1):
            v = lq**deg
            for b in basis:
                v = v - (float(v @ b) / float(b @ b)) * b
            v_std = _standardize_col(v)
            cols.append(v_std)
            basis.append(v_std)

    need_times = seasonal_interaction or (len(antecedent_taus) > 0) or include_rising_limb
    t: np.ndarray | None = None
    if need_times:
        if times is None:
            raise ValueError(
                "`times` is required when seasonal_interaction, antecedent_taus, "
                "or include_rising_limb is enabled"
            )
        t = np.asarray(times, dtype=np.float64).ravel()
        if t.shape != lq.shape:
            raise ValueError("`times` and `discharge` must have the same length")

    if seasonal_interaction:
        assert t is not None
        for k in range(1, harmonics + 1):
            ang = 2.0 * np.pi * k * t / period
            cols.append(lq * np.cos(ang))
            cols.append(lq * np.sin(ang))

    if (len(antecedent_taus) > 0) or include_rising_limb:
        assert t is not None
        if (continuous_times is None) != (continuous_discharge is None):
            raise ValueError(
                "Pass both `continuous_times` and `continuous_discharge`, or neither"
            )
        if continuous_times is not None and continuous_discharge is not None:
            src_t = np.asarray(continuous_times, dtype=np.float64).ravel()
            src_x = _transform_q(continuous_discharge)
            if src_t.shape != src_x.shape:
                raise ValueError("`continuous_times` and `continuous_discharge` must match length")
            src_lq = (src_x - mean_x) / sd
        else:
            src_t = t
            src_lq = lq

        for tau in antecedent_taus:
            ewma = _causal_ewma_irregular(src_t, src_lq, t, float(tau))
            cols.append(_standardize_col(ewma))

        if include_rising_limb:
            slope = _causal_slope_irregular(src_t, src_lq, t)
            cols.append(_standardize_col(slope))

    return np.column_stack(cols)
