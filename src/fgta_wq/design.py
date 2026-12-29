"""Design-matrix helpers: seasonality, trend, flow and 'sponge' (antecedent storage) covariates."""

from __future__ import annotations

import warnings

import numpy as np
from scipy.signal import lfilter

DAYS_PER_YEAR = 365.25

BURN_IN_WARN = 0.2   # warn when the flow record's initial condition still carries this weight at the first sample


def harmonics(t_days: np.ndarray, n: int = 2, period: float = DAYS_PER_YEAR) -> np.ndarray:
    w = 2.0 * np.pi * np.asarray(t_days, dtype=float) / period
    cols = []
    for k in range(1, n + 1):
        cols += [np.cos(k * w), np.sin(k * w)]
    return np.column_stack(cols) if cols else np.zeros((len(t_days), 0))


def trend_column(t_days: np.ndarray) -> np.ndarray:
    """Centred time in years: its coefficient is a slope per year."""
    t = np.asarray(t_days, dtype=float)
    return (t - t.mean()) / DAYS_PER_YEAR


def ewma(x: np.ndarray, tau_days: float) -> np.ndarray:
    """Causal exponential memory filter S(t) = a S(t-1) + (1-a) x(t), S(0) = x(0)."""
    a = np.exp(-1.0 / tau_days)
    x = np.asarray(x, dtype=float)
    y, _ = lfilter([1.0 - a], [1.0, -a], x, zi=[a * x[0]])
    return y


def flow_features(q_day: np.ndarray, q_values: np.ndarray, sample_day: np.ndarray,
                  taus=(90.0, 1095.0), log_base: float = 10.0, quadratic: bool = True,
                  season_interaction: bool = False, cubic: bool = False, cq_drift: bool = False,
                  rich: bool = False) -> dict:
    """Same-day flow ('climatic', WRTDS-like) and antecedent-storage ('sponge') covariates.

    Parameters
    ----------
    q_day : integer day numbers of the daily flow record (may have gaps; filled by log-linear
        interpolation). Should start several years before the first water-quality sample.
    q_values : daily discharge (> 0).
    sample_day : integer day numbers of the water-quality samples.
    taus : e-folding memories of the storage filters in days.
    quadratic, cubic : add (log Q)^2, (log Q)^3 (a curved C-Q relation).
    season_interaction : add log Q x (cos, sin) of the annual cycle (C-Q slope that changes with season).
    cq_drift : add log Q x centred time in years (C-Q slope that drifts over the record). With it in the design the
        trend coefficient is the trend at mean log Q.
    rich : shorthand for quadratic + cubic + season_interaction + cq_drift, the flow model that predicted held-out
        USGS grabs best (docs/validation.md) and is used for flow normalisation.

    Returns dict with 'flow' (n x 1-2[+2]) and 'sponge' (n x len(taus)) matrices, both
    standardised over the sample dates, plus the daily versions on the same scaling and
    the residual weight of the filter initial condition at the first sample (burn-in check).
    """
    q_day = np.asarray(q_day, dtype=np.int64)
    order = np.argsort(q_day)
    q_day, q_values = q_day[order], np.asarray(q_values, dtype=float)[order]
    ok = np.isfinite(q_values) & (q_values > 0)
    full = np.arange(q_day[ok].min(), q_day[ok].max() + 1)
    lq = np.interp(full, q_day[ok], np.log(q_values[ok]) / np.log(log_base))
    sample_day = np.asarray(sample_day, dtype=np.int64)
    if sample_day.min() < full[0] or sample_day.max() > full[-1]:
        raise ValueError("Water-quality samples fall outside the daily flow record.")
    idx = sample_day - full[0]
    burn = sample_day.min() - full[0]
    init_weight = {f"S{int(tau)}": float(np.exp(-burn / tau)) for tau in taus}
    for k, w in init_weight.items():
        if w > BURN_IN_WARN:
            warnings.warn(f"{k}: only {burn/365.25:.1f} yr of flow burn-in; initial condition still carries "
                          f"{w:.0%} weight at the first sample. Start the flow record earlier.")
    S = np.column_stack([ewma(lq, tau) for tau in taus])

    def std(v_daily, v_samp):
        mu, sd = v_samp.mean(axis=0), v_samp.std(axis=0) + 1e-12
        return (v_samp - mu) / sd, (v_daily - mu) / sd

    if rich:
        quadratic = cubic = season_interaction = cq_drift = True
    q0s, q0d = std(lq[:, None], lq[idx][:, None])
    flow_s, flow_d = [q0s], [q0d]
    names = ["logQ"]
    if quadratic:
        flow_s.append(q0s ** 2 - np.mean(q0s ** 2)); flow_d.append(q0d ** 2 - np.mean(q0s ** 2)); names.append("logQ^2")
    if cubic:
        c_s = q0s ** 3
        mu, sd = c_s.mean(), c_s.std() + 1e-12
        flow_s.append((c_s - mu) / sd); flow_d.append((q0d ** 3 - mu) / sd); names.append("logQ^3")
    if season_interaction:
        for nm, h_s, h_d in zip(["logQ*cos", "logQ*sin"],
                                harmonics(sample_day, 1).T, harmonics(full, 1).T):
            flow_s.append((q0s[:, 0] * h_s)[:, None]); flow_d.append((q0d[:, 0] * h_d)[:, None]); names.append(nm)
    if cq_drift:
        t0 = sample_day.mean()
        flow_s.append(q0s * ((sample_day - t0) / DAYS_PER_YEAR)[:, None])
        flow_d.append(q0d * ((full - t0) / DAYS_PER_YEAR)[:, None]); names.append("logQ*time")
    sp_s, sp_d = std(S, S[idx])
    return {
        "flow": np.column_stack(flow_s), "flow_daily": np.column_stack(flow_d), "flow_names": names,
        "sponge": sp_s, "sponge_daily": sp_d, "sponge_names": [f"S{int(t)}" for t in taus],
        "day": full, "burn_in_years": burn / DAYS_PER_YEAR, "init_weight": init_weight,
    }
