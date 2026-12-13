"""Core result types and nuisance-projection utilities for fgta_scaling."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import numpy as np
from scipy import linalg

DAYS_PER_YEAR = 365.25


def _to_builtin(value: Any) -> Any:
    """Recursively convert NumPy scalars/arrays into JSON-serializable Python objects."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _to_builtin(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_builtin(v) for v in value]
    return value


@dataclass(frozen=True)
class BilinearScalingResult:
    """Unified output returned by every single-slope / bilinear scaling estimator in ``fgta_scaling``.

    Attributes
    ----------
    method : str
        Identifier of the estimator (e.g., ``"reml_bochner_gp"``,
        ``"reml_bochner_gp_t"``, or ``"regularized_sf"``).
    selected_model : str
        Selected spectral topology: ``"single"``, ``"convex"``
        (``beta_low < beta_high``), or ``"concave"`` (``beta_low > beta_high``).
    beta_single : float
        Best single-power-law spectral exponent fit across resolved frequencies.
    beta_low : float
        Low-frequency (interannual) scaling exponent (equals ``beta_single`` when
        ``selected_model == "single"``).
    beta_high : float
        High-frequency (short-timescale) scaling exponent (equals ``beta_single``
        when ``selected_model == "single"``).
    f_break_yr : float or None
        Estimated break frequency in cycles per period (``yr^-1`` when ``period=365.25``),
        or ``None`` when ``selected_model == "single"``.
    period_break_yr : float or None
        Estimated break period ``1 / f_break_yr`` in period units (years), or ``None``.
    kozlowski_ratio : float or None
        Ratio ``span_yr / period_break_yr`` measuring how many break cycles fit inside
        the observation baseline, or ``None``.
    break_resolvable : bool
        ``True`` if both Kozlowski (``kozlowski_ratio >= 5.0``) and Nyquist
        (``f_break_yr <= 0.4 * f_nyq_yr``) resolution criteria hold.
    nugget_fraction : float or None
        Estimated share of residual variance attributable to an uncorrelated nugget
        plus super-resolved aliasing floor, or ``None``.
    delta_evidence : float
        Model-selection evidence favoring the bilinear model over single power law
        (Laplace log Bayes factor ``ln B_10`` for REML-Bochner GP; ``0.5 * delta_BIC``
        for Regularized SF).
    runtime_sec : float
        Wall-clock estimation time in seconds.
    diagnostics : dict of str to Any
        Estimator-specific diagnostic quantities (e.g., marginal log-evidences,
        conditioning metrics, IRLS weights, empirical lag bins).
    """

    method: str
    selected_model: str  # "single", "convex", or "concave"
    beta_single: float
    beta_low: float
    beta_high: float
    f_break_yr: float | None
    period_break_yr: float | None
    kozlowski_ratio: float | None
    break_resolvable: bool
    nugget_fraction: float | None
    delta_evidence: float
    runtime_sec: float
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation of this result."""
        return {
            "method": self.method,
            "selected_model": self.selected_model,
            "beta_single": float(self.beta_single),
            "beta_low": float(self.beta_low),
            "beta_high": float(self.beta_high),
            "f_break_yr": None if self.f_break_yr is None else float(self.f_break_yr),
            "period_break_yr": None if self.period_break_yr is None else float(self.period_break_yr),
            "kozlowski_ratio": None if self.kozlowski_ratio is None else float(self.kozlowski_ratio),
            "break_resolvable": bool(self.break_resolvable),
            "nugget_fraction": None if self.nugget_fraction is None else float(self.nugget_fraction),
            "delta_evidence": float(self.delta_evidence),
            "runtime_sec": float(self.runtime_sec),
            "diagnostics": _to_builtin(self.diagnostics),
        }

    def summary(self) -> str:
        """Return a concise single-line text summary of the scaling estimate."""
        ev_label = "logBF" if self.method.startswith("reml_bochner_gp") else "deltaBIC"
        nug_str = (
            "nugget=n/a"
            if self.nugget_fraction is None
            else f"nugget={100.0 * float(self.nugget_fraction):.1f}%"
        )
        if self.selected_model == "single" or self.period_break_yr is None:
            core = f"beta={self.beta_single:.2f}"
        else:
            res_tag = "resolvable" if self.break_resolvable else "under-resolved"
            core = f"beta={self.beta_low:.2f}->{self.beta_high:.2f}, P_b={self.period_break_yr:.2f}yr [{res_tag}]"
        return (
            f"{self.method}: {self.selected_model} "
            f"({core}, {nug_str}, {ev_label}={self.delta_evidence:.2f}, {self.runtime_sec:.2f}s)"
        )


def prepare_series(
    times: np.ndarray,
    y: np.ndarray,
    covariates: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Validate and sort (times, y, covariates) in ascending time order."""
    t = np.asarray(times, dtype=np.float64)
    vals = np.asarray(y, dtype=np.float64)
    if t.ndim != 1 or vals.ndim != 1 or t.shape[0] != vals.shape[0]:
        raise ValueError(
            f"times and y must be 1D arrays of equal length; got {t.shape} and {vals.shape}"
        )
    if t.shape[0] < 12:
        raise ValueError(f"At least 12 observations are required; got {t.shape[0]}")
    if not (np.all(np.isfinite(t)) and np.all(np.isfinite(vals))):
        raise ValueError("times and y must contain only finite values")

    cov_arr: np.ndarray | None = None
    if covariates is not None:
        cov_arr = np.asarray(covariates, dtype=np.float64)
        if cov_arr.ndim == 1:
            cov_arr = cov_arr[:, None]
        if cov_arr.ndim != 2 or cov_arr.shape[0] != t.shape[0]:
            raise ValueError(
                f"covariates must have shape (N,) or (N, q) with N={t.shape[0]}; got {cov_arr.shape}"
            )
        if not np.all(np.isfinite(cov_arr)):
            raise ValueError("covariates must contain only finite values")

    if np.any(np.diff(t) < 0.0):
        order = np.argsort(t, kind="mergesort")
        t = t[order]
        vals = vals[order]
        if cov_arr is not None:
            cov_arr = cov_arr[order]

    if t[-1] <= t[0]:
        raise ValueError("Time span t_max - t_min must be strictly positive")

    return t, vals, cov_arr


def build_design_matrix(
    times: np.ndarray,
    harmonics: int = 2,
    period: float = DAYS_PER_YEAR,
    include_trend: bool = True,
    covariates: np.ndarray | None = None,
) -> np.ndarray:
    """Build nuisance design X = [1, trend_yr, cos/sin harmonics, covariates]."""
    t = np.asarray(times, dtype=np.float64)
    cols = [np.ones_like(t)]
    if include_trend:
        cols.append((t - float(np.mean(t))) / float(period))
    for k in range(1, harmonics + 1):
        ang = 2.0 * np.pi * k * t / float(period)
        cols.append(np.cos(ang))
        cols.append(np.sin(ang))
    X = np.column_stack(cols)
    if covariates is not None:
        C = np.asarray(covariates, dtype=np.float64)
        if C.ndim == 1:
            C = C[:, None]
        if C.ndim != 2 or C.shape[0] != t.shape[0]:
            raise ValueError(
                f"covariates must have shape (N,) or (N, q) with N={t.shape[0]}; got {C.shape}"
            )
        X = np.column_stack([X, C])
    return X


def build_contrast_basis(X: np.ndarray, rcond: float = 1e-12) -> tuple[np.ndarray, int]:
    """Return orthonormal null-space basis Q (Q^T X = 0) and numerical rank via pivoted QR."""
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim == 1:
        X_arr = X_arr[:, None]
    n, _ = X_arr.shape
    svals = linalg.svdvals(X_arr)
    rank = int(np.sum(svals > rcond * svals[0])) if svals.size > 0 and svals[0] > 0.0 else 0
    if rank >= n:
        raise ValueError(f"Design matrix rank ({rank}) >= sample size ({n})")
    Q_full, _, _ = linalg.qr(X_arr, mode="full", pivoting=True)
    return Q_full[:, rank:], rank


def ols_residuals(
    times: np.ndarray,
    y: np.ndarray,
    harmonics: int = 2,
    period: float = DAYS_PER_YEAR,
    include_trend: bool = True,
    covariates: np.ndarray | None = None,
) -> np.ndarray:
    """Project out nuisance design X via OLS for nonparametric spectral/fluctuation estimators."""
    X = build_design_matrix(
        times,
        harmonics=harmonics,
        period=period,
        include_trend=include_trend,
        covariates=covariates,
    )
    coef, _, _, _ = linalg.lstsq(X, y)
    return y - X @ coef


def compute_kozlowski_metrics(
    span_days: float,
    dt_med_days: float,
    f_break_yr: float | None,
    period: float = DAYS_PER_YEAR,
) -> tuple[float | None, float | None, bool]:
    """Compute (period_break_yr, kozlowski_ratio = T / P_b, break_resolvable)."""
    if f_break_yr is None or not np.isfinite(f_break_yr) or f_break_yr <= 0.0:
        return None, None, False
    span_yr = float(span_days) / float(period)
    period_break_yr = 1.0 / float(f_break_yr)
    kozlowski_ratio = span_yr / period_break_yr
    f_nyq_yr = float(period) / (2.0 * max(float(dt_med_days), 1e-6))
    resolvable = bool((kozlowski_ratio >= 5.0) and (float(f_break_yr) <= 0.4 * f_nyq_yr))
    return float(period_break_yr), float(kozlowski_ratio), resolvable
