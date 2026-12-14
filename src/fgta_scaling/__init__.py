"""Standalone continuous-time fractal and bilinear spectral scaling module for FractalGTA.

Primary API
-----------
- ``trend_test`` -> ``TrendResult``: linear-trend test whose p-values account for uncertain
  persistence (plug-in, beta-integrated and Berger-Boos robust), with the p-value as a function
  of beta.
- ``uniform_trend_test`` -> ``UniformTrendResult``: linear-trend test whose false-trend rate is
  at most alpha for every beta up to a cap (default 2) and every nugget fraction, with the
  tipping-point beta, a slope interval valid over the same set and the smallest detectable trend.
- ``estimate_beta`` -> ``BetaEstimate``: single-slope beta with a likelihood-ratio interval,
  posterior, and a status saying whether the record determines beta (recommended for beta).
- ``estimate_scaling`` -> ``ScalingAssessment``: recommended production workflow
  pairing ``estimate_reml_bochner_gp`` (Gaussian or Student-t ``robust=True``)
  with the fast ``estimate_regularized_sf`` cross-check and agreement triage.
- ``estimate_reml_bochner_gp`` -> ``BilinearScalingResult``: primary calibrated
  REML-Bochner GP estimator with exact Laplace+1D model evidence.
- ``estimate_regularized_sf`` -> ``BilinearScalingResult``: fast regularized
  second-order structure-function inversion estimator.

Diagnostic & Benchmark Utilities
--------------------------------
- ``estimate_mad_haar``, ``estimate_multitaper_nufft``: comparative scaling
  estimators evaluated during benchmarking.
- ``compute_empirical_sf``, ``compute_irregular_multitaper_psd``,
  ``compute_mad_haar_curve``, ``eval_psd``, ``eval_bochner_variogram``,
  ``make_irregular_mask``, ``simulate_continuous_psd``.
"""

from .beta_inference import BetaEstimate, estimate_beta
from .kendall_check import KendallCheck, kendall_false_trend_rate
from .mad_haar import compute_mad_haar_curve, estimate_mad_haar
from .multitaper_nufft import compute_irregular_multitaper_psd, estimate_multitaper_nufft
from .psd_models import (
    DEFAULT_CONVEX_KAPPA,
    F_REF_DAY,
    BochnerQuadratureGrid,
    build_bochner_grid,
    build_cancellation_free_fourier_basis,
    eval_bochner_variogram,
    eval_psd,
    eval_psd_and_grads,
)
from .regularized_sf import compute_empirical_sf, estimate_regularized_sf
from .reml_bochner_gp import estimate_reml_bochner_gp
from .synthetic import make_irregular_mask, simulate_continuous_psd
from .trend_inference import TrendResult, trend_test
from .uniform_trend import UniformTrendResult, uniform_trend_test
from .types import (
    DAYS_PER_YEAR,
    BilinearScalingResult,
    build_contrast_basis,
    build_design_matrix,
    compute_kozlowski_metrics,
    ols_residuals,
    prepare_series,
)
from .workflow import ScalingAssessment, estimate_scaling

__all__ = [
    "BetaEstimate",
    "estimate_beta",
    "TrendResult",
    "trend_test",
    "UniformTrendResult",
    "uniform_trend_test",
    "KendallCheck",
    "kendall_false_trend_rate",
    "BilinearScalingResult",
    "BochnerQuadratureGrid",
    "DAYS_PER_YEAR",
    "DEFAULT_CONVEX_KAPPA",
    "F_REF_DAY",
    "ScalingAssessment",
    "build_bochner_grid",
    "build_cancellation_free_fourier_basis",
    "build_contrast_basis",
    "build_design_matrix",
    "compute_empirical_sf",
    "compute_irregular_multitaper_psd",
    "compute_kozlowski_metrics",
    "compute_mad_haar_curve",
    "estimate_mad_haar",
    "estimate_multitaper_nufft",
    "estimate_regularized_sf",
    "estimate_reml_bochner_gp",
    "estimate_scaling",
    "eval_bochner_variogram",
    "eval_psd",
    "eval_psd_and_grads",
    "make_irregular_mask",
    "ols_residuals",
    "prepare_series",
    "simulate_continuous_psd",
]
