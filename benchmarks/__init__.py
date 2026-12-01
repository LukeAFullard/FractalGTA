"""Stage 1 FGTA benchmark generators, competitors, and Monte Carlo runners (v5.3)."""

from .competitors import (
    fit_hamed_rao_mk,
    fit_lennartz_bunde_dfa2,
    fit_oracle_gls,
    fit_reml_regime_selection,
    fit_seasonal_mann_kendall,
    fit_self_normalized_wilcoxon,
    fit_stationary_fgn_gls,
)
from .generators import (
    DEFAULT_OU_LAMBDA_MAX,
    DEFAULT_PHYSICAL_CUTOFF_DAYS,
    exact_fgn_fbm_ou_cov,
    generate_exact_fgn_fbm_ou,
    generate_fgta_variogram,
    generate_spectral_fft,
    make_core_masks,
)

__all__ = [
    "DEFAULT_OU_LAMBDA_MAX",
    "DEFAULT_PHYSICAL_CUTOFF_DAYS",
    "exact_fgn_fbm_ou_cov",
    "fit_hamed_rao_mk",
    "fit_lennartz_bunde_dfa2",
    "fit_oracle_gls",
    "fit_reml_regime_selection",
    "fit_seasonal_mann_kendall",
    "fit_self_normalized_wilcoxon",
    "fit_stationary_fgn_gls",
    "generate_exact_fgn_fbm_ou",
    "generate_fgta_variogram",
    "generate_spectral_fft",
    "make_core_masks",
]
