"""fgta_wq: fractal (1/f^beta) beta estimation, calibrated trend tests and flow/sponge decomposition
for irregular monthly water-quality grab samples (with optional daily discharge).

Main entry points
-----------------
estimate_beta(t, y, X)            alias-exact REML beta with profile CI (optionally QA-anchored nugget)
signal_test(t, y, X0, x1, B)      parametric-bootstrap-calibrated test of a trend / step / interaction
monthly_signal_test(t, y, X0, x1) the same on calendar-month means of a daily (sensor) record of 5+ years
sen_slope(x, y, seasons)          the Sen / seasonal Sen slope, descriptive (as LWP-TRENDS / MannKS; no test)
censored_sen_slope(x, y, cens)    the same with non-detects: LWP-TRENDS rule or Akritas-Theil-Sen
predict(t, y, X, t_new, X_new)    kriged prediction of new grabs (held-out skill, gap filling)
decompose(t, y, blocks)           level + seasonal + flow + sponge + trend + fractal + noise
decompose_bands(t, y, blocks, daily, q=Q)  posterior bands for the daily components, concentration and loads
flow_features(...)                same-day flow and antecedent-storage ('sponge') covariates
bend_test(t, y, X0, t0)           a trend whose slope changes at a date given in advance
change_tests(t, y, X0, signals)   several pre-specified change tests (steps, ramps, drivers, C-Q changes)
step_against_rivers(river, others, t0)  did the river change more at a known date than comparison rivers? (experimental)
regional_test(sites, B)           pooled regional trend / signal and beta across correlated sites; confidence that
                                  most sites change in one direction (Snelder et al. 2022)
step_scan(t, y, X0, B)            one level step at an unknown date (experimental): calibrated sup-t test, rough date/size intervals
impute_censored(t, y, cens, dl, X)          kriging imputation of values below a reporting limit
censored_signal_test(t, y, cens, dl, X0, x1) trend test whose bootstrap replicates are censored at the same limits
flow_memory(t, y, q_day, q)       half-life of the flow-storage (wet/dry spell) effect on concentration
ttd_profile / pool_ttd / washout_envelope   gamma travel-time tau0 and zero-input washout envelopes (experimental)
load_apportionment(t, c, q)       flow-independent (point-like) vs flow-dependent (diffuse) share of concentration
site_report(t, y, q_day, q, ...)  everything above on one record: plain-English summary, table row and figure
detectable_trend(t_plan, noise)    the trend a planned sampling schedule could detect (monitoring design)
fixcheck.check_table(samples)     could a fix at a discharge be seen in the river? (experimental; needs pandas:
                                  `from fgta_wq import fixcheck`)
"""

from importlib.metadata import PackageNotFoundError, version as _version

try:
    __version__ = _version("fgta-wq")
except PackageNotFoundError:  # running from a source tree that is not installed
    __version__ = "unknown"

from .bands import DecompositionBands, decompose_bands
from .censor import censored_signal_test, impute_censored
from .sen import censored_sen_slope, sen_slope
from .compare import (FlowDifference, MemoryDifference, PersistenceSideBySide, SiteComparison,
                      compare_sites)
from .changes import (BendTest, ChangeTable, RiverComparison, bend_test, change_tests, cq_drift, cq_step, driver_column, ramp_column,
                      step_against_rivers, step_column)
from .covariance import BETA_GRID_DEFAULT, M_DEFAULT, acf_row, simulate_daily
from .decompose import Decomposition, Prediction, decompose, predict
from .design import ewma, flow_features, harmonics, trend_column
from .engine import FitResult, FractalEngine
from .plan import DesignResult, NoiseModel, compare_designs, detectable_trend, sampling_days
from .memory import (FlowMemory, LoadApportionment, TTDProfile, WashoutEnvelope, flow_memory, load_apportionment,
                     pool_ttd, ttd_profile, washout, washout_envelope)
from .report import SiteReport, default_limits, site_report
from .regional import (AggregateDirection, PooledEstimate, RegionalResult, aggregate_direction, regional_test,
                       simulate_joint_noise)
from .scan import StepScan, step_scan
from .trend import (CONFIDENCE_SCALES, SignalTest, confidence_category, monthly_signal_test, pct_per_decade,
                    signal_test)


def estimate_beta(t_days, y, X, nugget_prior=None, **engine_kw) -> FitResult:
    """REML estimate of beta given the full mean design X (intercept, season, trend, covariates).

    nugget_prior : optional (variance, log_sd): log-normal prior on the nugget variance in data
        units, e.g. from QA field duplicates. Duplicates usually capture only part of the nugget
        (not sub-daily variability), so use a generous log_sd (0.5-1.0).
    """
    return FractalEngine(t_days, y, X, None, **engine_kw).fit(False, nugget_prior=nugget_prior)


__all__ = [
    "DecompositionBands", "decompose_bands", "compare_sites", "SiteComparison", "FlowDifference", "MemoryDifference",
    "PersistenceSideBySide", "sen_slope", "censored_sen_slope",
    "BETA_GRID_DEFAULT", "M_DEFAULT", "acf_row", "simulate_daily", "Decomposition", "decompose", "ewma",
    "flow_features", "harmonics", "trend_column", "FitResult", "FractalEngine",
    "CONFIDENCE_SCALES", "SignalTest", "confidence_category", "pct_per_decade", "signal_test", "monthly_signal_test",
    "estimate_beta",
    "BendTest", "bend_test", "ChangeTable", "change_tests", "cq_drift", "cq_step", "driver_column", "ramp_column", "step_column",
    "RiverComparison", "step_against_rivers",
    "Prediction", "predict", "PooledEstimate", "RegionalResult", "regional_test", "simulate_joint_noise",
    "AggregateDirection", "aggregate_direction",
    "StepScan", "step_scan", "censored_signal_test", "impute_censored",
    "FlowMemory", "LoadApportionment", "TTDProfile", "WashoutEnvelope", "flow_memory", "load_apportionment",
    "pool_ttd", "ttd_profile", "washout", "washout_envelope", "SiteReport", "default_limits", "site_report",
    "DesignResult", "NoiseModel", "compare_designs", "detectable_trend", "sampling_days",
]
