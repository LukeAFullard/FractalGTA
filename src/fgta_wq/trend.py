"""Calibrated tests for a trend (or any fixed signal: known-date step, regime-flip interaction)
under 1/f^beta + nugget noise, by parametric bootstrap of the REML-GLS t statistic.

Why a bootstrap: the plug-in GLS t test treats the estimated (beta, eta) as known. Under strong
persistence beta-hat is uncertain (SD ~0.25 at beta = 1 for 25 yr of monthly data) and the
plug-in test over-rejects (7-11% at nominal 5% in our checks). Re-estimating (beta, eta) on every
bootstrap replicate carries that uncertainty into the p-value and the confidence interval.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

from .engine import FractalEngine, FitResult


def confidence_category(p_dir: float) -> str:
    if p_dir >= 0.99:
        return "Virtually certain"
    if p_dir >= 0.90:
        return "Very likely"
    if p_dir >= 0.67:
        return "Likely"
    return "As likely as not"


@dataclass
class SignalTest:
    estimate: float          # GLS coefficient (per year for a trend column in years)
    se: float
    t: float
    p_boot: float            # two-sided bootstrap p-value (calibrated)
    p_plugin: float          # naive plug-in t-test p-value, for comparison only
    ci95: tuple              # bootstrap-t interval
    p_increase: float        # bootstrap confidence that the true coefficient is > 0
    p_direction: float
    category: str
    fit_h1: FitResult
    fit_h0: FitResult
    B: int

    def summary(self, units: str = "per yr") -> str:
        lo, hi = self.ci95
        return (f"estimate {self.estimate:+.4g} {units} (95% CI {lo:+.4g} to {hi:+.4g}), p_boot={self.p_boot:.3f} "
                f"[plug-in {self.p_plugin:.3f}], {self.category} {'increasing' if self.p_increase >= 0.5 else 'decreasing'} "
                f"(P={self.p_direction:.2f}); beta={self.fit_h1.beta:.2f} [{self.fit_h1.beta_ci95[0]:.2f}, "
                f"{self.fit_h1.beta_ci95[1]:.2f}], nugget frac={self.fit_h1.nugget_fraction:.2f}")


def signal_test(t_days, y, X0, x1, B: int = 499, rng=None, engine: FractalEngine | None = None,
                ci: bool = True, stat: str = "bma", null: str = "h1", **engine_kw) -> SignalTest:
    """Test H0: theta = 0 for the single column x1, with nuisance design X0 (must include intercept).

    Statistic (stat="bma"): posterior-averaged GLS coefficient / SD over the (beta, eta) grid.
    Null (null="h1"): replicates simulated with the noise parameters (beta, eta, sigma2) of the
    REML fit that INCLUDES x1, with theta set to 0, re-estimating everything on each replicate.
    (null="h0" fits the noise without x1; that reads any real trend as extra persistence and was
    badly conservative in our calibration study.) The CI is a bootstrap-t interval from the same fit.
    null="h1post" draws the noise parameters per replicate from the H1-fit posterior instead; use it with
    noise="robust" (extra non-power-law shapes) as a sensitivity check (guide section 3.2a).
    """
    rng = np.random.default_rng(rng)
    eng = engine if engine is not None else FractalEngine(t_days, y, X0, np.asarray(x1)[:, None], **engine_kw)
    f1 = eng.fit(True)
    f0 = eng.fit(False)
    est, se, t_obs, _ = eng.refit_tstats(eng.z[:, None], stat=stat)[0]
    p_plug = 2 * stats.t.sf(abs(t_obs), f1.df)
    if null == "h1post":
        # noise shape, nugget and scale drawn per replicate from the H1-fit posterior (signal set to 0). Needed when the
        # noise family is flexible (noise="robust"): one best-fitting shape can understate long memory.
        Z0 = eng.simulate_posterior(B, rng, use_X1=True, theta=np.zeros(eng.k))
    else:
        fn = f1 if null == "h1" else f0
        Z0 = eng.simulate_contrasts(fn.bi, fn.eta, fn.sigma2, None, B, rng)
    tb = eng.refit_tstats(Z0, stat=stat)[:, 2]
    p_boot = (1 + np.sum(np.abs(tb) >= abs(t_obs))) / (B + 1)
    p_up = (1 + np.sum(tb >= t_obs)) / (B + 1)      # one-sided p for H1: theta > 0
    p_inc = 1.0 - p_up
    p_dir = max(p_inc, 1.0 - p_inc)
    if ci:
        if null == "h1post":
            Z1 = eng.simulate_posterior(B, rng, use_X1=True, theta=np.full(eng.k, est))
        else:
            Z1 = eng.simulate_contrasts(f1.bi, f1.eta, f1.sigma2, [est], B, rng)
        r = eng.refit_tstats(Z1, stat=stat)
        tstar = (r[:, 0] - est) / r[:, 1]
        q_lo, q_hi = np.quantile(tstar, [0.025, 0.975])
        ci95 = (est - q_hi * se, est - q_lo * se)
    else:
        ci95 = (np.nan, np.nan)
    return SignalTest(float(est), float(se), float(t_obs), float(p_boot), float(p_plug), ci95,
                      float(p_inc), float(p_dir), confidence_category(p_dir), f1, f0, B)


def pct_per_decade(slope_log10_per_yr: float) -> float:
    """Convert a slope in log10 units per year to % change per decade."""
    return (10.0 ** (10.0 * slope_log10_per_yr) - 1.0) * 100.0
