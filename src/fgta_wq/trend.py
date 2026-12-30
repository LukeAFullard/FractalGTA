"""Calibrated tests for a trend (or any fixed signal: known-date step, regime-flip interaction)
under 1/f^beta + nugget noise, by parametric bootstrap of the REML-GLS t statistic.

Why a bootstrap: the plug-in GLS t test treats the estimated (beta, eta) as known. Under strong
persistence beta-hat is uncertain (SD ~0.25 at beta = 1 for 25 yr of monthly data) and the
plug-in test can over-reject. Re-estimating (beta, eta) on every
bootstrap replicate carries that uncertainty into the p-value and the confidence interval.

Power and minimum detectable change. The refit on every replicate keeps the tested column x1 in the
REML model, so adding theta * x1 to a record leaves the (beta, eta) posterior and the SE unchanged and shifts the
estimate by exactly theta. Each null replicate therefore also answers "would this test have rejected had the
true coefficient been theta?": t(theta) = t_null + theta / se_null, judged against the same bootstrap critical value.
`SignalTest.power(theta)` averages that over the replicates, and `mdt(power)` inverts it, with no extra simulation.
`equivalence(margin)` is the two-one-sided-tests (TOST) statement from the confidence interval.

Confidence interval. By the same equivariance, testing H0: theta = theta0 gives the statistic t - theta0 / se against
the same null replicates, so the interval is the set of theta0 the test does not reject: estimate +- c * se, with c
the bootstrap critical value (`critical`). The interval and the p-value therefore always agree (0 lies outside the
(1 - alpha) interval exactly when p_boot <= alpha), and it needs no simulation of its own. A symmetric bootstrap-t
interval also has smaller coverage error than an equal-tailed one (Hall 1992).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

from .engine import FractalEngine, FitResult, _posterior_median


def _rank_k(alpha: float, B: int) -> int:
    """Largest k with (1 + k) / (B + 1) <= alpha: p_boot <= alpha  <=>  #{|t*| >= |t|} <= k. The small tolerance
    absorbs floating-point error in alpha: ci(0.90) passes alpha = 1 - 0.9 = 0.09999999999999998, which would
    otherwise drop k by one (and widen the interval by one rank)."""
    return int(np.floor(alpha * (B + 1) - 1 + 1e-9))


def _critical(t_null, alpha: float) -> float:
    """|t| above which the two-sided bootstrap p-value is <= alpha."""
    a = np.sort(np.abs(np.asarray(t_null, float)))[::-1]
    k = _rank_k(alpha, a.size)
    return float(a[k]) if k >= 0 else np.inf


def _p_increase(t_null, t_obs) -> float:
    """Confidence that the true coefficient is > 0: the share of null replicates below the observed t, counted the
    same way in both directions (ties and the +1 of the p-value split evenly), so that a rise and a fall with the
    same evidence get the same confidence: p_increase(t) = 1 - p_increase(-t) for a symmetric null. Ranges over
    [0.5 / (B + 1), 1 - 0.5 / (B + 1)]."""
    tb = np.asarray(t_null, float)
    return float((np.sum(tb < t_obs) + 0.5 * np.sum(tb == t_obs) + 0.5) / (tb.size + 1))


def _num(v: float) -> str:
    """Signed number rounded for reading: whole numbers from 10, one decimal from 1, two significant digits below."""
    a = abs(v)
    if not np.isfinite(v):
        return "n/a"
    return f"{v:+.0f}" if a >= 10 else f"{v:+.1f}" if a >= 1 else f"{v:+.2g}"


# Wording of the confidence in the direction of a change (a number between 0.5 and 1).
# "lwp" (default): the four categories of Snelder, Fraser and Whitehead (2022, Table 2) and LWP-TRENDS, as used in New
#   Zealand water-quality trend reporting; classes are right-closed (0.95 exactly is "Very likely").
# "ipcc": the IPCC calibrated likelihood language (Mastrandrea et al. 2010); thresholds inclusive.
# "lawa": the five categories of Land, Air, Water Aotearoa trend reporting (very likely / likely improving or
#   degrading at 0.90 and 0.67, otherwise indeterminate); right-closed like "lwp". Pass `better` to site_report to
#   word directions as improving / degrading, as LAWA does.
CONFIDENCE_SCALES = {
    "lwp": (((0.95, "Highly likely"), (0.90, "Very likely"), (0.67, "Likely")), "As likely as not", False),
    "ipcc": (((0.99, "Virtually certain"), (0.90, "Very likely"), (0.66, "Likely")), "About as likely as not", True),
    "lawa": (((0.90, "Very likely"), (0.67, "Likely")), "Indeterminate", False),
}


def confidence_category(p_dir: float, scale: str = "lwp") -> str:
    """Word for the confidence in direction p_dir (0.5 to 1) on the named scale (see CONFIDENCE_SCALES)."""
    if scale not in CONFIDENCE_SCALES:
        raise ValueError(f"scale must be one of {sorted(CONFIDENCE_SCALES)}")
    levels, bottom, inclusive = CONFIDENCE_SCALES[scale]
    for thr, word in levels:
        if p_dir >= thr if inclusive else p_dir > thr:
            return word
    return bottom


@dataclass
class SignalTest:
    estimate: float          # GLS coefficient (per year for a trend column in years)
    se: float
    t: float
    p_boot: float            # two-sided bootstrap p-value (calibrated)
    p_plugin: float          # naive plug-in t-test p-value, for comparison only
    ci95: tuple              # 95% confidence interval (the test inverted; see ci)
    p_increase: float        # bootstrap confidence that the true coefficient is > 0
    p_direction: float       # confidence in the estimated direction, max(p_increase, 1 - p_increase)
    category: str            # its wording on the default scale (confidence_category)
    fit_h1: FitResult
    fit_h0: FitResult
    B: int
    t_null: np.ndarray | None = None      # t of the B null replicates
    se_null: np.ndarray | None = None     # their SEs
    beta_borrowed: float | None = None     # with beta_prior: the record's beta under the prior (posterior median)

    # ------------------------------------------------------------------ power / detectable change
    def critical(self, alpha: float = 0.05) -> float:
        """|t| above which p_boot <= alpha (the bootstrap critical value of the two-sided test)."""
        return _critical(self.t_null, alpha)

    def power(self, theta, alpha: float = 0.05):
        """Probability that the test rejects at level alpha if the true coefficient were theta (scalar or array),
        under the noise model of the null replicates."""
        if self.t_null is None:
            raise ValueError("no null replicates stored")
        c = self.critical(alpha)
        th = np.atleast_1d(np.asarray(theta, float))
        tt = self.t_null[None, :] + th[:, None] / self.se_null[None, :]
        pw = np.mean(np.abs(tt) > c, axis=1)
        return float(pw[0]) if np.ndim(theta) == 0 else pw

    def mdt(self, power: float = 0.8, alpha: float = 0.05, direction: str = "both") -> float:
        """Minimum detectable change: the smallest |theta| (in units of the coefficient, e.g. per year for a trend
        column) that this record's test would detect with the given power. direction "up", "down" or "both" (the
        larger of the two, which are nearly equal)."""
        if self.t_null is None:
            raise ValueError("no null replicates stored")
        c = self.critical(alpha)
        if not np.isfinite(c):
            return np.inf

        def one(sign):
            # replicate j rejects once sign * theta > u_j (the "far" branch). The near branch (replicates already past
            # -c, about alpha/2 of them) only adds power at small theta, so the MDT is the power-quantile of u_j.
            u = np.sort(self.se_null * (c - sign * self.t_null))
            k = int(np.ceil(power * u.size)) - 1
            return float(np.nextafter(max(u[k], 0.0), np.inf))     # just past the k-th threshold

        if direction == "up":
            return one(1.0)
        if direction == "down":
            return one(-1.0)
        return max(one(1.0), one(-1.0))

    def ci(self, level: float = 0.95) -> tuple:
        """Confidence interval at any level: the values theta0 that the test does not reject at 1 - level,
        estimate +- critical(1 - level) * se. It excludes 0 exactly when p_boot <= 1 - level."""
        if self.t_null is None:
            raise ValueError("no null replicates stored")
        if not 0 < level < 1:
            raise ValueError("level must be between 0 and 1")
        c = self.critical(1 - level)
        if not np.isfinite(c):
            raise ValueError(f"a {level:g} interval needs at least {int(np.ceil(1 / (1 - level))) - 1} bootstrap "
                             f"replicates (B = {self.t_null.size}); rerun with a larger B")
        return (self.estimate - c * self.se, self.estimate + c * self.se)

    def equivalence(self, margin: float, alpha: float = 0.05) -> bool:
        """TOST: True if the change is shown to lie inside (-margin, +margin) at level alpha, i.e. the
        (1 - 2 alpha) confidence interval lies inside the margin."""
        lo, hi = self.ci(1 - 2 * alpha)
        return bool(-margin < lo and hi < margin)

    def statement(self, margin: float | None = None, alpha: float = 0.05, power: float = 0.8,
                  scale=lambda v: v, units: str = "per yr") -> str:
        """One-line reporting category: 'change detected', 'no change larger than the margin' (equivalence), or
        'inconclusive', with the largest change consistent with the data and the minimum detectable change.
        scale converts the coefficient for display (e.g. lambda b: pct_per_decade(b) with units='% per decade')."""
        lo, hi = self.ci(1 - alpha)
        f = lambda v: _num(scale(v))
        d = self.mdt(power, alpha)
        mdt_txt = f"detectable with {power:.0%} power: {f(-d)} / {f(d)} {units}"
        if self.p_boot <= alpha:
            return (f"change detected: {f(self.estimate)} {units} ({1 - alpha:.0%} CI {f(lo)} to {f(hi)}); "
                    f"{mdt_txt}")
        if margin is not None and self.equivalence(margin, alpha):
            return (f"no change larger than {f(-margin)} / {f(margin)} {units} (equivalence, TOST at {alpha:g}); "
                    f"estimate {f(self.estimate)}")
        return (f"inconclusive: changes from {f(lo)} to {f(hi)} {units} are consistent with the data; "
                f"{mdt_txt}")

    def summary(self, units: str = "per yr", level: float = 0.95) -> str:
        lo, hi = self.ci(level)
        blo, bhi = self.fit_h1.beta_ci(level)
        return (f"estimate {self.estimate:+.4g} {units} ({100 * level:g}% CI {lo:+.4g} to {hi:+.4g}), "
                f"p_boot={self.p_boot:.3f} [plug-in {self.p_plugin:.3f}], {self.category} "
                f"{'increasing' if self.p_increase >= 0.5 else 'decreasing'} (P={self.p_direction:.2f}); "
                f"beta={self.fit_h1.beta:.2f} [{blo:.2f}, {bhi:.2f}], nugget frac={self.fit_h1.nugget_fraction:.2f}")


def signal_test(t_days, y, X0, x1, B: int = 499, rng=None, engine: FractalEngine | None = None,
                stat: str = "bma", null: str = "h1", beta_prior=None, **engine_kw) -> SignalTest:
    """Test H0: theta = 0 for the single column x1, with nuisance design X0 (must include intercept).

    Statistic (stat="bma"): posterior-averaged GLS coefficient / SD over the (beta, eta) grid.
    Null (null="h1"): replicates simulated with the noise parameters (beta, eta, sigma2) of the
    REML fit that INCLUDES x1, with theta set to 0, re-estimating everything on each replicate.
    The CI inverts the test: the coefficients it does not reject (SignalTest.ci).
    null="h1post" draws the noise parameters per replicate from the posterior of that fit instead; use it with
    noise="robust" (extra non-power-law shapes) as a sensitivity check (docs/user_guide.md, section 13).
    beta_prior: log prior weights over the engine's beta grid, e.g. borrowed from other sites
    (regional.borrowed_beta_prior; validation/simulation/BETA_BORROWING_PROTOCOL.md). The statistic and every replicate
    average over beta under it, and the null is simulated at the record's posterior-median beta under it (eta and
    sigma2 the REML values at that beta). Power-law noise only.
    """
    if null not in ("h1", "h1post"):
        raise ValueError("null must be 'h1' or 'h1post'")
    rng = np.random.default_rng(rng)
    eng = engine if engine is not None else FractalEngine(t_days, y, X0, np.asarray(x1)[:, None], **engine_kw)
    b_borrow = None
    if beta_prior is not None:
        import copy
        lp = np.asarray(beta_prior, float)
        if eng.extra_shapes or lp.shape != (eng.n_pl,):
            raise ValueError("beta_prior needs power-law noise and one log weight per beta grid value")
        eng = copy.copy(eng)
        eng.log_w_shape = lp - np.logaddexp.reduce(lp)
    f1 = eng.fit(True)
    f0 = eng.fit(False)
    est, se, t_obs, _ = eng.refit_tstats(eng.z[:, None], stat=stat)[0]
    p_plug = 2 * stats.t.sf(abs(t_obs), f1.df)
    if beta_prior is not None and null == "h1":
        ll, _, _, s2 = eng.loglik_grid(eng._rotate(eng.z[:, None]), True)
        ll, s2 = ll[..., 0], s2[..., 0]
        lw = np.logaddexp.reduce(ll + eng.log_w_eta[None, :], axis=1) + eng.log_w_shape
        wb = np.exp(lw - lw.max())
        b_borrow = _posterior_median(eng.betas, wb / wb.sum())
        bi = int(np.argmin(np.abs(eng.betas - b_borrow)))
        ei = int(np.argmax(ll[bi]))
        Z0 = eng.simulate_contrasts(bi, float(eng.etas[ei]), float(s2[bi, ei]), None, B, rng)
    elif null == "h1post":
        # noise shape, nugget and scale drawn per replicate from the H1-fit posterior (signal set to 0). Needed when the
        # noise family is flexible (noise="robust"): one best-fitting shape can understate long memory.
        Z0 = eng.simulate_posterior(B, rng, use_X1=True, theta=np.zeros(eng.k))
    else:
        Z0 = eng.simulate_contrasts(f1.bi, f1.eta, f1.sigma2, None, B, rng)
    rb = eng.refit_tstats(Z0, stat=stat)
    tb = rb[:, 2]
    p_boot = (1 + np.sum(np.abs(tb) >= abs(t_obs))) / (B + 1)
    p_inc = _p_increase(tb, t_obs)
    p_dir = max(p_inc, 1.0 - p_inc)
    res = SignalTest(float(est), float(se), float(t_obs), float(p_boot), float(p_plug), (np.nan, np.nan),
                     float(p_inc), float(p_dir), confidence_category(p_dir), f1, f0, B,
                     t_null=tb, se_null=rb[:, 1], beta_borrowed=b_borrow)
    res.ci95 = res.ci(0.95)  # level-ok: the field named ci95 is the 0.95 interval; ci(level) gives any level
    return res


def monthly_signal_test(t_days, y, X0, x1, origin="1970-01-01", min_days: int = 15, B: int = 499, rng=None,
                        stat: str = "bma", **engine_kw) -> SignalTest:
    """signal_test on calendar-month means of a daily record (continuous sensors), with the averaging modelled exactly.

    t_days: distinct integer day numbers of the daily values, day 0 being the date `origin` (which fixes the calendar
    months). y, X0 (nuisance design, with intercept), x1 (tested column): daily values. Months with values on at least
    `min_days` days are kept; y, X0 and x1 are averaged over each kept month's days, and the noise is the daily model
    sigma^2 (K_beta + eta I) averaged over the same days (FractalEngine(support=...)), so neither the gaps nor the
    number of days per month bias the test.

    Validated with min_days = 15 for records of 5 years or more (docs/validation.md section 19): at daily resolution
    the short-period (storm and recession) part of the spectrum makes a single power law overstate persistence, while
    calendar-month means keep only periods of about 60 days and longer, where one slope holds.
    """
    import pandas as pd
    t = np.asarray(t_days, dtype=np.int64)
    if np.unique(t).size != t.size:
        raise ValueError("t_days must be distinct days (one value per day)")
    order = np.argsort(t)
    t = t[order]
    y = np.asarray(y, float)[order]
    X0 = np.asarray(X0, float)[order]
    x1 = np.asarray(x1, float)[order]
    d = pd.Timestamp(origin) + pd.to_timedelta(t, unit="D")
    mon = (d.year * 12 + d.month - 1).to_numpy()
    groups = [np.flatnonzero(mon == m) for m in np.unique(mon)]
    groups = [g for g in groups if g.size >= min_days]
    if len(groups) < X0.shape[1] + 3:
        raise ValueError("too few months with at least min_days values")
    used = np.concatenate(groups)
    ym = np.array([y[g].mean() for g in groups])
    X0m = np.array([X0[g].mean(axis=0) for g in groups])
    x1m = np.array([x1[g].mean() for g in groups])
    tm = np.array([t[g].mean() for g in groups])
    eng = FractalEngine(tm, ym, X0m, x1m[:, None], support=[t[g] for g in groups], support_X0=X0[used],
                        **engine_kw)
    return signal_test(tm, ym, X0m, x1m, B=B, rng=rng, engine=eng, stat=stat)


def pct_per_decade(slope_log10_per_yr: float) -> float:
    """Convert a slope in log10 units per year to % change per decade."""
    return (10.0 ** (10.0 * slope_log10_per_yr) - 1.0) * 100.0
