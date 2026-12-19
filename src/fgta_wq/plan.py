"""Monitoring design: the trend a planned sampling schedule could detect, before any sample is taken.

Under persistent (1/f^beta) noise the detectable trend is set mostly by the record's length, not by how often it is
sampled: slow wander does not average out with more samples, measurement scatter does. `detectable_trend` makes that
concrete for a planned schedule, from the noise of an existing record (`NoiseModel.from_record`) or from assumed
values.

The noise model is the package's own: a daily 1/f^beta process plus a white nugget, around a seasonal mean (and any
other nuisance columns). Its size is given as `sd_year`, the standard deviation of the noise within one year, and
`white_share`, the share of that variance that is white. Both are the same for any record length, so plans of
different lengths can be compared on one scale.

Two answers:
- `mdt_exact`: generalised least squares with the noise parameters known. Instant; a lower bound.
- `mdt_calibrated` (calibrate=True): the trend that `signal_test` itself detects with the given power on records
  simulated from the noise model on the planned dates, so it includes the cost of estimating beta and the nugget.
  Adding a trend theta to a record moves its estimate by exactly theta and leaves its SE and bootstrap critical value
  unchanged, so the power at every theta is read from the same trend-free records: record j rejects when
  |t_j + theta / se_j| > c_j. Slower (one engine build and n_records bootstrap tests). `mdt_reported` is the median of
  what those records would each report as their own minimum detectable trend.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np
from scipy import stats

from .covariance import BETA_GRID_DEFAULT, M_DEFAULT, acf_row, cov_matrix, lag_matrix
from .design import DAYS_PER_YEAR, harmonics, trend_column
from .engine import FitResult, FractalEngine, contrast_basis
from .trend import pct_per_decade, signal_test


def sampling_days(years: float, per_year: float, start_day: int = 0, jitter_days: float = 0.0,
                  missing: float = 0.0, rng=None) -> np.ndarray:
    """Integer sample days of a regular schedule: `per_year` samples a year for `years` years from `start_day`,
    each moved by up to +-jitter_days and a share `missing` dropped at random."""
    rng = np.random.default_rng(rng)
    n = int(round(years * per_year))
    t = start_day + np.arange(n) * DAYS_PER_YEAR / per_year
    if jitter_days:
        t = t + rng.uniform(-jitter_days, jitter_days, n)
    t = np.unique(np.rint(t).astype(int))
    if missing:
        t = np.sort(rng.choice(t, size=int(round(t.size * (1 - missing))), replace=False))
    return t


def _within_year_var(beta: float, M: int = M_DEFAULT, days: int = 365) -> float:
    """Expected variance, within a window of `days` consecutive days, of the daily process with covariance
    acf_row(beta): R(0) - mean over all pairs in the window of R(|i - j|)."""
    R = acf_row(beta, M)[:days]
    k = np.arange(1, days)
    return float(R[0] - (R[0] + 2.0 * np.sum((1.0 - k / days) * R[1:])) / days)


@dataclass
class NoiseModel:
    beta: float           # persistence exponent of the 1/f^beta part
    white_share: float    # share of the within-year noise variance that is white (nugget)
    sd_year: float        # SD of the noise within one year, in data units (log10 units for log10 data)

    @classmethod
    def from_record(cls, t_days, y, X0, M: int = M_DEFAULT, **engine_kw) -> "NoiseModel":
        """The noise of an existing record (recommended): beta at the posterior median of a fit with a trend column,
        and the nugget and scale best supported at that beta (posterior mode over the nugget grid). X0: the record's
        nuisance design, without the trend. More stable than the single REML optimum (`from_fit`), which can sit on
        the 'very red signal plus large nugget' ridge."""
        t = np.asarray(t_days, float)
        eng = FractalEngine(t, np.asarray(y, float), X0, trend_column(t)[:, None], M=M, **engine_kw)
        fit = eng.fit(True)
        bi = int(np.argmin(np.abs(eng.betas[: eng.n_pl] - fit.beta)))
        ll, _, _, s2 = eng.loglik_grid(eng._rotate(eng.z[:, None]), True)
        ei = int(np.argmax(ll[bi, :, 0] + eng.log_w_eta))
        return cls._from_params(float(eng.betas[bi]), float(s2[bi, ei, 0]), float(eng.etas[ei]), eng.sc[bi], M)

    @classmethod
    def from_fit(cls, fit: FitResult, t_days, X0, M: int = M_DEFAULT, betas=BETA_GRID_DEFAULT) -> "NoiseModel":
        """The noise at the REML optimum of an existing fit: `fit` from signal_test(...).fit_h1 (or estimate_beta),
        with the record's sample days and the nuisance design X0 of that fit (without the tested column). These are
        the noise parameters the trend test simulates its null from. The optimum must be a power-law shape."""
        if fit.bi >= len(betas):
            raise ValueError("the fit's optimum is not a power-law shape; refit with the default noise family")
        b = float(betas[fit.bi])
        U0 = contrast_basis(np.asarray(X0, float))
        C = U0.T @ cov_matrix(b, lag_matrix(np.asarray(t_days, float)), M) @ U0
        return cls._from_params(b, fit.sigma2, fit.eta, np.trace(C) / U0.shape[1], M)

    @classmethod
    def _from_params(cls, beta, sigma2, eta, sc, M):
        a = sigma2 / sc                                        # data-unit scale of acf_row(beta)
        v_sig = a * _within_year_var(beta, M)
        v_white = sigma2 * eta
        return cls(beta=beta, white_share=float(v_white / (v_sig + v_white)), sd_year=float(np.sqrt(v_sig + v_white)))

    def scales(self, M: int = M_DEFAULT):
        """(a, nugget variance): the covariance of the noise at days t is a * acf_row(beta)[lags] + nugget * I."""
        v = self.sd_year ** 2
        return (1.0 - self.white_share) * v / _within_year_var(self.beta, M), self.white_share * v


@dataclass
class DesignResult:
    n: int
    years: float
    mdt_exact: float                 # per year (data units); lower bound with the noise known
    se_exact: float
    mdt_calibrated: float = float("nan")      # the bootstrap test's power reaches `power` here (simulated records)
    mdt_reported: float = float("nan")        # median of the MDT each simulated record reports for itself
    mdt_reported_range: tuple = (float("nan"), float("nan"))      # its 25-75% range
    power: float = 0.8
    alpha: float = 0.05
    log10: bool = True
    mdt_records: np.ndarray | None = field(repr=False, default=None)

    @property
    def mdt(self) -> float:
        """The calibrated value when computed, else the exact one."""
        return self.mdt_calibrated if np.isfinite(self.mdt_calibrated) else self.mdt_exact

    def pct_per_decade(self, direction: str = "down") -> float:
        """The detectable trend as % change per decade (log10 data): a decline ("down", negative) or a rise ("up")."""
        return pct_per_decade(-self.mdt if direction == "down" else self.mdt)

    def summary(self) -> str:
        def f(v):
            if self.log10:
                return f"{pct_per_decade(-v):+.0f}% / {pct_per_decade(v):+.0f}% per decade"
            return f"+-{10 * v:.3g} per decade"
        s = f"{self.n} samples over {self.years:.1f} yr, detectable with {self.power:.0%} power: "
        if np.isfinite(self.mdt_calibrated):
            lo, hi = self.mdt_reported_range
            s += (f"{f(self.mdt_calibrated)} (noise known: {f(self.mdt_exact)}; single records would report "
                  f"{f(self.mdt_reported)}, half of them between {f(lo)} and {f(hi)})")
        else:
            s += f"{f(self.mdt_exact)} with the noise known (a lower bound; calibrate=True for the test's own value)"
        return s


def detectable_trend(t_days, noise: NoiseModel, X0=None, power: float = 0.8, alpha: float = 0.05,
                     calibrate: bool = False, n_records: int = 100, B: int = 199, log10: bool = True,
                     M: int = M_DEFAULT, rng=None, **engine_kw) -> DesignResult:
    """The smallest linear trend (per year, data units) that a record sampled on `t_days` would detect with the
    given power, under `noise`. X0: nuisance columns on those days (default: intercept and 2 seasonal harmonics).
    Plans that extend an existing record should pass the existing and the planned days together."""
    t = np.asarray(t_days, float)
    X0 = np.column_stack([np.ones(t.size), harmonics(t, 2)]) if X0 is None else np.asarray(X0, float)
    x1 = trend_column(t)
    a, nug = noise.scales(M)
    lags = lag_matrix(t)
    S = a * cov_matrix(noise.beta, lags, M) + nug * np.eye(t.size)
    U0 = contrast_basis(X0)
    A = U0.T @ x1
    se = float(np.sqrt(1.0 / (A @ np.linalg.solve(U0.T @ S @ U0, A))))
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    out = DesignResult(n=int(t.size), years=float((t.max() - t.min()) / DAYS_PER_YEAR), mdt_exact=float(z * se),
                       se_exact=se, power=power, alpha=alpha, log10=log10)
    if not calibrate:
        return out
    rng = np.random.default_rng(rng)
    # simulate on the engine's grid: beta rounded to the grid, (sigma2, eta) matched to the scales above
    eng = FractalEngine(t, np.zeros(t.size), X0, x1[:, None], M=M, **engine_kw)
    bi = int(np.argmin(np.abs(eng.betas - noise.beta)))
    C = eng.U0.T @ cov_matrix(float(eng.betas[bi]), lags, M) @ eng.U0
    sc = np.trace(C) / eng.m0
    a_b, _ = NoiseModel(float(eng.betas[bi]), noise.white_share, noise.sd_year).scales(M)
    sigma2 = a_b * sc
    eta = nug / sigma2
    Z = eng.simulate_contrasts(bi, eta, sigma2, None, n_records, rng)
    tt, se_r, cc, rep = (np.empty(n_records) for _ in range(4))
    for j in range(n_records):
        e = copy.copy(eng)
        e.z = Z[:, j]
        r = signal_test(t, None, X0, x1, B=B, rng=rng, engine=e, ci=False)
        tt[j], se_r[j], cc[j], rep[j] = r.t, r.se, r.critical(alpha), r.mdt(power, alpha)

    def theta_at(sign):
        # record j rejects once sign * theta > se_j (c_j - sign * t_j) (the far branch, as in SignalTest.mdt)
        u = np.sort(se_r * (cc - sign * tt))
        return float(max(u[int(np.ceil(power * u.size)) - 1], 0.0))

    out.mdt_calibrated = max(theta_at(1.0), theta_at(-1.0))
    out.mdt_reported = float(np.median(rep))
    out.mdt_reported_range = (float(np.quantile(rep, 0.25)), float(np.quantile(rep, 0.75)))
    out.mdt_records = rep
    return out


def compare_designs(plans: dict, noise: NoiseModel, **kw) -> list:
    """detectable_trend for several plans {name: sample days}; returns [(name, DesignResult), ...]."""
    return [(name, detectable_trend(t, noise, **kw)) for name, t in plans.items()]
