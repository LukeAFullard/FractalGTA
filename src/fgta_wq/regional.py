"""Regional partial pooling of trends (or any common signal) and of beta across sites.

Why pooling needs care under 1/f noise
--------------------------------------
Rivers in one region share weather: their slow 1/f wander is correlated. A wet decade raises (or lowers)
concentrations at every site at once, so the sites' trend *errors* are correlated. A standard meta-analysis that
treats the sites as independent then counts one regional wet decade as K independent pieces of evidence and reports
false regional trends far too often (see validation/simulation/regional_pooling.py).

Model
-----
Each site keeps its own noise model, 1/f^beta_i + nugget, fitted by the usual REML. Across sites, the fractal parts
are joined with constant coherence: the cross-spectrum of sites i and j is rho_ij * sqrt(S_i S_j), so each site keeps
its own beta. Nuggets are independent. rho is estimated from the correlation of the sites' annual-mean residuals,
bias-corrected by simulation (detrending and the nugget both pull the raw estimate towards zero).

Joint parametric bootstrap
--------------------------
B joint draws of all sites' noise are simulated on one daily calendar and refitted site by site exactly as
`signal_test` does (BMA estimate and SD, re-estimating beta and nugget). This gives (i) each site's calibrated p-value
and (ii) the joint null distribution of the sites' studentised estimates, including their correlation. Four choices
keep the pooled null honest, each found necessary in validation/simulation/regional_pooling.py:
  * pooling is done on the studentised scale (estimate / its own SD, draw by draw), as raw estimates' bootstrap
    spread depends on the uncertain fitted beta (raw pooling: 14% false positives with independent sites);
  * the null is simulated at each site's POOLED beta, because single-site betas scatter more than the true ones and
    that understates the cross-site correlation of trend errors;
  * each draw gets its own coherence, spread like the estimator's simulated error;
  * random-effects draws take their between-site SD tau from its REML likelihood rather than the point estimate.
Pooled estimates:

  common     GLS combination of the studentised site estimates: tests "no change at any site", with power aimed at a
             shared direction. Its weights can be uneven or negative when sites differ; read the estimate when tau ~ 0.
  random     random-effects mean, heterogeneity tau^2 by REML: tests "the regional mean change is zero" while
             allowing sites to differ.
  naive      the textbook independent inverse-variance meta-analysis, reported only for comparison.
  shrunken   per-site estimates pulled toward the regional mean by the random-effects model (BLUP).

Calibration (8 sites, coherence 0.5): the pooled tests run at about 6-9% at nominal 5%, the naive meta-analysis at
28-43%. Treat pooled p-values between 0.01 and 0.05 as moderate evidence.

Beta pooling: each site's marginal likelihood over the beta grid is combined under beta_i ~ N(mu, tau_b^2), fitted by
empirical Bayes. That gives shrunken per-site betas and a regional mu. The interval for mu is widened by the
correlation of beta errors across sites, measured from the same joint draws.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np
from scipy.special import logsumexp

from .covariance import M_DEFAULT
from .design import DAYS_PER_YEAR
from .engine import FractalEngine
from .trend import _critical, _p_increase, confidence_category


# ----------------------------------------------------------------------------- joint simulation
def simulate_joint_noise(t_list, betas, scale_fractal, sd_nugget, R, B, rng, M: int = M_DEFAULT):
    """Draw B joint noise realisations at each site's sample days.

    t_list         list of integer-day sample times on a COMMON calendar
    betas          per-site spectral exponent (the engine's grid value)
    scale_fractal  per-site multiplier of the unit-model 1/f process (sqrt(sigma2 / sc) in engine terms)
    sd_nugget      per-site nugget SD (sqrt(sigma2 * eta))
    R              K x K coherence matrix of the fractal parts (PSD), or (B, K, K): one per draw
    Returns a list of (n_i, B) arrays.
    """
    K = len(t_list)
    t_list = [np.rint(np.asarray(t, float)).astype(np.int64) for t in t_list]
    d0 = min(int(t.min()) for t in t_list)
    span = max(int(t.max()) for t in t_list) - d0 + 1
    if span >= M // 2:
        raise ValueError(f"Regional span {span} d exceeds half the outer scale M={M}.")
    f = np.fft.rfftfreq(M, d=1.0)
    sqS = np.zeros((K, f.size))
    for i, b in enumerate(betas):
        sqS[i, 1:] = f[1:] ** (-b / 2.0)
    R = np.asarray(R, float)

    def chol_like(Rm):
        w, V = np.linalg.eigh(0.5 * (Rm + Rm.T))
        return V * np.sqrt(np.clip(w, 0.0, None))               # L L' = R

    L = chol_like(R) if R.ndim == 2 else None
    out = [np.empty((t.size, B)) for t in t_list]
    for b in range(B):
        g = (rng.standard_normal((K, f.size)) + 1j * rng.standard_normal((K, f.size))) / np.sqrt(2.0)
        Lb = L if L is not None else chol_like(R[b])
        x = np.fft.irfft((Lb @ g) * sqS, n=M, axis=1) * np.sqrt(M)
        start = int(rng.integers(0, M - span))
        for i, t in enumerate(t_list):
            out[i][:, b] = scale_fractal[i] * x[i, start + t - d0] + sd_nugget[i] * rng.standard_normal(t.size)
    return out


# ----------------------------------------------------------------------------- cross-site correlation
class _AnnualMeans:
    """Calendar-year means of residuals; years with fewer than min_per_year samples are dropped."""

    def __init__(self, t_days, min_per_year):
        yr = np.floor(np.asarray(t_days, float) / DAYS_PER_YEAR).astype(int)
        ys, inv, cnt = np.unique(yr, return_inverse=True, return_counts=True)
        keep = cnt >= min_per_year
        G = np.zeros((keep.sum(), yr.size))
        rows = np.cumsum(keep) - 1
        for k in range(yr.size):
            if keep[inv[k]]:
                G[rows[inv[k]], k] = 1.0 / cnt[inv[k]]
        self.years, self.G = ys[keep], G


def _pair_corr(a, b):
    """Column-wise Pearson correlation of (n, B) arrays."""
    a = a - a.mean(0)
    b = b - b.mean(0)
    return np.sum(a * b, 0) / np.sqrt(np.sum(a * a, 0) * np.sum(b * b, 0) + 1e-300)


def _rho_from_resid(am_list, resid_list, min_years):
    """Pairwise annual-mean correlations. resid_list: (n_i, B) arrays. Returns (K, K, B) r and (K, K) overlap n."""
    K = len(am_list)
    B = resid_list[0].shape[1]
    means = [am.G @ r for am, r in zip(am_list, resid_list)]
    r = np.full((K, K, B), np.nan)
    nn = np.zeros((K, K), int)
    for i in range(K):
        r[i, i] = 1.0
        for j in range(i + 1, K):
            common, ia, ja = np.intersect1d(am_list[i].years, am_list[j].years, return_indices=True)
            nn[i, j] = nn[j, i] = common.size
            if common.size >= min_years:
                r[i, j] = r[j, i] = _pair_corr(means[i][ia], means[j][ja])
    return r, nn


def _exchangeable(r, nn):
    """Fisher-z average of the off-diagonal pairwise correlations, weighted by (n - 3). r: (K, K, B)."""
    K = r.shape[0]
    iu = np.triu_indices(K, 1)
    rr = r[iu]                                                   # (P, B)
    w = np.maximum(nn[iu] - 3, 0).astype(float)[:, None] * np.isfinite(rr)
    z = np.arctanh(np.clip(np.nan_to_num(rr), -0.999, 0.999))
    return np.tanh(np.sum(w * z, 0) / np.maximum(np.sum(w, 0), 1e-12))


def _nearest_corr(R, floor=1e-3):
    w, V = np.linalg.eigh(0.5 * (R + R.T))
    R2 = (V * np.clip(w, floor, None)) @ V.T
    d = np.sqrt(np.diag(R2))
    return R2 / np.outer(d, d)


# ----------------------------------------------------------------------------- pooling
def _tau2_grid(Sigma):
    s = np.sqrt(np.mean(np.diag(Sigma)))
    return np.concatenate([[0.0], (s * np.logspace(-2, 1.5, 70)) ** 2])


def _re_fit(theta, Sigma, tau2s):
    """REML tau^2 on a grid. theta (B, K); Sigma (B, K, K) or (1, K, K). Returns mu, se, tau2 (each (B,)) and the
    REML log-likelihood over the grid (B, G)."""
    B, K = theta.shape
    eye = np.eye(K)
    best_ll = np.full(B, -np.inf)
    mu, se, tau2 = np.zeros(B), np.zeros(B), np.zeros(B)
    LL = np.empty((B, len(tau2s)))
    for g, t2 in enumerate(tau2s):
        V = Sigma + t2 * eye
        Vi = np.linalg.inv(V)
        Vi1 = Vi.sum(-1)                                          # (B|1, K)
        a = Vi1.sum(-1)                                           # (B|1,)
        m = np.einsum("bk,bk->b", np.broadcast_to(Vi1, theta.shape), theta) / a
        res = theta - m[:, None]
        q = np.einsum("bi,bij,bj->b", res, np.broadcast_to(Vi, (B, K, K)), res)
        ll = -0.5 * (np.linalg.slogdet(V)[1] + np.log(a) + q)
        LL[:, g] = ll
        upd = ll > best_ll
        best_ll[upd] = ll[upd]
        mu[upd] = m[upd]
        se[upd] = np.broadcast_to(1.0 / np.sqrt(a), (B,))[upd]
        tau2[upd] = t2
    return mu, se, tau2, LL


@dataclass
class PooledEstimate:
    name: str
    estimate: float
    se: float
    p: float
    ci95: tuple
    p_increase: float
    weights: np.ndarray = field(repr=False, default=None)
    tau: float = 0.0
    t_null: np.ndarray | None = field(repr=False, default=None)   # bootstrap null statistics (None for "naive")
    seed_sd: float = float("nan")        # "common" only: SD of the estimate over random seeds, se * sqrt(Q / B)

    def ci(self, level: float = 0.95) -> tuple:
        """Interval at any level: the test inverted, as SignalTest.ci (so it excludes 0 exactly when p <= 1 - level).
        The naive estimate's interval is normal-theory."""
        if not 0 < level < 1:
            raise ValueError("level must be between 0 and 1")
        if self.t_null is None:
            from scipy.stats import norm
            c = float(norm.ppf(0.5 + level / 2))
        else:
            c = _critical(self.t_null, 1 - level)
            if not np.isfinite(c):
                raise ValueError(f"a {level:g} interval needs more bootstrap replicates (B = {self.t_null.size})")
        return (self.estimate - c * self.se, self.estimate + c * self.se)

    @property
    def p_direction(self):
        return max(self.p_increase, 1.0 - self.p_increase)

    @property
    def category(self):
        return confidence_category(self.p_direction)


@dataclass
class SiteRow:
    name: str
    n: int
    estimate: float
    se: float
    t: float
    p_boot: float
    beta: float
    beta_pooled: float
    beta_pooled_ci90: tuple
    nugget_fraction: float
    shrunken: float
    shrunken_se: float
    weight_common: float = float("nan")     # this site's weight in the common (GLS) pooled estimate
    p_increase: float = float("nan")        # confidence that this site's true change is upward (as in signal_test)


@dataclass
class AggregateDirection:
    """Direction of change across the sites of a domain, and Snelder, Fraser and Whitehead (2022) confidences in it.

    direction  the modal direction of the site estimates (+1 up, -1 down, 0 for a tie)
    share      share of the site estimates in that direction
    T_hat      Snelder's T: the expected share of sites whose true change is in that direction, mean over sites of
               C_i (estimate in the modal direction) or 1 - C_i (against it)
    C_T        confidence that MORE THAN HALF of the sites truly change in the modal direction, from the joint
               bootstrap draws (they carry each site's persistence and the cross-site correlation of trend errors)
    C_T_indep, C_T_corr  Snelder's normal approximation, assuming independent sites, and with the Douglas et al.
               (2000) correction using the cross-site correlation of the site t statistics

    NOT CALIBRATED WHEN SITES SHARE NOISE. In simulation (validation section 8) C_T meant what it said only for
    independent sites: with cross-site coherence 0.5-0.8, claims of C_T > 0.90 were right 74-78% of the time. The
    three C_T values are kept for research and comparison and are not reported by text() or RegionalResult.table().
    For a regional statement use the pooled estimates of regional_test, which are calibrated.
    """
    direction: int
    share: float
    T_hat: float
    C_T: float
    C_T_indep: float
    C_T_corr: float

    def text(self):
        if self.direction == 0:
            return "no modal direction (tie)"
        return (f"{self.share:.0%} of site estimates are {'increasing' if self.direction > 0 else 'decreasing'} "
                f"(confidence that most sites truly change this way is not reported: not calibrated when sites "
                f"share noise)")


def aggregate_direction(p_increase, rho=None):
    """Snelder, Fraser and Whitehead (2022) confidence in the aggregate direction from site confidences.

    p_increase  per-site confidence that the true change is upward (0 to 1), e.g. SignalTest.p_increase, or 1 - C
                for a site assessed as decreasing.
    rho         optional K x K correlation used in the Douglas et al. (2000) variance correction (Snelder et al. use
                the cross-correlation of concurrent observations); None assumes independent sites.
    Returns (direction, T_hat, C_T). C_T is the normal-approximation probability that T > 0.5.
    """
    from scipy.stats import norm
    pi = np.asarray(p_increase, float)
    D = int(np.sign(np.sum(np.sign(pi - 0.5))))
    if D == 0:
        return 0, 0.5, 0.5
    p = pi if D > 0 else 1.0 - pi
    K = p.size
    v = p * (1.0 - p)
    if rho is None:
        var = v.sum() / K ** 2
    else:
        R = np.asarray(rho, float).copy()
        np.fill_diagonal(R, 1.0)
        sv = np.sqrt(v)
        var = float(sv @ R @ sv) / K ** 2
    T_hat = float(p.mean())
    if var <= 0:
        return D, T_hat, float(T_hat > 0.5)
    return D, T_hat, float(norm.cdf((T_hat - 0.5) / np.sqrt(var)))


@dataclass
class RegionalResult:
    sites: list
    common: PooledEstimate
    random: PooledEstimate
    naive: PooledEstimate
    rho: np.ndarray                      # K x K coherence used for the joint null
    rho_raw: float                       # exchangeable annual-mean correlation before bias correction
    rho_exchangeable: float              # after bias correction
    beta_mu: float
    beta_mu_ci95: tuple                  # profile interval for mu at 0.95, widened for correlated errors
    beta_tau: float
    beta_inflation: float                # widening of the beta_mu interval for correlated errors
    sigma_theta: np.ndarray = field(repr=False, default=None)   # covariance of the site estimates (se_i se_j R_t)
    theta_star: np.ndarray = field(repr=False, default=None)    # (B, K) null draws of site estimates
    B: int = 0
    direction: AggregateDirection = None  # modal direction of the site estimates (C_T not calibrated)
    beta_pool_detail: dict = field(repr=False, default=None)   # profile of mu and per-site posteriors (any level)

    def beta_mu_ci(self, level: float = 0.95) -> tuple:
        """Interval for the regional beta mu at any level: profile likelihood over mu (cut chi2_1(level) / 2),
        widened by beta_inflation for the correlation of beta errors across sites."""
        d = self.beta_pool_detail
        lo, hi = _profile_range(d["mus"], d["prof_mu"], level)
        m = self.beta_mu
        return (m - self.beta_inflation * (m - lo), m + self.beta_inflation * (hi - m))

    def beta_pooled_ci(self, level: float = 0.90) -> np.ndarray:
        """(K, 2) central posterior intervals of each site's pooled (shrunken) beta at any level."""
        d = self.beta_pool_detail
        a = (1.0 - level) / 2.0
        if not 0 < level < 1:
            raise ValueError("level must be between 0 and 1")
        return np.array([[np.interp(a, c, d["edges"]), np.interp(1.0 - a, c, d["edges"])] for c in d["cdf"]])

    def draws_needed(self, seed_error: float = 0.05) -> int:
        """Draws B for which the common estimate varies between random seeds with an SD of seed_error standard errors:
        Q / seed_error^2, Q the heterogeneity statistic of the sites (validation/simulation/POOLING_WEIGHTS_PROTOCOL.md)."""
        if not seed_error > 0:
            raise ValueError("seed_error must be positive")
        return int(np.ceil(self.B * (self.common.seed_sd / self.common.se / seed_error) ** 2))

    def table(self, units: str = "per yr", level: float = 0.95, seed_error: float = 0.05) -> str:
        """The result as text, with intervals at `level`. The last line on the common estimate gives its SD over random
        seeds and the draws B that bring it down to seed_error standard errors."""
        L = [f"{'site':16s} {'n':>5s} {'estimate':>10s} {'se':>8s} {'p_boot':>7s} {'shrunken':>10s} "
             f"{'beta':>5s} {'beta_pool':>9s} {'nug':>5s} {'w_common':>8s}"]
        for s in self.sites:
            L.append(f"{s.name:16s} {s.n:5d} {s.estimate:+10.4g} {s.se:8.3g} {s.p_boot:7.3f} {s.shrunken:+10.4g} "
                     f"{s.beta:5.2f} {s.beta_pooled:9.2f} {s.nugget_fraction:5.2f} {s.weight_common:8.2f}")
        L.append(f"cross-site coherence of the fractal noise: rho = {self.rho_exchangeable:.2f} "
                 f"(raw annual-mean correlation {self.rho_raw:.2f})")
        bl, bh = self.beta_mu_ci(level)
        pc = f"{100 * level:g}%"
        L.append(f"regional beta: mu = {self.beta_mu:.2f} ({pc} CI {bl:.2f}-{bh:.2f}), "
                 f"between-site SD tau = {self.beta_tau:.2f}")
        for e in (self.common, self.random, self.naive):
            extra = f", tau = {e.tau:.3g}" if e.name == "random" else ""
            lo, hi = e.ci(level)
            L.append(f"{e.name:7s} pooled {e.estimate:+.4g} {units} ({pc} CI {lo:+.4g} to {hi:+.4g}), "
                     f"p = {e.p:.4f}{extra}" + ("" if e.name == "naive" else f", {e.category} "
                     f"{'increase' if e.p_increase >= 0.5 else 'decrease'}"))
        sd, need = self.common.seed_sd, self.draws_needed(seed_error)
        L.append(f"random draws: with another seed the common estimate would differ by about {sd:.2g} {units} "
                 f"({sd / self.common.se:.2f} standard errors, 1 SD, B = {self.B})"
                 + (f"; B = {need} would bring this to {seed_error:g}" if need > self.B else ""))
        if self.direction is not None:
            L.append("across sites: " + self.direction.text())
        return "\n".join(L)


# Numerical safeguards on the estimated coherence (not tuning constants): a coherence matrix must stay positive
# definite, so estimates are kept inside (-1/(K-1) + RHO_MARGIN, RHO_MAX), and pairwise ones inside (RHO_PAIR_MIN,
# RHO_MAX), before projection to the nearest correlation matrix.
RHO_MAX, RHO_PAIR_MIN, RHO_MARGIN = 0.97, -0.95, 0.02
CI_LEVEL = 0.95          # level of the stored *_ci95 fields (by their name); any level via the ci / beta_mu_ci methods
SITE_BETA_LEVEL = 0.90   # level of SiteRow.beta_pooled_ci90 (by its name); any level via beta_pooled_ci


def _profile_range(grid, prof, level):
    """Grid values whose profile lies within chi2_1(level) / 2 of its maximum (grid ends, not interpolated)."""
    from scipy.stats import chi2
    if not 0 < level < 1:
        raise ValueError("level must be between 0 and 1")
    ok = grid[prof >= prof.max() - 0.5 * chi2.ppf(level, 1)]
    return (float(ok.min()), float(ok.max()))


def _beta_pool(logL, betas):
    """Empirical-Bayes normal pooling of per-site beta likelihoods on a grid. logL: (K, nb)."""
    h = betas[1] - betas[0]
    mus = np.arange(betas[0], betas[-1] + 1e-9, h / 2)
    taus = np.concatenate([[0.01], np.logspace(-1.7, 0.0, 40)])  # level-ok: search grid
    best = (-np.inf, None, None)
    prof_mu = np.full(mus.size, -np.inf)
    for a, mu in enumerate(mus):
        for tau in taus:
            lp = -0.5 * ((betas - mu) / tau) ** 2
            lp -= logsumexp(lp)
            ll = float(np.sum(logsumexp(logL + lp[None, :], axis=1)))
            prof_mu[a] = max(prof_mu[a], ll)
            if ll > best[0]:
                best = (ll, mu, tau)
    _, mu, tau = best
    lo_mu, hi_mu = _profile_range(mus, prof_mu, CI_LEVEL)
    lp = -0.5 * ((betas - mu) / tau) ** 2
    post = logL + (lp - logsumexp(lp))[None, :]
    post = np.exp(post - post.max(1, keepdims=True))
    post /= post.sum(1, keepdims=True)
    cdf = np.concatenate([np.zeros((post.shape[0], 1)), np.cumsum(post, 1)], 1)
    edges = np.concatenate([betas - h / 2, [betas[-1] + h / 2]])
    q = lambda p: np.array([np.interp(p, c, edges) for c in cdf])
    a = (1.0 - SITE_BETA_LEVEL) / 2.0
    detail = dict(mus=mus, prof_mu=prof_mu, cdf=cdf, edges=edges)
    return mu, (lo_mu, hi_mu), tau, q(0.5), q(a), q(1.0 - a), detail


def regional_test(sites: dict, B: int = 499, rng=None, rho="exchangeable", bias_correct: bool = True,
                  pilot: int = 200, propagate_rho: bool = True, rho_resid: str = "h1", null_beta: str = "pooled", min_per_year: int = 4, min_years: int = 8, engines: dict | None = None,
                  M: int = M_DEFAULT, **engine_kw) -> RegionalResult:
    """Pooled test of one common signal (trend, step, driver, C-Q drift...) across the sites of a region.

    sites   {name: (t_days, y, X0, x1)}. t_days must be on a COMMON calendar (e.g. days since 1970) so that the
            cross-site correlation is lined up in time. X0 must contain an intercept. x1 must mean the same thing
            at every site (same units, e.g. log10 change per year), because the site estimates are averaged.
    rho     "exchangeable" (one coherence for all pairs; default and most stable), "pairwise" (each pair its own,
            projected to a valid correlation matrix), a float, or a K x K matrix.
    bias_correct  correct the annual-mean correlation for attenuation by simulation (pilot draws).
    propagate_rho give each null draw its own coherence, spread like the estimator's simulated error, so the
                  p-values account for rho being estimated (default; ignored when rho is given as a number or matrix).
    B       draws. They set the null distribution and the weights of the sites, so the pooled estimates vary a little with
            the seed, more with many sites: common.seed_sd gives the SD, draws_needed() the B for a smaller one.
    engines optional {name: FractalEngine} already built for these data (saves the per-beta eigendecompositions).
    """
    return _regional_pool(_regional_draws(
        sites, B=B, rng=rng, rho=rho, bias_correct=bias_correct, pilot=pilot, propagate_rho=propagate_rho,
        rho_resid=rho_resid, null_beta=null_beta, min_per_year=min_per_year, min_years=min_years, engines=engines,
        M=M, **engine_kw))


def _regional_draws(sites, B, rng, rho, bias_correct, pilot, propagate_rho, rho_resid, null_beta, min_per_year,
                    min_years, engines, M, **engine_kw):
    """The first half of regional_test: each site's fit, the noise model of the joint null, and the refitted draws."""
    if engine_kw.get("noise", "powerlaw") != "powerlaw" or engine_kw.get("extra_shapes"):
        raise ValueError("regional_test supports the power-law noise family only")
    rng = np.random.default_rng(rng)
    names = list(sites)
    K = len(names)
    if K < 2:
        raise ValueError("Need at least two sites.")
    T, Y, X0s, X1s, engs, fits, est = [], [], [], [], [], [], []
    for nm in names:
        t, y, X0, x1 = sites[nm]
        t = np.asarray(t, float)
        x1 = np.asarray(x1, float).ravel()
        e = engines[nm] if engines and nm in engines else FractalEngine(t, y, X0, x1[:, None], M=M, **engine_kw)
        T.append(t); Y.append(np.asarray(y, float)); X0s.append(np.asarray(X0, float)); X1s.append(x1)
        engs.append(e)
        fits.append(e.fit(True))
        est.append(e.refit_tstats(e.z[:, None])[0])
    est = np.array(est)                                             # (K, 4): theta, se, t, beta
    # ---- beta pooling (empirical Bayes across sites)
    logL, grids = [], []
    for e in engs:
        ll, _, _, s2 = e.loglik_grid(e._rotate(e.z[:, None]), True)
        grids.append((ll[..., 0], s2[..., 0]))
        logL.append(logsumexp(ll[..., 0] + e.log_w_eta[None, :], axis=1))
    logL = np.array(logL)
    bmu, bci, btau, bmed, b05, b95, bdetail = _beta_pool(logL, engs[0].betas)

    # ---- noise parameters for the joint null. Default: each site at its POOLED beta (with the REML nugget and
    # scale at that beta). Single-site beta estimates scatter more than the true betas (+-0.2), and that extra
    # scatter makes the sites' simulated trend errors less correlated than the real ones, which made the pooled
    # null too narrow. null_beta="site" uses each site's own REML optimum instead.
    if null_beta == "pooled":
        bis = [int(np.argmin(np.abs(e.betas - bm))) for e, bm in zip(engs, bmed)]
        eis = [int(np.argmax(g[0][bi])) for g, bi in zip(grids, bis)]
        s2s = [float(g[1][bi, ei]) for g, bi, ei in zip(grids, bis, eis)]
    else:
        bis, eis, s2s = [f.bi for f in fits], [f.ei for f in fits], [f.sigma2 for f in fits]
    betas_fit = np.array([e.betas[bi] for e, bi in zip(engs, bis)])
    scale = np.array([np.sqrt(s2 / e.sc[bi]) for e, bi, s2 in zip(engs, bis, s2s)])
    sdn = np.array([np.sqrt(s2 * e.etas[ei]) for e, ei, s2 in zip(engs, eis, s2s)])

    # ---- cross-site coherence from annual-mean OLS residuals
    proj = []
    for t, X0, x1 in zip(T, X0s, X1s):
        X = np.column_stack([X0, x1]) if rho_resid == "h1" else X0
        Q, _ = np.linalg.qr(X)
        proj.append(Q)
    resid = lambda i, E: E - proj[i] @ (proj[i].T @ E)
    ams = [_AnnualMeans(t, min_per_year) for t in T]
    r_obs, nn = _rho_from_resid(ams, [resid(i, Y[i][:, None]) for i in range(K)], min_years)
    r_obs = r_obs[..., 0]
    rho_raw = float(_exchangeable(r_obs[..., None], nn)[0])

    def pilot_bias(R_in):
        E = simulate_joint_noise(T, betas_fit, scale, sdn, R_in, pilot, rng, M)
        rs, _ = _rho_from_resid(ams, [resid(i, E[i]) for i in range(K)], min_years)
        return rs

    if isinstance(rho, str):
        if rho == "exchangeable":
            r_hat = rho_raw
            if bias_correct:
                lo = -1.0 / (K - 1) + RHO_MARGIN
                for _ in range(2):
                    R_in = np.full((K, K), np.clip(r_hat, lo, RHO_MAX)); np.fill_diagonal(R_in, 1.0)
                    rs = pilot_bias(R_in)
                    bias = float(np.mean(_exchangeable(rs, nn))) - float(np.clip(r_hat, lo, RHO_MAX))
                    r_hat = rho_raw - bias
            r_hat = float(np.clip(r_hat, -1.0 / (K - 1) + RHO_MARGIN, RHO_MAX))
            R = np.full((K, K), r_hat); np.fill_diagonal(R, 1.0)
        elif rho == "pairwise":
            Rr = np.where(np.isfinite(r_obs), r_obs, rho_raw)
            R = Rr.copy()
            if bias_correct:
                for _ in range(2):
                    Rin = _nearest_corr(np.clip(R, RHO_PAIR_MIN, RHO_MAX))
                    rs = np.nanmean(pilot_bias(Rin), axis=2)
                    R = Rr - (np.where(np.isfinite(rs), rs, Rin) - Rin)
            R = _nearest_corr(np.clip(R, RHO_PAIR_MIN, RHO_MAX))
            r_hat = float(np.mean(R[np.triu_indices(K, 1)]))
        else:
            raise ValueError("rho must be 'exchangeable', 'pairwise', a float or a K x K matrix")
    elif np.isscalar(rho):
        R = np.full((K, K), float(rho)); np.fill_diagonal(R, 1.0)
        r_hat = float(rho)
    else:
        R = _nearest_corr(np.asarray(rho, float))
        r_hat = float(np.mean(R[np.triu_indices(K, 1)]))

    # ---- propagate the uncertainty of the estimated coherence: each null draw gets its own rho, the estimate
    # shifted by one simulated estimation error of the annual-mean estimator. With the true rho plugged in the pooled
    # tests ran at 6-7%; with the estimate plugged in, at 8.5-9.5% (coherence 0.5). See validation/simulation/regional_pooling.py.
    R_draws, rho_spread = R, None
    if isinstance(rho, str) and propagate_rho:
        rs = pilot_bias(R)                                       # (K, K, pilot) estimates when the truth is R
        pick = rng.integers(0, rs.shape[2], B)
        if rho == "exchangeable":
            ex = _exchangeable(rs, nn)
            lo = -1.0 / (K - 1) + RHO_MARGIN
            rho_spread = np.clip(r_hat - (ex - ex.mean()), lo, RHO_MAX)
            rb = rho_spread[pick]
            R_draws = np.repeat(rb[:, None, None], K, 1).repeat(K, 2)
            R_draws[:, np.arange(K), np.arange(K)] = 1.0
        else:
            dev = np.nan_to_num(rs - np.nanmean(rs, axis=2, keepdims=True))
            R_draws = np.stack([_nearest_corr(np.clip(R - dev[..., j], RHO_PAIR_MIN, RHO_MAX)) for j in pick])

    # ---- joint null draws, refitted site by site
    E = simulate_joint_noise(T, betas_fit, scale, sdn, R_draws, B, rng, M)
    star = np.stack([engs[i].refit_tstats(engs[i].U0.T @ E[i]) for i in range(K)], axis=1)   # (B, K, 4)
    return SimpleNamespace(names=names, K=K, B=B, M=M, T=T, X0s=X0s, X1s=X1s, engs=engs, fits=fits, est=est, bis=bis,
                           eis=eis, betas_fit=betas_fit, scale=scale, sdn=sdn, R=R, r_hat=r_hat, rho_raw=rho_raw,
                           star=star, rng=rng, bmu=bmu, bci=bci, btau=btau, bmed=bmed, b05=b05, b95=b95,
                           bdetail=bdetail, rho_spread=rho_spread)


def _regional_pool(st, Rt=None):
    """The second half of regional_test: the pooled estimates and tests from the draws of _regional_draws.
    Rt: the K x K correlation of the sites' t statistics used for the weights; None estimates it from the draws."""
    names, K, B, T, est, fits, rng, star = st.names, st.K, st.B, st.T, st.est, st.fits, st.rng, st.star
    R, r_hat, rho_raw = st.R, st.r_hat, st.rho_raw
    bmu, bci, btau, bmed, b05, b95, bdetail = st.bmu, st.bci, st.btau, st.bmed, st.b05, st.b95, st.bdetail
    th_star, t_star, b_star = star[..., 0], star[..., 2], star[..., 3]
    theta = est[:, 0]
    p_site = (1 + np.sum(np.abs(t_star) >= np.abs(est[:, 2])[None, :], 0)) / (B + 1)
    p_inc_site = np.array([_p_increase(t_star[:, i], est[i, 2]) for i in range(K)])
    # Pool on the STUDENTISED scale. The raw bootstrap spread of a site estimate depends on the fitted beta and
    # sigma2, which are themselves uncertain; pooling raw estimates against their raw null spread over-rejected
    # (14% at nominal 5% with independent sites). Each site's (estimate, se) pair is studentised exactly as in
    # signal_test, and the pooled statistics below are built from them draw by draw, so they inherit that pivot.
    se_obs = est[:, 1]
    if Rt is None:
        Rt = np.corrcoef(t_star.T)                                # cross-site correlation of the site t statistics
    Ri = np.linalg.inv(Rt)
    Sigma = Rt * np.outer(se_obs, se_obs)                         # covariance of the site estimates
    one = np.ones(K)

    def pooled_t(tt, ss):
        """GLS pooled statistic from t values tt and inverse SEs ss (both (..., K)): returns (T, 1/se_pooled)."""
        num = np.einsum("...i,ij,...j->...", ss, Ri, tt)
        den = np.sqrt(np.einsum("...i,ij,...j->...", ss, Ri, ss))
        return num / den, den

    def summarise(name, val, se, T_obs, T_null, w=None, tau=0.0):
        p = (1 + np.sum(np.abs(T_null) >= abs(T_obs))) / (B + 1)
        # the test inverted, as in signal_test: the pooled values it does not reject, so the interval excludes 0
        # exactly when p <= 1 - CI_LEVEL
        pe = PooledEstimate(name, float(val), float(se), float(p), (np.nan, np.nan), _p_increase(T_null, T_obs), w,
                            tau, t_null=np.asarray(T_null, float))
        pe.ci95 = pe.ci(CI_LEVEL)
        return pe

    T_c, den = pooled_t(est[:, 2], 1.0 / se_obs)
    se_c = 1.0 / den
    Si = np.linalg.inv(Sigma)
    w_c = Si @ one / (one @ Si @ one)
    T_c_null, _ = pooled_t(t_star, 1.0 / star[..., 1])
    common = summarise("common", T_c * se_c, se_c, T_c, T_c_null, w_c)
    # the weights come from a correlation estimated from B draws, so the estimate varies with the seed: SD about
    # se * sqrt(Q / B), Q the heterogeneity statistic (checked for this estimate only; POOLING_WEIGHTS_PROTOCOL.md)
    dev = theta - common.estimate
    common.seed_sd = float(se_c * np.sqrt(dev @ Si @ dev / B))

    tau2s = _tau2_grid(Sigma)
    mu, se_mu, tau2, LL = _re_fit(theta[None, :], Sigma[None], tau2s)
    mu, se_mu, tau2 = float(mu[0]), float(se_mu[0]), float(tau2[0])
    # Null draws need site effects u ~ N(0, tau^2). With few sites the REML tau^2 is often too small (frequently 0),
    # and plugging it in made the random-effects test over-reject (11.5% with heterogeneous site trends, 8.5-10.5%
    # with correlated noise). Each draw therefore takes its own tau from the REML likelihood over the grid (flat
    # prior on tau), which carries the uncertainty about the between-site spread into the null.
    taus = np.sqrt(tau2s)
    dtau = np.diff(np.concatenate([[0.0], 0.5 * (taus[1:] + taus[:-1]), [taus[-1]]]))
    lw = LL[0] + np.log(np.maximum(dtau, 1e-300))
    pw = np.exp(lw - lw.max()); pw /= pw.sum()
    tau_b = taus[rng.choice(taus.size, size=B, p=pw)]
    u = tau_b[:, None] * rng.standard_normal((B, K))
    Sig_b = Rt[None] * (star[..., 1][:, :, None] * star[..., 1][:, None, :])
    mu_b, se_b, _, _ = _re_fit(th_star + u, Sig_b, tau2s)
    random = summarise("random", mu, se_mu, mu / se_mu, mu_b / se_b, None, float(np.sqrt(tau2)))

    w_n = (1 / se_obs ** 2) / np.sum(1 / se_obs ** 2)
    est_n, se_n = float(w_n @ theta), float(1 / np.sqrt(np.sum(1 / se_obs ** 2)))
    from scipy.stats import norm
    zn = est_n / se_n
    naive = PooledEstimate("naive", est_n, se_n, float(2 * norm.sf(abs(zn))), (np.nan, np.nan), float(norm.cdf(zn)), w_n)
    naive.ci95 = naive.ci(CI_LEVEL)

    # BLUP shrinkage of site estimates under the random-effects model
    V = Sigma + tau2 * np.eye(K)
    Vi = np.linalg.inv(V)
    shr = mu + tau2 * Vi @ (theta - mu)
    Pm = Vi - np.outer(Vi @ one, one @ Vi) / (one @ Vi @ one)
    shr_var = np.diag(tau2 * np.eye(K) - tau2 ** 2 * Pm)
    shr_se = np.sqrt(np.maximum(shr_var, 0.0))

    vb = np.var(b_star, axis=0, ddof=1)
    infl = float(np.sqrt(max(np.var(b_star.mean(1), ddof=1) / (vb.sum() / K ** 2), 1.0)))
    bci = (bmu - infl * (bmu - bci[0]), bmu + infl * (bci[1] - bmu))

    rows = [SiteRow(nm, int(T[i].size), float(theta[i]), float(est[i, 1]), float(est[i, 2]), float(p_site[i]),
                    float(fits[i].beta), float(bmed[i]), (float(b05[i]), float(b95[i])),
                    float(fits[i].nugget_fraction), float(shr[i]), float(shr_se[i]), float(w_c[i]),
                    float(p_inc_site[i]))
            for i, nm in enumerate(names)]

    # ---- aggregate direction (Snelder et al. 2022). In draw b the true change of site i is taken as upward when
    # t_i > t*_bi, the same reading of the null replicates that gives each site's own confidence in direction; the
    # draws are joint, so C_T carries the cross-site correlation of the trend errors without a normal approximation.
    D = int(np.sign(np.sum(np.sign(est[:, 2]))))
    if D == 0:
        agg = AggregateDirection(0, 0.5, 0.5, 0.5, 0.5, 0.5)
    else:
        agree = ((est[:, 2][None, :] - t_star) * D) > 0                 # (B, K)
        C_T = float(np.mean(agree.sum(1) > K / 2))
        _, T_hat, C_ind = aggregate_direction(p_inc_site)
        _, _, C_cor = aggregate_direction(p_inc_site, Rt)
        agg = AggregateDirection(D, float(np.mean(np.sign(est[:, 2]) == D)), T_hat, C_T, C_ind, C_cor)
    return RegionalResult(rows, common, random, naive, R, rho_raw, r_hat, float(bmu), bci, float(btau), infl,
                          Sigma, th_star, B, agg, beta_pool_detail=bdetail)
