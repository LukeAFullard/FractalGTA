"""Catchment memory from concentration + discharge alone: how long weather keeps acting on concentration, how
long concentration would keep falling if inputs stopped, and how much of it is flow-independent (point-like).

Three tools. The washout tools (ttd_profile, pool_ttd, washout_envelope) are EXPERIMENTAL: tested on simulated records
that share their assumptions, never against a real shut-off of inputs (docs/validation.md, section 11).

flow_memory(t, y, q_day, q)
    "How long does a wet or dry spell keep affecting concentration?" Profiles the e-folding memory tau of an
    exponential flow store (EWMA of log Q) added to season + same-day flow (+ trend), with 1/f^beta + nugget
    noise. Half-life = tau ln 2. Detection is tested against parametric-bootstrap nulls (tau is profiled, so the
    usual chi-square reference does not apply). Optionally a second, slower store.

ttd_profile(t, y, X0) / pool_ttd(profiles) / washout_envelope(profile)
    "If all inputs stopped today, how long would concentration keep falling?" Fits Kirchner's gamma travel-time
    spectrum S(f) = (1 + (2 pi f tau0)^2)^-alpha (white input through a gamma travel-time distribution with
    shape alpha and scale tau0) by REML and profiles tau0. The washout curve after a total input shut-off is the
    gamma survival function. tau0 is usually bounded on one side only at a single site, so the result is an
    envelope with open ends; pooling a species across catchments with a common tau0 (site-specific alpha) is
    the main way to narrow it, valid only for catchments that do share a tau0 (see pool_ttd).

load_apportionment(t, c, q)
    "How much of the concentration comes from flow-independent sources?" The load apportionment model of
    Bowes et al. (2008): C = A Q^(b-1) + Cd Q^(d-1), b in [0, 1] (load nearly independent of flow, so diluted by
    flow) and d >= 1 (load rising with flow: diffuse wash-off). Flow-independent is not the same as point source:
    effluent and septic systems behave this way, but so does solute delivered steadily by groundwater baseflow
    (nitrate in agricultural coastal-plain catchments reads 100% flow-independent). Only treat the share as
    removable at once in the washout thought experiment where it is known to be effluent.
    Shares of time-averaged concentration and of load, with parametric-bootstrap intervals whose residual noise
    is 1/f^beta + nugget fitted to the residuals. In washout_envelope the flow-independent share can be removed
    at t = 0 ('two-speed' washout).

What these do not give: water ages or new/medium/old fractions (they need a tracer with known input, e.g.
chloride or stable isotopes in rainfall), and a washout time when tau0 is unbounded above (only a lower bound).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import stats
from scipy.optimize import least_squares

from .covariance import M_DEFAULT, lag_matrix
from .design import flow_features, harmonics, trend_column
from .engine import FractalEngine, projected_cov

LN2 = float(np.log(2.0))
TAUS_DEFAULT = np.array([2, 3, 5, 7, 10, 15, 21, 30, 45, 60, 90, 135, 180, 270, 365, 545, 730, 1095, 1825], float)
ALPHAS_DEFAULT = np.round(np.arange(0.15, 1.0001, 0.05), 3)
TAU0_YEARS_DEFAULT = np.array([0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32, 64], float)
LEVEL_DEFAULT = 0.95                 # default level of the profile intervals (any level can be asked for)


def profile_cut(level: float = LEVEL_DEFAULT) -> float:
    """Log-likelihood drop that bounds a profile-likelihood interval at `level`: chi2_1(level) / 2."""
    if not 0 < level < 1:
        raise ValueError("level must be between 0 and 1")
    return float(0.5 * stats.chi2.ppf(level, 1))


CUT95 = profile_cut(LEVEL_DEFAULT)   # kept for scripts that read it; the code below takes the level as an argument


# ============================================================================ helpers
def _grid_interval(grid, prof, log=True, level=LEVEL_DEFAULT):
    """Point estimate (quadratic interpolation of the profile, on log grid if log) and profile interval with
    open-end flags (interval reaches a grid end, so the true bound may lie beyond it)."""
    g = np.log(grid) if log else np.asarray(grid, float)
    j = int(np.argmax(prof))
    est = g[j]
    if 0 < j < len(g) - 1:
        x0, x1, x2 = g[j - 1 : j + 2]
        y0, y1, y2 = prof[j - 1 : j + 2]
        den = (x1 - x0) * (x2 - x0) * (x2 - x1)
        a = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / den
        b = (x2**2 * (y0 - y1) + x1**2 * (y2 - y0) + x0**2 * (y1 - y2)) / den
        if a < 0:
            est = float(np.clip(-b / (2 * a), x0, x2))
    top = prof.max() - profile_cut(level)
    ok = np.where(prof >= top)[0]
    lo_i, hi_i = ok.min(), ok.max()
    lo = g[lo_i] if lo_i == 0 else np.interp(top, [prof[lo_i - 1], prof[lo_i]], g[lo_i - 1 : lo_i + 1])
    hi = g[hi_i] if hi_i == len(g) - 1 else np.interp(top, [prof[hi_i + 1], prof[hi_i]], [g[hi_i + 1], g[hi_i]])
    f = np.exp if log else (lambda v: v)
    return float(f(est)), (float(f(lo)), float(f(hi))), (bool(lo_i == 0), bool(hi_i == len(g) - 1))


def _pct(level):
    """'95%' for 0.95, '97.5%' for 0.975."""
    return f"{100 * level:g}%"


def _fmt_range(lo, hi, open_, unit, nd=0):
    a, b = f"{max(lo, 10 ** -nd if nd else 1):.{nd}f}", f"{hi:.{nd}f}"
    if open_[0] and open_[1]:
        return "not bounded by this record"
    if open_[0]:
        return f"{b} {unit} or less"
    if open_[1]:
        return f"{a} {unit} or more"
    return f"{a}-{b} {unit}"


def _n(v, unit):
    """'1 day', '3 days', '1 month' ..."""
    k = round(v)
    return f"{k:.0f} {unit if k == 1 else unit + 's'}"


# ============================================================================ 1. flow memory
@dataclass
class FlowMemory:
    taus: np.ndarray                  # candidate e-folding memories (days)
    profile: np.ndarray               # log-likelihood over taus, relative to its maximum
    gain: float                       # log-likelihood gain of the best store over no store
    p_value: float                    # parametric-bootstrap p of that gain (tau profiled); nan if B = 0
    tau: float                        # e-folding memory (days), interpolated
    tau_ci: tuple                     # profile interval at `level` (days)
    ci_open: tuple                    # (lower bound at grid min, upper bound at grid max)
    coef: float                       # effect on y of +1 SD of the store (at the grid tau nearest the optimum)
    coef_se: float
    log10: bool                       # y is log10 concentration (effects reported as % changes)
    slow: "FlowMemory | None" = None  # second, slower store fitted on top of this one
    null_gains: np.ndarray = field(default=None, repr=False)
    alpha: float = 0.05               # level of `detected` (site_report sets its own alpha)
    level: float = LEVEL_DEFAULT      # level of tau_ci (flow_memory sets it to 1 - alpha unless asked otherwise)

    def interval(self, level: float | None = None):
        """((lo, hi), (open lo, open hi)) profile interval for tau (days) at any level."""
        _, ci, op = _grid_interval(self.taus, self.profile, log=True, level=self.level if level is None else level)
        return ci, op

    @property
    def half_life(self):
        return self.tau * LN2

    @property
    def half_life_ci(self):
        return (self.tau_ci[0] * LN2, self.tau_ci[1] * LN2)

    @property
    def detected(self):
        return bool(self.p_value <= self.alpha) if np.isfinite(self.p_value) else bool(self.gain > profile_cut(1 - self.alpha))

    def remaining(self, days):
        """Fraction of a wet/dry-spell effect on concentration still present `days` after the spell ends."""
        return np.exp(-np.asarray(days, float) / self.tau)

    def effect(self):
        """Concentration change for +1 SD of the store (wetter-than-usual antecedent conditions)."""
        if self.log10:
            return f"{100 * (10 ** self.coef - 1):+.0f}% (SE {100 * np.log(10) * self.coef_se:.0f}%)"
        return f"{self.coef:+.3g} (SE {self.coef_se:.2g})"

    def statement(self, what="concentration"):
        if not self.detected:
            return (f"No flow-memory effect detected beyond same-day flow (p = {self.p_value:.2f}): {what} "
                    f"responds to the flow on the day, not to the weeks or months before.")
        lo, hi = self.half_life_ci
        rng = _fmt_range(lo, hi, self.ci_open, "days")
        s = (f"A wet or dry spell keeps affecting {what} with a half-life of about {_n(self.half_life, 'day')} "
             f"({_pct(self.level)} range {rng}; p = {self.p_value:.3f}): {_n(self.half_life, 'day')} after the spell ends half its "
             f"effect remains, after {_n(3 * self.half_life, 'day')} one eighth. Wetter-than-usual antecedent "
             f"conditions (+1 SD) shift {what} by {self.effect()}.")
        if self.slow is not None and self.slow.detected:
            sl = self.slow
            lo2, hi2 = sl.half_life_ci
            s += (f" A second, slower memory is also detected: half-life about {_n(sl.half_life / 30.44, 'month')} "
                  f"({_pct(sl.level)} range {_fmt_range(lo2 / 30.44, hi2 / 30.44, sl.ci_open, 'months')}, p = {sl.p_value:.3f}).")
        return s


def _store_loglik(eng, A, Z):
    """Log-likelihood of contrasts Z (m0, B) maximised over the power-law (beta, eta) grid, with no store (ll0, (B,))
    and with each store column of A = U0' S (m0, ntau) added, its coefficient profiled by GLS (ll, (ntau, B)).
    Uses the ML (not REML) form so different store columns are comparable."""
    m0, ne = eng.m0, eng.etas.size
    B, nt = Z.shape[1], A.shape[1]
    ll0, ll = np.full(B, -np.inf), np.full((nt, B), -np.inf)
    for bi in range(eng.n_pl):
        V, lam = eng.V[bi], eng.lam[bi]
        zt, at = V.T @ Z, V.T @ A
        W = 1.0 / (lam[:, None] + eng.etas[None, :])                       # (m0, ne)
        half_logdet = 0.5 * np.log(W).sum(0)                                # -0.5 logdet
        rss0 = W.T @ zt**2                                                  # (ne, B)
        G = W.T @ at**2                                                     # (ne, nt)
        h = ((W[:, :, None] * at[:, None, :]).reshape(m0, ne * nt).T @ zt).reshape(ne, nt, B)
        rss = np.maximum(rss0[:, None, :] - h**2 / G[:, :, None], 1e-300)
        ll0 = np.maximum(ll0, (half_logdet[:, None] - 0.5 * m0 * np.log(rss0 / m0)).max(0))
        ll = np.maximum(ll, (half_logdet[:, None, None] - 0.5 * m0 * np.log(rss / m0)).max(0))
    return ll0, ll


def _profile_store(eng, S, taus, log10, B, rng, level=LEVEL_DEFAULT):
    A = eng.U0.T @ S
    ll0, ll = _store_loglik(eng, A, eng.z[:, None])
    ll0, ll = ll0[0], ll[:, 0]
    gain = float(ll.max() - ll0)
    null = np.full(0, np.nan)
    p = float("nan")
    if B:
        Zn = eng.simulate_posterior(B, rng)                                 # H0: no store, nuisance from the data
        n0, n1 = _store_loglik(eng, A, Zn)
        null = n1.max(0) - n0
        p = float((1 + np.sum(null >= gain - 1e-9)) / (B + 1))
    prof = ll - ll.max()
    tau, ci, op = _grid_interval(taus, prof, log=True, level=level)
    j = int(np.argmax(prof))
    fit = eng.with_signal(S[:, j]).fit(True)
    return FlowMemory(taus=np.asarray(taus, float), profile=prof, gain=gain, p_value=p, tau=tau, tau_ci=ci,
                      ci_open=op, coef=float(fit.theta[0]), coef_se=float(np.sqrt(fit.cov_theta[0, 0])),
                      log10=log10, null_gains=null, level=level), j


def flow_memory(t_days, y, q_day, q, X0=None, taus=TAUS_DEFAULT, trend=True, slow=True, slow_min_days=90.0,
                B=199, rng=None, log10=True, n_harmonics=2, alpha: float = 0.05,
                level: float | None = None) -> FlowMemory:
    """Profile the memory of the flow-storage effect on concentration.

    t_days, y : sample days and (log10) concentration.  q_day, q : the daily flow record (integer days, values);
        it should start several years before the first sample when long memories are considered.
    X0 : base design; default intercept + n_harmonics seasonal harmonics + log Q + (log Q)^2 (+ trend).
    taus : candidate e-folding memories in days (half-life = tau ln 2).
    slow : also test a second store with tau >= max(slow_min_days, 4 x the first): best pair vs best single store,
        bootstrapped under the single-store fit; when detected both memories come from the joint profile.
    B : parametric-bootstrap null replicates for the detection p-value (0: skip; then 'detected' uses gain > chi2_1(1 - alpha) / 2).
    alpha : level of the detection test (p <= alpha), for the first and the second store.
    level : level of the tau intervals; default 1 - alpha, so that the interval and the test agree.
    """
    rng = np.random.default_rng(rng)
    level = 1.0 - alpha if level is None else level
    t = np.asarray(t_days, float)
    y = np.asarray(y, float)
    taus = np.asarray(taus, float)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        feats = flow_features(np.asarray(q_day), np.asarray(q, float), t.astype(int), taus=tuple(taus))
    S = feats["sponge"]
    if X0 is None:
        cols = [np.ones((t.size, 1)), harmonics(t, n_harmonics), feats["flow"]]
        if trend:
            cols.append(trend_column(t)[:, None])
        X0 = np.column_stack(cols)
    eng = FractalEngine(t, y, X0)
    fm, j = _profile_store(eng, S, taus, log10, B, rng, level)
    fm.alpha = alpha
    valid = taus[None, :] >= np.maximum(slow_min_days, 4.0 * taus[:, None])
    if slow and valid.any():
        # Second, slower store. Test: best pair of stores vs best single store (both taus re-profiled, so a fast
        # memory that a lone store mis-reads, e.g. 7 d + 365 d read as ~21 d, does not cost the test its power),
        # with the null drawn from the single-store fit. Only when it is detected are the memories read from the
        # joint profile; otherwise the single-store profile stands (a slow memory alone is then the single store).
        A = eng.U0.T @ S
        ll1, L = _pair_loglik(eng, A, valid, eng.z[:, None])
        ll1, L = ll1[:, 0], L[..., 0]
        T = float(L.max() - ll1.max())
        p2 = float("nan")
        if B:
            eng1 = eng.with_signal(S[:, j])
            Zn = eng1.simulate_posterior(B, rng, use_X1=True)              # includes the fitted single store
            n1, nL = _pair_loglik(eng, A, valid, Zn)
            Tn = nL.reshape(-1, B).max(0) - n1.max(0)
            p2 = float((1 + np.sum(Tn >= T - 1e-9)) / (B + 1))
        jf, ks = np.unravel_index(np.argmax(L), L.shape)
        cols = valid.any(0)
        ps_ = L.max(0)[cols]
        sp_ = ps_ - ps_.max()
        tau2, ci2, op2 = _grid_interval(taus[cols], sp_, log=True, level=level)
        fit = eng.with_signal(S[:, [jf, ks]]).fit(True)
        se = np.sqrt(np.diag(fit.cov_theta))
        fm.slow = FlowMemory(taus=taus[cols], profile=sp_, gain=T, p_value=p2, tau=tau2, tau_ci=ci2, ci_open=op2,
                             coef=float(fit.theta[1]), coef_se=float(se[1]), log10=log10, alpha=alpha, level=level)
        if fm.slow.detected:
            pf = np.maximum(ll1, L.max(1))
            fm.profile = pf - pf.max()
            fm.tau, fm.tau_ci, fm.ci_open = _grid_interval(taus, fm.profile, log=True, level=level)
            fm.coef, fm.coef_se = float(fit.theta[0]), float(se[0])
    return fm


def _pair_loglik(eng, A, valid, Z):
    """Log-likelihood of contrasts Z (m0, B), max over the power-law (beta, eta) grid (ML form), with one store column
    j (ll1, (nt, B)) and with two columns j < k (L, (nt, nt, B), -inf where not valid), coefficients profiled by GLS."""
    m0, ne, nt, B = eng.m0, eng.etas.size, A.shape[1], Z.shape[1]
    ll1, L = np.full((nt, B), -np.inf), np.full((nt, nt, B), -np.inf)
    vmask = valid[None, :, :, None]
    for bi in range(eng.n_pl):
        V, lam = eng.V[bi], eng.lam[bi]
        zt, at = V.T @ Z, V.T @ A
        W = 1.0 / (lam[:, None] + eng.etas[None, :])
        hl = 0.5 * np.log(W).sum(0)
        rss0 = W.T @ zt**2                                                  # (ne, B)
        h = ((W[:, :, None] * at[:, None, :]).reshape(m0, ne * nt).T @ zt).reshape(ne, nt, B)
        G = ((W[:, :, None] * at[:, None, :]).reshape(m0, ne * nt).T @ at).reshape(ne, nt, nt)
        gd = np.einsum("ejj->ej", G)
        r1 = np.maximum(rss0[:, None, :] - h**2 / gd[:, :, None], 1e-300)
        ll1 = np.maximum(ll1, (hl[:, None, None] - 0.5 * m0 * np.log(r1 / m0)).max(0))
        det = gd[:, :, None] * gd[:, None, :] - G**2
        det = np.where(det > 1e-12 * gd[:, :, None] * gd[:, None, :], det, np.nan)[..., None]
        hj, hk = h[:, :, None, :], h[:, None, :, :]
        quad = (gd[:, None, :, None] * hj**2 - 2 * G[..., None] * hj * hk + gd[:, :, None, None] * hk**2) / det
        r2 = np.maximum(rss0[:, None, None, :] - quad, 1e-300)
        l2 = hl[:, None, None, None] - 0.5 * m0 * np.log(r2 / m0)
        l2 = np.where(vmask & np.isfinite(l2), l2, -np.inf).max(0)
        L = np.maximum(L, l2)
    return ll1, L


# ============================================================================ 2. gamma travel-time washout
_GCACHE: dict = {}


def acf_gamma(alpha: float, tau0_days: float, M: int = M_DEFAULT) -> np.ndarray:
    """Autocovariance row (lags 0..M-1 days) of white input passed through a gamma travel-time distribution with
    shape alpha and scale tau0: S(f) = (1 + (2 pi f tau0)^2)^-alpha (Kirchner, Feng and Neal 2000)."""
    key = (round(float(alpha), 6), round(float(tau0_days), 3), int(M))
    if key not in _GCACHE:
        f = np.fft.rfftfreq(M, d=1.0)
        S = np.zeros_like(f)
        S[1:] = (1.0 + (2.0 * np.pi * f[1:] * tau0_days) ** 2) ** (-alpha)
        _GCACHE[key] = np.fft.irfft(S, n=M)
    return _GCACHE[key]


@dataclass
class TTDProfile:
    alphas: np.ndarray
    tau0_years: np.ndarray
    profile: np.ndarray               # log-likelihood over tau0 (max over alpha), relative to its maximum
    alpha_at: np.ndarray              # best alpha at each tau0 (median over sites when pooled)
    alpha: float                      # alpha at the optimum
    tau0: float                       # tau0 at the optimum (years, grid value)
    tau0_ci: tuple                    # profile interval at `level` on the grid (years)
    ci_open: tuple                    # (lower bound at grid min, upper bound at grid max)
    n_sites: int = 1
    heterogeneity_p: float = float("nan")   # pooled only: LR test of a common tau0 across sites
    ll: np.ndarray = field(default=None, repr=False)   # (n_alpha, n_tau0) for a single site
    level: float = LEVEL_DEFAULT

    def interval(self, level: float | None = None):
        """((lo, hi), (open lo, open hi)) of tau0 (years, grid values) at any level."""
        return _grid_ci(self.tau0_years, self.profile, self.level if level is None else level)

    def to_dict(self) -> dict:
        """JSON-ready record of the profile. Store one per catchment and species; pool_ttd(from_dict(...) for each)
        re-pools any set of catchments (new ones included) without refitting the old ones."""
        return {"alphas": list(map(float, self.alphas)), "tau0_years": list(map(float, self.tau0_years)),
                "profile": list(map(float, self.profile)), "alpha_at": list(map(float, self.alpha_at)),
                "n_sites": int(self.n_sites), "heterogeneity_p": float(self.heterogeneity_p), "level": float(self.level)}

    @classmethod
    def from_dict(cls, d: dict) -> "TTDProfile":
        taus, prof = np.asarray(d["tau0_years"], float), np.asarray(d["profile"], float)
        alpha_at = np.asarray(d["alpha_at"], float)
        p = _ttd_from_profile(np.asarray(d["alphas"], float), taus, prof, alpha_at, float(d.get("level", LEVEL_DEFAULT)))
        p.n_sites, p.heterogeneity_p = int(d.get("n_sites", 1)), float(d.get("heterogeneity_p", np.nan))
        return p

    @property
    def mean_transit_years(self):
        return self.alpha * self.tau0

    def summary(self):
        lo, hi = self.tau0_ci
        s = (f"alpha = {self.alpha:.2f} (spectral slope ~ {2 * self.alpha:.1f}); tau0 = {self.tau0:g} yr, {_pct(self.level)} range "
             f"{'<=' if self.ci_open[0] else ''}{lo:g}-{hi:g}{'+' if self.ci_open[1] else ''} yr")
        if self.n_sites > 1:
            s += f"; pooled over {self.n_sites} sites, heterogeneity p = {self.heterogeneity_p:.2f}"
        return s


def ttd_profile(t_days, y, X0, alphas=ALPHAS_DEFAULT, tau0_years=TAU0_YEARS_DEFAULT, eta_grid=None,
                M: int = M_DEFAULT, nugget_prior: bool = True, level: float = LEVEL_DEFAULT) -> TTDProfile:
    """REML fit of the gamma travel-time spectrum + nugget to the contrasts of y orthogonal to X0, profiled over
    tau0 (maximised over alpha and the nugget). X0 should hold intercept, season and flow terms; adding a trend
    column asks how much of the slow variation a straight line could explain instead (a stricter, lower bound).
    level : level of the tau0 interval."""
    t = np.asarray(t_days, float)
    eng = FractalEngine(t, np.asarray(y, float), X0, betas=np.array([0.0]),
                        **({} if eta_grid is None else {"eta_grid": eta_grid}))
    z, m0, etas = eng.z, eng.m0, eng.etas
    lags = lag_matrix(t)
    if lags.max() >= M // 2:
        raise ValueError("record too long for the outer scale M")
    alphas, taus = np.asarray(alphas, float), np.asarray(tau0_years, float)
    lp = eng.log_w_eta if nugget_prior else 0.0          # Beta(1.2, 3) nugget-fraction prior, as for beta
    LL = np.full((alphas.size, taus.size), -np.inf)
    for i, a in enumerate(alphas):
        for j, ty in enumerate(taus):
            C = projected_cov(X0, acf_gamma(a, ty * 365.25, M)[lags])       # = U0' K U0, O(p n^2)
            C = 0.5 * (C + C.T)
            lam, V = np.linalg.eigh(C / (np.trace(C) / m0))
            lam = np.maximum(lam, 1e-12)
            zt = V.T @ z
            W = 1.0 / (lam[:, None] + etas[None, :])
            rss = (W * zt[:, None] ** 2).sum(0)
            LL[i, j] = np.max(0.5 * np.log(W).sum(0) - 0.5 * m0 * np.log(rss / m0) + lp)
    return _ttd_from_ll(alphas, taus, LL, level)


def _grid_ci(taus, prof, level):
    """Grid values whose profile lies within chi2_1(level) / 2 of the maximum, and open-end flags."""
    ok = np.where(prof >= prof.max() - profile_cut(level))[0]
    return (float(taus[ok.min()]), float(taus[ok.max()])), (bool(ok.min() == 0), bool(ok.max() == taus.size - 1))


def _ttd_from_ll(alphas, taus, LL, level=LEVEL_DEFAULT):
    prof = LL.max(0)
    i, j = np.unravel_index(np.argmax(LL), LL.shape)
    ci, op = _grid_ci(taus, prof, level)
    return TTDProfile(alphas=alphas, tau0_years=taus, profile=prof - prof.max(), alpha_at=alphas[LL.argmax(0)],
                      alpha=float(alphas[i]), tau0=float(taus[j]), tau0_ci=ci, ci_open=op, ll=LL, level=level)


def _ttd_from_profile(alphas, taus, prof, alpha_at, level=LEVEL_DEFAULT):
    j = int(np.argmax(prof))
    ci, op = _grid_ci(taus, prof, level)
    return TTDProfile(alphas=alphas, tau0_years=taus, profile=prof - prof.max(), alpha_at=alpha_at,
                      alpha=float(alpha_at[j]), tau0=float(taus[j]), tau0_ci=ci, ci_open=op, level=level)


def pool_ttd(profiles, level: float | None = None) -> TTDProfile:
    """Common tau0 across sites (each site keeps its own alpha): sum of the site profiles, for any list of profiles
    (new catchments included: store each with TTDProfile.to_dict and re-pool).

    The pooled interval is a statement about a typical member of a group that shares one tau0. heterogeneity_p
    (LR, df = sites - 1) can only reject: single-site profiles are so flat that in simulation it rejected 0-5% of
    pools that mixed 1-yr and 16-yr catchments, and the pooled lower limit then exceeded the faster catchments'
    tau0 in 38% of pools. So pool catchments you have physical reasons to group, read a small p as 'do not
    pool', and use each site's own profile for site-level lower limits (valid in 100% of simulated records).
    level : level of the pooled tau0 interval (default: that of the first profile)."""
    profiles = list(profiles)
    level = profiles[0].level if level is None else level
    taus = profiles[0].tau0_years
    if any(p.tau0_years.shape != taus.shape or not np.allclose(p.tau0_years, taus) for p in profiles):
        raise ValueError("all profiles must use the same tau0 grid")
    P = np.array([p.profile for p in profiles])
    L = P.sum(0)
    stat = -2.0 * L.max()                              # each site profile has max 0
    het = float(stats.chi2.sf(stat, len(profiles) - 1)) if len(profiles) > 1 else float("nan")
    j = int(np.argmax(L))
    ci, op = _grid_ci(taus, L, level)
    alpha_at = np.median(np.array([p.alpha_at for p in profiles]), axis=0)
    return TTDProfile(alphas=profiles[0].alphas, tau0_years=taus, profile=L - L.max(), alpha_at=alpha_at,
                      alpha=float(alpha_at[j]), tau0=float(taus[j]), tau0_ci=ci, ci_open=op, n_sites=len(profiles),
                      heterogeneity_p=het, level=level)


def washout(t_years, alpha, tau0_years, point_share=0.0):
    """Fraction of the pre-shut-off concentration remaining t years after ALL inputs stop: the flow-independent
    (point-like) share disappears at once, the rest drains along the gamma survival function."""
    t = np.asarray(t_years, float)
    r = (1.0 - point_share) * stats.gamma.sf(t, alpha, scale=tau0_years)
    return np.where(t <= 0, 1.0, r)


def _time_to(remaining, alpha, tau0, f):
    if 1.0 - f <= remaining:
        return 0.0
    return float(stats.gamma.ppf(1.0 - remaining / (1.0 - f), alpha, scale=tau0))


@dataclass
class WashoutEnvelope:
    t_years: np.ndarray
    best: np.ndarray                  # remaining fraction at the optimum (tau0, alpha, point share)
    fast: np.ndarray                  # lower edge of the envelope (fastest curve in the tau0 range at `level`)
    slow: np.ndarray                  # upper edge (slowest curve in that range)
    times: dict                       # {"t50": (best, fastest, slowest, fastest at the best share), "t90", "t99"}, yr
    open_fast: bool                   # tau0 range reaches the bottom of the grid: could be faster still
    open_slow: bool                   # tau0 range reaches the top of the grid: could be slower still
    point_share: tuple                # (best, low, high) flow-independent share removed at t = 0
    profile: TTDProfile = field(repr=False, default=None)
    level: float = LEVEL_DEFAULT

    def statement(self, what="concentration"):
        def part(k, label):
            b, lo, hi, lo_mid = self.times[k]
            if self.open_slow and lo_mid < 1 / 365.25:
                return f"{label} at a time this record cannot bound (from almost at once to very long)"
            if self.open_slow:
                if lo < 1 / 365.25 <= lo_mid:
                    return (f"{label} after at least {_yr(lo_mid)} (at once if the effluent share is at its upper "
                            f"limit; longer cannot be ruled out)")
                return f"{label} after at least {_yr(lo)} (longer cannot be ruled out)"
            if self.open_fast:
                return f"{label} within at most {_yr(hi)}"
            return f"{label} after about {_yr(b)} ({_pct(self.level)} range {_yr(lo)} to {_yr(hi)})"
        ps = self.point_share
        s = f"If all inputs stopped, {what} would fall "
        if ps[0] > 0:
            s += (f"at once by the flow-independent share if it is effluent ({100 * ps[0]:.0f}%, range "
                  f"{100 * ps[1]:.0f}-{100 * ps[2]:.0f}%), then ")
        return s + f"{part('t50', 'to half')}, and {part('t90', 'to 10%')}."


def _yr(v):
    if v < 0.0005:
        return "immediately"
    if v < 1 / 12:
        return f"{v * 365.25:.0f} days"
    if v < 1:
        m = round(v * 12)
        return f"{m} month{'s' if m != 1 else ''}"
    return f"{v:.1f} yr" if v < 10 else f"{v:.0f} yr"


def washout_envelope(profile: TTDProfile, t_years=None, point_share=0.0, level: float | None = None) -> WashoutEnvelope:
    """Washout after a total input shut-off over the tau0 range at `level` (default: the profile's own level) of a site
    or pooled profile (each tau0 with its best alpha). point_share: a number, or (best, low, high) e.g. from
    LoadApportionment.conc_share_tuple."""
    level = profile.level if level is None else level
    t = np.linspace(0, 30, 601) if t_years is None else np.asarray(t_years, float)
    ps = (float(point_share),) * 3 if np.isscalar(point_share) else tuple(float(v) for v in point_share)
    keep = np.where(profile.profile >= -profile_cut(level))[0]
    (_, _), op = _grid_ci(profile.tau0_years, profile.profile, level)
    jb = int(np.argmax(profile.profile))
    a_b, t_b = float(profile.alpha_at[jb]), float(profile.tau0_years[jb])
    best = washout(t, a_b, t_b, ps[0])
    curves, times, mid = [], {k: [] for k in ("t50", "t90", "t99")}, {k: [] for k in ("t50", "t90", "t99")}
    for j in keep:
        a, tau = float(profile.alpha_at[j]), float(profile.tau0_years[j])
        for f in sorted(set(ps)):
            curves.append(washout(t, a, tau, f))
            for k, r in (("t50", 0.5), ("t90", 0.1), ("t99", 0.01)):  # level-ok: definitions of t50, t90, t99
                times[k].append(_time_to(r, a, tau, f))
                if f == ps[0]:
                    mid[k].append(_time_to(r, a, tau, f))
    C = np.array(curves)
    out = {}
    for k, r in (("t50", 0.5), ("t90", 0.1), ("t99", 0.01)):  # level-ok: definitions of t50, t90, t99
        v = np.array(times[k])
        out[k] = (_time_to(r, a_b, t_b, ps[0]), float(v.min()), float(v.max()), float(min(mid[k])))
    return WashoutEnvelope(t_years=t, best=best, fast=C.min(0), slow=C.max(0), times=out,
                           open_fast=op[0], open_slow=op[1], point_share=ps, profile=profile, level=level)


# ============================================================================ 3. load apportionment
@dataclass
class LoadApportionment:
    params: np.ndarray                # (ln A, b, ln Cd, d, nuisance...) with Q scaled by q_ref
    q_ref: float
    conc_share: float                 # flow-independent share of time-averaged concentration
    conc_share_ci: tuple
    load_share: float                 # flow-independent share of total load
    load_share_ci: tuple
    rmse_ln: float                    # residual SD of ln C
    boot: np.ndarray = field(repr=False, default=None)   # (B, 2) bootstrap shares
    level: float = LEVEL_DEFAULT      # level of the share intervals
    ci_method: str = "percentile"

    def interval(self, level: float | None = None, which: str = "conc"):
        """Bootstrap interval of the concentration ("conc") or load ("load") share at any level."""
        level = self.level if level is None else level
        j, est = (0, self.conc_share) if which == "conc" else (1, self.load_share)
        return _boot_ci(est, self.boot[:, j], self.ci_method, level)

    @property
    def conc_share_tuple(self):
        return (self.conc_share, *self.conc_share_ci)

    def components(self, q):
        """(flow-independent, flow-dependent) concentration at discharge q."""
        la, b, lc, d = self.params[:4]
        x = np.log(np.asarray(q, float) / self.q_ref)
        return np.exp(la + (b - 1.0) * x), np.exp(lc + (d - 1.0) * x)

    def statement(self, what="concentration"):
        lo, hi = self.conc_share_ci
        llo, lhi = self.load_share_ci
        return (f"Flow-independent sources (effluent, septic or steady groundwater delivery: the data cannot tell "
                f"which) supply about {100 * self.conc_share:.0f}% of time-averaged {what} ({_pct(self.level)} range {100 * lo:.0f}-"
                f"{100 * hi:.0f}%) and {100 * self.load_share:.0f}% of the load ({100 * llo:.0f}-{100 * lhi:.0f}%); "
                f"the rest rises with flow (wash-off).")


def _lam_fit(x, lc_obs, N, starts=None):
    """Least squares on ln C of ln(A Q^(b-1) + Cd Q^(d-1)) + N gamma (N: seasonal / trend nuisance acting on both)."""
    k = N.shape[1]

    def resid(p):
        return np.logaddexp(p[0] + (p[1] - 1.0) * x, p[2] + (p[3] - 1.0) * x) + N @ p[4:] - lc_obs
    m = float(np.median(lc_obs))
    starts = starts or [(m - 0.7, b, m - 0.7, d) for b in (0.0, 0.6) for d in (1.2, 2.0)] + [(m, 0.3, m - 6, 1.5),
                                                                                       (m - 6, 0.3, m, 1.5)]
    lb = [m - 30, 0.0, m - 30, 1.0] + [-np.inf] * k
    ub = [m + 30, 1.0, m + 30, 4.0] + [np.inf] * k
    best = None
    for s in starts:
        s = np.concatenate([np.clip(s[:4], lb[:4], ub[:4]), s[4:] if len(s) > 4 else np.zeros(k)])
        r = least_squares(resid, s, bounds=(lb, ub), method="trf")
        if best is None or r.cost < best.cost:
            best = r
    return best.x, float(np.sqrt(2 * best.cost / x.size))


def _shares(p, xe):
    la, b, lc, d = p[:4]
    P, D = np.exp(la + (b - 1.0) * xe), np.exp(lc + (d - 1.0) * xe)
    Q = np.exp(xe)
    return float(P.mean() / (P + D).mean()), float((P * Q).sum() / ((P + D) * Q).sum())


def _boot_ci(est, boot, method, level=LEVEL_DEFAULT):
    a = (1.0 - level) / 2.0
    if method == "percentile":
        lo, hi = np.quantile(boot, [a, 1.0 - a])
    elif method == "basic":
        q1, q2 = np.quantile(boot, [a, 1.0 - a])
        lo, hi = 2 * est - q2, 2 * est - q1
    elif method == "bc":
        frac = (np.sum(boot < est) + 0.5 * np.sum(boot == est)) / boot.size
        z0 = stats.norm.ppf(np.clip(frac, 0.5 / boot.size, 1 - 0.5 / boot.size))
        za = stats.norm.ppf(a)
        lo, hi = np.quantile(boot, [stats.norm.cdf(2 * z0 + za), stats.norm.cdf(2 * z0 - za)])
    else:
        raise ValueError("ci must be 'percentile', 'basic' or 'bc'")
    return (float(np.clip(lo, 0.0, 1.0)), float(np.clip(hi, 0.0, 1.0)))


def load_apportionment(t_days, c, q, q_daily=None, B=199, rng=None, n_harmonics=2, trend=True,
                       ci="percentile", level: float = LEVEL_DEFAULT) -> LoadApportionment:
    """Bowes et al. (2008) load apportionment model fitted to ln C (multiplicative errors), with seasonal harmonics
    (and a log-linear trend) multiplying both source terms so that season and long-term change do not masquerade as
    flow dependence. Shares are those of the model with the nuisance factor at its average.

    c : concentration on its natural (positive) scale at the sample times; q : discharge on the sample days.
    q_daily : discharge record to average the shares over (default: the sample-day flows).
    B : parametric-bootstrap replicates: the residuals are redrawn from the 1/f^beta + nugget posterior fitted to
        them, so serial dependence in the errors widens the interval.  ci : bootstrap interval type.
    level : level of the share intervals.
    """
    rng = np.random.default_rng(rng)
    t = np.asarray(t_days, float)
    c, q = np.asarray(c, float), np.asarray(q, float)
    q_ref = float(np.median(q))
    x, lc_obs = np.log(q / q_ref), np.log(c)
    xe = np.log((q if q_daily is None else np.asarray(q_daily, float)) / q_ref)
    cols = [harmonics(t, n_harmonics)] + ([trend_column(t)[:, None]] if trend else [])
    N = np.column_stack(cols) if cols else np.zeros((t.size, 0))
    N = N - N.mean(0)
    p, rmse = _lam_fit(x, lc_obs, N)
    cs, ls = _shares(p, xe)
    boot = np.full((0, 2), np.nan)
    ci_c = ci_l = (float("nan"), float("nan"))
    if B:
        fit = np.logaddexp(p[0] + (p[1] - 1.0) * x, p[2] + (p[3] - 1.0) * x) + N @ p[4:]
        r = lc_obs - fit
        X0 = np.column_stack([np.ones(t.size), harmonics(t, n_harmonics)])
        eng = FractalEngine(t, r, X0)
        keep = r - eng.U0 @ eng.z                                     # seasonal + mean part of the residuals
        Z = eng.simulate_posterior(B, rng)
        boot = np.empty((B, 2))
        g = tuple(p[4:])
        starts = [tuple(p), (p[0], 0.0, p[2], 2.0, *g), (p[0], 0.6, p[2], 1.2, *g), (p[0], 0.9, p[2], 2.5, *g)]  # level-ok: optimiser starts
        for k in range(B):
            pk, _ = _lam_fit(x, fit + keep + eng.U0 @ Z[:, k], N, starts=starts)
            boot[k] = _shares(pk, xe)
        ci_c = _boot_ci(cs, boot[:, 0], ci, level)
        ci_l = _boot_ci(ls, boot[:, 1], ci, level)
    return LoadApportionment(params=p, q_ref=q_ref, conc_share=cs, conc_share_ci=ci_c, load_share=ls,
                             load_share_ci=ci_l, rmse_ln=rmse, boot=boot, level=level, ci_method=ci)
