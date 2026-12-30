"""Comparing two sites that measure the same variable: persistence, flow effect and flow-memory timescale.

Tests and their validation: validation/simulation/SITE_COMPARISON_PROTOCOL.md and docs/validation.md.

compare_sites(a, b)
    Persistence: each site's beta and profile interval, side by side, NOT tested for a difference. The test of a
        difference (T1: likelihood ratio of the two REML profiles, bootstrap null) failed its pre-specified validation:
        it rejected 0.5-0.7% of true nulls at beta = 0.5 against 5%, and found a difference of 0.5 in beta in only
        6-11% of records (docs/validation.md section 22). `_persistence_difference` keeps it for the validation
        script only; it is not part of the package.
    T2  flow effect, H0 b_A = b_B: b is the C-Q elasticity at the site's mean flow (log-log slope). Studentised
        difference of the sites' posterior-averaged GLS estimates, bootstrap-t null and interval.
    T3  flow-memory timescale, H0 tau_A = tau_B: likelihood ratio of the two sites' flow-memory profiles, with a
        parametric-bootstrap null at the common tau. Run only when both sites show a store (flow_memory, p <= alpha).

alpha (default 0.05) sets every test level and every interval (level 1 - alpha) in one place; each result also
gives intervals at any other level through its interval(level) method.

The two sites are simulated independently under each null. Nearby sites share weather; their positively correlated
noise makes these tests conservative, not liberal (checked in the validation).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .covariance import acf_row
from .design import flow_features, harmonics, trend_column
from .engine import FractalEngine
from .memory import TAUS_DEFAULT, FlowMemory, _profile_store, _store_loglik


def _check_level(v):
    if not 0 < v < 1:
        raise ValueError("levels and alpha must be between 0 and 1")


def _pct(level):
    return f"{100 * level:g}%"


HAAR_SCALE_DAYS = 730      # default timescale of the slow wander: two adjacent 365-day windows (SLOW_WANDER_PROTOCOL)


def _haar_var(R, L):
    """Variance of (mean over days 1..L) - (mean over days L+1..2L) of a daily process with autocovariance R."""
    k = np.arange(1, 2 * L)
    within = L * R[0] + 2.0 * np.sum((L - k[:L - 1]) * R[1:L])
    cross = np.sum(np.where(k <= L, k, 2 * L - k) * R[1:2 * L])
    return 2.0 / L ** 2 * (within - cross)


def _log_wander_unit(eng, scale_days=HAAR_SCALE_DAYS):
    """Per power-law beta: 0.5 log(Haar variance of K_beta / sc_beta), so that log h = 0.5 log sigma2 + this (the
    engine's daily fractal covariance is sigma2 K_beta / sc_beta)."""
    L = int(scale_days) // 2
    return np.array([0.5 * (np.log(_haar_var(acf_row(b, eng.M), L)) - np.log(eng.sc[i]))
                     for i, b in enumerate(eng.betas[:eng.n_pl])])


def _wquantiles(v, w, qs):
    """Weighted quantiles of each column of v (G, B) with weights w (G, B): mid-point CDF, linear interpolation."""
    o = np.argsort(v, axis=0)
    vs, ws = np.take_along_axis(v, o, 0), np.take_along_axis(w, o, 0)
    c = np.cumsum(ws, axis=0) - 0.5 * ws
    return np.array([[np.interp(q, c[:, j], vs[:, j]) for j in range(v.shape[1])] for q in qs])


def _wander_stats(eng, Z, use_X1, g, level):
    """Posterior median, SD and central `level` interval of log h for each contrast vector in Z (m0, B)."""
    Zt = np.matmul(eng.V[:eng.n_pl].transpose(0, 2, 1), Z[None, :, :])
    ll, _, _, s2 = eng.loglik_grid(Zt, use_X1)
    lw = ll + eng.log_w_eta[None, :, None]
    w = np.exp(lw - lw.max(axis=(0, 1), keepdims=True))
    w /= w.sum(axis=(0, 1), keepdims=True)
    lh = 0.5 * np.log(s2) + g[:, None, None]
    B = Z.shape[1]
    lh, w = lh.reshape(-1, B), w.reshape(-1, B)
    a = (1.0 - level) / 2.0
    med, lo, hi = _wquantiles(lh, w, [0.5, a, 1.0 - a])
    mean = np.sum(w * lh, axis=0)
    sd = np.sqrt(np.maximum(np.sum(w * (lh - mean) ** 2, axis=0), 1e-300))
    return med, sd, lo, hi


@dataclass
class WanderDifference:
    """Slow wander h: SD of the Haar fluctuation of the fitted 1/f part at `scale_days` (difference of the means of
    two adjacent windows), in the units of y. Validation: SLOW_WANDER_PROTOCOL.md."""
    wander: tuple                    # each site's h (posterior median)
    wander_ci: tuple                 # each site's central posterior interval at 1 - alpha
    ratio: float                     # h_A / h_B
    ratio_ci: tuple                  # bootstrap-t interval at 1 - alpha
    t: float
    p_value: float
    alpha: float = 0.05
    scale_days: int = HAAR_SCALE_DAYS
    log10: bool = True
    t_null: np.ndarray = field(default=None, repr=False)
    _sd: float = field(default=float("nan"), repr=False)

    def interval(self, level: float) -> tuple:
        """Bootstrap-t interval for h_A / h_B at any level."""
        _check_level(level)
        d = np.log(self.ratio)
        q_lo, q_hi = np.quantile(self.t_null, [(1 - level) / 2, (1 + level) / 2])
        return (float(np.exp(d - q_hi * self._sd)), float(np.exp(d - q_lo * self._sd)))

    def statement(self, names=("A", "B")):
        a, b = names
        win = f"{self.scale_days / 2 / 365.25:g}-year windows"
        fmt = (lambda h: f"{100 * (10 ** h - 1):.0f}%") if self.log10 else (lambda h: f"{h:.3g}")
        (ha, hb), (ca, cb) = self.wander, self.wander_ci
        lo, hi = self.ratio_ci
        s = (f"Slow wander (typical change between the means of consecutive {win} that flow, season and trend leave "
             f"over): {a} {fmt(ha)} ({_pct(1 - self.alpha)} interval {fmt(ca[0])} to {fmt(ca[1])}), {b} {fmt(hb)} "
             f"({fmt(cb[0])} to {fmt(cb[1])}). Ratio {a} / {b}: {self.ratio:.2f} (interval {lo:.2f} to {hi:.2f}; "
             f"p = {self.p_value:.3f}). ")
        if self.p_value <= self.alpha:
            s += f"{a if self.ratio > 1 else b} wanders more."
        else:
            s += "No difference in slow wander is detected."
        return s


def _wander_difference(eng_a: FractalEngine, eng_b: FractalEngine, B: int = 199, rng=None, alpha: float = 0.05,
                       scale_days: int = HAAR_SCALE_DAYS, log10: bool = True) -> WanderDifference:
    """Test of h_A = h_B (SLOW_WANDER_PROTOCOL.md): studentised log ratio of the posterior medians, bootstrap-t null
    from each site's own REML fit, centred on the true log ratio of each bootstrap world."""
    _check_level(alpha)
    rng = np.random.default_rng(rng)
    obs, null, truth = [], [], []
    for e in (eng_a, eng_b):
        u = e.k > 0
        g = _log_wander_unit(e, scale_days)
        obs.append(_wander_stats(e, e.z[:, None], u, g, 1.0 - alpha))
        f = e.fit(u)
        if f.bi >= e.n_pl:
            raise ValueError("the slow-wander comparison supports the power-law noise family only")
        Z = e.simulate_contrasts(f.bi, f.eta, f.sigma2, None, B, rng)
        null.append(_wander_stats(e, Z, u, g, 1.0 - alpha))
        truth.append(0.5 * np.log(f.sigma2) + g[f.bi])
    (ma, sa, la, ha), (mb, sb, lb, hb) = [tuple(float(x[0]) for x in o) for o in obs]
    d, sd = ma - mb, float(np.hypot(sa, sb))
    t = d / sd
    tn = ((null[0][0] - null[1][0]) - (truth[0] - truth[1])) / np.hypot(null[0][1], null[1][1])
    p = float((1 + np.sum(np.abs(tn) >= abs(t) - 1e-12)) / (B + 1))
    q_lo, q_hi = np.quantile(tn, [alpha / 2.0, 1.0 - alpha / 2.0])
    ex = np.exp
    return WanderDifference(wander=(float(ex(ma)), float(ex(mb))), wander_ci=((float(ex(la)), float(ex(ha))),
                                                                          (float(ex(lb)), float(ex(hb)))),
                            ratio=float(ex(d)), ratio_ci=(float(ex(d - q_hi * sd)), float(ex(d - q_lo * sd))),
                            t=float(t), p_value=p, alpha=alpha, scale_days=int(scale_days), log10=log10,
                            t_null=tn, _sd=sd)


TREND_MODELS = ("measured", "flow", "storage")
TREND_TAUS = (90.0, 1095.0)          # storage filters of site_report's storage model
MIN_OVERLAP_YEARS = 10            # calendar years sampled at both sites in the common period (TREND_COMPARISON_PROTOCOL)
DAYS_PER_YEAR = 365.25


def _common_period(a: dict, b: dict, min_years: float = MIN_OVERLAP_YEARS):
    """Both sites cut to the days they share (latest first sample to earliest last sample). At least min_years
    calendar years (365.25-day bins of t_days) must hold samples at both sites in that period."""
    ta, tb = np.asarray(a["t_days"], float), np.asarray(b["t_days"], float)
    lo, hi = max(ta.min(), tb.min()), min(ta.max(), tb.max())
    yrs = [set(np.floor(t[(t >= lo) & (t <= hi)] / DAYS_PER_YEAR).astype(int)) for t in (ta, tb)]
    n_common = len(yrs[0] & yrs[1])
    if n_common < min_years:
        raise ValueError(f"the two records share {n_common} sampled calendar years; at least {min_years} are needed "
                         "to compare trends")
    out = []
    for s, t in ((a, ta), (b, tb)):
        k = (t >= lo) & (t <= hi)
        out.append(dict(s, t_days=t[k], y=np.asarray(s["y"], float)[k]))
    return out


def _trend_engine(site, model, taus=TREND_TAUS):
    """Engine testing the trend (centred years) in one of site_report's three trend models."""
    import warnings
    t = np.asarray(site["t_days"], float)
    cols = [np.ones((t.size, 1)), harmonics(t, 2)]
    if model != "measured":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ft = flow_features(np.asarray(site["q_day"]), np.asarray(site["q"], float), t.astype(int),
                               taus=tuple(taus), cq_drift=True)
        cols.append(ft["flow"])
        if model == "storage":
            cols.append(ft["sponge"])
    elif model not in TREND_MODELS:
        raise ValueError(f"model must be one of {TREND_MODELS}")
    return FractalEngine(t, np.asarray(site["y"], float), np.column_stack(cols), trend_column(t)[:, None])


@dataclass
class TrendDifference:
    """Difference in linear trend (per year) between two sites over their common period, in one trend model.
    Validation: TREND_COMPARISON_PROTOCOL.md."""
    model: str
    trend: tuple                     # each site's trend per year (posterior-averaged GLS)
    trend_sd: tuple
    delta: float                     # trend_A - trend_B
    delta_ci: tuple                  # bootstrap-t interval at 1 - alpha
    t: float
    p_value: float
    period: tuple                    # common period, (first, last) sample day
    alpha: float = 0.05
    log10: bool = True
    t_null: np.ndarray = field(default=None, repr=False)

    def interval(self, level: float) -> tuple:
        """Bootstrap-t interval for trend_A - trend_B at any level."""
        _check_level(level)
        sd = float(np.hypot(*self.trend_sd))
        q_lo, q_hi = np.quantile(self.t_null, [(1 - level) / 2, (1 + level) / 2])
        return (float(self.delta - q_hi * sd), float(self.delta - q_lo * sd))

    def statement(self, names=("A", "B")):
        a, b = names
        if self.log10:
            fmt = lambda v: f"{100 * (10 ** (10 * v) - 1):+.0f}% per decade"
            fd = lambda v: f"{100 * (10 ** (10 * v) - 1):+.0f}%"
            dtxt = "rate ratio A / B"
        else:
            fmt = lambda v: f"{10 * v:+.3g} per decade"
            fd = lambda v: f"{10 * v:+.3g}"
            dtxt = "difference"
        (ta, tb), (lo, hi) = self.trend, self.delta_ci
        yrs = (self.period[1] - self.period[0]) / DAYS_PER_YEAR
        lab = {"measured": "as measured", "flow": "at a given flow", "storage": "beyond wet and dry years"}[self.model]
        s = (f"Trend {lab}, over the {yrs:.0f} years both sites were sampled: {a} {fmt(ta)}, {b} {fmt(tb)}. "
             f"{a} - {b} ({dtxt}): {fd(self.delta)} per decade ({_pct(1 - self.alpha)} interval {fd(lo)} to "
             f"{fd(hi)}; p = {self.p_value:.3f}). ")
        if self.p_value <= self.alpha:
            s += f"{a if self.delta > 0 else b} is rising faster (or falling slower)."
        else:
            s += "No difference in trend is detected."
        return s


def _trend_difference(eng_a: FractalEngine, eng_b: FractalEngine, B: int = 199, rng=None, alpha: float = 0.05,
                      model: str = "measured", period=(np.nan, np.nan), log10: bool = True) -> TrendDifference:
    """Test of trend_A = trend_B on two engines whose single signal column is centred time in years: studentised
    difference of the posterior-averaged GLS trends, bootstrap-t null from each site's own fit with the trend in the
    model (TREND_COMPARISON_PROTOCOL.md)."""
    _check_level(alpha)
    rng = np.random.default_rng(rng)
    obs, nul = [], []
    for e in (eng_a, eng_b):
        if e.k != 1:
            raise ValueError("_trend_difference needs one signal column (centred time in years)")
        f1 = e.fit(True)
        obs.append(e.refit_tstats(e.z[:, None])[0])
        Z = e.simulate_contrasts(f1.bi, f1.eta, f1.sigma2, None, B, rng)
        nul.append(e.refit_tstats(Z))
    (ea, sa, _, _), (eb, sb, _, _) = obs
    d, sd = ea - eb, float(np.hypot(sa, sb))
    t = float(d / sd)
    tn = (nul[0][:, 0] - nul[1][:, 0]) / np.hypot(nul[0][:, 1], nul[1][:, 1])
    p = float((1 + np.sum(np.abs(tn) >= abs(t) - 1e-12)) / (B + 1))
    q_lo, q_hi = np.quantile(tn, [alpha / 2.0, 1.0 - alpha / 2.0])
    return TrendDifference(model=model, trend=(float(ea), float(eb)), trend_sd=(float(sa), float(sb)), delta=float(d),
                           delta_ci=(float(d - q_hi * sd), float(d - q_lo * sd)), t=t, p_value=p,
                           period=tuple(float(v) for v in period), alpha=alpha, log10=log10, t_null=tn)


PERM_EXACT_MAX = 20000          # enumerate every relabelling up to this many (GROUP_PERSISTENCE_PROTOCOL)
PERM_RANDOM = 9999              # otherwise the observed labelling plus this many random ones
DELTA_STEP = 0.01               # grid step of the interval for the difference in group means of beta


GRID_PER_YEAR = (24, 12, 6, 4, 3, 2, 1)   # calendar cells a year: half-months ... years (GROUP_PERSISTENCE_TEST)


@dataclass
class CommonDesign:
    """Every site cut to the calendar years all sites sampled and thinned to the coarsest site's calendar grid."""
    years: tuple                     # calendar years kept (365.25-day bins of t_days)
    per_year: int                    # cells a year of the common grid
    keep: dict                       # site -> indices into its t_days of the samples kept
    site_per_year: dict              # site -> the grid nearest its own median sampling interval


def _common_design(times: dict, min_years: float = MIN_OVERLAP_YEARS, per_year=GRID_PER_YEAR) -> CommonDesign:
    """Common design of GROUP_PERSISTENCE_TEST_PROTOCOL.md. times : {site: t_days}. Choices use dates only."""
    t = {s: np.asarray(v, float) for s, v in times.items()}
    yr = {s: np.floor(v / DAYS_PER_YEAR).astype(int) for s, v in t.items()}
    common = set.intersection(*(set(v.tolist()) for v in yr.values()))
    if len(common) < min_years:
        worst = sorted(t, key=lambda s: len(set(yr[s].tolist())))[:3]
        raise ValueError(f"the sites share {len(common)} sampled calendar years; at least {min_years} are needed "
                         f"(shortest records: {', '.join(map(str, worst))})")
    years = np.array(sorted(common))
    grids = np.sort(np.asarray(per_year, int))[::-1]
    site_py = {}
    for s in t:
        ts = np.sort(t[s][np.isin(yr[s], years)])
        gap = float(np.median(np.diff(ts))) if ts.size > 1 else DAYS_PER_YEAR
        site_py[s] = int(grids[np.argmin(np.abs(np.log(gap) - np.log(DAYS_PER_YEAR / grids)))])
    py = min(site_py.values())
    L = DAYS_PER_YEAR / py
    keep = {}
    for s in t:
        idx = np.flatnonzero(np.isin(yr[s], years))
        tt = t[s][idx]
        cell = yr[s][idx] * py + np.minimum(np.floor((tt - yr[s][idx] * DAYS_PER_YEAR) / L), py - 1).astype(int)
        mid = (cell // py) * DAYS_PER_YEAR + (cell % py + 0.5) * L
        o = np.lexsort((tt, np.abs(tt - mid), cell))           # by cell, then distance to midpoint, then earlier
        first = np.r_[True, cell[o][1:] != cell[o][:-1]]
        keep[s] = np.sort(idx[o[first]])
    return CommonDesign(years=tuple(int(y) for y in years), per_year=py, keep=keep, site_per_year=site_py)


def _perm_labels(K, k1, n_exact_max, n_random, rng):
    """Boolean (N, K) matrix of group-1 memberships: every relabelling, or the observed (first k1) plus random ones."""
    from itertools import combinations
    from math import comb
    if comb(K, k1) <= n_exact_max:
        L = np.zeros((comb(K, k1), K), bool)
        for r, c in enumerate(combinations(range(K), k1)):
            L[r, list(c)] = True
        return L, True
    L = np.zeros((n_random + 1, K), bool)
    L[0, :k1] = True
    for r in range(1, n_random + 1):
        L[r, rng.permutation(K)[:k1]] = True
    return L, False


class _StratumT:
    """Welch t of one stratum for every relabelling, for any shift delta of the observed group 1 (vectorised)."""

    def __init__(self, x, present, g1, L):
        self.x, self.g1 = np.where(present, x, 0.0), (g1 & present).astype(float)
        P = present.astype(float)
        Lf, Mf = L.astype(float) * P, (~L).astype(float) * P
        self.n1, self.n2 = Lf.sum(1), Mf.sum(1)
        self.ok = (self.n1 >= 2) & (self.n2 >= 2)
        x, g = self.x, self.g1
        self.S = [(M @ x, M @ x ** 2, M @ g, M @ (x * g)) for M in (Lf, Mf)]

    def t(self, delta):
        out = []
        for (sx, sxx, sg, sxg), n in zip(self.S, (self.n1, self.n2)):
            n_ = np.maximum(n, 1.0)
            s1 = sx - delta * sg                                   # sums of x - delta 1[observed group 1]
            s2 = sxx - 2 * delta * sxg + delta ** 2 * sg
            m = s1 / n_
            v = (s2 - n_ * m ** 2) / np.maximum(n_ - 1.0, 1.0)
            out.append((m, np.maximum(v, 0.0) / n_))
        (m1, w1), (m2, w2) = out
        t = (m1 - m2) / np.sqrt(np.maximum(w1 + w2, 1e-300))
        return np.where(self.ok, t, 0.0)


@dataclass
class GroupDifference:
    """Difference in mean beta between two groups of sites (studentised permutation test).
    Validation: GROUP_PERSISTENCE_PROTOCOL.md."""
    groups: tuple                    # the two group labels
    n_sites: tuple
    mean_beta: tuple                 # mean of the sites' beta estimates per group (averaged over strata)
    sd_beta: tuple                   # between-site SD per group (averaged over strata)
    delta: float                     # group 1 - group 2 (averaged over strata)
    delta_ci: tuple                  # test inversion at 1 - alpha
    t: float                         # Welch t (summed over strata)
    p_value: float
    n_perm: int
    exact: bool                      # every relabelling enumerated
    alpha: float = 0.05
    strata: tuple = ()

    def statement(self):
        a, b = self.groups
        (ma, mb), (sa, sb), (na, nb) = self.mean_beta, self.sd_beta, self.n_sites
        lo, hi = self.delta_ci
        s = (f"Persistence by group: mean beta {ma:.2f} at {na} {a} sites (between-site SD {sa:.2f}) and {mb:.2f} at "
             f"{nb} {b} sites (SD {sb:.2f}). Difference {a} - {b}: {self.delta:+.2f} ({_pct(1 - self.alpha)} interval "
             f"{lo:+.2f} to {hi:+.2f}; permutation p = {self.p_value:.3f}, "
             f"{'all' if self.exact else 'random'} {self.n_perm} relabellings of the sites). ")
        s += (f"{a if self.delta > 0 else b} sites are more persistent on average." if self.p_value <= self.alpha
              else "No difference in mean persistence between the groups is detected.")
        return s


def _group_difference(values: dict, groups: dict, alpha: float = 0.05, n_exact_max: int = PERM_EXACT_MAX,
                      n_random: int = PERM_RANDOM, step: float = DELTA_STEP, rng=None,
                      interval: bool = True) -> GroupDifference:
    """Studentised permutation test of equal mean beta in two groups of sites (GROUP_PERSISTENCE_PROTOCOL.md).

    values : {site: beta} for one variable, or {variable: {site: beta}} for several variables at the same sites
             (stratified: the sum of the variables' Welch t, with one relabelling of the sites for all variables).
    groups : {site: label}, exactly two labels; the first label met is group 1.
    interval : False skips the interval (GROUP_PERSISTENCE_TEST_PROTOCOL.md tests only); delta_ci is then (nan, nan).
    """
    _check_level(alpha)
    rng = np.random.default_rng(rng)
    strat = values if all(isinstance(v, dict) for v in values.values()) else {"": values}
    sites = list(groups)
    labs = list(dict.fromkeys(groups[s] for s in sites))
    if len(labs) != 2:
        raise ValueError("groups needs exactly two labels")
    sites = [s for s in sites if groups[s] == labs[0]] + [s for s in sites if groups[s] == labs[1]]
    K, k1 = len(sites), sum(groups[s] == labs[0] for s in sites)
    g1 = np.arange(K) < k1
    L, exact = _perm_labels(K, k1, n_exact_max, n_random, rng)
    obs = 0 if not exact else int(np.flatnonzero((L == g1).all(1))[0])
    parts, means, sds, deltas = [], [], [], []
    for v in strat.values():
        x = np.array([float(v.get(s, np.nan)) for s in sites])
        present = np.isfinite(x)
        st = _StratumT(x, present, g1, L)
        if not st.ok[obs]:
            continue
        parts.append(st)
        xa, xb = x[g1 & present], x[~g1 & present]
        means.append((xa.mean(), xb.mean()))
        sds.append((xa.std(ddof=1), xb.std(ddof=1)))
        deltas.append(xa.mean() - xb.mean())
    if not parts:
        raise ValueError("no variable has at least 2 sites in each group")

    def pval(delta):
        T = sum(p.t(delta) for p in parts)
        return float(np.mean(np.abs(T) >= abs(T[obs]) - 1e-12)), float(T[obs])

    p, t = pval(0.0)
    d = float(np.mean(deltas))
    m, sd = np.mean(means, axis=0), np.mean(sds, axis=0)
    if not interval:
        return GroupDifference(groups=tuple(labs), n_sites=(k1, K - k1), mean_beta=(float(m[0]), float(m[1])),
                               sd_beta=(float(sd[0]), float(sd[1])), delta=d, delta_ci=(np.nan, np.nan), t=t,
                               p_value=p, n_perm=int(L.shape[0]), exact=exact, alpha=alpha,
                               strata=tuple(k for k in strat))
    grid = np.arange(d - 2.5, d + 2.5 + step / 2, step)
    pv = np.array([pval(g)[0] for g in grid])
    keep = np.flatnonzero(pv > alpha)
    i0, i1 = keep.min(), keep.max()
    lo = grid[i0] if i0 == 0 else float(np.interp(alpha, [pv[i0 - 1], pv[i0]], [grid[i0 - 1], grid[i0]]))
    hi = grid[i1] if i1 == grid.size - 1 else float(np.interp(alpha, [pv[i1 + 1], pv[i1]], [grid[i1 + 1], grid[i1]]))
    return GroupDifference(groups=tuple(labs), n_sites=(k1, K - k1), mean_beta=(float(m[0]), float(m[1])),
                           sd_beta=(float(sd[0]), float(sd[1])), delta=d, delta_ci=(float(lo), float(hi)), t=t,
                           p_value=p, n_perm=int(L.shape[0]), exact=exact, alpha=alpha,
                           strata=tuple(k for k in strat))


def _log10_flow_at(q_day, q, t):
    q_day = np.asarray(q_day, np.int64)
    o = np.argsort(q_day)
    qd, qv = q_day[o], np.asarray(q, float)[o]
    ok = np.isfinite(qv) & (qv > 0)
    return np.interp(np.asarray(t, float), qd[ok], np.log10(qv[ok]))


def _design(site, use_flow):
    t = np.asarray(site["t_days"], float)
    cols = [np.ones(t.size), harmonics(t, 2), trend_column(t)]
    if not use_flow:
        return t, np.column_stack(cols), None
    x = _log10_flow_at(site["q_day"], site["q"], t)
    xc = x - x.mean()
    return t, np.column_stack(cols + [xc ** 2 - np.mean(xc ** 2)]), xc


def _shift_profile(pa, pb):
    """l(delta) = max_beta [pa(beta + delta) + pb(beta)] for delta = k grid steps, k = -(nb-1) .. nb-1."""
    nb = pa.size
    ks = np.arange(-(nb - 1), nb)
    out = np.full(ks.size, -np.inf)
    for i, k in enumerate(ks):
        lo, hi = max(0, -k), min(nb, nb - k)
        if hi > lo:
            out[i] = np.max(pa[lo + k:hi + k] + pb[lo:hi])
    return ks, out


def _interval(x, D, c):
    """{x : D(x) <= c} on a grid, ends linearly interpolated; open ends flagged."""
    ok = np.where(D <= c)[0]
    i0, i1 = ok.min(), ok.max()
    lo = x[i0] if i0 == 0 else float(np.interp(c, [D[i0], D[i0 - 1]], [x[i0], x[i0 - 1]]))
    hi = x[i1] if i1 == x.size - 1 else float(np.interp(c, [D[i1], D[i1 + 1]], [x[i1], x[i1 + 1]]))
    return (float(lo), float(hi)), (bool(i0 == 0), bool(i1 == x.size - 1))


@dataclass
class PersistenceDifference:
    beta: tuple                      # each site's beta (posterior median, as the single-site fit reports it)
    beta_ci: tuple                   # each site's profile interval at 1 - alpha
    delta: float                     # beta_A - beta_B at the joint profile maximum (grid)
    delta_ci: tuple                  # interval at 1 - alpha for beta_A - beta_B (test inversion, bootstrap cut)
    ci_open: tuple
    lr: float
    p_value: float
    design: str                      # "flow" or "measured"
    alpha: float = 0.05
    lr_null: np.ndarray = field(default=None, repr=False)
    _inv: tuple = field(default=None, repr=False)     # (delta grid, LR profile) for intervals at other levels

    def interval(self, level: float):
        """((lo, hi), (open lo, open hi)) for beta_A - beta_B at any level: test inversion with the bootstrap
        quantile of the null LR at that level."""
        _check_level(level)
        x, D = self._inv
        return _interval(x, D, max(float(np.quantile(self.lr_null, level)), 0.0))

    def statement(self, names=("A", "B")):
        a, b = names
        (ba, bb), (ca, cb) = self.beta, self.beta_ci
        lo, hi = self.delta_ci
        s = (f"Persistence (beta; {self.design} design): {a} {ba:.2f} ({ca[0]:.2f} to {ca[1]:.2f}), {b} {bb:.2f} "
             f"({cb[0]:.2f} to {cb[1]:.2f}). Difference {a} - {b}: {self.delta:+.2f} ({_pct(1 - self.alpha)} interval "
             f"{lo:+.2f} to {hi:+.2f}; p = {self.p_value:.3f}). ")
        if self.p_value <= self.alpha:
            more = a if self.delta > 0 else b
            s += f"{more} is the more persistent: its slow wander carries more of the variation beyond flow and season."
        else:
            s += "No difference in persistence is detected."
        return s


@dataclass
class FlowDifference:
    elasticity: tuple                # each site's C-Q elasticity at its mean flow (log-log slope)
    elasticity_sd: tuple
    delta: float                     # b_A - b_B
    delta_ci: tuple                  # bootstrap-t interval at 1 - alpha
    t: float
    p_value: float
    variance_share: tuple            # descriptive: variance of the fitted flow terms / variance of y (OLS)
    alpha: float = 0.05
    t_null: np.ndarray = field(default=None, repr=False)

    def interval(self, level: float) -> tuple:
        """Bootstrap-t interval for b_A - b_B at any level."""
        _check_level(level)
        sd = float(np.hypot(*self.elasticity_sd))
        q_lo, q_hi = np.quantile(self.t_null, [(1 - level) / 2, (1 + level) / 2])
        return (float(self.delta - q_hi * sd), float(self.delta - q_lo * sd))

    def statement(self, names=("A", "B")):
        a, b = names
        (ea, eb), (sa, sb) = self.elasticity, self.elasticity_sd
        lo, hi = self.delta_ci
        va, vb = self.variance_share
        s = (f"Flow effect (C-Q elasticity at mean flow: % change in concentration per % change in flow): {a} "
             f"{ea:+.2f} (SD {sa:.2f}), {b} {eb:+.2f} (SD {sb:.2f}). Difference {a} - {b}: {self.delta:+.2f} "
             f"({_pct(1 - self.alpha)} interval {lo:+.2f} to {hi:+.2f}; p = {self.p_value:.3f}). Flow terms explain "
             f"{100 * va:.0f}% of the variance at {a} and {100 * vb:.0f}% at {b} (descriptive). ")
        if self.p_value <= self.alpha:
            s += "The two sites respond to flow differently."
        else:
            s += "No difference in the response to flow is detected."
        return s


@dataclass
class MemoryDifference:
    memory: tuple                    # each site's FlowMemory (first store only)
    tested: bool                     # both sites show a store (p <= alpha)
    lr: float
    p_value: float
    alpha: float = 0.05
    lr_null: np.ndarray = field(default=None, repr=False)

    def statement(self, names=("A", "B")):
        a, b = names
        ma, mb = self.memory

        def one(nm, m):
            if not m.detected:
                return f"{nm}: no flow memory beyond same-day flow (p = {m.p_value:.2f})"
            lo, hi = m.half_life_ci
            return (f"{nm}: half-life {m.half_life:.0f} d ({_pct(m.level)} range {lo:.0f}-{hi:.0f} d, "
                    f"p = {m.p_value:.3f})")
        s = f"Flow memory: {one(a, ma)}; {one(b, mb)}. "
        if not self.tested:
            return s + "The timescales are not compared: both sites need a detected store."
        if self.p_value <= self.alpha:
            faster = a if ma.tau < mb.tau else b
            return s + f"The timescales differ (p = {self.p_value:.3f}): {faster} forgets wet and dry spells faster."
        return s + f"No difference in timescale is detected (p = {self.p_value:.3f})."


@dataclass
class PersistenceSideBySide:
    """Each site's beta and profile interval. Not a test of a difference (see the module notes)."""
    beta: tuple                      # each site's beta (posterior median)
    beta_ci: tuple                   # each site's profile interval at `level`
    level: float
    design: str                      # "flow" or "measured"
    fits: tuple = field(default=None, repr=False)

    def interval(self, level: float) -> tuple:
        """Each site's profile interval for beta at any level."""
        return tuple(f.beta_ci(level) for f in self.fits)

    def statement(self, names=("A", "B")):
        a, b = names
        (ba, bb), (ca, cb) = self.beta, self.beta_ci
        return (f"Persistence (beta; {self.design} design): {a} {ba:.2f} ({_pct(self.level)} interval {ca[0]:.2f} to "
                f"{ca[1]:.2f}), {b} {bb:.2f} ({cb[0]:.2f} to {cb[1]:.2f}). Not tested for a difference: no test of a "
                f"difference in beta passed validation, and overlap or separation of these intervals is not a test.")


@dataclass
class TrendSideBySide:
    """Each site's trend over the two sites' common period, in one trend model, with its own calibrated test and
    interval. Not a test of a difference: the one built failed its validation (TREND_COMPARISON_PROTOCOL.md)."""
    model: str
    period: tuple                    # common period, (first, last) sample day
    trend: tuple                     # each site's trend per year
    trend_ci: tuple                  # each site's interval at `level` (its own test inverted)
    p_value: tuple                   # each site's bootstrap p-value for no trend
    level: float
    log10: bool = True
    tests: tuple = field(default=None, repr=False)

    def interval(self, level: float) -> tuple:
        """Each site's trend interval at any level."""
        return tuple(t.ci(level) for t in self.tests)

    def statement(self, names=("A", "B")):
        a, b = names
        f = (lambda v: f"{100 * (10 ** (10 * v) - 1):+.0f}%") if self.log10 else (lambda v: f"{10 * v:+.3g}")
        (ta, tb), (ca, cb), (pa, pb) = self.trend, self.trend_ci, self.p_value
        yrs = (self.period[1] - self.period[0]) / DAYS_PER_YEAR
        lab = {"measured": "as measured", "flow": "at a given flow", "storage": "beyond wet and dry years"}[self.model]
        return (f"Trend {lab} over the {yrs:.0f} years both sites were sampled, per decade: {a} {f(ta)} "
                f"({_pct(self.level)} interval {f(ca[0])} to {f(ca[1])}; p = {pa:.3f}), {b} {f(tb)} ({f(cb[0])} to "
                f"{f(cb[1])}; p = {pb:.3f}). Not tested for a difference: the test built for it failed its validation, "
                f"and overlap or separation of these intervals is not a test.")


@dataclass
class SiteComparison:
    names: tuple
    persistence: PersistenceSideBySide
    flow: FlowDifference | None
    memory: MemoryDifference | None
    trend: TrendSideBySide | None = None

    def statement(self):
        out = [self.persistence.statement(self.names)]
        if self.trend is not None:
            out.append(self.trend.statement(self.names))
        if self.flow is not None:
            out.append(self.flow.statement(self.names))
        if self.memory is not None:
            out.append(self.memory.statement(self.names))
        return "\n".join(out)


# ----------------------------------------------------------------------------- the three tests
def _persistence_difference(eng_a: FractalEngine, eng_b: FractalEngine, B: int = 199, rng=None,
                            design: str = "flow", alpha: float = 0.05) -> PersistenceDifference:
    """T1 on two engines built on the same beta grid (the signal column, if any, stays in each model). It FAILED its
    validation (too conservative at low beta, little power) and is kept only to reproduce that study.
    alpha : test level; the intervals (difference and each site's beta) are at 1 - alpha."""
    _check_level(alpha)
    rng = np.random.default_rng(rng)
    if eng_a.betas.shape != eng_b.betas.shape or not np.allclose(eng_a.betas, eng_b.betas):
        raise ValueError("both sites need the same beta grid")
    if eng_a.n_pl != eng_a.lam.shape[0] or eng_b.n_pl != eng_b.lam.shape[0]:
        raise ValueError("persistence_difference supports the power-law noise family only")
    use = [e.k > 0 for e in (eng_a, eng_b)]
    fits, grids = [], []
    for e, u in zip((eng_a, eng_b), use):
        fits.append(e.fit(u))
        ll, _, _, s2 = e.loglik_grid(e._rotate(e.z[:, None]), u)
        grids.append((ll[..., 0], s2[..., 0]))
    pa, pb = (g[0].max(axis=1) for g in grids)
    lr = float(2.0 * (pa.max() + pb.max() - (pa + pb).max()))
    b0 = int(np.argmax(pa + pb))
    nulls = []
    for e, u, (ll, s2) in zip((eng_a, eng_b), use, grids):
        ei = int(np.argmax(ll[b0]))
        Z = e.simulate_contrasts(b0, e.etas[ei], float(s2[b0, ei]), None, B, rng)
        lln, _, _, _ = e.loglik_grid(e._rotate(Z), u)
        nulls.append(lln.max(axis=1))                                    # (nb, B)
    na, nb_ = nulls
    lr_null = 2.0 * (na.max(0) + nb_.max(0) - (na + nb_).max(0))
    p = float((1 + np.sum(lr_null >= lr - 1e-9)) / (B + 1))
    c = float(np.quantile(lr_null, 1.0 - alpha))
    ks, prof = _shift_profile(pa, pb)
    h = float(eng_a.betas[1] - eng_a.betas[0])
    dgrid = ks * h
    D = 2.0 * (prof.max() - prof)
    ci, op = _interval(dgrid, D, max(c, 0.0))
    return PersistenceDifference(beta=(fits[0].beta, fits[1].beta),
                                 beta_ci=(fits[0].beta_ci(1.0 - alpha), fits[1].beta_ci(1.0 - alpha)),
                                 delta=float(dgrid[np.argmax(prof)]), delta_ci=ci, ci_open=op, lr=lr, p_value=p,
                                 design=design, alpha=alpha, lr_null=lr_null, _inv=(dgrid, D))


def flow_difference(eng_a: FractalEngine, eng_b: FractalEngine, B: int = 199, rng=None,
                    shares=(np.nan, np.nan), alpha: float = 0.05) -> FlowDifference:
    """T2 on two engines whose single signal column is the centred log10 flow (x - mean x).
    alpha : test level; the interval is at 1 - alpha."""
    _check_level(alpha)
    rng = np.random.default_rng(rng)
    obs, nul = [], []
    for e in (eng_a, eng_b):
        if e.k != 1:
            raise ValueError("flow_difference needs one signal column (centred log10 flow)")
        f1 = e.fit(True)
        obs.append(e.refit_tstats(e.z[:, None])[0])
        Z = e.simulate_contrasts(f1.bi, f1.eta, f1.sigma2, None, B, rng)
        nul.append(e.refit_tstats(Z))
    (ea, sa, _, _), (eb, sb, _, _) = obs
    d, sd = ea - eb, float(np.hypot(sa, sb))
    t = float(d / sd)
    tn = (nul[0][:, 0] - nul[1][:, 0]) / np.hypot(nul[0][:, 1], nul[1][:, 1])
    p = float((1 + np.sum(np.abs(tn) >= abs(t) - 1e-12)) / (B + 1))
    q_lo, q_hi = np.quantile(tn, [alpha / 2.0, 1.0 - alpha / 2.0])
    return FlowDifference(elasticity=(float(ea), float(eb)), elasticity_sd=(float(sa), float(sb)), delta=float(d),
                          delta_ci=(float(d - q_hi * sd), float(d - q_lo * sd)), t=t, p_value=p,
                          variance_share=tuple(float(v) for v in shares), alpha=alpha, t_null=tn)


def _memory_parts(site, taus, n_harmonics=2):
    t = np.asarray(site["t_days"], float)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        feats = flow_features(np.asarray(site["q_day"]), np.asarray(site["q"], float), t.astype(int),
                              taus=tuple(taus))
    X0 = np.column_stack([np.ones(t.size), harmonics(t, n_harmonics), feats["flow"], trend_column(t)[:, None]])
    eng = FractalEngine(t, np.asarray(site["y"], float), X0)
    return eng, feats["sponge"]


def memory_difference(parts_a, parts_b, taus=TAUS_DEFAULT, B: int = 199, B_detect: int = 99, rng=None,
                      log10: bool = True, alpha: float = 0.05) -> MemoryDifference:
    """T3. parts_x = (engine with the flow-memory base design, store matrix S over taus), as _memory_parts builds.
    alpha : level of each site's store detection and of the timescale test; tau intervals at 1 - alpha."""
    _check_level(alpha)
    rng = np.random.default_rng(rng)
    taus = np.asarray(taus, float)
    mems, As = [], []
    for eng, S in (parts_a, parts_b):
        fm, _ = _profile_store(eng, S, taus, log10, B_detect, rng, level=1.0 - alpha)
        fm.alpha = alpha
        mems.append(fm)
        As.append(eng.U0.T @ S)
    tested = all(m.detected for m in mems)
    if not tested:
        return MemoryDifference(memory=tuple(mems), tested=False, lr=float("nan"), p_value=float("nan"), alpha=alpha)
    L = mems[0].profile + mems[1].profile                                 # each relative to its own maximum
    lr = float(-2.0 * L.max())
    j0 = int(np.argmax(L))
    rel = []
    for (eng, S), A in zip((parts_a, parts_b), As):
        e1 = eng.with_signal(S[:, j0])
        f1 = e1.fit(True)
        Z = e1.simulate_contrasts(f1.bi, f1.eta, f1.sigma2, f1.theta, B, rng)
        _, ll = _store_loglik(eng, A, Z)                                  # (ntau, B)
        rel.append(ll - ll.max(0))
    lr_null = -2.0 * (rel[0] + rel[1]).max(0)
    p = float((1 + np.sum(lr_null >= lr - 1e-9)) / (B + 1))
    return MemoryDifference(memory=tuple(mems), tested=True, lr=lr, p_value=p, alpha=alpha, lr_null=lr_null)


def _ols_share(y, X0, x1, flow_cols):
    X = np.column_stack([X0, x1])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    fl = X[:, flow_cols] @ coef[flow_cols]
    return float(np.var(fl) / np.var(y))


def compare_sites(a: dict, b: dict, B: int = 199, rng=None, names=("A", "B"), memory: bool = True,
                  B_memory: int = 99, design: str | None = None, alpha: float = 0.05, trend: bool = True,
                  trend_model: str | None = None, log10: bool = True) -> SiteComparison:
    """Compare two sites that measure the same variable.

    a, b : dicts with t_days (sample days), y (log10 concentration) and, for the flow and memory comparisons,
        q_day (integer days of the daily flow record) and q (daily discharge, > 0). The flow record should start
        several years before the first sample (flow memory).
    design : "flow" (default when both sites have flow) or "measured" (season + trend only) for the beta estimates.
    B : bootstrap replicates of each test; B_memory : replicates of each site's flow-memory detection test.
    alpha : level of every test (and of store detection); every interval is at 1 - alpha. Each result's
        interval(level) method gives other levels.
    trend : also show each site's trend over the two records' common period (at least MIN_OVERLAP_YEARS calendar
        years sampled at both; otherwise left out), side by side and NOT tested for a difference. trend_model is one
        of site_report's trend models: "measured", "flow" or "storage" (default "storage" with flow, as site_report's
        primary model, else "measured"). log10 : y is log10, so trends are also given in % per decade.
    Tests: the flow effect (C-Q elasticity) and the flow-memory timescale. Persistence and trends are shown side by
    side only.
    Returns a SiteComparison; .statement() gives the plain-language summary.
    """
    rng = np.random.default_rng(rng)
    have_flow = all("q" in s and s.get("q") is not None for s in (a, b))
    design = design or ("flow" if have_flow else "measured")
    if design == "flow" and not have_flow:
        raise ValueError("design='flow' needs q_day and q at both sites")
    engs, shares = [], []
    for s in (a, b):
        t, X0, xc = _design(s, design == "flow")
        y = np.asarray(s["y"], float)
        if xc is None:
            engs.append(FractalEngine(t, y, X0))
        else:
            engs.append(FractalEngine(t, y, X0, xc[:, None]))
            shares.append(_ols_share(y, X0, xc, [X0.shape[1] - 1, X0.shape[1]]))
    _check_level(alpha)
    fits = tuple(e.fit(e.k > 0) for e in engs)
    pers = PersistenceSideBySide(beta=tuple(f.beta for f in fits), beta_ci=tuple(f.beta_ci(1.0 - alpha) for f in fits),
                                 level=1.0 - alpha, design=design, fits=fits)
    flow = flow_difference(engs[0], engs[1], B, rng, tuple(shares), alpha) if design == "flow" else None
    mem = None
    if memory and have_flow:
        mem = memory_difference(_memory_parts(a, TAUS_DEFAULT), _memory_parts(b, TAUS_DEFAULT), TAUS_DEFAULT, B,
                                B_memory, rng, alpha=alpha)
    tr = None
    if trend:
        from .trend import signal_test
        model = trend_model or ("storage" if have_flow else "measured")
        if model != "measured" and not have_flow:
            raise ValueError(f"trend_model={model!r} needs q_day and q at both sites")
        try:
            ca, cb = _common_period(a, b)
        except ValueError:
            ca = cb = None
        if ca is not None:
            tests = []
            for s in (ca, cb):
                e = _trend_engine(s, model)
                tests.append(signal_test(e.t, e.y, e.X0, e.X1[:, 0], B=B, rng=rng, engine=e))
            period = (float(max(ca["t_days"].min(), cb["t_days"].min())),
                      float(min(ca["t_days"].max(), cb["t_days"].max())))
            tr = TrendSideBySide(model=model, period=period, trend=tuple(t.estimate for t in tests),
                                 trend_ci=tuple(t.ci(1.0 - alpha) for t in tests),
                                 p_value=tuple(t.p_boot for t in tests), level=1.0 - alpha, log10=log10,
                                 tests=tuple(tests))
    return SiteComparison(names=tuple(names), persistence=pers, flow=flow, memory=mem, trend=tr)
