"""A trend test that is valid whatever the persistence (beta) and the nugget, with tipping-point beta.

Why
---
`trend_test`'s decision p-value is calibrated at the fitted model. Where the record cannot tell
strong persistence plus white noise from weak persistence, that fit is wrong in the direction
that produces false trends: for a random walk (beta 2) hidden in 82-93% white noise it reported
10.5-16% false trends at the 5% level (docs/fgta_trend_inference.md, study 10). This test keeps
the false-trend rate at or below alpha at every beta in [0, beta_max] and every nugget fraction
at once, by construction rather than by a switching rule.

Model and invariance
--------------------
The model is `trend_test`'s: in the contrast space (seasonal cycle and covariates projected out)
z = Q'y ~ N(s x, sigma^2 V(beta, f)), x = Q'(t - tbar), V = (1 - f)(A_beta / s_ref + tail x x')
+ f I. The test uses only u = z / |z|, so it does not depend on the units of y or on sigma.
Under the null at (beta, f) u has the angular central Gaussian density
|V|^-1/2 (u'V^-1 u)^(-m/2). With a normal prior on the slope, N(0, tau^2), the alternative
is the same family with tail + tau^2 in place of tail, so every density is in closed form.

The test (Elliott, Mueller & Watson 2015, Econometrica 83, 771-811)
-------------------------------------------------------------------
* Alternative: an average over beta (uniform on [0, beta_max]), the nugget fraction (uniform)
  and the trend size (0.5, 1 and 2 standard deviations of the series per decade).
* Statistic: T(u) = log[alternative density] - log[sum_k lambda_k null density at node k].
  The weights lambda are approximately least favourable: they are found by the EMW iteration
  so that the test has its full size alpha only at the null worlds that are hardest to tell
  from a trend.
* Null grid: beta 0 to 1.4 in steps of 0.1 and 1.45 to beta_max in steps of 0.05 (27 values
  for beta_max = 2), times 31 nugget fractions logit-spaced from 1e-4 to 0.999.
* Calibration: trend-free series are drawn at every node of the grid. Importance weighting
  turns them into an estimate of the null distribution of T at every node. The weights lambda
  are fitted on one such bank of series, and the critical value and p-value come from a second,
  independent bank (fitting and calibrating on the same bank let lambda adapt to that bank's
  noise, and the true rate reached 7%). The critical value is the smallest one at which the
  false-trend rate is at most alpha at every node. All of this depends only on the sampling
  times (and covariates), not on y.
* p-value: the largest, over the nodes, of the probability that T is at least the observed T.
  It is valid at each node, so at every (beta, f) in the grid; between nodes it was checked by
  simulation (docs/fgta_trend_inference.md, study 11).
* Runtime (one core): about 30 s for a 10-yr monthly record, 35 s for 20 yr and 65 s for
  40 yr with the default tipping curve; about half of that is the curve.

Tipping-point beta
------------------
The cap beta_max is an assumption about the constituent that the record cannot check, and it
matters most for weakly persistent records. The same machinery is run with caps from
beta_max down to 0.8 (`TIPPING_CAPS`), each with its own least favourable weights.
`beta_tipping` is the largest cap such that the trend is significant at that cap and at every
lower cap tried: "the trend is significant unless beta can be as high as ..." Each cap's test is
valid for its own null set; read the curve as a sensitivity analysis, and decide with the cap
chosen in advance.

Warning signs of a record the model does not describe
-----------------------------------------------------
For a trend the evidence can only weaken as the cap rises (more persistence explains more of it).
Each cap has its own test, so the curve is not exactly monotone, but a record that is significant
at a cap and clearly not at a lower one (`diagnostics["cap_curve_consistent"]` False), or whose
slope interval is empty (no slope makes it look like any null), is being rejected for something
other than a trend: outliers, skewed or heavy-tailed noise, steps. On one USGS nitrate record
(skewness -1.2, 16% of points beyond 3 MAD) p was 0.03 at cap 1.4 and 0.88 at cap 1.0 with a
slope of about 0, and nothing was significant once outliers were removed. `summary()` flags both
signs.

Outlier-resistant version (robust=True)
---------------------------------------
Real nitrate records are not Gaussian: most of the 12 USGS records have strong negative skew
(dilution dips) and heavy tails. A few dips cost the plain test most of its power: they look
like white noise, and white noise hides trends (20-yr design, beta 0.5, 1 SD per decade: 72%
power clean, 10% with dips at 5% of samples). The robust test replaces each point that sits
more than `ROBUST_K` robust SDs from the median of its six nearest neighbours by that median
(`_clip`, in rounds that leave flagged points out), and calibrates on the trend-free bank with every draw treated the same way, so the
bound on false trends under the model holds exactly as for the plain test; with Gaussian noise
it treats about 0.03 (white noise) to 0.1 (random walk) points per 20-yr record and its power is
the plain test's. With dips at 2-5% of
samples it recovered most of the lost power; dips are outside the model, so its false-trend
rate there is only measured, not guaranteed: at most about 6% with dips at 5% of samples and
up to 8% at 10% (docs/fgta_trend_inference.md, study 12).

Slope interval and smallest detectable trend
--------------------------------------------
The same test applied to z - s0 x tests "slope = s0", so inverting it gives a slope interval
that is valid for every beta up to the cap and every nugget (`slope_ci`). The smallest trend the
test detects with probability `mdt_power` at the fitted (beta, f) is `mdt`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time
import warnings
from typing import Any

import numpy as np
from scipy import linalg, special, stats

from .beta_inference import F_MAX, F_MIN, estimate_beta
from .reml_bochner_gp import _build_workspace
from .trend_inference import TREND_BETA_MAX, _A_unnormalised
from .types import DAYS_PER_YEAR, _to_builtin, prepare_series

__all__ = ["UniformTrendResult", "uniform_trend_test"]

#: nugget fractions (logit-spaced over [F_MIN, F_MAX]) of the grid on which the least favourable
#: weights are fitted
N_F_NODES = 16
#: nugget fractions of the grid on which the test is calibrated: the N_F_NODES values and their
#: logit midpoints. With calibration on the 16 alone, a 40-yr record had 6.2% false trends
#: between them at beta 2 with little white noise; fitting the weights on 31 values instead cost
#: 5-11 points of power at 20 yr (docs/fgta_trend_inference.md, study 11)
N_F_CHECK = 2 * N_F_NODES - 1
#: trend-free draws per node of the fitting grid with beta in [1, 1.5); 0.4 times that below 1 and
#: twice that from 1.5, where neighbouring nodes overlap least. The calibration bank has half as
#: many per node of its (twice as fine) grid
DEFAULT_N_PER_NODE = 100
#: draws are processed in blocks of about this many columns
_BLOCK = 4096


def _beta_grid(beta_max):
    """Null-grid betas: step 0.1 up to 1.4, 0.05 above (the covariance changes faster there)."""
    lo = np.arange(0.0, min(beta_max, 1.4) + 1e-9, 0.1)
    hi = np.arange(1.45, beta_max + 1e-9, 0.05) if beta_max > 1.4 + 1e-9 else np.array([])
    g = np.round(np.concatenate([lo, hi]), 4)
    if g[-1] < beta_max - 1e-9:
        g = np.append(g, round(float(beta_max), 4))
    return g


def _draw_weight(beta):
    return 0.4 if beta < 1.0 - 1e-9 else (1.0 if beta < 1.5 - 1e-9 else 2.0)
#: alternatives the test is tuned to: trends of 0.5, 1 and 2 standard deviations of the series
#: per decade, at every beta of the grid, with a flat prior on the nugget fraction
DEFAULT_ALTERNATIVE = {"kind": "sd", "values": (0.5, 1.0, 2.0), "f_weight": "uniform"}
#: caps for the tipping-point curve (those below beta_max are used)
TIPPING_CAPS = (1.8, 1.6, 1.4, 1.2, 1.0, 0.8)


@dataclass
class UniformTrendResult:
    """Result of `uniform_trend_test`. Slopes are per year, in the units of y."""

    p_value: float
    alpha: float
    beta_max: float
    slope_per_yr: float
    slope_ci: tuple[float, float]
    beta_mle: float
    nugget_fraction: float
    beta_tipping: float | None
    p_by_cap: dict[float, float]
    mdt: float | None
    mdt_power: float
    n_obs: int
    span_yr: float
    runtime_sec: float
    diagnostics: dict[str, Any] = field(default_factory=dict)

    @property
    def significant(self) -> bool:
        return self.p_value <= self.alpha

    def summary(self) -> str:
        ci = self.slope_ci
        lines = [
            f"uniform trend test: n={self.n_obs}, span {self.span_yr:.1f} yr, beta in [0, {self.beta_max:g}],"
            f" any nugget",
            f"  p = {self.p_value:.4f} -> {'significant' if self.significant else 'not significant'} at {self.alpha:g}",
            f"  slope {self.slope_per_yr:+.4g} per yr (GLS at beta-hat {self.beta_mle:.2f}, nugget {self.nugget_fraction:.2f});"
            f" {100 * (1 - self.alpha):.0f}% interval valid for any beta <= {self.beta_max:g}: [{ci[0]:+.4g}, {ci[1]:+.4g}]",
        ]
        if self.beta_tipping is None:
            lines.append("  not significant at every cap tried")
        else:
            lines.append(f"  significant for every cap tried up to beta = {self.beta_tipping:g} (tipping point)")
        if not self.diagnostics.get("cap_curve_consistent", True):
            lines.append("  WARNING: significant at some cap but not at a lower one; the rejection is probably not a "
                         "trend (outliers, skewed noise, steps?). Check the record; try robust=True.")
        if self.diagnostics.get("ci_empty", False):
            lines.append("  WARNING: the slope interval is empty: no slope makes this record look like the model. "
                         "Treat the p-value as a misfit signal, not a trend.")
        if self.diagnostics.get("clipped_index"):
            lines.append(f"  robust: {len(self.diagnostics['clipped_index'])} outlying points replaced by their neighbours' line"
                         " (calibrated)")
        if self.mdt is not None:
            lines.append(f"  smallest trend detected with {self.mdt_power:.0%} power at the fitted model: {self.mdt:.4g} per yr")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        out = {k: getattr(self, k) for k in self.__dataclass_fields__}
        out["significant"] = self.significant
        return _to_builtin(out)


# ---------------------------------------------------------------------------------------------
# node statistics

def _eig(ws, x, beta):
    A, tau = _A_unnormalised(ws, float(beta))
    s = float(np.trace(A)) / ws.m
    mu, E = linalg.eigh(A / s, check_finite=False)
    return dict(E=E, mu=np.maximum(mu, 0.0), tail=tau / s, ux=E.T @ x)


def _alt_spec(spec):
    """Alternative weighting: a tuple of noncentralities (kappas, logit-uniform f) or a dict
    {"kind": "kappa" | "sd", "values": (...), "f_weight": "logit" | "uniform"}."""
    if isinstance(spec, dict):
        out = {"kind": "kappa", "f_weight": "logit"}
        out.update(spec)
        out["values"] = tuple(float(v) for v in out["values"])
        return out
    return {"kind": "kappa", "values": tuple(float(v) for v in spec), "f_weight": "logit"}


class _NodeStats:
    """Per (beta, f) constants: eigenvalues lam, 1/lam, a = x'Lam^-1 x, tail coefficient c."""

    def __init__(self, ent, fs):
        self.fs = np.asarray(fs, dtype=np.float64)
        lam = (1.0 - self.fs)[:, None] * ent["mu"][None, :] + self.fs[:, None]
        self.il = 1.0 / lam
        self.sumlog = np.log(lam).sum(1)
        self.c = (1.0 - self.fs) * ent["tail"]
        self.a = self.il @ ent["ux"] ** 2
        self.ux = ent["ux"]

    def quad(self, W):
        """Q1 = z'Lam^-1 z and B1 = x'Lam^-1 z (nf x N) for W = E'z (m x N)."""
        return self.il @ (W * W), self.il @ (self.ux[:, None] * W)

    def logdens(self, Q1, B1, extra=0.0):
        """log density of u (up to a constant common to all nodes) with the rank-one coefficient
        c + extra along x; extra = tau^2 gives the alternative with slope ~ N(0, tau^2)."""
        cc = self.c[:, None] + extra
        d = 1.0 + cc * self.a[:, None]
        q = np.maximum(Q1 - (cc / d) * B1 ** 2, 1e-300)
        m = self.il.shape[1]
        return -0.5 * (self.sumlog[:, None] + np.log(d)) - 0.5 * m * np.log(q)


class _Engine:
    """Everything that depends on the sampling times only: the null grid, the trend-free draws
    and their node densities.

    Nodes are ordered beta-major, so the nodes of a cap (beta <= cap) are a prefix. P0T[k, i] is
    the importance weight f0_k(u_i) / proposal(u_i) of draw i at node k (float32, K x N)."""

    def __init__(self, t, harmonics, period, cov, f_cut_day, max_resolved_modes, beta_max, alternative,
                 n_per_node, rng, nf=N_F_NODES, keep_draws=False):
        mrm = max_resolved_modes if max_resolved_modes is not None else int(np.clip(2.6 * t.size + 150, 520, 1400))
        self.ws = _build_workspace(t, np.zeros(t.size), harmonics=harmonics, period=period, include_trend=False,
                                   covariates=cov, f_cut_day=f_cut_day, max_resolved_modes=mrm)
        m = self.ws.m
        self.m = m
        self.x = self.ws.Q.T @ (t - float(np.mean(t)))
        self.betas = _beta_grid(beta_max)
        self.fs = special.expit(np.linspace(special.logit(F_MIN), special.logit(F_MAX), nf))
        nb, nf = self.betas.size, self.fs.size
        self.K = nb * nf
        self.node_beta = np.repeat(self.betas, nf)
        self.node_f = np.tile(self.fs, nb)
        self.alt = _alt_spec(alternative)
        # alternatives: uniform in beta over the grid (trapezoid weights, since the grid is finer above 1.4)
        bmax_alt = self.alt.get("beta_max_alt", np.inf)
        gaps = np.diff(self.betas)
        wb = 0.5 * (np.concatenate([[0.0], gaps]) + np.concatenate([gaps, [0.0]]))
        self.alt_logw_beta = np.where(self.betas <= bmax_alt + 1e-9, np.log(wb), -np.inf)
        self.ents = [_eig(self.ws, self.x, b) for b in self.betas]
        self.stats = [_NodeStats(e, self.fs) for e in self.ents]
        # trend-free draws: n_k at node k; the importance-sampling proposal is their mixture
        n_node = np.repeat([max(8, int(round(n_per_node * _draw_weight(b)))) for b in self.betas], nf)
        self.N = int(n_node.sum())
        logpi = np.log(n_node / self.N)
        self.P0T = np.empty((self.K, self.N), dtype=np.float32)
        self.A1 = np.empty((self.N, nb))
        self.lprop = np.full(self.N, -np.inf)
        self.Z = np.empty((m, self.N), dtype=np.float32) if keep_draws else None
        col = 0
        for i, (e, st) in enumerate(zip(self.ents, self.stats)):        # one block per beta
            Zb = []
            for j in range(nf):
                n = int(n_node[i * nf + j])
                Zb.append(e["E"] @ (np.sqrt(1.0 / st.il[j])[:, None] * rng.standard_normal((m, n)))
                          + np.sqrt(st.c[j]) * self.x[:, None] * rng.standard_normal(n)[None, :])
            Zb = np.concatenate(Zb, axis=1)
            sl = slice(col, col + Zb.shape[1])
            if keep_draws:
                self.Z[:, sl] = Zb
            for l, (el, stl) in enumerate(zip(self.ents, self.stats)):
                Q1, B1 = stl.quad(el["E"].T @ Zb)
                ld = stl.logdens(Q1, B1)                                    # nf x n
                self.P0T[l * nf:(l + 1) * nf, sl] = ld
                self.lprop[sl] = np.logaddexp(self.lprop[sl],
                                              special.logsumexp(ld + logpi[l * nf:(l + 1) * nf, None], axis=0))
                self.A1[sl, l] = self._alt_sum(stl, Q1, B1)
            col += Zb.shape[1]
        self.P0T -= self.lprop[None, :].astype(np.float32)
        np.exp(self.P0T, out=self.P0T)
        _flush(self.P0T)
        self.A1 += self.alt_logw_beta[None, :]                           # log alternative sums per beta

    def n_cols(self, cap):
        """Number of nodes with beta <= cap (a prefix)."""
        return int(np.sum(self.node_beta <= cap + 1e-9))

    def _alt_sum(self, st, Q1, B1):
        """log of the weighted sum over f nodes and trend sizes of the alternative densities
        (normal slope prior at each node; see `_alt_spec`)."""
        aeff = st.a / (1.0 + st.c * st.a)                     # x'V^-1 x with the tail included
        kind, vals, fw = self.alt["kind"], self.alt["values"], self.alt["f_weight"]
        if fw == "uniform":                                   # flat prior on f: Jacobian of the logit grid
            logw = np.log(st.fs * (1.0 - st.fs))
        else:
            logw = np.zeros(st.fs.size)
        if self.alt.get("f_min", 0.0) > 0.0:
            logw = np.where(st.fs >= self.alt["f_min"], logw, -np.inf)
        parts = []
        for v in vals:
            if kind == "kappa":
                tau2 = v * v / aeff
            else:                                             # v total SDs per decade (unit scale)
                tau2 = np.full(st.fs.size, (v / (10.0 * DAYS_PER_YEAR)) ** 2)
            parts.append(st.logdens(Q1, B1, extra=tau2[:, None]) + logw[:, None])
        return special.logsumexp(np.concatenate(parts, axis=0), axis=0)

    def node_quad(self, Z):
        """Q1, B1, each (nb, nf, n), at every node for contrast vectors Z (m x n)."""
        Z = Z.reshape(self.m, -1)
        out = [st.quad(e["E"].T @ Z) for e, st in zip(self.ents, self.stats)]
        return np.stack([o[0] for o in out]), np.stack([o[1] for o in out])

    def a_all(self):
        return np.stack([st.a for st in self.stats])[:, :, None]

    def stat(self, Q1, B1, bmask, loglam):
        """T for series with node quadratic forms Q1, B1 (nb, nf, n)."""
        return self.stats_many(Q1, B1, [(bmask, loglam)])[0]

    def stats_many(self, Q1, B1, specs):
        """T for each (bmask, loglam) in specs, sharing the node densities."""
        l0 = np.concatenate([st.logdens(Q1[i], B1[i]) for i, st in enumerate(self.stats)], axis=0)   # K x n
        a1 = np.stack([self._alt_sum(st, Q1[i], B1[i]) for i, st in enumerate(self.stats)])           # nb x n
        a1 = a1 + self.alt_logw_beta[:, None]
        return [special.logsumexp(a1[bm], axis=0) - special.logsumexp(l0 + ll[:, None], axis=0) for bm, ll in specs]


# ---------------------------------------------------------------------------------------------
# least favourable weights and calibration

def _flush(a, tiny=1e-30):
    """Set float32 values below `tiny` to 0 in place: subnormal numbers make matrix-vector
    products several times slower, and weights this small change no rate."""
    a[a < tiny] = 0.0
    return a


def _lfd(P0T, base, Kc, alpha, iters=250, eps=0.05, omega0=20.0):
    """Approximately least favourable weights over the first Kc null nodes (EMW appendix):
    lambda_k <- lambda_k exp(omega (RP_k - alpha)), with RP_k the importance-sampled rejection
    rate at node k of the smoothed test 'reject if alt > sum_k lambda_k f0_k'; base = log(alt /
    proposal) at the draws."""
    P = P0T[:Kc]
    N = P.shape[1]
    loglam = np.full(Kc, float(np.quantile(base, 1.0 - alpha)))
    for it in range(iters):
        omega = omega0 / np.sqrt(1.0 + it)
        sh = loglam.max()
        mix = (_flush(np.exp(loglam - sh).astype(np.float32)) @ P).astype(np.float64)
        stat = base - sh - np.log(np.maximum(mix, 1e-300))
        phi = _flush(special.expit(stat / eps).astype(np.float32))
        rp = (P @ phi) / N
        loglam += omega * (rp - alpha)
    return loglam


def _bank_stat(P0T, base, Kc, loglam):
    sh = loglam.max()
    mix = (_flush(np.exp(loglam - sh).astype(np.float32)) @ P0T[:Kc]).astype(np.float64)
    return base - sh - np.log(np.maximum(mix, 1e-300))


class _Calibrated:
    """Null distribution of T at every node of one cap (importance-weighted bank), for p-values
    and the critical value."""

    def __init__(self, P0T, T, Kc):
        self.P = P0T[:Kc]
        self.N = T.size
        self.order = np.argsort(-T)
        self.Tsorted = T[self.order]

    def rate(self, j):
        """Largest rejection rate over the nodes when the j largest bank values of T are rejected."""
        if j <= 0:
            return 0.0
        ind = np.zeros(self.N, dtype=np.float32)
        ind[self.order[:j]] = 1.0
        return float(np.max(self.P @ ind)) / self.N

    def p(self, t_obs):
        j = int(np.searchsorted(-self.Tsorted, -t_obs, side="right"))   # draws with T >= t_obs
        return float(min(1.0, max(self.rate(j), 1.0 / self.N)))          # floor: the bank's resolution

    def cv(self, alpha):
        lo, hi = 0, self.N                                # rate(lo) <= alpha < rate(hi) (or hi = N)
        if self.rate(hi) <= alpha:
            return -float("inf")
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if self.rate(mid) <= alpha:
                lo = mid
            else:
                hi = mid
        return float(self.Tsorted[lo - 1]) if lo > 0 else float("inf")


#: outlier threshold of the robust test, in robust SDs of the second difference (see `_clip`). With
#: Gaussian noise it changes almost no record and the power is that of the plain test; with
#: dilution dips at 2-5% of samples it recovered most of the power the dips cost
#: (docs/fgta_trend_inference.md, study 12)
ROBUST_K = 4.0


#: neighbours on each side used to predict a point (the 2 * _CLIP_HALF nearest in sample order)
_CLIP_HALF = 3
#: an end point's prediction (median of the next points on one side) is further off than an
#: interior one, so its threshold is this many times wider
_CLIP_END_FACTOR = 2.0
#: rounds of detection; flagged points are left out of their neighbours' medians in the next
#: round and every point is re-checked. One round missed dips hidden by a second dip nearby and
#: pulled good points next to them down ("corrected" them into new dips): at 40 yr that gave
#: 7.5% false trends with dips at 5% of samples (three rounds: 4.3%; study 12)
_CLIP_ROUNDS = 5


def _clip(Y, t, k):
    """Outlier treatment of the (time-sorted) columns of Y. Each point is predicted by the median of
    its 2 _CLIP_HALF nearest neighbours in sample order, leaving out neighbours flagged in the
    previous round; d is the deviation from that prediction and sd is 1.4826 times the column's
    median |d| over interior points in the first round. Points with |d| > k sd (_CLIP_END_FACTOR
    times wider at the two ends) are flagged; the rounds stop when the flags no longer change.
    Flagged points are put on their prediction. Returns the treated copy and the mask."""
    Y = np.array(Y, dtype=np.float64, copy=True)
    if Y.ndim == 1:
        Y = Y[:, None]
    n = Y.shape[0]
    h = _CLIP_HALF
    flag = np.zeros(Y.shape, dtype=bool)
    if n < 2 * h + 3:
        return Y, flag
    nb = np.empty((n, 2 * h), dtype=int)
    for i in range(n):
        lo = min(max(i - h, 0), n - 2 * h - 1)
        nb[i] = [j for j in range(lo, lo + 2 * h + 1) if j != i]
    fac = np.ones((n, 1))
    fac[[0, -1]] = _CLIP_END_FACTOR
    thr = None
    pred = np.median(Y[nb], axis=1)
    for _ in range(_CLIP_ROUNDS):
        if flag.any():
            vals = np.where(flag[nb], np.nan, Y[nb])
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                pm = np.nanmedian(vals, axis=1)
            pred = np.where(np.isnan(pm), pred, pm)
        d = Y - pred
        if thr is None:
            sd = 1.4826 * np.median(np.abs(d[h:-h]), axis=0)
            thr = k * fac * np.where(sd > 0, sd, np.inf)[None, :]
        new = np.abs(d) > thr
        if np.array_equal(new, flag):
            break
        flag = new
    Y[flag] = pred[flag]
    return Y, flag


#: if, with weights fitted on the N_F_NODES grid, the nugget midpoints force the false-trend rate
#: at every fitting node below alpha minus this, the weights are refitted on the N_F_CHECK grid
REFIT_MARGIN = 0.01


class _Prepared:
    """Least favourable weights for each cap and null distributions of the resulting statistic.

    The weights are fitted on one bank of trend-free draws over the N_F_NODES grid; the critical
    value and p-values come from a second, independent bank over the N_F_CHECK grid (the same
    nodes and their nugget midpoints), so the critical value is not tuned to the noise the weights
    were fitted to and the false-trend rate is bounded between the fitting nodes. In long records
    neighbouring nugget values are easy to tell apart and the midpoints then force the rate at
    the fitting nodes well below alpha (power is lost); the weights are then refitted on a third
    bank over the N_F_CHECK grid. Every choice depends on the sampling times only."""

    def __init__(self, t, *, harmonics, period, cov, f_cut_day, max_resolved_modes, beta_max, alternative,
                 n_per_node, alpha, caps, rng, clip_k=None):
        args = (t, harmonics, period, cov, f_cut_day, max_resolved_modes, beta_max, alternative)
        n_fine = max(4, n_per_node // 2)
        fit = _Engine(*args, n_per_node, rng, nf=N_F_NODES)
        self.eng = eng = _Engine(*args, n_fine, rng, nf=N_F_CHECK, keep_draws=clip_k is not None)
        self.t = t
        self.clip_k = clip_k
        fine = None
        # fitting node (i, j) is calibration node (i, 2 j)
        to_cal = (np.arange(fit.betas.size)[:, None] * N_F_CHECK + 2 * np.arange(N_F_NODES)[None, :]).ravel()
        self.alpha = alpha
        self.caps = {}
        for cap in sorted(caps, reverse=True):
            bmask = eng.betas <= cap + 1e-9
            Kc, Kf = eng.n_cols(cap), fit.n_cols(cap)
            base = special.logsumexp(eng.A1[:, bmask], axis=1) - eng.lprop
            loglam = np.full(eng.K, -np.inf)
            loglam[to_cal[:Kf]] = _lfd(fit.P0T, special.logsumexp(fit.A1[:, bmask], axis=1) - fit.lprop, Kf, alpha)
            T = _bank_stat(eng.P0T, base, Kc, loglam[:Kc])
            cal = _Calibrated(eng.P0T, T, Kc)
            cv = cal.cv(alpha)
            node_rate = float(np.max(eng.P0T[to_cal[:Kf]] @ (T >= cv).astype(np.float32))) / eng.N
            grid = "coarse"
            if node_rate < alpha - REFIT_MARGIN:
                if fine is None:
                    fine = _Engine(*args, n_fine, rng, nf=N_F_CHECK)
                loglam = np.full(eng.K, -np.inf)
                loglam[:Kc] = _lfd(fine.P0T, special.logsumexp(fine.A1[:, bmask], axis=1) - fine.lprop, Kc, alpha)
                T = _bank_stat(eng.P0T, base, Kc, loglam[:Kc])
                cal = _Calibrated(eng.P0T, T, Kc)
                cv = cal.cv(alpha)
                grid = "fine"
            self.caps[round(float(cap), 4)] = dict(bmask=bmask, Kc=Kc, loglam=loglam, cal=cal, cv=cv, grid=grid,
                                                   coarse_node_rate=node_rate)
        if clip_k is not None:
            # the robust statistic is T of the clipped series; its null distribution comes from the
            # same bank, each draw clipped the same way (the importance weights are those of the
            # draws themselves, so the calibration is exact at every node as for the plain test)
            keys = list(self.caps)
            specs = [(self.caps[c]["bmask"], self.caps[c]["loglam"]) for c in keys]
            Ts = [[] for _ in keys]
            for a in range(0, eng.N, _BLOCK):
                Q1, B1 = eng.node_quad(self.clipz(eng.Z[:, a:a + _BLOCK].astype(np.float64)))
                for lst, T in zip(Ts, eng.stats_many(Q1, B1, specs)):
                    lst.append(T)
            for c, lst in zip(keys, Ts):
                d = self.caps[c]
                d["cv_plain"] = d["cv"]
                d["cal"] = _Calibrated(eng.P0T, np.concatenate(lst), d["Kc"])
                d["cv"] = d["cal"].cv(alpha)
            eng.Z = None

    def clipz(self, Z, return_mask=False):
        """Contrast vectors with outliers of the time-domain residual Q z replaced (`_clip`);
        identity when the test is not robust."""
        if self.clip_k is None:
            return (Z, None) if return_mask else Z
        Q = self.eng.ws.Q
        Yc, mask = _clip(Q @ Z.reshape(self.eng.m, -1), self.t, self.clip_k)
        Zc = Q.T @ Yc
        Zc = Zc[:, 0] if Z.ndim == 1 else Zc
        return (Zc, mask) if return_mask else Zc

    def stat(self, Q1, B1, cap):
        c = self.caps[round(float(cap), 4)]
        return self.eng.stat(Q1, B1, c["bmask"], c["loglam"])

    def stat_z(self, Z, cap):
        Q1, B1 = self.eng.node_quad(self.clipz(Z))
        return self.stat(Q1, B1, cap)


def uniform_trend_test(
    times: np.ndarray,
    y: np.ndarray,
    *,
    harmonics: int = 2,
    period: float = DAYS_PER_YEAR,
    covariates: np.ndarray | None = None,
    alpha: float = 0.05,
    beta_max: float = TREND_BETA_MAX,
    tipping: bool = True,
    tipping_caps: tuple[float, ...] | None = None,
    alternative: dict | tuple[float, ...] = DEFAULT_ALTERNATIVE,
    n_per_node: int = DEFAULT_N_PER_NODE,
    mdt_power: float = 0.8,
    robust: bool | str = False,
    f_cut_day: float = 0.5,
    max_resolved_modes: int | None = None,
    random_state: int | np.random.Generator | None = None,
) -> UniformTrendResult:
    """Linear-trend test valid for every beta in [0, beta_max] and every nugget fraction.

    Parameters
    ----------
    times, y : arrays of length N
        Sample times in days and values (log-transform concentrations first).
    covariates : array (N, k), optional
        Extra nuisance regressors (e.g. log discharge), projected out with the seasonal cycle.
    alpha : float
        Level of the test, of `slope_ci` (1 - alpha) and of the tipping-point curve.
    beta_max : float
        Largest persistence the null allows (default 2, a random walk).
    tipping : bool
        Also compute the p-value for the caps in `TIPPING_CAPS` below beta_max (1.8 to 0.8) and
        `beta_tipping`.
    tipping_caps : tuple of float, optional
        The caps to use instead (implies tipping).
    alternative : dict or tuple of float
        The alternatives the test is tuned to (power is near the most any valid test can have
        for this average; see `_alt_spec`). Default: trends of 0.5, 1 and 2 SD of the series per
        decade, beta uniform up to beta_max, nugget fraction uniform.
    n_per_node : int
        Trend-free draws per null-grid node with beta in [1, 1.5); 0.4 times that below 1 and
        twice that from 1.5 (about 50,000 draws per bank for beta_max = 2).
    robust : bool or "reject"
        True: outlier-resistant version that keeps the guarantee. Points of the deseasonalised
        series that sit more than `ROBUST_K` robust SDs off the line through their neighbours are
        replaced by that line (`_clip`), and the critical value and p-values come from the same
        trend-free series clipped the same way, so the false-trend rate is still at most alpha
        under the model. Replaced points (indices into the time-sorted series) are in
        diagnostics["clipped_index"]. "reject": the leave-one-out rejection of
        `estimate_beta(robust=True)` (as `trend_test`), then the plain test; that removal is
        not part of the calibration, so the guarantee then rests on the removed points being
        errors.
    random_state : int or Generator, optional
        Seed for the trend-free draws. Different seeds give slightly different (each valid)
        tests; a p-value near alpha can move across it. Fix the seed before looking at the data.

    Returns
    -------
    UniformTrendResult
    """
    t_start = time.perf_counter()
    t, vals, cov = prepare_series(times, y, covariates)
    if not (0.0 < alpha < 0.5):
        raise ValueError("need 0 < alpha < 0.5")
    if not (alpha < mdt_power < 1.0):
        raise ValueError("need alpha < mdt_power < 1")
    if not (0.0 < beta_max <= 3.0):
        raise ValueError("need 0 < beta_max <= 3")
    if robust not in (False, True, "reject"):
        raise ValueError("robust must be False, True or 'reject'")
    rejected: list[int] = []
    if isinstance(robust, str):
        eb = estimate_beta(t, vals, harmonics=harmonics, period=period, covariates=cov, robust=True,
                           f_cut_day=f_cut_day, max_resolved_modes=max_resolved_modes)
        rejected = [int(i) for i in eb.diagnostics.get("rejected_index", [])]
        if rejected:
            keep = np.ones(t.size, dtype=bool)
            keep[rejected] = False
            t, vals = t[keep], vals[keep]
            cov = None if cov is None else cov[keep]
    rng = np.random.default_rng(random_state)
    caps = [float(beta_max)]
    if tipping or tipping_caps is not None:
        extra = TIPPING_CAPS if tipping_caps is None else tipping_caps
        caps += sorted({round(float(c), 4) for c in extra if 0.0 < c < beta_max - 1e-9}, reverse=True)
    prep = _Prepared(t, harmonics=harmonics, period=period, cov=cov, f_cut_day=f_cut_day,
                     max_resolved_modes=max_resolved_modes, beta_max=float(beta_max), alternative=alternative,
                     n_per_node=int(n_per_node), alpha=alpha, caps=caps, rng=rng,
                     clip_k=ROBUST_K if robust is True else None)
    eng = prep.eng
    z_raw = eng.ws.Q.T @ vals
    z, cmask = prep.clipz(z_raw, return_mask=True)
    clipped = [] if cmask is None else [int(i) for i in np.nonzero(cmask[:, 0])[0]]
    Q1, B1 = eng.node_quad(z)
    a_all = eng.a_all()
    p_by_cap = {c: prep.caps[c]["cal"].p(float(prep.stat(Q1, B1, c)[0])) for c in prep.caps}
    main = prep.caps[round(float(beta_max), 4)]
    p_value = p_by_cap[round(float(beta_max), 4)]
    caps_up = sorted(p_by_cap)
    sig = [p_by_cap[c] <= alpha for c in caps_up]
    n_lead = next((k for k, v in enumerate(sig) if not v), len(sig))
    beta_tipping = caps_up[n_lead - 1] if n_lead > 0 else None
    cap_curve_consistent = not any(sig[n_lead:])

    # REML fit (slope free) over the node grid in beta and a fine nugget grid, for the slope estimate
    fn = special.expit(np.linspace(special.logit(F_MIN), special.logit(F_MAX), 241))
    best = (-np.inf, 0, 0.0, 0.0, 0.0, 1.0)
    dof = eng.m - 1
    for i, e in enumerate(eng.ents):
        st = _NodeStats(e, fn)
        q1, b1 = st.quad((e["E"].T @ z)[:, None])
        q1, b1 = q1[:, 0], b1[:, 0]
        bh = b1 / st.a
        rss = np.maximum(q1 - b1 * bh, 1e-300)
        ll = -0.5 * (st.sumlog + np.log(st.a) + dof * np.log(rss / dof))
        j = int(np.argmax(ll))
        if ll[j] > best[0]:
            best = (ll[j], i, fn[j], bh[j], np.sqrt(rss[j] / dof), st.a[j])
    _, i_hat, f_hat, slope_hat, sigma_hat, a_hat = best
    se0 = sigma_hat / np.sqrt(a_hat)

    # slope interval by test inversion: z - s0 x shifts Q1 and B1 in closed form
    cv = main["cv"]

    def accept(s0):
        if prep.clip_k is not None:                     # clip the series the hypothesis leaves trend-free
            return prep.stat_z(z_raw - s0 * eng.x, beta_max)[0] < cv
        return prep.stat(Q1 - 2.0 * s0 * B1 + s0 * s0 * a_all, B1 - s0 * a_all, beta_max)[0] < cv

    ci = _invert(accept, slope_hat, se0)

    # power of the test at the fitted (beta, f) and the smallest detectable trend
    mdt, curve = _mdt(prep, beta_max, i_hat, f_hat, sigma_hat, se0, cv, mdt_power, rng)

    cols = np.arange(main["Kc"])
    lam = np.exp(main["loglam"][cols] - special.logsumexp(main["loglam"][cols]))
    top = np.argsort(-lam)[:5]
    return UniformTrendResult(
        p_value=float(p_value),
        alpha=float(alpha),
        beta_max=float(beta_max),
        slope_per_yr=float(slope_hat * DAYS_PER_YEAR),
        slope_ci=(float(ci[0] * DAYS_PER_YEAR), float(ci[1] * DAYS_PER_YEAR)),
        beta_mle=float(eng.betas[i_hat]),
        nugget_fraction=float(f_hat),
        beta_tipping=beta_tipping,
        p_by_cap=p_by_cap,
        mdt=float(mdt * DAYS_PER_YEAR),
        mdt_power=float(mdt_power),
        n_obs=int(t.size),
        span_yr=float((t[-1] - t[0]) / DAYS_PER_YEAR),
        runtime_sec=float(time.perf_counter() - t_start),
        diagnostics={
            "critical_value": cv,
            "lfd_grid": {c: v["grid"] for c, v in prep.caps.items()},
            "cap_curve_consistent": bool(cap_curve_consistent),
            "ci_empty": bool(np.isnan(ci[0])),
            "n_draws": int(eng.N),
            "n_contrasts": int(eng.m),
            "rejected_index": rejected,
            "clipped_index": clipped,
            "robust": robust,
            "least_favourable": [(float(eng.node_beta[cols][k]), float(eng.node_f[cols][k]), float(lam[k]))
                                 for k in top if lam[k] > 1e-3],
            "power_curve": curve,
        },
    )


def _invert(accept, s_hat, se, n=200):
    """Hull of the accepted slopes on a grid around s_hat (+-15 SE), widened if it touches the edge."""
    for width in (15.0, 60.0):
        grid = s_hat + se * np.linspace(-width, width, n + 1)
        ok = np.array([accept(s) for s in grid])
        if not ok.any():
            return (float("nan"), float("nan"))
        lo, hi = np.nonzero(ok)[0][[0, -1]]
        if lo > 0 and hi < n:
            return (float(grid[lo]), float(grid[hi]))
    return (float(grid[lo]) if lo > 0 else -float("inf"), float(grid[hi]) if hi < n else float("inf"))


def _mdt(prep, cap, i_hat, f_hat, sigma_hat, se, cv, power, rng, n=400):
    """Power of the calibrated test for slopes added to draws at the fitted (beta, f)."""
    eng = prep.eng
    e = eng.ents[i_hat]
    st = _NodeStats(e, np.array([f_hat]))
    lam = 1.0 / st.il[0]
    Z = e["E"] @ (np.sqrt(lam)[:, None] * rng.standard_normal((eng.m, n))) \
        + np.sqrt(st.c[0]) * eng.x[:, None] * rng.standard_normal(n)[None, :]
    mult = np.array([0.0, 1, 2, 3, 4, 5, 6, 8, 10, 15])
    deltas = mult * se / sigma_hat                    # draws have unit scale
    if prep.clip_k is not None:
        pw = np.array([float(np.mean(prep.stat_z(Z + d * eng.x[:, None], cap) >= cv)) for d in deltas])
    else:
        Q1, B1 = eng.node_quad(Z)
        a_all = eng.a_all()
        pw = np.array([float(np.mean(prep.stat(Q1 + 2.0 * d * B1 + d * d * a_all, B1 + d * a_all, cap) >= cv))
                       for d in deltas])
    slopes = deltas * sigma_hat
    above = np.nonzero(pw >= power)[0]
    if above.size == 0:
        mdt = float("inf")
    elif above[0] == 0:
        mdt = 0.0
    else:
        k = above[0]
        mdt = float(slopes[k - 1] + (power - pw[k - 1]) * (slopes[k] - slopes[k - 1]) / max(pw[k] - pw[k - 1], 1e-12))
    return mdt, {"slope_per_yr": slopes * DAYS_PER_YEAR, "power": pw}
