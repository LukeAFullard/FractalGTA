"""Unknown-date step scan: did the level change abruptly somewhere in the record, and when?

EXPERIMENTAL: the p-value is calibrated, but the date and size intervals are too narrow on real records (date
interval coverage 64-84% at a stated 90%; docs/validation.md sections 14 and 18) and detected steps are oversized.

For every candidate date tau (by default every sample date that leaves at least `trim` of the samples on each side),
the step column step(tau) is fitted on top of the nuisance design X0 by REML-GLS, posterior-averaged over the
(beta, eta) grid exactly as in `signal_test` (stat="bma"). The scan statistic is the largest squared t over the
candidates (a sup-Wald statistic). Searching many dates inflates the largest t, so its null distribution is
obtained by parametric bootstrap with the WHOLE scan repeated on every replicate.

Null: each replicate draws (beta, eta, sigma2) from the posterior of the fit WITHOUT a step and simulates noise
only; everything is re-estimated on every replicate. (Unlike `signal_test`, the fit WITH the step is the wrong
source here: the step the scan selects absorbs the largest slow excursion of the noise, so that fit understates
persistence and its null over-rejects.)

Date and size: tau-hat maximises t^2. A second parametric bootstrap, simulated with the fitted step at tau-hat (noise
drawn from the posterior of the fit with that step) and re-scanned, gives a percentile interval for the date and a
basic-bootstrap interval for the size (which removes the first-order selection bias of the size at the best date).

All candidates and replicates reuse the per-beta eigendecompositions of `FractalEngine`, which depend only on the
sample times and X0, so a full scan with B = 499 takes seconds.

What the test asks depends on X0. Without a trend column in X0, a gradual change is reported as a step somewhere
in the middle; with a trend column, the question is "an abrupt change beyond a linear trend".
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .engine import FractalEngine, FitResult


@dataclass
class StepScan:
    day: float               # best date: first sample day of the "after" regime
    prev_day: float          # last sample day before the step (the change happened in (prev_day, day])
    size: float              # posterior-averaged step size at the best date
    se: float
    t: float
    p_boot: float            # calibrated p-value of the sup statistic
    size_ci: tuple           # basic-bootstrap interval for the step size (level of `level`)
    day_ci: tuple            # percentile interval for the date
    level: float
    candidates: np.ndarray   # candidate days
    t_profile: np.ndarray    # t statistic at every candidate
    fit_h1: FitResult        # REML fit with the step at the best date
    B: int
    sup_null: np.ndarray     # bootstrap sup statistics under H0 (t^2)

    def summary(self, units: str = "", epoch: str = "1970-01-01") -> str:
        """epoch: the date of day 0 of the record's day numbers."""
        d = lambda x: str(np.datetime64(epoch, "D") + np.timedelta64(int(round(x)), "D"))
        u = f" {units}" if units else ""
        a = int(round(100 * self.level))
        return (f"step of {self.size:+.4g}{u} between {d(self.prev_day)} and {d(self.day)} "
                f"({a}% CI for the size {self.size_ci[0]:+.4g} to {self.size_ci[1]:+.4g}; date {d(self.day_ci[0])} "
                f"to {d(self.day_ci[1])}); sup-t p_boot = {self.p_boot:.3f} over {self.candidates.size} candidate dates; "
                f"beta = {self.fit_h1.beta:.2f}")


def _candidates(t, trim, max_candidates):
    """Sample days at which the step column changes, leaving >= trim of the samples on each side."""
    ts = np.unique(t)
    n = t.size
    lo = int(np.ceil(trim * n))
    cand = []
    for d in ts[1:]:
        k = int(np.sum(t < d))
        if lo <= k <= n - lo:
            cand.append(d)
    cand = np.array(cand, float)
    if cand.size > max_candidates:
        cand = cand[np.unique(np.round(np.linspace(0, cand.size - 1, max_candidates)).astype(int))]
    return cand


def _scan(eng: FractalEngine, AtC: np.ndarray, Z: np.ndarray, chunk: int = 100):
    """BMA coefficient and SD of every candidate step (columns of AtC, rotated per beta) for every column of Z.

    Returns theta, se with shape (C, B). Posterior weights are per candidate (the REML likelihood of the model
    with that step), accumulated over the beta grid with a running log-sum-exp so memory stays O(ne * C * B_chunk).
    """
    nb = eng.n_pl
    m0 = eng.m0
    df = m0 - 1
    C = AtC.shape[2]
    th_out, se_out = [], []
    lw_eta = eng.log_w_eta[:, None, None]
    for c0 in range(0, Z.shape[1], chunk):
        Zt = eng._rotate(Z[:, c0 : c0 + chunk])[:nb]                      # (nb, m0, b)
        b = Zt.shape[2]
        mx = np.full((C, b), -np.inf)
        S0 = np.zeros((C, b)); S1 = np.zeros((C, b)); S2 = np.zeros((C, b))
        for bi in range(nb):
            W = 1.0 / (eng.lam[bi][:, None] + eng.etas[None, :])          # (m0, ne)
            logdet = -np.sum(np.log(W), axis=0)                           # (ne,)
            zz = W.T @ (Zt[bi] ** 2)                                      # (ne, b)
            At = AtC[bi]                                                  # (m0, C)
            G = W.T @ (At ** 2)                                           # (ne, C)
            AW = At[None, :, :] * W.T[:, :, None]                         # (ne, m0, C)
            h = np.matmul(AW.transpose(0, 2, 1), Zt[bi][None, :, :])      # (ne, C, b)
            th = h / G[:, :, None]
            rss = np.maximum(zz[:, None, :] - h * th, 1e-300)
            s2 = rss / df
            ll = (-0.5 * logdet[:, None, None] - 0.5 * np.log(G)[:, :, None] - 0.5 * df * np.log(s2)
                  + lw_eta + eng.log_w_shape[bi])
            m_new = np.maximum(mx, ll.max(axis=0))
            r = np.exp(mx - m_new)
            w = np.exp(ll - m_new[None])
            v = s2 / G[:, :, None]
            S0 = S0 * r + w.sum(axis=0)
            S1 = S1 * r + (w * th).sum(axis=0)
            S2 = S2 * r + (w * (v + th ** 2)).sum(axis=0)
            mx = m_new
        th_b = S1 / S0
        se_b = np.sqrt(np.maximum(S2 / S0 - th_b ** 2, 1e-300))
        th_out.append(th_b)
        se_out.append(se_b)
    return np.hstack(th_out), np.hstack(se_out)


def step_scan(t_days, y, X0, B: int = 499, rng=None, trim: float = 0.15, candidates=None, max_candidates: int = 300,
              null: str = "h0post", ci: bool = True, level: float = 0.90, B_ci: int | None = None,
              ci_noise: str = "h1post", engine: FractalEngine | None = None,
              **engine_kw) -> StepScan:
    """Scan for one level step at an unknown date.

    X0 : nuisance design (must include an intercept; add a trend column to ask for a step beyond a linear trend).
    trim : each candidate leaves at least this share of the samples on each side.
    candidates : optional explicit candidate days (else every qualifying sample date, thinned to max_candidates).
    null : noise of the null replicates. "h0post" (default): (beta, eta, sigma2) drawn per replicate from the posterior
           of the fit WITHOUT a step. "h0": that fit's REML optimum. "h1" / "h1post": the fit with the step at the best
           date (step set to 0); the selected step absorbs the largest slow excursion of the noise, so these
           understate persistence and over-reject.
    ci_noise : noise of the interval replicates, simulated with the fitted step: "h1post" (default) or "h1".
    ci, level, B_ci : bootstrap intervals for the date and size (B_ci replicates, default B).
    engine : optional FractalEngine already built for these t, y and X0 (with any signal column), e.g. the one of a
             trend test on the same design; it is reused instead of building another (same results, less time).
    """
    rng = np.random.default_rng(rng)
    t = np.asarray(t_days, float)
    if engine_kw.get("noise", "powerlaw") != "powerlaw" or engine_kw.get("extra_shapes") or (
            engine is not None and engine.extra_shapes):
        raise ValueError("step_scan supports the power-law noise family only")
    cand = _candidates(t, trim, max_candidates) if candidates is None else np.asarray(candidates, float)
    if cand.size == 0:
        raise ValueError("no candidate dates: too few samples for this trim")
    Sx = (t[:, None] >= cand[None, :]).astype(float)                       # (n, C)
    if engine is None:
        eng = FractalEngine(t, y, X0, Sx[:, :1], **engine_kw)
    else:
        if not np.array_equal(engine.t, t) or not np.array_equal(engine.y, np.asarray(y, float)) \
                or not np.array_equal(engine.X0, np.asarray(X0, float)):
            raise ValueError("engine was built for different data or a different X0")
        eng = engine.with_signal(Sx[:, :1])
    A = eng.U0.T @ Sx                                                      # (m0, C)
    AtC = np.matmul(eng.V[: eng.n_pl].transpose(0, 2, 1), A[None, :, :])   # (nb, m0, C)

    th, se = _scan(eng, AtC, eng.z[:, None])
    tt = (th / se)[:, 0]
    j = int(np.argmax(tt ** 2))
    e1 = eng.with_signal(Sx[:, j : j + 1])
    f1 = e1.fit(True)
    if null == "h1post":
        Z0 = e1.simulate_posterior(B, rng, use_X1=True, theta=np.zeros(1))
    elif null == "h1":
        Z0 = e1.simulate_contrasts(f1.bi, f1.eta, f1.sigma2, None, B, rng)
    elif null == "h0":
        f0 = eng.fit(False)
        Z0 = eng.simulate_contrasts(f0.bi, f0.eta, f0.sigma2, None, B, rng)
    elif null == "h0post":
        Z0 = eng.simulate_posterior(B, rng, use_X1=False)
    else:
        raise ValueError("null must be 'h1', 'h1post', 'h0' or 'h0post'")
    thb, seb = _scan(eng, AtC, Z0)
    sup = ((thb / seb) ** 2).max(axis=0)
    p = (1 + np.sum(sup >= tt[j] ** 2)) / (B + 1)

    a = (1 - level) / 2
    size_ci, day_ci = (np.nan, np.nan), (np.nan, np.nan)
    if ci:
        Bc = B_ci or B
        if ci_noise == "h1post":
            Z1 = e1.simulate_posterior(Bc, rng, use_X1=True, theta=np.array([th[j, 0]]))
        else:
            Z1 = e1.simulate_contrasts(f1.bi, f1.eta, f1.sigma2, [th[j, 0]], Bc, rng)
        th1, se1 = _scan(eng, AtC, Z1)
        jb = np.argmax((th1 / se1) ** 2, axis=0)
        sz = th1[jb, np.arange(Bc)]
        q_lo, q_hi = np.quantile(sz, [a, 1 - a])
        size_ci = (float(2 * th[j, 0] - q_hi), float(2 * th[j, 0] - q_lo))
        day_ci = (float(np.quantile(cand[jb], a, method="lower")), float(np.quantile(cand[jb], 1 - a, method="higher")))
    prev = float(t[t < cand[j]].max())
    return StepScan(float(cand[j]), prev, float(th[j, 0]), float(se[j, 0]), float(tt[j]), float(p), size_ci, day_ci,
                    level, cand, tt, f1, B, sup)
