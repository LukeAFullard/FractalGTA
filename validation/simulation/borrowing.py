"""Borrowing persistence (beta) from other sites in the trend test: the method tested by BETA_BORROWING_PROTOCOL.md.

It failed that protocol (docs/validation.md, "Borrowing persistence from other sites"), so it is not part of the
package; it lives here so the study can be rerun.

  beta_profile(engine)                 a record's log likelihood over the beta grid, nugget integrated out
  borrowed_beta_prior(profiles, betas) leave-one-out prior for a site from the OTHER sites' profiles
  borrowed_signal_test(...)            signal_test with that prior on beta (statistic, null and replicates)
"""
from __future__ import annotations

import copy

import numpy as np
from scipy import stats
from scipy.special import logsumexp

from fgta_wq.engine import FractalEngine, _posterior_median
from fgta_wq.trend import SignalTest, _p_increase, confidence_category

BORROW_TAU_MAX = 1.0    # upper end of the uniform prior on the between-site SD of beta (protocol)
BORROW_TAU_N = 100      # grid points of that prior (step BORROW_TAU_MAX / BORROW_TAU_N)


def beta_profile(engine: FractalEngine, use_X1: bool = True) -> np.ndarray:
    """log sum_eta exp(l(beta, eta) + log w(eta)) over the engine's beta grid (power-law family)."""
    ll = engine.loglik_grid(engine._rotate(engine.z[:, None]), use_X1)[0][: engine.n_pl, :, 0]
    return logsumexp(ll + engine.log_w_eta[None, :], axis=1)


def borrowed_beta_prior(profiles, betas, tau_max: float = BORROW_TAU_MAX, n_tau: int = BORROW_TAU_N) -> np.ndarray:
    """Log prior over the beta grid from the other sites of a group: beta_j ~ N(mu, tau^2), mu flat over the grid's
    range, tau uniform on (0, tau_max] (Gelman 2006), both integrated out; the predictive for a new site."""
    betas = np.asarray(betas, float)
    P = np.atleast_2d(np.asarray(profiles, float)) if np.size(profiles) else np.zeros((0, betas.size))
    h = betas[1] - betas[0]
    mus = np.arange(betas[0], betas[-1] + h / 4, h / 2)
    taus = np.arange(1, n_tau + 1) * (tau_max / n_tau)
    M, T = np.meshgrid(mus, taus, indexing="ij")
    lp = -0.5 * ((betas[None, None, :] - M[..., None]) / T[..., None]) ** 2
    lp -= logsumexp(lp, axis=2, keepdims=True)                     # normal normalised on the grid
    lh = np.zeros(M.shape)
    for L in P:
        lh += logsumexp(lp + L[None, None, :], axis=2)
    lh -= logsumexp(lh)
    return logsumexp(lh[..., None] + lp, axis=(0, 1))


def borrowed_signal_test(t_days, y, X0, x1, beta_prior, B: int = 499, rng=None, engine: FractalEngine | None = None,
                         stat: str = "bma"):
    """fgta_wq.signal_test (null="h1") with log prior weights `beta_prior` over the beta grid: the statistic and every
    replicate average over beta under it; the null is simulated at the posterior-median beta under it, with the
    grid nugget of highest likelihood at that beta and its profiled sigma2. Returns (SignalTest, borrowed beta)."""
    rng = np.random.default_rng(rng)
    eng = engine if engine is not None else FractalEngine(t_days, y, X0, np.asarray(x1)[:, None])
    lp = np.asarray(beta_prior, float)
    if eng.extra_shapes or lp.shape != (eng.n_pl,):
        raise ValueError("beta_prior needs power-law noise and one log weight per beta grid value")
    eng = copy.copy(eng)
    eng.log_w_shape = lp - np.logaddexp.reduce(lp)
    f1, f0 = eng.fit(True), eng.fit(False)
    est, se, t_obs, _ = eng.refit_tstats(eng.z[:, None], stat=stat)[0]
    p_plug = 2 * stats.t.sf(abs(t_obs), f1.df)
    ll, _, _, s2 = eng.loglik_grid(eng._rotate(eng.z[:, None]), True)
    ll, s2 = ll[..., 0], s2[..., 0]
    lw = np.logaddexp.reduce(ll + eng.log_w_eta[None, :], axis=1) + eng.log_w_shape
    wb = np.exp(lw - lw.max())
    b_borrow = _posterior_median(eng.betas, wb / wb.sum())
    bi = int(np.argmin(np.abs(eng.betas - b_borrow)))
    ei = int(np.argmax(ll[bi]))
    Z0 = eng.simulate_contrasts(bi, float(eng.etas[ei]), float(s2[bi, ei]), None, B, rng)
    rb = eng.refit_tstats(Z0, stat=stat)
    tb = rb[:, 2]
    p_boot = (1 + np.sum(np.abs(tb) >= abs(t_obs))) / (B + 1)
    p_inc = _p_increase(tb, t_obs)
    p_dir = max(p_inc, 1.0 - p_inc)
    res = SignalTest(float(est), float(se), float(t_obs), float(p_boot), float(p_plug), (np.nan, np.nan),
                     float(p_inc), float(p_dir), confidence_category(p_dir), f1, f0, B, t_null=tb, se_null=rb[:, 1])
    return res, float(b_borrow)
