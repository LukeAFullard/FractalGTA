"""Tests for fgta_scaling.estimate_beta (exact grid inference on the REML-Bochner likelihood)."""

import numpy as np
import pytest

from fgta_scaling import (
    DAYS_PER_YEAR,
    estimate_beta,
    make_irregular_mask,
    simulate_continuous_psd,
)
from fgta_scaling.beta_inference import _ll_free, _ll_known, _spectral_pieces, _trace_normalised_A
from fgta_scaling.reml_bochner_gp import _build_workspace, _eval_reml_loglik_and_grad


def _series(mask, beta, seed, nugget=0.08, **kw):
    rng = np.random.default_rng(seed)
    t = make_irregular_mask(mask, rng)
    sim = simulate_continuous_psd(t, "single", beta, rng, nugget_30d_frac=nugget, **kw)
    return t, sim["y"], sim


def test_grid_likelihood_matches_reference_cholesky():
    t, y, _ = _series("med_10yr_gapped", 1.0, 1)
    ws = _build_workspace(t, y, 2, DAYS_PER_YEAR, True, None, 0.5, 520)
    rng = np.random.default_rng(2)
    W = (ws.Q.T * (1.0 + rng.uniform(0, 2, size=t.size))[None, :]) @ ws.Q
    W = 0.5 * (W + W.T)
    const = 0.5 * ws.m * (1.0 + np.log(2.0 * np.pi))
    for beta, f in ((0.0, 0.3), (0.4, 0.2), (1.3, 0.05), (2.8, 0.6)):
        A = _trace_normalised_A(ws, beta)
        ref = _eval_reml_loglik_and_grad(ws, "single", beta, None, None, f, compute_grad=False)[0]
        mu, w2, ld = _spectral_pieces(A, None, ws.z)
        assert abs(_ll_free(mu, w2, ld, np.array([f]), ws.m)[0] - const - ref) < 1e-7
        ws.W_nug = W
        ref_w = _eval_reml_loglik_and_grad(ws, "single", beta, None, None, f, compute_grad=False)[0]
        ws.W_nug = None
        mu2, w22, ld2 = _spectral_pieces(A, W, ws.z)
        assert abs(_ll_free(mu2, w22, ld2, np.array([f]), ws.m)[0] - const - ref_w) < 1e-7
        s, s2n = 0.7, 0.09
        V = s * A + s2n * np.eye(ws.m)
        ref_k = -0.5 * np.linalg.slogdet(V)[1] - 0.5 * ws.z @ np.linalg.solve(V, ws.z)
        assert abs(_ll_known(mu, w2, ld, np.array([s]), s2n)[0] - ref_k) < 1e-7


def test_outputs_are_consistent():
    t, y, _ = _series("long_30yr_jitter", 1.6, 3)
    r = estimate_beta(t, y)
    lo, hi = r.beta_ci95
    assert lo <= r.beta_ci68[0] <= r.beta_mle <= r.beta_ci68[1] <= hi
    assert r.beta_cri95[0] <= r.beta_cri68[0] <= r.beta_median <= r.beta_cri68[1] <= r.beta_cri95[1]
    assert abs(np.trapezoid(r.posterior, r.beta_grid) - 1.0) < 1e-6
    assert r.profile_loglik.max() == 0.0
    assert r.status == "resolved" and lo < 1.6 < hi
    d = r.to_dict(include_curves=True)
    assert len(d["beta_grid"]) == r.beta_grid.size and "BetaEstimate" not in r.summary()
    # one-sided 95% bounds are the ends of the 90% interval: inside the 95% interval
    assert r.beta_lower95 is not None and r.beta_upper95 is not None
    assert lo <= r.beta_lower95 <= r.beta_mle <= r.beta_upper95 <= hi
    assert "one-sided 95%" in r.summary() and d["beta_lower95"] == r.beta_lower95


def test_short_record_is_flagged_not_overconfident():
    t, y, _ = _series("short_4yr", 0.6, 4, nugget=0.2)
    r = estimate_beta(t, y)
    assert r.status in ("weak", "unresolved")
    assert r.ci95_width > 0.8
    for bnd in (r.beta_lower95, r.beta_upper95):
        assert bnd is None or r.beta_ci95[0] <= bnd <= r.beta_ci95[1]
    assert isinstance(r.bounds_statement(), str)


def test_known_nugget_sharpens_and_covers():
    rng = np.random.default_rng(5)
    t = make_irregular_mask("med_10yr_gapped", rng)
    sim = simulate_continuous_psd(t, "single", 0.8, rng, nugget_30d_frac=0.0)
    sd = 0.4 * sim["sd_stoch"]
    y = sim["y"] + sd * rng.normal(size=t.size)
    free = estimate_beta(t, y)
    known = estimate_beta(t, y, nugget_sd=sd)
    assert known.ci95_width < free.ci95_width
    assert known.beta_ci95[0] <= 0.8 <= known.beta_ci95[1]
    assert known.nugget_mode == "known"
    with pytest.raises(ValueError):
        estimate_beta(t, y, nugget_sd=-1.0)


def test_robust_rejects_outliers_and_is_inert_on_clean_data():
    t, y, sim = _series("long_30yr_jitter", 1.0, 6, outlier_frac=0.03, outlier_scale_sd=6.0)
    rob = estimate_beta(t, y, robust=True)
    out_idx = set(np.flatnonzero(sim["outliers"] != 0.0).tolist())
    rej = set(rob.diagnostics["rejected_index"])
    assert len(out_idx & rej) >= 0.7 * len(out_idx)
    assert len(rej - out_idx) <= 2
    assert rob.n_obs == t.size - len(rej)
    t2, y2, _ = _series("med_10yr_gapped", 1.0, 7)
    a, b = estimate_beta(t2, y2), estimate_beta(t2, y2, robust=True)
    assert b.diagnostics["n_rejected"] <= 1
    assert abs(a.beta_mle - b.beta_mle) < 0.1


def test_permutation_invariance_and_validation():
    t, y, _ = _series("med_10yr_gapped", 1.2, 8)
    perm = np.random.default_rng(9).permutation(t.size)
    a, b = estimate_beta(t, y), estimate_beta(t[perm], y[perm])
    assert abs(a.beta_mle - b.beta_mle) < 1e-9 and np.allclose(a.profile_loglik, b.profile_loglik)
    with pytest.raises(ValueError):
        estimate_beta(t, y, beta_grid=np.array([0.5, 1.0]))


# ---------------------------------------------------------------------------------------------
# trend_test
# ---------------------------------------------------------------------------------------------

def test_trend_test_gls_matches_dense_solve_and_is_consistent():
    from scipy import linalg as sla
    from fgta_scaling.trend_inference import _A_unnormalised, trend_test

    t, y, _ = _series("med_10yr_gapped", 1.0, 21)
    y = y + 0.4 * (t - t.mean()) / (t.max() - t.min())
    r = trend_test(t, y)
    ws = _build_workspace(t, y, 2, DAYS_PER_YEAR, False, None, 0.5, int(np.clip(2.6 * t.size + 150, 520, 1400)))
    x = ws.Q.T @ (t - t.mean())
    for beta in (0.4, 1.3, 2.4):
        i = int(np.argmin(np.abs(r.beta_grid - beta)))
        f = r.diagnostics["nugget_fraction_by_beta"][i]
        A, tau = _A_unnormalised(ws, float(r.beta_grid[i]))
        s_ref = np.trace(A) / ws.m
        V = (1 - f) * A / s_ref + f * np.eye(ws.m)
        Vi_x, Vi_z = sla.solve(V, x, assume_a="pos"), sla.solve(V, ws.z, assume_a="pos")
        a = x @ Vi_x
        b = (x @ Vi_z) / a
        rss = ws.z @ Vi_z - a * b * b
        se = np.sqrt(rss / (ws.m - 1) * (1 / a + (1 - f) * tau / s_ref))
        assert abs(b * DAYS_PER_YEAR - r.slope_by_beta[i]) < 1e-8 * max(1.0, abs(b * DAYS_PER_YEAR))
        assert abs(se * DAYS_PER_YEAR / r.se_by_beta[i] - 1) < 1e-7
    # Berger-Boos is never below the plug-in p-value; the profile is the estimate_beta profile
    assert r.p_robust >= r.p_plugin
    assert r.beta_set[0] <= r.beta_mle <= r.beta_set[1]
    eb = estimate_beta(t, y)
    assert abs(eb.beta_mle - r.beta_mle) <= 0.1
    assert "per yr" in r.summary() and r.to_dict(include_curves=True)["p_by_beta"]


def test_trend_test_detects_strong_trend_and_is_shift_invariant():
    from fgta_scaling.trend_inference import trend_test

    t, y, sim = _series("long_30yr_jitter", 0.5, 22)
    sd = np.std(y)
    y1 = y + 3.0 * sd * (t - t.mean()) / (t.max() - t.min())
    r = trend_test(t, y1)
    assert r.p_plugin < 1e-3 and r.p_marginal < 0.05 and r.slope_per_yr > 0
    r2 = trend_test(t, y1 + 5.0)
    assert abs(r2.p_plugin - r.p_plugin) < 1e-9 and abs(r2.slope_per_yr - r.slope_per_yr) < 1e-9
    with pytest.raises(ValueError):
        trend_test(t, y1, gamma=0.1, alpha=0.05)



def test_trend_test_monte_carlo_calibration_is_reproducible_and_bounded():
    from fgta_scaling import trend_test

    t, y, _ = _series("med_10yr_gapped", 1.4, 24)
    r1 = trend_test(t, y, n_boot=99, random_state=3)
    r2 = trend_test(t, y, n_boot=99, random_state=3)
    assert r1.p_boot == r2.p_boot
    assert 1.0 / 100 <= r1.p_boot <= 1.0
    assert trend_test(t, y).p_boot is None
    assert "Monte Carlo" in r1.summary()


def test_two_slope_diagonal_matches_single_slope():
    from fgta_scaling import trend_test, trend_test_two_slope

    t, y, _ = _series("med_10yr_gapped", 1.2, 25)
    g = np.round(np.arange(0.0, 2.8001, 0.4), 4)
    r1 = trend_test(t, y, beta_grid=g, n_nugget=121)
    r2 = trend_test_two_slope(t, y, beta_hi_grid=g, beta_lo_grid=g)
    diag = np.diag(r2.loglik_grid) - r1.profile_loglik
    assert np.ptp(diag) < 1e-8  # equal up to the normalising constant
    assert r2.beta_lo_set95[0] <= r2.beta_lo_mle <= r2.beta_lo_set95[1]
    assert "long-timescale" in r2.summary()
