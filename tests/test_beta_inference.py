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
    # null-restricted Monte Carlo and the decision p-value
    assert r1.p_boot_null == r2.p_boot_null and 1.0 / 100 <= r1.p_boot_null <= 1.0
    assert r1.p_decision == (r1.p_boot_null if r1.diagnostics["noise_dominated"] else r1.p_boot)
    assert trend_test(t, y).p_decision is None
    assert r1.diagnostics["beta_null"] in set(np.round(r1.beta_grid, 6).tolist())
    assert 0.0 < r1.diagnostics["nugget_fraction_null"] < 1.0
    d = r1.to_dict()
    assert d["p_boot_null"] == r1.p_boot_null and d["p_decision"] == r1.p_decision



def test_trend_test_default_beta_cap_and_smallest_detectable_trend():
    from scipy import stats
    from fgta_scaling.trend_inference import TREND_BETA_MAX, trend_test

    t, y, _ = _series("med_10yr_gapped", 1.0, 31)
    r = trend_test(t, y)
    # beta is capped at 2 by default; a wider grid can still be passed
    assert r.beta_grid.max() == TREND_BETA_MAX == 2.0 and r.beta_grid.min() == 0.0
    assert trend_test(t, y, beta_grid=np.arange(0, 2.91, 0.1)).beta_grid.max() > 2.8
    # with beta known, the smallest trend detected 80% of the time at the 5% level is
    # (t_{0.975,dof} + z_{0.8}) slope standard errors; the beta-interval version is never smaller
    i = int(np.argmin(np.abs(r.beta_grid - r.beta_mle)))
    k = stats.t.ppf(0.975, r.diagnostics["n_contrasts"] - 1) + stats.norm.ppf(0.8)
    assert abs(r.mdt_known_beta / (k * r.se_by_beta[i]) - 1) < 1e-9
    assert r.mdt_beta_hi >= r.mdt_known_beta * (1 - 1e-12)
    assert r.mdt_test is None and r.mdt_power == 0.8
    with pytest.raises(ValueError):
        trend_test(t, y, mdt_power=0.04)
    # Monte Carlo power curve: starts near alpha at zero slope, never decreases much, and the
    # reported detectable trend is where it crosses the requested power
    rb = trend_test(t, y, n_boot=99, random_state=4)
    pc = rb.diagnostics["power_curve"]
    assert pc["slope_per_yr"][0] == 0.0 and pc["power"][0] <= 0.2
    assert np.all(np.diff(pc["power"]) >= -0.1)
    if np.isfinite(rb.mdt_test):
        assert abs(np.interp(rb.mdt_test, pc["slope_per_yr"], pc["power"]) - 0.8) < 0.02
    assert "Smallest trend" in rb.summary()
    # units: rescaling y rescales the detectable trends and leaves the power curve unchanged
    rc = trend_test(t, 7.0 * y, n_boot=99, random_state=4)
    assert np.allclose(rc.diagnostics["power_curve"]["power"], pc["power"])
    assert abs(rc.mdt_known_beta / rb.mdt_known_beta - 7.0) < 1e-6
    if np.isfinite(rb.mdt_test):
        assert abs(rc.mdt_test / rb.mdt_test - 7.0) < 1e-6
    d = rb.to_dict()
    assert d["mdt_test"] == rb.mdt_test and d["mdt_known_beta"] == rb.mdt_known_beta


def test_nugget_integrated_p_reduces_to_t_test_and_is_wider_when_f_uncertain():
    from scipy import stats
    from fgta_scaling.trend_inference import _p_nugget_integrated, trend_test

    dof = 120
    tstat = np.array([0.5, 2.3, -2.3, 1.0, 3.0])
    jac = np.ones(5)
    # likelihood concentrated on one nugget value: the ordinary two-sided t-test at that value
    ll = np.array([-1e6, -1e6, 0.0, -1e6, -1e6])
    assert abs(_p_nugget_integrated(ll, tstat, jac, dof) - 2 * stats.t.sf(2.3, dof)) < 1e-12
    # flat likelihood: average of the one-sided tails, so a mixture of large and small |t|
    # gives a larger p-value than the profiled (largest-likelihood) t alone would
    ll_flat = np.zeros(5)
    t_mix = np.array([2.5, 2.5, 2.5, 0.5, 0.5])
    p_mix = _p_nugget_integrated(ll_flat, t_mix, jac, dof)
    assert p_mix > 2 * stats.t.sf(2.5, dof)
    # vectorised over leading axes, as used by the Monte Carlo calibration
    both = _p_nugget_integrated(np.vstack([ll, ll_flat]), np.vstack([tstat, t_mix]), jac, dof)
    assert both.shape == (2,) and abs(both[1] - p_mix) < 1e-15
    # the trend p-values at each beta come from this function; the profiled ones are kept
    t, y, _ = _series("med_10yr_gapped", 1.0, 5)
    r = trend_test(t, y)
    assert r.diagnostics["p_profile_by_beta"].shape == r.p_by_beta.shape
    assert np.all((r.p_by_beta > 0) & (r.p_by_beta <= 1))


# kendall_false_trend_rate
# ---------------------------------------------------------------------------------------------

def test_kendall_false_trend_rate_white_noise_and_persistent():
    from scipy import stats
    from fgta_scaling import kendall_false_trend_rate

    rng = np.random.default_rng(7)
    t = make_irregular_mask("med_10yr_gapped", rng)
    # white noise: the classical tests are valid, so the predicted false-trend rate is near alpha
    y = rng.standard_normal(t.size)
    r = kendall_false_trend_rate(t, y, n_sim=1000, random_state=1)
    assert r.beta_mle <= 0.5
    assert abs(r.mk_false_rate_at_mle - 0.05) < 0.025 and abs(r.sk_false_rate_at_mle - 0.05) < 0.025
    # the record's own MK p-value is the classical tie-corrected one
    n = t.size
    S = np.sum(np.triu(np.sign(y[None, :] - y[:, None]), 1))
    z = (S - np.sign(S)) / np.sqrt(n * (n - 1) * (2 * n + 5) / 18.0)
    assert abs(r.p_mk - 2 * stats.norm.sf(abs(z))) < 1e-12
    assert r.beta_mle in set(r.betas.tolist()) and r.betas.size <= 5
    assert np.all((r.mk_p_calibrated > 0) & (r.mk_p_calibrated <= 1))
    # reproducible
    r2 = kendall_false_trend_rate(t, y, n_sim=1000, random_state=1)
    assert np.array_equal(r.mk_false_rate, r2.mk_false_rate)
    # strongly persistent series: the classical tests report many false trends
    t2, y2, _ = _series("med_10yr_gapped", 1.6, 8)
    r3 = kendall_false_trend_rate(t2, y2, n_sim=400, random_state=2)
    assert r3.sk_false_rate_at_mle > 0.2 and r3.mk_false_rate.max() > 0.3
    assert "Seasonal Kendall reports a trend" in r3.summary()
    assert r3.to_dict()["n_sim"] == 400
    with pytest.raises(ValueError):
        kendall_false_trend_rate(t, y, alpha=0.6)
