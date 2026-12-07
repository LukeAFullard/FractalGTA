"""Tests for Amendments A12-A14: neutral generators, beta estimation, broken-scaling model, draws."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from scipy import linalg

from benchmarks import competitors as C
from benchmarks import generators as G
from benchmarks.beta_estimators import haar_fluctuation_slope, lomb_scargle_slope
from fgta_stage1 import (
    build_contrast_space,
    build_nuisance_design,
    fit_broken_scaling,
    fit_case_a_frequentist,
    fit_case_b_frequentist,
    fit_scaling,
    ou_mixture_rates,
    ou_mixture_variogram,
    ou_mixture_weights,
    pairwise_lags,
)
from fgta_stage1.scaling import _profile_interval


def test_masks_have_expected_shapes() -> None:
    rng = np.random.default_rng(0)
    assert G.make_mask("monthly").size == 150
    gaps = G.make_mask("jittered_gaps", rng=rng)
    assert np.all(np.diff(gaps) > 0) and 100 < gaps.size < 150
    cs = G.make_mask("cadence_switch")
    assert np.median(np.diff(cs[: cs.size // 4])) > 80.0 and np.median(np.diff(cs[-20:])) < 35.0
    burst = G.make_mask("burst")
    assert burst.size > 1300 and np.min(np.diff(burst)) < 0.3


def test_fgn_davies_harte_moments() -> None:
    rng = np.random.default_rng(1)
    for H in (0.6, 0.85):
        x = np.stack([G.fgn_davies_harte(2000, H, rng) for _ in range(40)])
        assert abs(x.var() - 1.0) < 0.05
        r1 = float(np.mean(x[:, 1:] * x[:, :-1]))
        assert abs(r1 - 0.5 * (2.0 ** (2 * H) - 2.0)) < 0.03


def test_generators_recover_slope_on_regular_grid() -> None:
    """Averaged log-binned periodogram slope matches the nominal beta for all three generators."""
    rng = np.random.default_rng(2)
    t = np.arange(4096.0)

    def slope(y: np.ndarray) -> float:
        f = np.fft.rfftfreq(y.size, 1.0)[1:]
        P = np.abs(np.fft.rfft(y - y.mean()))[1:] ** 2
        edges = np.logspace(np.log10(2e-3), np.log10(0.1), 10)
        fb, pb = [], []
        for a, b in zip(edges[:-1], edges[1:]):
            s = (f >= a) & (f < b)
            fb.append(np.exp(np.mean(np.log(f[s]))))
            pb.append(np.mean(P[s]))
        return -float(np.polyfit(np.log(fb), np.log(pb), 1)[0])

    for dgp, beta in [("spectral", 0.6), ("spectral", 1.5), ("fgn_fbm", 1.5), ("ou", 1.0)]:
        est = np.mean([slope(G.generate(dgp, t, beta, rng=rng, dt=1.0)) for _ in range(12)])
        assert abs(est - beta) < 0.15, (dgp, beta, est)


def test_ou_superposition_oracle_variance() -> None:
    rng = np.random.default_rng(3)
    x = np.array(
        [G.ou_superposition(np.array([0.0, 10.0, 400.0]), 1.2, rng=rng, normalize=False) for _ in range(3000)]
    )
    assert np.all(np.abs(x.var(axis=0) - 1.0) < 0.08)


def test_ou_mixture_variogram_is_cnd_and_weights_normalised() -> None:
    lam = ou_mixture_rates(1e-4, 10.0, 4)
    for args in [(1.2, None, None), (1.6, 0.4, 365.0), (0.6, 1.5, 100.0)]:
        v = ou_mixture_weights(lam, *args)
        assert np.isclose(v.sum(), 1.0) and np.all(v > 0)
        t = np.sort(np.random.default_rng(4).uniform(0, 3000, 60))
        cs = build_contrast_space(build_nuisance_design(t, harmonics=1))
        V = -(cs.Q.T @ ou_mixture_variogram(pairwise_lags(t), lam, v) @ cs.Q)
        assert linalg.eigvalsh(0.5 * (V + V.T))[0] > 0.0


def test_profile_interval_on_exact_parabola() -> None:
    grid = np.linspace(0.0, 2.0, 41)
    prof = -0.5 * ((grid - 1.0) / 0.2) ** 2  # Gaussian log-likelihood, SD 0.2
    lo, hi = _profile_interval(grid, prof, 0.0)
    assert abs(lo - (1.0 - 1.96 * 0.2)) < 0.01 and abs(hi - (1.0 + 1.96 * 0.2)) < 0.01


def test_fit_scaling_recovers_beta_on_fbm() -> None:
    rng = np.random.default_rng(5)
    t = G.make_mask("monthly")
    est = [fit_scaling(t, G.generate("fgn_fbm", t, 1.5, rng=rng), profile_grid=np.array([]))["beta_hat"]
           for _ in range(4)]
    assert abs(np.mean(est) - 1.5) < 0.3
    res = fit_scaling(t, G.generate("fgn_fbm", t, 1.5, rng=rng), profile_grid=np.linspace(0.5, 2.5, 9))
    lo, hi = res["beta_ci_95"]
    assert lo <= res["beta_hat"] <= hi


def test_comparison_estimators_and_competitors_run() -> None:
    rng = np.random.default_rng(6)
    t = G.make_mask("monthly")
    y = G.generate("spectral", t, 1.0, rng=rng)
    assert np.isfinite(lomb_scargle_slope(t, y)["beta_hat"])
    assert np.isfinite(haar_fluctuation_slope(t, y)["beta_hat"])
    s = (t - t.mean()) / 365.25
    assert 0.0 <= C.mann_kendall(t, y)["p_value"] <= 1.0
    assert 0.0 <= C.seasonal_kendall(t, y)["p_value"] <= 1.0
    o = C.ou_gls_trend(t, y, s)
    assert o["se"] > 0 and 0.0 <= o["p_value"] <= 1.0


def test_fit_broken_scaling_smoke_and_nesting() -> None:
    rng = np.random.default_rng(7)
    t = np.arange(0.0, 3000.0, 20.0)
    y = G.generate("ou", t, 1.6, rng=rng, beta_lo=0.4, tau_c=365.25)
    res = fit_broken_scaling(t, y, per_decade=3)
    assert res["broken"]["loglik"] >= res["single"]["loglik"]
    assert res["lr_break"] >= 0.0


def test_frequentist_routines_return_bootstrap_draws() -> None:
    rng = np.random.default_rng(8)
    t = np.arange(48, dtype=np.float64) * 30.0
    y = G.generate("fgn_fbm", t, 1.2, rng=rng) + 1.0 * (t >= t[24])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fa = fit_case_a_frequentist(t, y, (t >= t[24]).astype(float), harmonics=1, n_boot=2, rng=rng)
        fb = fit_case_b_frequentist(t, y, harmonics=1, top_k=3, n_boot=1, rng=rng)
    assert fa.lr_boot_draws is not None and fa.lr_boot_draws.shape == (2,)
    assert fa.theta_boot_draws is not None and fa.ci_method == "percentile"
    assert fb["theta_boot_draws"].shape == (1,)
    lo_b, hi_b = fb["ci_95_post_selection_basic"]
    assert np.isclose(lo_b + fb["ci_95_post_selection"][1], 2 * fb["theta_hat_cond_t0"])
    assert np.isclose(hi_b + fb["ci_95_post_selection"][0], 2 * fb["theta_hat_cond_t0"])


@pytest.mark.parametrize("name", ["monthly", "burst"])
def test_spectral_synthesis_handles_masks(name: str) -> None:
    t = G.make_mask(name)
    y = G.generate("spectral", t, 1.3, rng=np.random.default_rng(9))
    assert y.shape == t.shape and np.isclose(np.std(y), 1.0)


def test_trend_se_across_beta_and_oracle() -> None:
    from benchmarks.beta_estimators import fgn_exact_ml_beta
    from fgta_stage1 import trend_se_across_beta

    rng = np.random.default_rng(10)
    t = G.make_mask("monthly")
    y = G.fractional_gaussian(t, 1.5, dt=365.25 / 12, rng=rng)
    d = trend_se_across_beta(t, y, (t - t.mean()) / 365.25, profile_grid=np.linspace(0.6, 2.4, 7))
    assert d["se"].shape == (7,) and np.all(d["se"] > 0) and d["in_ci"].any()
    assert d["se_ratio_in_ci"] >= 1.0
    assert abs(fgn_exact_ml_beta(y, beta_above_one=True) - 1.5) < 0.4


def test_fit_scaling_free_tau0_respects_bounds() -> None:
    rng = np.random.default_rng(11)
    t = G.mask_regular_monthly(80)
    y = G.fractional_gaussian(t, 1.5, dt=365.25 / 12, rng=rng)
    res = fit_scaling(t, y, tau0="free", profile_grid=np.array([]))
    lo, hi = res["tau0_bounds"]
    assert np.isclose(hi, 365.25 / 12) and lo <= res["tau0_hat"] <= hi
    assert np.isfinite(res["beta_hat"]) and len(res["tau0_profile"][0]) >= 6
    with pytest.raises(ValueError):
        fit_scaling(t, y, tau0="auto")


def test_case_a_null_params_both_returns_two_nulls() -> None:
    rng = np.random.default_rng(12)
    t = np.arange(48, dtype=np.float64) * 30.0
    s = (t - t.mean()) / (t.max() - t.min())
    y = G.generate("fgn_fbm", t, 1.2, rng=rng)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fa = fit_case_a_frequentist(t, y, s, harmonics=1, n_boot=2, rng=rng, null_params="both")
    assert fa.lr_boot_draws.shape == (2,) and fa.lr_boot_draws_m1.shape == (2,)
    assert 0.0 < fa.p_value_boot <= 1.0 and 0.0 < fa.p_value_boot_m1 <= 1.0
    with pytest.raises(ValueError):
        fit_case_a_frequentist(t, y, s, harmonics=1, n_boot=1, null_params="m2")


def test_case_a_null_params_all_adds_reml_null() -> None:
    rng = np.random.default_rng(13)
    t = np.arange(48, dtype=np.float64) * 30.0
    s = (t - t.mean()) / (t.max() - t.min())
    y = G.generate("fgn_fbm", t, 1.2, rng=rng)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fa = fit_case_a_frequentist(t, y, s, harmonics=1, n_boot=2, rng=rng, null_params="all")
        fr = fit_case_a_frequentist(t, y, s, harmonics=1, n_boot=2, rng=rng, null_params="m1r")
    assert fa.lr_boot_draws_m1.shape == (2,) and fa.lr_boot_draws_m1r.shape == (2,)
    assert 0.0 < fa.p_value_boot_m1r <= 1.0 and fa.beta_hat_m1r is not None
    assert fr.lr_boot_draws.shape == (2,) and fr.lr_boot_draws_m1r is None


def test_case_a_bayesian_fast_zeta_matches_cholesky_path() -> None:
    from fgta_stage1.matched_filter import fit_case_a_bayesian
    rng = np.random.default_rng(21)
    t = np.arange(60, dtype=np.float64) * 30.0
    s = (t - t.mean()) / (t.max() - t.min())
    y = 1.5 * s + G.generate("spectral", t, 0.9, rng=rng)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = fit_case_a_bayesian(t, y, s, harmonics=1, n_gl_coarse=3, n_gl_fine=5, auto_refine=False, fast_zeta=True)
        b = fit_case_a_bayesian(t, y, s, harmonics=1, n_gl_coarse=3, n_gl_fine=5, auto_refine=False, fast_zeta=False)
    assert abs(a.theta_median - b.theta_median) < 1e-8
    assert max(abs(a.cri_95[0] - b.cri_95[0]), abs(a.cri_95[1] - b.cri_95[1])) < 1e-8
    assert abs(a.p_tail - b.p_tail) < 1e-9 and abs(a.beta_mean - b.beta_mean) < 1e-8
