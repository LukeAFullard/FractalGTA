"""Stage 1 tests for Amendment A6: flow (log-discharge) as a known covariate in X_0."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from fgta_stage1 import flow_covariates
from fgta_stage1.matched_filter import (
    _warn_if_signal_weakly_identified,
    fit_case_b_frequentist,
    fit_case_b_sup_lr_statistic,
)
from fgta_stage1.reml import (
    build_contrast_space,
    build_nuisance_design,
    eval_common_z0_stats,
    extract_cholesky_lower,
    factorize_intrinsic_cov,
)
from fgta_stage1.variograms import pairwise_lags


def _monthly(n: int) -> np.ndarray:
    return np.arange(n, dtype=np.float64) * 30.0


def test_flow_covariates_construction_and_validation() -> None:
    rng = np.random.default_rng(1)
    t = _monthly(60)
    q = np.exp(rng.normal(1.0, 0.8, t.size))

    c1 = flow_covariates(q)
    assert c1.shape == (60, 1)
    assert np.isclose(c1[:, 0].mean(), 0.0, atol=1e-12)
    assert np.isclose(c1[:, 0].std(), 1.0, atol=1e-12)

    c3 = flow_covariates(q, times=t, seasonal_interaction=True, harmonics=1)
    assert c3.shape == (60, 3)

    with pytest.raises(ValueError):
        flow_covariates(np.r_[q[:-1], 0.0])  # zero flow without a floor
    assert np.all(np.isfinite(flow_covariates(np.r_[q[:-1], 0.0], floor=1e-3)))
    with pytest.raises(ValueError):
        flow_covariates(q, seasonal_interaction=True)  # times missing
    with pytest.raises(ValueError):
        flow_covariates(np.ones(10))  # constant covariate


def test_design_with_covariates_is_projected_out_exactly() -> None:
    rng = np.random.default_rng(2)
    t = _monthly(80)
    cov = flow_covariates(np.exp(rng.normal(size=t.size)), times=t, seasonal_interaction=True)

    X_plain = build_nuisance_design(t, harmonics=2)
    X_flow = build_nuisance_design(t, harmonics=2, covariates=cov)
    assert X_flow.shape == (80, X_plain.shape[1] + cov.shape[1])
    assert np.array_equal(build_nuisance_design(t, harmonics=2, covariates=None), X_plain)

    cs = build_contrast_space(X_flow)
    assert cs.rank == X_flow.shape[1]
    assert np.max(np.abs(cs.Q.T @ cov)) < 1e-10

    with pytest.raises(ValueError):
        build_nuisance_design(t, covariates=cov[:-1])
    with pytest.raises(ValueError):
        build_nuisance_design(t, covariates=np.r_[cov[:-1, 0], np.nan])


def test_flow_adjustment_reduces_step_error_when_concentration_depends_on_flow() -> None:
    """With log C = b * log Q + theta * step + fractal noise, adding log Q to X_0 must cut the
    RMSE of the GLS step estimate (fixed true covariance, so this tests the design itself)."""
    rng = np.random.default_rng(3)
    t = _monthly(120)
    lag = pairwise_lags(t)
    step = (t >= t[60]).astype(np.float64)
    theta_true, b_flow = 0.5, 1.5

    cs_plain = build_contrast_space(build_nuisance_design(t, harmonics=1))
    L = extract_cholesky_lower(
        factorize_intrinsic_cov(lag, cs_plain.Q, beta=1.2, alpha_f=1.0, zeta=-2.0).cho_factor
    )

    err_plain, err_flow, err_oracle = [], [], []
    for _ in range(200):
        lq = rng.normal(size=t.size)  # standardized log-discharge at the sample times
        noise = 0.3 * (cs_plain.Q @ (L @ rng.normal(size=cs_plain.m)))
        y = b_flow * lq + theta_true * step + noise

        st_p = eval_common_z0_stats(
            lag, cs_plain.Q, cs_plain.Q.T @ y, cs_plain.Q.T @ step, 1.2, 1.0, -2.0
        )
        cs_f = build_contrast_space(build_nuisance_design(t, harmonics=1, covariates=lq))
        st_f = eval_common_z0_stats(lag, cs_f.Q, cs_f.Q.T @ y, cs_f.Q.T @ step, 1.2, 1.0, -2.0)
        # Oracle: the same noise with NO flow effect, fitted without the covariate
        y_oracle = theta_true * step + noise
        st_o = eval_common_z0_stats(
            lag, cs_plain.Q, cs_plain.Q.T @ y_oracle, cs_plain.Q.T @ step, 1.2, 1.0, -2.0
        )
        err_plain.append(st_p["theta_hat"] - theta_true)
        err_flow.append(st_f["theta_hat"] - theta_true)
        err_oracle.append(st_o["theta_hat"] - theta_true)

    rmse_plain = float(np.sqrt(np.mean(np.square(err_plain))))
    rmse_flow = float(np.sqrt(np.mean(np.square(err_flow))))
    rmse_oracle = float(np.sqrt(np.mean(np.square(err_oracle))))
    # Flow adjustment recovers (almost) oracle precision: only one extra nuisance column is spent
    assert rmse_flow < 1.10 * rmse_oracle, (rmse_flow, rmse_oracle)
    # Ignoring flow leaves the flow-driven variance in the residual and is clearly worse
    assert rmse_plain > 1.30 * rmse_flow, (rmse_plain, rmse_flow)
    assert abs(float(np.mean(err_flow))) < 3.0 * rmse_flow / np.sqrt(200)  # unbiased


def test_weak_identification_warning_for_trending_flow_vs_ramp() -> None:
    rng = np.random.default_rng(4)
    t = _monthly(100)
    ramp = (t - t.mean()) / 365.25
    trending_flow = ramp + 0.01 * rng.normal(size=t.size)  # flow trend nearly collinear with ramp
    cs = build_contrast_space(build_nuisance_design(t, harmonics=1, covariates=trending_flow))
    with pytest.warns(RuntimeWarning, match="weakly identified"):
        frac = _warn_if_signal_weakly_identified(ramp, cs.Q.T @ ramp)
    assert frac < 0.05

    cs_ok = build_contrast_space(
        build_nuisance_design(t, harmonics=1, covariates=rng.normal(size=t.size))
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _warn_if_signal_weakly_identified(ramp, cs_ok.Q.T @ ramp) > 0.5


def test_covariates_pass_through_case_b_and_bootstrap() -> None:
    rng = np.random.default_rng(5)
    t = _monthly(60)
    lag = pairwise_lags(t)
    lq = rng.normal(size=t.size)
    cs = build_contrast_space(build_nuisance_design(t, harmonics=1, covariates=lq))
    L = extract_cholesky_lower(
        factorize_intrinsic_cov(lag, cs.Q, beta=1.1, alpha_f=1.0, zeta=-2.0).cho_factor
    )
    y = 2.0 * lq + 2.5 * (t >= t[30]) + cs.Q @ (L @ rng.normal(size=cs.m))

    res = fit_case_b_sup_lr_statistic(t, y, harmonics=1, covariates=lq, top_k=4, strict_nesting=True)
    assert res["sup_lr"] >= 0.0 and res["n_nesting_violations"] == 0

    res_b = fit_case_b_frequentist(
        t, y, harmonics=1, covariates=lq, top_k=4, n_boot=1, rng=rng, strict_nesting=True
    )
    assert res_b["p_value_boot"] is not None
    assert res_b["ci_95_simultaneous_t0_hat"] is not None


def test_a16_nonlinear_antecedent_flow_and_modulated_seasonality() -> None:
    """Verify A16 nonlinear C-Q terms, causal antecedent EWMA filters, rising limb, and modulated seasonality."""
    rng = np.random.default_rng(16)
    # Daily continuous discharge over 5 years + monthly chemistry samples
    t_daily = np.arange(0.0, 1825.0, 1.0)
    log_q_daily = np.cumsum(rng.normal(0.0, 0.15, size=t_daily.size))
    q_daily = np.exp(log_q_daily - log_q_daily.mean())

    t_samp = np.arange(30.0, 1800.0, 30.0)
    q_samp = np.interp(t_samp, t_daily, q_daily)

    cov = flow_covariates(
        q_samp,
        times=t_samp,
        seasonal_interaction=True,
        harmonics=1,
        nonlinear_degree=2,
        antecedent_taus=(7.0, 30.0, 180.0),
        continuous_times=t_daily,
        continuous_discharge=q_daily,
        include_rising_limb=True,
    )
    # Columns: lq (1) + lq^2_orth (1) + seasonal (2) + 3 EWMA + rising_limb (1) = 8
    assert cov.shape == (t_samp.size, 8)
    assert np.all(np.isfinite(cov))
    # Quadratic column must be orthogonal to [1, lq]
    assert abs(float(cov[:, 0] @ cov[:, 1])) < 1e-10
    assert abs(float(np.mean(cov[:, 1]))) < 1e-10

    # Strict causality check: perturbing future discharge after t=900 must NOT affect antecedent EWMA at t<=900
    q_daily_fut = q_daily.copy()
    q_daily_fut[t_daily > 900.0] *= 5.0
    cov_base = flow_covariates(
        q_samp,
        times=t_samp,
        antecedent_taus=(30.0,),
        continuous_times=t_daily,
        continuous_discharge=q_daily,
    )
    # Compare raw causal EWMA directly via private helper to avoid global re-standardization shift
    from fgta_stage1.covariates import _causal_ewma_irregular

    ewma_a = _causal_ewma_irregular(t_daily, np.log(q_daily), t_samp, tau=30.0)
    ewma_b = _causal_ewma_irregular(t_daily, np.log(q_daily_fut), t_samp, tau=30.0)
    past = t_samp <= 900.0
    assert np.allclose(ewma_a[past], ewma_b[past], atol=1e-14)
    assert not np.allclose(ewma_a[~past], ewma_b[~past])
    assert cov_base.shape == (t_samp.size, 2)

    # Modulated seasonality design (A16): 1 + 2*H stationary + 2*H modulated = 1 + 4*H
    X_mod = build_nuisance_design(t_samp, harmonics=2, seasonality="modulated", covariates=cov)
    assert X_mod.shape == (t_samp.size, 1 + 8 + 8)
    cs_mod = build_contrast_space(X_mod)
    assert cs_mod.rank == X_mod.shape[1]
    assert np.max(np.abs(cs_mod.Q.T @ X_mod)) < 1e-10
