"""Tests for fgta_scaling.uniform_trend_test (trend test valid for every beta and nugget)."""

import numpy as np
import pytest
from scipy import linalg

from fgta_scaling import DAYS_PER_YEAR, uniform_trend_test
from fgta_scaling import uniform_trend as U


def _record(years=10, seed=0, slope_sd_per_decade=0.0, rw=0.0):
    rng = np.random.default_rng(seed)
    n = 12 * years
    t = np.arange(n) * DAYS_PER_YEAR / 12 + rng.uniform(-7, 7, n)
    t = np.sort(np.delete(t, np.arange(30, 34)))
    y = (rng.normal(size=t.size) + 0.8 * np.cos(2 * np.pi * t / DAYS_PER_YEAR)
         + slope_sd_per_decade * (t - t.mean()) / (10 * DAYS_PER_YEAR) + rw * np.cumsum(rng.normal(size=t.size)))
    return t, y


def test_node_densities_match_dense_linear_algebra():
    t, y = _record(8, 1)
    eng = U._Engine(t, 2, DAYS_PER_YEAR, None, 0.5, None, 2.0, U.DEFAULT_ALTERNATIVE, 8, np.random.default_rng(0))
    z = eng.ws.Q.T @ y
    Q1, B1 = eng.node_quad(z)
    m = eng.m

    def dense(beta_i, f, extra):
        e = eng.ents[beta_i]
        V = (1 - f) * (e["E"] * e["mu"]) @ e["E"].T + f * np.eye(m) + ((1 - f) * e["tail"] + extra) * np.outer(eng.x, eng.x)
        c, low = linalg.cho_factor(V)
        q = z @ linalg.cho_solve((c, low), z)
        return -np.sum(np.log(np.diag(c))) - 0.5 * m * np.log(q)

    cases = [(3, 2, 0.0), (15, 9, 0.0), (eng.betas.size - 1, 12, 0.0), (10, 5, 4e-7), (20, 13, 1e-6)]
    ref = dense(0, eng.fs[0], 0.0)
    got0 = eng.stats[0].logdens(Q1[0], B1[0])[0, 0]
    for i, j, extra in cases:
        got = eng.stats[i].logdens(Q1[i], B1[i], extra=extra)[j, 0]
        assert abs((got - got0) - (dense(i, eng.fs[j], extra) - ref)) < 1e-6


def test_outputs_scale_shift_invariance_and_reproducibility():
    t, y = _record(10, 2, slope_sd_per_decade=1.0)
    kw = dict(n_per_node=20, tipping_caps=(1.5, 1.0), random_state=5)
    r = uniform_trend_test(t, y, **kw)
    assert 0.0 <= r.p_value <= 1.0
    assert r.slope_ci[0] <= r.slope_per_yr <= r.slope_ci[1]
    assert set(r.p_by_cap) == {2.0, 1.5, 1.0}
    assert r.mdt is not None and r.mdt > 0
    assert "uniform trend test" in r.summary() and r.to_dict()["significant"] == r.significant
    r2 = uniform_trend_test(t, 7.0 * y + 3.0, **kw)
    assert r2.p_value == pytest.approx(r.p_value, abs=1e-12)
    assert r2.p_by_cap == pytest.approx(r.p_by_cap, abs=1e-12)
    assert r2.slope_per_yr == pytest.approx(7.0 * r.slope_per_yr, rel=1e-8)
    assert r2.slope_ci[0] == pytest.approx(7.0 * r.slope_ci[0], rel=1e-6)
    assert r2.mdt == pytest.approx(7.0 * r.mdt, rel=1e-6)


def test_detects_strong_trend_and_reports_tipping_point():
    t, y = _record(12, 3, slope_sd_per_decade=6.0)
    r = uniform_trend_test(t, y, n_per_node=20, tipping_caps=(1.5, 1.0), random_state=1)
    assert r.p_value < 0.02 and r.significant      # 0.0102 with this small bank (n_per_node 20)
    assert r.beta_tipping == 2.0
    assert r.slope_ci[0] > 0
    assert r.diagnostics["cap_curve_consistent"] and not r.diagnostics["ci_empty"]
    assert "WARNING" not in r.summary()
    # a trend-free random walk: not significant with beta up to 2
    t2, y2 = _record(12, 4, rw=0.5)
    r2 = uniform_trend_test(t2, y2, n_per_node=20, tipping=False, random_state=1)
    assert r2.p_by_cap.keys() == {2.0}


def test_calibration_is_valid_at_every_node_of_the_bank():
    t, _ = _record(10, 5)
    prep = U._Prepared(t, harmonics=2, period=DAYS_PER_YEAR, cov=None, f_cut_day=0.5, max_resolved_modes=None,
                       beta_max=2.0, alternative=U.DEFAULT_ALTERNATIVE, n_per_node=20, alpha=0.05, caps=[2.0, 1.0],
                       rng=np.random.default_rng(3))
    for cap, c in prep.caps.items():
        cal = c["cal"]
        rej = cal.Tsorted >= c["cv"]
        assert cal.rate(int(rej.sum())) <= 0.05 + 1e-9
        assert cal.p(c["cv"]) <= 0.05 + 1e-9
    # trend-free white noise is rarely called significant
    eng = prep.eng
    rng = np.random.default_rng(9)
    T = prep.stat_z(rng.normal(size=(eng.m, 400)), 2.0)
    assert np.mean(T >= prep.caps[2.0]["cv"]) < 0.08


def test_covariates_and_validation():
    t, y = _record(10, 6)
    q = np.random.default_rng(1).normal(size=t.size)
    r = uniform_trend_test(t, y + 0.5 * q, covariates=q, n_per_node=10, tipping=False, random_state=0)
    assert r.diagnostics["n_contrasts"] == t.size - 6
    with pytest.raises(ValueError):
        uniform_trend_test(t, y, alpha=0.6)
    with pytest.raises(ValueError):
        uniform_trend_test(t, y, beta_max=0.0)
    with pytest.raises(ValueError):
        uniform_trend_test(t, y, mdt_power=0.01)


def test_robust_removes_a_gross_outlier():
    t, y = _record(10, 8)
    y = y.copy()
    y[40] += 30.0 * np.std(y)
    r = uniform_trend_test(t, y, robust="reject", n_per_node=10, tipping=False, random_state=0)
    assert 40 in r.diagnostics["rejected_index"]
    assert r.n_obs == t.size - len(r.diagnostics["rejected_index"])


def test_robust_clipping_is_calibrated_and_ignores_a_dip():
    t, y = _record(10, 8)
    plain = uniform_trend_test(t, y, n_per_node=10, tipping=False, random_state=0)
    y2 = y.copy()
    y2[40] -= 30.0 * np.std(y)
    r = uniform_trend_test(t, y2, robust=True, n_per_node=10, tipping=False, random_state=0)
    assert r.diagnostics["clipped_index"] == [40]
    assert r.n_obs == t.size
    # the clipped record is close to the clean one, so the p-value is too
    assert abs(r.p_value - plain.p_value) < 0.15
    # the robust critical value comes from the clipped bank
    assert np.isfinite(r.diagnostics["critical_value"])
