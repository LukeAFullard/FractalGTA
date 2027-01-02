import numpy as np
import pytest

from fgta_wq import (FractalEngine, decompose, estimate_beta, ewma, harmonics, simulate_daily, signal_test,
                     trend_column)
from fgta_wq.covariance import cov_matrix, lag_matrix
from fgta_wq.engine import contrast_basis


def _series(n_years=12, beta=1.0, seed=0, nug=0.3):
    rng = np.random.default_rng(seed)
    nd = int(n_years * 365.25)
    t = np.unique(np.rint(15 + np.arange(n_years * 12) * 30.44 + rng.uniform(-8, 8, n_years * 12)).astype(int))
    x = simulate_daily(beta, nd, rng)[t]
    y = x / x.std() + nug * rng.standard_normal(t.size)
    return t.astype(float), y


def _dense_reml(t, y, X0, X1, beta, eta, sc):
    X = np.column_stack([X0, X1])
    U = contrast_basis(X)
    K = cov_matrix(beta, lag_matrix(t)) / sc
    C = U.T @ (K + eta * np.eye(t.size)) @ U
    z = U.T @ y
    m = U.shape[1]
    return -0.5 * np.linalg.slogdet(C)[1] - 0.5 * m * np.log(z @ np.linalg.solve(C, z) / m)


def test_engine_matches_dense_reml():
    t, y = _series()
    X0 = np.column_stack([np.ones_like(t), harmonics(t, 1)])
    x1 = trend_column(t)
    eng = FractalEngine(t, y, X0, x1[:, None], betas=np.array([0.5, 1.0, 1.5]), eta_grid=np.array([0.1, 1.0]))
    ll, *_ = eng.loglik_grid(eng._rotate(eng.z[:, None]), True)
    dense = np.array([[_dense_reml(t, y, X0, x1, b, e, eng.sc[i]) for e in eng.etas] for i, b in enumerate(eng.betas)])
    d1 = ll[..., 0] - ll[0, 0, 0]
    d2 = dense - dense[0, 0]
    assert np.allclose(d1, d2, atol=1e-6)


def test_ewma_matches_loop():
    x = np.random.default_rng(1).standard_normal(500)
    a = np.exp(-1 / 30.0)
    ref = np.empty_like(x); ref[0] = x[0]
    for i in range(1, x.size):
        ref[i] = a * ref[i - 1] + (1 - a) * x[i]
    assert np.allclose(ewma(x, 30.0), ref)


def test_beta_recovered_roughly():
    t, y = _series(n_years=25, beta=1.0, seed=3, nug=0.2)
    X = np.column_stack([np.ones_like(t), trend_column(t), harmonics(t, 2)])
    f = estimate_beta(t, y, X)
    assert 0.6 < f.beta < 1.5
    assert f.beta_ci95[0] <= f.beta <= f.beta_ci95[1]


def test_decomposition_sums_and_recovers_covariate():
    rng = np.random.default_rng(5)
    t, e = _series(n_years=20, beta=0.9, seed=5)
    z = rng.standard_normal(t.size)
    y = 2.0 + 0.8 * z + 0.05 * trend_column(t) + e
    d = decompose(t, y, {"flow": z[:, None]})
    assert np.allclose(sum(d.components.values()), y)
    c, s, _ = d.coef["flow"]
    assert abs(c[0] - 0.8) < 4 * s[0]


def test_signal_test_runs_and_detects_large_trend():
    t, e = _series(n_years=20, beta=0.8, seed=7)
    X0 = np.column_stack([np.ones_like(t), harmonics(t, 2)])
    y = e + 0.15 * trend_column(t)
    r = signal_test(t, y, X0, trend_column(t), B=99, rng=0)
    assert r.p_boot < 0.05
    assert r.ci95[0] < 0.15 < r.ci95[1]


def test_with_signal_matches_fresh_engine():
    t, y = _series(seed=3)
    X0 = np.column_stack([np.ones(t.size), harmonics(t, 2)])
    x1 = trend_column(t)
    x2 = (t > np.median(t)).astype(float)
    base = FractalEngine(t, y, X0, x1[:, None], betas=np.array([0.5, 1.0, 1.5]))
    reused = base.with_signal(x2[:, None]).fit(True)
    fresh = FractalEngine(t, y, X0, x2[:, None], betas=np.array([0.5, 1.0, 1.5])).fit(True)
    assert np.isclose(reused.loglik, fresh.loglik) and np.allclose(reused.theta, fresh.theta)
    assert base.k == 1 and np.allclose(base.X1[:, 0], x1)       # original engine untouched


def test_change_helpers_and_tests():
    from fgta_wq import change_tests, cq_drift, cq_step, driver_column, ramp_column, step_column
    t, y = _series(n_years=15, seed=5, nug=0.2)
    t0 = t.min() + 0.5 * (t.max() - t.min())
    s = step_column(t, t0)
    assert s[0] == 0 and s[-1] == 1
    r = ramp_column(t, t0, t0 + 365.25)
    assert r.max() == pytest.approx(1.0) and r[0] == 0
    np.testing.assert_allclose(step_column(t, np.datetime64("1970-01-01") + np.timedelta64(int(t0), "D")), s)
    d = driver_column([t.min() - 400, t.max() + 400], [0.0, 1.0], t)
    assert abs(d.mean()) < 1e-9 and np.corrcoef(d, t)[0, 1] > 0.999
    q = np.sin(t / 50.0)
    assert np.allclose(cq_drift(t, q), (q - q.mean()) * (t - t.mean()) / 365.25)
    x1, nuis = cq_step(t, q, t0)
    assert nuis.shape == (t.size, 1) and np.all(x1[t < t0] == 0)
    X0 = np.column_stack([np.ones(t.size), harmonics(t, 2), q])
    y2 = y + 2.0 * s                                   # large known-date step
    tab = change_tests(t, y2, X0, {"step": s, "trend": trend_column(t), "cq_step": (x1, nuis)}, B=99, rng=1)
    assert tab.names == ["step", "trend", "cq_step"]
    assert tab.results[0].p_boot < 0.05 and "step" in tab.table()


def test_joint_noise_has_requested_coherence():
    from fgta_wq import simulate_joint_noise
    rng = np.random.default_rng(0)
    t = [np.arange(0, 3000, 30), np.arange(0, 3000, 30)]          # same days: white noise is only correlated in-day
    R = np.array([[1.0, 0.7], [0.7, 1.0]])
    E = simulate_joint_noise(t, [0.0, 0.0], [1.0, 1.0], [0.0, 0.0], R, 200, rng)   # white: coherence = correlation
    r = np.mean([np.corrcoef(E[0][:, b], E[1][:, b])[0, 1] for b in range(200)])
    assert abs(r - 0.7) < 0.05


def test_regional_test_runs_and_pools():
    from fgta_wq import regional_test
    rng = np.random.default_rng(4)
    sites = {}
    for i in range(3):
        t, e = _series(n_years=12, beta=0.8, seed=10 + i)
        X0 = np.column_stack([np.ones_like(t), harmonics(t, 1)])
        sites[f"s{i}"] = (t + 3 * i, e + 0.12 * trend_column(t), X0, trend_column(t))
    r = regional_test(sites, B=49, rng=1, pilot=20, betas=np.arange(0.2, 1.61, 0.2))
    assert len(r.sites) == 3 and r.rho.shape == (3, 3)
    assert r.common.ci95[0] < r.common.estimate < r.common.ci95[1]
    assert 0 < r.common.p <= 1 and 0 < r.random.p <= 1
    assert abs(r.common.weights.sum() - 1) < 1e-9
    assert "common" in r.table()
    d = r.direction
    assert d.direction in (-1, 0, 1) and 0 <= d.share <= 1 and 0 <= d.C_T <= 1
    assert "across sites" in r.table() and "C_T" not in r.table()
    # the error from the draws: se * sqrt(Q / B), and the B that brings it to any chosen size
    d_ = np.array([s.estimate for s in r.sites]) - r.common.estimate
    Q = d_ @ np.linalg.solve(r.sigma_theta, d_)
    assert abs(r.common.seed_sd - r.common.se * np.sqrt(Q / 49)) < 1e-12 and np.isnan(r.random.seed_sd)
    assert r.draws_needed(0.1) == int(np.ceil(Q / 0.1 ** 2)) and r.draws_needed(0.05) >= r.draws_needed(0.1)
    assert "random draws" in r.table() and f"B = {r.draws_needed(0.01)}" in r.table(seed_error=0.01)


def test_aggregate_direction_matches_snelder_formula():
    from scipy.stats import norm
    from fgta_wq import aggregate_direction
    p = np.array([0.95, 0.80, 0.60, 0.30])               # three of four sites lean upward
    D, T, C = aggregate_direction(p)
    q = np.array([0.95, 0.80, 0.60, 0.30])                # confidence that each site agrees with the modal (upward) direction
    assert D == 1 and abs(T - q.mean()) < 1e-12
    assert abs(C - norm.cdf((q.mean() - 0.5) / np.sqrt(np.sum(q * (1 - q)) / 16))) < 1e-12
    _, _, C1 = aggregate_direction(p, np.ones((4, 4)))     # perfect correlation widens the variance
    assert C1 < C
    D2, T2, C2 = aggregate_direction(1 - p)                # mirror image: same confidence, downward
    assert D2 == -1 and abs(T2 - T) < 1e-12 and abs(C2 - C) < 1e-12
    assert aggregate_direction([0.7, 0.3]) == (0, 0.5, 0.5)


def test_predict_kriging_beats_regression_on_neighbours():
    from fgta_wq import predict
    t, y = _series(n_years=15, beta=1.2, seed=2, nug=0.2)
    X = np.column_stack([np.ones_like(t), harmonics(t, 1)])
    te = np.arange(t.size) % 5 == 0
    p = predict(t[~te], y[~te], X[~te], t[te], X[te])
    assert np.mean((y[te] - p.mean) ** 2) < np.mean((y[te] - p.regression) ** 2)
    assert np.all(p.sd < p.sd_regression + 1e-12)


def test_robust_noise_option_runs_and_keeps_powerlaw_beta():
    from fgta_wq import regional_test
    from fgta_wq.covariance import ROBUST_SHAPES
    t, y = _series(n_years=12, beta=1.0, seed=7)
    X0 = np.column_stack([np.ones_like(t), harmonics(t, 1)])
    x1 = trend_column(t)
    betas = np.arange(0.2, 1.61, 0.2)
    r0 = signal_test(t, y, X0, x1, B=29, rng=3, betas=betas)
    r = signal_test(t, y, X0, x1, B=29, rng=3, betas=betas, extra_shapes=ROBUST_SHAPES[:3] + ROBUST_SHAPES[-2:],
                       null="h1post")
    assert 0 < r.p_boot <= 1 and r.ci95[0] < r.estimate < r.ci95[1]
    assert isinstance(r.fit_h1.noise_shape, str)
    assert 0.0 <= r.fit_h1.beta <= 2.0 and np.isfinite(r0.fit_h1.beta)
    with pytest.raises(ValueError):
        regional_test({"a": (t, y, X0, x1), "b": (t, y, X0, x1)}, B=9, noise="robust")


def test_flow_features_rich_option():
    from fgta_wq import flow_features
    rng = np.random.default_rng(5)
    qd = np.arange(0, 6000)
    q = np.exp(np.convolve(rng.standard_normal(qd.size), np.ones(30) / 30, mode="same") + 3)
    t = np.sort(rng.choice(np.arange(2500, 6000), 200, replace=False))
    f = flow_features(qd, q, t, rich=True)
    assert f["flow_names"] == ["logQ", "logQ^2", "logQ^3", "logQ*cos", "logQ*sin", "logQ*time"]
    assert f["flow"].shape == (200, 6) and f["flow_daily"].shape == (qd.size, 6)
    assert np.allclose(f["flow_daily"][t - qd[0]], f["flow"])      # daily and sample versions share one scaling
    lq = f["flow"][:, 0]
    manual = np.column_stack([np.ones(200), lq, lq ** 2, lq ** 3, lq[:, None] * harmonics(t, 1),
                              lq * trend_column(t)])
    both = np.column_stack([manual, f["flow"]])
    assert np.linalg.matrix_rank(both) == np.linalg.matrix_rank(manual) == 7


def test_decompose_bands_cover_and_cohere():
    from fgta_wq import decompose_bands
    rng = np.random.default_rng(11)
    t, y = _series(n_years=10, beta=1.0, seed=3)
    t = np.rint(t).astype(int)
    t, idx = np.unique(t, return_index=True)
    y = y[idx]
    dd = np.arange(t.min(), t.max() + 1)
    q = np.exp(0.3 * rng.standard_normal(dd.size))
    r = decompose_bands(t.astype(float), y, None, {"day": dd}, B=60, rng=1, q=q, log_base=10.0,
                        betas=np.arange(0.2, 1.61, 0.2))
    lo, hi = r.band("conc", 0.9)
    assert lo.shape == (dd.size,) and np.all(hi >= lo)
    inside = np.mean((y >= lo[t - dd[0]] - 0.5) & (y <= hi[t - dd[0]] + 0.5))
    assert inside > 0.8                                           # latent band near the data (nugget aside)
    assert r.annual is not None and r.annual["load"].shape[0] == len(r.probs)
    assert np.all(r.annual["load"][0] <= r.annual["load"][-1])
    assert r.table().startswith("Load bands are experimental")
    d = decompose(t.astype(float), y, None, betas=np.arange(0.2, 1.61, 0.2))
    slope = d.coef["trend"][0][0]
    assert r.coef["trend"][0, 1] < slope < r.coef["trend"][0, 2]  # GLS slope inside the posterior 95% interval


def test_decompose_bands_flow_normalisation():
    from fgta_wq import decompose_bands, flow_features
    rng = np.random.default_rng(12)
    qd = np.arange(0, 7000)
    q = np.exp(np.convolve(rng.standard_normal(qd.size), np.ones(20) / 20, mode="same") * 3 + 4)
    t = np.unique(np.sort(rng.choice(np.arange(3300, 7000), 150, replace=False)))
    f = flow_features(qd, q, t, rich=True)
    y = 0.4 * f["flow"][:, 0] + 0.1 * rng.standard_normal(t.size) + 0.02 * (t - t.mean()) / 365.25
    dd = np.arange(3287, t.max() + 1)                       # 1979-01-01 onwards: whole water years from 1979
    kw = dict(B=40, rng=2, q=q[dd], log_base=10.0, betas=np.arange(0.2, 1.61, 0.2))
    with pytest.raises(ValueError):                         # block names are required
        decompose_bands(t.astype(float), y, {"flow": f["flow"]}, {"day": dd, "flow": f["flow_daily"][dd]},
                        flow_normalise=("flow",), **kw)
    r = decompose_bands(t.astype(float), y, {"flow": f["flow"]}, {"day": dd, "flow": f["flow_daily"][dd]},
                        flow_normalise=("flow",), block_names={"flow": f["flow_names"]}, **kw)
    F = r.fn
    assert F is not None and F["flux"].shape == (len(r.probs), F["year"].size)
    assert np.allclose(F["flux_smooth_rel"][:, 0], 1.0)            # relative to the first year
    lo, hi = F["conc_change_pct"][1], F["conc_change_pct"][-2]
    assert lo < hi and 0.0 <= F["p_conc_decrease"] <= 1.0
    assert "FN flux change" in r.fn_table()
    # generalised FN: a window wider than the grid equals the stationary FN; a narrow one gives the split
    blk = dict(flow_normalise=("flow",), block_names={"flow": f["flow_names"]}, **kw)
    wide = decompose_bands(t.astype(float), y, {"flow": f["flow"]}, {"day": dd, "flow": f["flow_daily"][dd]},
                           fn_window=50, **blk)
    assert np.allclose(wide.fn["flux"], F["flux"], rtol=1e-5) and np.allclose(wide.fn["flux_q_change_pct"], 0, atol=1e-3)
    nar = decompose_bands(t.astype(float), y, {"flow": f["flow"]}, {"day": dd, "flow": f["flow_daily"][dd]},
                          fn_window=3, **blk)
    assert np.allclose(nar.fn["flux_stationary"], F["flux"], rtol=1e-5)
    assert not np.allclose(nar.fn["flux"], F["flux"], rtol=1e-3)
    assert "flow-regime part (7-yr window)" in nar.fn_table()


def test_step_scan_matches_signal_test_and_finds_large_step():
    from fgta_wq import step_scan
    from fgta_wq.scan import _candidates, _scan
    t, e = _series(n_years=15, beta=0.8, seed=21)
    X0 = np.column_stack([np.ones_like(t), harmonics(t, 2)])
    t_true = t.min() + 0.6 * (t.max() - t.min())
    y = e + 3.0 * (t >= t_true)
    kw = dict(betas=np.arange(0.2, 1.61, 0.2))
    cand = _candidates(t, 0.15, 300)
    assert cand.size > 50 and np.sum(t < cand[0]) >= 0.15 * t.size and np.sum(t >= cand[-1]) >= 0.15 * t.size
    Sx = (t[:, None] >= cand[None, :]).astype(float)
    eng = FractalEngine(t, y, X0, Sx[:, :1], **kw)
    AtC = np.matmul(eng.V[: eng.n_pl].transpose(0, 2, 1), (eng.U0.T @ Sx)[None])
    th, se = _scan(eng, AtC, eng.z[:, None])
    for j in (0, cand.size // 2, cand.size - 1):               # every candidate = the signal_test BMA statistic
        ref = eng.with_signal(Sx[:, j : j + 1]).refit_tstats(eng.z[:, None])[0]
        assert np.isclose(th[j, 0], ref[0]) and np.isclose(se[j, 0], ref[1])
    r = step_scan(t, y, X0, B=99, rng=1, **kw)
    assert r.p_boot < 0.05 and r.prev_day < t_true + 60 and r.day > t_true - 60
    assert r.size_ci[0] < 3.0 < r.size_ci[1] and r.day_ci[0] <= r.day <= r.day_ci[1]
    assert r.t_profile.shape == r.candidates.shape and "step of" in r.summary()
    # reusing an engine built for the same data and design (e.g. by a trend test) gives identical results
    r2 = step_scan(t, y, X0, B=99, rng=1, engine=FractalEngine(t, y, X0, trend_column(t)[:, None], **kw))
    assert r2.day == r.day and r2.p_boot == r.p_boot and r2.size_ci == r.size_ci and r2.day_ci == r.day_ci
    with pytest.raises(ValueError):
        step_scan(t, y + 1.0, X0, B=9, rng=1, engine=eng)


def test_projected_cov_matches_dense_product():
    from fgta_wq.engine import projected_cov
    t, _ = _series(n_years=10, beta=0.8, seed=3)
    X = np.column_stack([np.ones_like(t), harmonics(t, 2), np.log1p(t)])
    K = cov_matrix(1.2, lag_matrix(t), 65536)
    U0 = contrast_basis(X)
    assert np.allclose(projected_cov(X, K.copy()), U0.T @ K @ U0, rtol=0, atol=1e-12 * np.abs(K).max())


def test_power_mdt_and_equivalence_from_null_replicates():
    from fgta_wq import signal_test
    from fgta_wq.design import trend_column
    t, y = _series(n_years=15, beta=0.8, seed=31)
    X0 = np.column_stack([np.ones_like(t), harmonics(t, 2)])
    x1 = trend_column(t)
    kw = dict(betas=np.arange(0.2, 1.61, 0.2))
    r = signal_test(t, y, X0, x1, B=199, rng=3, **kw)
    d = r.mdt(0.8)
    # exact shift invariance: a record with trend d has estimate + d and the same SE and null replicates
    r2 = signal_test(t, y + d * x1, X0, x1, B=199, rng=3, **kw)
    assert abs(r2.estimate - r.estimate - d) < 1e-10 and abs(r2.se - r.se) < 1e-10
    assert np.allclose(r2.t_null, r.t_null, atol=1e-9)
    # power curve: low at 0, >= 0.8 at the MDT, < 0.8 just below it, monotone beyond
    assert r.power(0.0) <= 0.10
    assert r.power(d) >= 0.8 and r.power(0.97 * r.mdt(0.8, direction="up")) < 0.8
    assert r.mdt(0.5) < d
    pw = r.power(np.linspace(d, 3 * d, 5))
    assert np.all(np.diff(pw) >= 0)
    # intervals and equivalence
    lo, hi = r.ci(0.95)
    assert np.isclose(lo, r.ci95[0]) and np.isclose(hi, r.ci95[1])
    l9, h9 = r.ci(0.90)
    assert lo < l9 < h9 < hi
    big = 2 * max(abs(l9), abs(h9))
    assert r.equivalence(big) and not r.equivalence(0.5 * min(abs(l9), abs(h9)))
    assert "no change larger" in r.statement(margin=big) or r.p_boot <= 0.05
    assert "change detected" in r2.statement() if r2.p_boot <= 0.05 else "inconclusive" in r2.statement()


def test_censored_imputation_and_censoring_aware_test():
    from fgta_wq.censor import censored_signal_test, impute_censored
    from fgta_wq.design import trend_column
    t, y = _series(n_years=15, beta=1.0, seed=41)
    X0 = np.column_stack([np.ones_like(t), harmonics(t, 2)])
    x1 = trend_column(t)
    X = np.column_stack([X0, x1])
    kw = dict(betas=np.arange(0.2, 1.61, 0.2))
    mid = t.min() + 0.5 * (t.max() - t.min())
    dl = np.where(t < mid, np.quantile(y, 0.45), np.quantile(y, 0.15))   # a limit that falls mid-record
    c = y < dl
    yc = np.where(c, dl, y)
    yi, f = impute_censored(t, yc, c, dl, X, **kw)
    assert np.array_equal(yi[~c], y[~c])                        # observed values untouched
    assert np.all(yi[c] <= dl[c] + 1e-12)                       # conditional means stay below the limit
    rmse_krig = np.sqrt(np.mean((yi[c] - y[c]) ** 2))
    rmse_half = np.sqrt(np.mean((dl[c] - np.log10(2.0) - y[c]) ** 2))   # half-limit substitution, for reference
    assert rmse_krig < rmse_half
    r = censored_signal_test(t, yc, c, dl, X0, x1, B=49, rng=5, **kw)
    assert 0 < r.p_boot <= 1 and r.ci95[0] < r.estimate < r.ci95[1]
    assert r.t_null.size == 49 and np.all(np.isfinite(r.t_null))


def test_memory_flow_store_washout_and_load_apportionment():
    from fgta_wq import memory as mm
    from fgta_wq.covariance import simulate_daily
    from fgta_wq.design import ewma
    rng = np.random.default_rng(7)
    nd, off = 365 * 18, 365 * 6
    lq = simulate_daily(0.9, nd, rng)
    lq = (lq - lq.mean()) / lq.std()
    day = np.arange(nd)
    t = np.unique(np.rint(off + np.arange(140) * 365.25 / 12 + rng.uniform(-8, 8, 140)).astype(int))
    s = ewma(lq, 30.0)
    y = 0.3 * lq[t] + 0.6 * (s[t] - s[t].mean()) / s[t].std() + 0.2 * rng.standard_normal(t.size)
    fm = mm.flow_memory(t.astype(float), y, day, np.exp(lq), B=39, rng=rng, slow=False)
    assert fm.detected and fm.tau_ci[0] <= 30 <= fm.tau_ci[1]
    assert abs(fm.half_life - fm.tau * np.log(2)) < 1e-12 and 0 < fm.remaining(10) < 1
    assert "half-life" in fm.statement()
    # washout: survival function, point share removed at once, envelope contains the best curve
    w = mm.washout([0, 1, 5], 0.5, 2.0, point_share=0.3)
    assert w[0] == 1.0 and w[1] < 0.7 and w[2] < w[1]
    from scipy.stats import gamma
    assert np.isclose(mm.washout([2.0], 0.5, 2.0)[0], gamma.sf(2.0, 0.5, scale=2.0))
    X0 = np.column_stack([np.ones(t.size), harmonics(t, 1), lq[t]])
    p = mm.ttd_profile(t.astype(float), y, X0, alphas=[0.3, 0.5], tau0_years=[0.25, 1, 4])
    assert p.profile.max() == 0 and p.tau0_ci[0] <= p.tau0 <= p.tau0_ci[1]
    import json
    p2 = mm.TTDProfile.from_dict(json.loads(json.dumps(p.to_dict())))   # stored per catchment, re-pooled later
    assert np.allclose(p2.profile, p.profile) and p2.tau0_ci == p.tau0_ci and p2.alpha == p.alpha
    pooled = mm.pool_ttd([p, p2])
    assert np.allclose(pooled.profile, 2 * p.profile) and pooled.heterogeneity_p > 0.99
    env = mm.washout_envelope(p, t_years=np.linspace(0, 10, 11), point_share=(0.2, 0.1, 0.3))
    assert np.all(env.fast <= env.best + 1e-12) and np.all(env.best <= env.slow + 1e-12)
    assert env.times["t50"][1] <= env.times["t50"][0] <= env.times["t50"][2]
    # load apportionment: a strong flow-independent source is found
    q = np.exp(lq[t])
    c = np.exp(np.log(2.0 / q + 0.5 * q ** 0.6) + 0.1 * rng.standard_normal(t.size))
    la = mm.load_apportionment(t.astype(float), c, q, B=19, rng=rng)
    pc, dc = la.components(q)
    assert la.conc_share > 0.4 and la.conc_share_ci[0] <= la.conc_share_ci[1]
    assert np.all(pc > 0) and np.all(dc > 0) and "Flow-independent" in la.statement()


def test_site_report_runs_end_to_end(tmp_path):
    from fgta_wq import site_report
    from fgta_wq.covariance import simulate_daily
    rng = np.random.default_rng(11)
    nd, off = 365 * 16, 365 * 4
    lq = simulate_daily(0.9, nd, rng)
    lq = (lq - lq.mean()) / lq.std()
    t = np.unique(np.rint(off + np.arange(120) * 365.25 / 12 + rng.uniform(-8, 8, 120)).astype(int))
    y = -0.3 * lq[t] - 0.02 * (t - t.mean()) / 365.25 + 0.15 * rng.standard_normal(t.size)
    q = np.exp(lq)
    kw = dict(B=39, B_scan=19, B_memory=19, B_bands=20, rng=1, taus=(90.0,))
    rep = site_report(t.astype(float), y, np.arange(nd).astype(float), q, name="Synthetic", what="NO3",
                      units="mg/L", sources=True, **kw)
    assert set(rep.trends) == {"raw", "flow", "sponge"} and not rep.errors
    assert rep.trends["flow"].estimate < 0 and rep.category("flow") in ("decrease", "inconclusive")
    row = rep.row()
    assert row["site"] == "Synthetic" and np.isfinite(row["flow_trend"]) and "mem_half_life_d" in row
    text = rep.summary()
    assert "Trend" in text and "Catchment memory" in text and "Thought experiment" in text
    rep.figure(tmp_path / "r.png", dpi=40)
    assert (tmp_path / "r.png").stat().st_size > 1000
    # the primary model: flow- and storage-adjusted by default with flow, marked in the summary and the row
    assert rep.primary == "sponge" and "- flow- and storage-adjusted (primary):" in text
    assert row["primary_model"] == "flow- and storage-adjusted" and row["primary_p"] == row["sponge_p"]
    assert row["primary_category"] == rep.category("sponge")
    with pytest.raises(ValueError):
        site_report(t.astype(float), y, primary="storage")       # needs flow
    with pytest.raises(ValueError):
        site_report(t.astype(float), y, primary="sponge")        # not a valid name
    # censored, no flow: only the as-measured model, censoring-aware
    cens = y < np.quantile(y, 0.3)
    yc = np.where(cens, np.quantile(y, 0.3), y)
    rep2 = site_report(t.astype(float), yc, censored=cens, name="S2", what="NH4", B=39, steps=False,
                       memory=False, rng=2)
    assert set(rep2.trends) == {"raw"} and rep2.censoring_aware and rep2.fn is None
    assert rep2.primary == "raw" and rep2.row()["primary_model"] == "as measured"
    assert np.isfinite(rep2.row()["raw_trend"])
    # the table's interval follows alpha: it is the (1 - alpha) interval of the test
    assert rep2.row()["ci_level"] == 0.95 and rep2.row()["raw_lo"] == rep2.scale(rep2.trends["raw"].ci95[0])
    rep2.alpha = 0.10
    lo90 = rep2.scale(rep2.trends["raw"].ci(0.90)[0])
    assert rep2.row()["ci_level"] == 0.9 and np.isclose(rep2.row()["raw_lo"], lo90)
    # wording of the confidence in direction: improving / degrading when the better direction is given
    rep2.better = "decrease"
    r2 = rep2.trends["raw"]
    word = "improving" if r2.p_increase < 0.5 else "degrading"
    assert f"{word} (C = {r2.p_direction:.2f})" in rep2.summary()
    assert np.isclose(rep2.row()["raw_p_improving"], 1 - r2.p_increase)
    assert not rep2.row()["heavily_censored"] and "WARNING" not in rep2.summary()
    # more than 40% below the limit: a warning, in the summary and the row (validation §20)
    cens3 = y < np.quantile(y, 0.5)
    y3 = np.where(cens3, np.quantile(y, 0.5), y)
    with pytest.warns(UserWarning, match="More than 40%"):
        rep3 = site_report(t.astype(float), y3, censored=cens3, B=19, steps=False, memory=False, rng=2)
    assert rep3.row()["heavily_censored"] and "WARNING: More than 40%" in rep3.summary()


def test_confidence_scales():
    from fgta_wq import confidence_category as cc
    # LWP-TRENDS / Snelder et al. (2022): right-closed classes
    assert [cc(v) for v in (0.5, 0.67, 0.671, 0.90, 0.901, 0.95, 0.951, 1.0)] == [
        "As likely as not", "As likely as not", "Likely", "Likely", "Very likely", "Very likely", "Highly likely",
        "Highly likely"]
    # IPCC (Mastrandrea et al. 2010): inclusive
    assert [cc(v, "ipcc") for v in (0.65, 0.66, 0.90, 0.99)] == [
        "About as likely as not", "Likely", "Very likely", "Virtually certain"]
    # LAWA: five categories, no direction named below 0.67
    assert [cc(v, "lawa") for v in (0.5, 0.67, 0.671, 0.90, 0.901, 0.99)] == [
        "Indeterminate", "Indeterminate", "Likely", "Likely", "Very likely", "Very likely"]


def test_detectable_trend_white_noise_matches_ols():
    from fgta_wq.plan import NoiseModel, detectable_trend, sampling_days
    from scipy import stats
    t = sampling_days(10, 12, jitter_days=3, rng=0).astype(float)
    r = detectable_trend(t, NoiseModel(beta=1.0, white_share=1.0, sd_year=0.2))
    X0 = np.column_stack([np.ones(t.size), harmonics(t, 2)])
    x = trend_column(t)
    xr = x - X0 @ np.linalg.lstsq(X0, x, rcond=None)[0]
    se = 0.2 / np.sqrt(np.sum(xr ** 2))
    assert np.isclose(r.se_exact, se, rtol=1e-6)
    assert np.isclose(r.mdt_exact, (stats.norm.ppf(0.975) + stats.norm.ppf(0.8)) * se, rtol=1e-6)


def test_detectable_trend_length_beats_frequency_under_persistence():
    from fgta_wq.plan import NoiseModel, detectable_trend, sampling_days
    nm = NoiseModel(beta=1.0, white_share=0.25, sd_year=0.15)
    m20 = detectable_trend(sampling_days(20, 12, rng=0), nm).mdt_exact
    w20 = detectable_trend(sampling_days(20, 52, rng=0), nm).mdt_exact
    m30 = detectable_trend(sampling_days(30, 12, rng=0), nm).mdt_exact
    assert 0.9 * m20 < w20 < m20          # weekly helps little
    assert m30 < 0.75 * m20               # ten more years help a lot


def test_noise_model_from_fit_round_trip():
    from fgta_wq.plan import NoiseModel
    t, y = _series(n_years=15)
    X0 = np.column_stack([np.ones_like(t), harmonics(t, 2)])
    eng = FractalEngine(t, y, X0, trend_column(t)[:, None])
    fit = eng.fit(True)
    nm = NoiseModel.from_fit(fit, t, X0)
    a, nug = nm.scales()
    assert np.isclose(nug, fit.sigma2 * fit.eta, rtol=1e-8)
    assert np.isclose(a * eng.sc[fit.bi], fit.sigma2, rtol=1e-8)


def test_noise_model_from_record_matches_from_fit():
    from fgta_wq.plan import NoiseModel
    t, y = _series(n_years=15)
    X0 = np.column_stack([np.ones_like(t), harmonics(t, 2)])
    nm = NoiseModel.from_record(t, y, X0)
    ref = NoiseModel.from_fit(FractalEngine(t, y, X0, trend_column(t)[:, None]).fit(True), t, X0)
    assert np.isclose(nm.beta, ref.beta) and np.isclose(nm.white_share, ref.white_share)
    assert np.isclose(nm.sd_year, ref.sd_year)

def test_signal_test_interval_is_the_inverted_test():
    t, y = _series(n_years=15)
    X0 = np.column_stack([np.ones_like(t), harmonics(t, 2)])
    r = signal_test(t, y, X0, trend_column(t), B=99, rng=3)
    for level in (0.9, 0.95):
        lo, hi = r.ci(level)
        c = r.critical(1 - level)
        assert np.isclose(lo, r.estimate - c * r.se) and np.isclose(hi, r.estimate + c * r.se)
        assert (r.p_boot <= 1 - level) == (lo > 0 or hi < 0)
    assert r.ci95 == r.ci(0.95)
    with pytest.raises(ValueError):
        r.ci(0.995)                          # needs at least 199 replicates; B = 99


def test_censored_interval_agrees_with_p():
    from fgta_wq import censored_signal_test
    t, y = _series(n_years=12)
    X0 = np.column_stack([np.ones_like(t), harmonics(t, 2)])
    dl = np.full_like(y, np.quantile(y, 0.2))
    cens = y < dl
    r = censored_signal_test(t, np.where(cens, dl, y), cens, dl, X0, trend_column(t), B=49, rng=5)
    lo, hi = r.ci95
    assert (r.p_boot <= 0.05) == (lo > 0 or hi < 0)
    c = r.critical(0.05)
    assert np.isclose(hi - lo, 2 * c * r.se)


def test_block_sums_match_direct_average_of_daily_covariance():
    from fgta_wq.covariance import BlockSums, acf_row
    rng = np.random.default_rng(1)
    sup = [np.sort(rng.choice(np.arange(30 * a, 30 * a + 30), size=rng.integers(1, 20), replace=False)) for a in range(12)]
    days = np.unique(np.concatenate(sup))
    idx = {d: i for i, d in enumerate(days)}
    bs = BlockSums(sup)
    for b in (0.3, 1.0, 1.8):
        K = cov_matrix(b, lag_matrix(days.astype(float)))
        S = np.array([[K[np.ix_([idx[d] for d in a], [idx[d] for d in c])].sum() for c in sup] for a in sup])
        assert np.allclose(bs.sums(acf_row(b)), S, rtol=1e-10, atol=1e-10 * np.abs(S).max())
        X = np.column_stack([np.ones(days.size), days])
        assert np.allclose(bs.xsums(acf_row(b), days, X), K @ X, rtol=1e-9, atol=1e-9 * np.abs(K @ X).max())


def test_one_day_support_reproduces_point_engine():
    t, y = _series(n_years=8, seed=4)
    X0 = np.column_stack([np.ones(t.size), harmonics(t, 2)])
    x1 = trend_column(t)
    e1 = FractalEngine(t, y, X0, x1[:, None])
    e2 = FractalEngine(t, y, X0, x1[:, None], support=[np.array([int(v)]) for v in t], support_X0=X0)
    assert np.allclose(e1.lam, e2.lam, atol=1e-9) and np.allclose(e1.sc, e2.sc, rtol=1e-10)
    r1 = signal_test(t, y, X0, x1, B=99, rng=3, engine=e1)
    r2 = signal_test(t, y, X0, x1, B=99, rng=3, engine=e2)
    assert np.isclose(r1.estimate, r2.estimate, rtol=1e-8) and np.isclose(r1.t, r2.t, rtol=1e-8)
    assert r1.p_boot == r2.p_boot


def test_monthly_mean_engine_recovers_coefficients_of_means():
    rng = np.random.default_rng(2)
    sup = [np.arange(30 * a, 30 * a + 30)[rng.random(30) < 0.8] for a in range(48)]
    tm = np.array([d.mean() for d in sup])
    days = np.concatenate(sup)
    yd = 0.3 + 0.2 * (days - days.mean()) / 365.25 + rng.standard_normal(days.size)
    ym = np.array([yd[np.isin(days, d)].mean() for d in sup])
    X0 = np.ones((tm.size, 1))
    x1 = np.array([((d - days.mean()) / 365.25).mean() for d in sup])
    e = FractalEngine(tm, ym, X0, x1[:, None], support=sup)
    f = e.fit()
    assert abs(f.theta[0] - 0.2) < 4 * np.sqrt(f.cov_theta[0, 0])
    with pytest.raises(ValueError):
        decompose(tm, ym, support=sup)


def test_monthly_signal_test_is_the_validated_monthly_mean_test():
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "validation", "simulation"))
    lr = pytest.importorskip("long_record", reason="needs validation/simulation from the repository")
    from fgta_wq import monthly_signal_test
    t, y, _ = lr.gen("pl", (1.0,), 0.25, 11, 5, 0.0)
    sup = lr.l2_support(t)
    r_ref, _ = lr.test_means(t, y, sup, 5)
    td = t.astype(float)
    r = monthly_signal_test(t, y, lr.design(td), trend_column(td), origin="2000-10-01", B=199, rng=5)
    assert np.isclose(r.estimate, r_ref.estimate, rtol=1e-9) and r.p_boot == r_ref.p_boot


def test_sen_slope_equals_mannks():
    MannKS = pytest.importorskip("MannKS")
    import pandas as pd
    from fgta_wq import sen_slope
    from fgta_wq.sen import months
    t, y = _series(n_years=8, beta=0.8, seed=9)
    t = np.unique(np.rint(t))
    y = y[: t.size]
    dt = pd.to_datetime("1970-01-01") + pd.to_timedelta(t, unit="D")
    assert np.isclose(sen_slope(t, y), MannKS.trend_test(y, dt).slope_per_second * 86400, rtol=1e-9)
    assert np.isclose(sen_slope(t, y, months(t)),
                      MannKS.seasonal_trend_test(y, dt, season_type="month").slope_per_second * 86400, rtol=1e-9)


def test_site_report_descriptive_sen_slope():
    import fgta_wq as fw
    from fgta_wq.design import trend_column
    from fgta_wq.sen import months
    t, y = _series(n_years=8, beta=1.0, seed=3)
    t, idx = np.unique(np.rint(t).astype(int), return_index=True)
    y = y[idx]
    rep = fw.site_report(t, y, B=49, steps=False, flow_normalised=False, memory=False, washout=False, rng=1)
    s = fw.sen_slope(trend_column(t), y)
    assert np.isclose(rep.sen_slopes["sen"], s)
    assert np.isclose(rep.sen_slopes["seasonal_sen"], fw.sen_slope(trend_column(t), y, months(t)))
    assert np.isclose(rep.row()["sen_slope"], rep.scale(s))
    assert "For comparison (no test): Sen slope" in rep.summary()



def test_censored_sen_slope_equals_mannks():
    pytest.importorskip("MannKS")
    from MannKS._ats import ats_slope, seasonal_ats_slope
    from MannKS._stats import _sens_estimator_censored
    from fgta_wq import censored_sen_slope, sen_slope
    rng = np.random.default_rng(4)
    for _ in range(25):
        n = int(rng.integers(30, 150))
        t = np.sort(rng.choice(np.arange(5000), n, replace=False)).astype(float)
        y = np.round(rng.normal(0, 1, n) - 0.2 * t / 3650, 2)
        dl = np.where(t < 2500, np.quantile(y, 0.4), np.quantile(y, 0.2))
        c = y < dl
        y = np.where(c, np.round(dl, 2), y)
        seas = (t // 30) % 12
        ref = ats_slope(t, y, c, compute_intercept=False)["beta"]
        assert np.isclose(censored_sen_slope(t, y, c), ref, rtol=1e-12, equal_nan=True)
        ref = seasonal_ats_slope(t, y, c, seas, var_s=0.0, compute_intercept=False)["beta"]
        assert np.isclose(censored_sen_slope(t, y, c, seas), ref, rtol=1e-12, equal_nan=True)
        z = 10 ** y
        ref = np.median(_sens_estimator_censored(z, t, np.where(c, "lt", "not"), lt_mult=0.5, method="lwp"))
        assert np.isclose(censored_sen_slope(t, z, c, None, "lwp", log10=False), ref, rtol=1e-12)
        none = np.zeros(n, bool)
        assert np.isclose(censored_sen_slope(t, y, none), sen_slope(t, y))
        assert np.isclose(censored_sen_slope(t, y, none, seas, "lwp"), sen_slope(t, y, seas))


def test_site_report_censored_sen_slopes():
    import fgta_wq as fw
    t, y = _series(n_years=8, beta=1.0, seed=3)
    t, idx = np.unique(np.rint(t).astype(int), return_index=True)
    y = y[idx]
    dl = np.quantile(y, 0.2)
    cens = y < dl
    y = np.where(cens, dl, y)
    rep = fw.site_report(t, y, censored=cens, B=49, steps=False, flow_normalised=False, memory=False, washout=False,
                         rng=1)
    assert set(rep.sen_slopes) == {"sen", "seasonal_sen", "ats", "seasonal_ats"}
    assert "Akritas-Theil-Sen slope" in rep.summary()
    assert np.isfinite(rep.row()["ats_slope"])


def test_interval_agrees_with_p_at_every_level_including_the_boundary():
    # A SignalTest whose p-value lands exactly on 1 - level: the interval must then just include 0 (p <= alpha
    # rejects, so 0 must be excluded only when p <= alpha). Checks the rank rule for levels whose 1 - level is not
    # exact in floating point (1 - 0.9 = 0.09999999999999998).
    from fgta_wq.trend import SignalTest
    B = 199
    tn = np.linspace(0.01, 4.0, B)                          # |t*| values, all distinct
    for level in (0.67, 0.8, 0.9, 0.95, 0.99):
        alpha = 1 - level
        for k in range(0, 60):                              # #{|t*| >= |t|} = k
            if k >= B:
                break
            a = np.sort(tn)[::-1]
            t_obs = a[k] - 1e-9 if k < B else 0.0           # just below the (k+1)-th largest: k+1 replicates >= it
            p = (1 + np.sum(tn >= t_obs)) / (B + 1)
            r = SignalTest(estimate=t_obs, se=1.0, t=t_obs, p_boot=p, p_plugin=np.nan, ci95=(0, 0), p_increase=0.5,
                           p_direction=0.5, category="", fit_h1=None, fit_h0=None, B=B, t_null=tn, se_null=np.ones(B))
            try:
                lo, hi = r.ci(level)
            except ValueError:
                continue
            assert (p <= alpha + 1e-12) == (lo > 0 or hi < 0), (level, k, p)


def test_pooled_interval_any_level():
    from fgta_wq.regional import PooledEstimate
    tn = np.random.default_rng(0).standard_normal(499)
    e = PooledEstimate("common", 0.3, 0.1, 0.01, (np.nan, np.nan), 0.9, t_null=tn)
    lo95, hi95 = e.ci(0.95)
    lo90, hi90 = e.ci(0.90)
    assert lo95 < lo90 < 0.3 < hi90 < hi95
    n = PooledEstimate("naive", 0.3, 0.1, 0.01, (0.3 - 0.196, 0.3 + 0.196), 0.9)
    assert np.allclose(n.ci(0.95), (0.3 - 1.959964 * 0.1, 0.3 + 1.959964 * 0.1))


def test_band_levels():
    from fgta_wq.bands import DecompositionBands, PROBS
    d = np.arange(5)
    q = np.tile(np.array(PROBS)[:, None], (1, 5))
    b = DecompositionBands(day=d, probs=PROBS, bands={"x": q}, mean={}, coef={}, annual=None, fit=None, n_draws=3,
                           theta_draws=None)
    assert np.allclose(b.band("x", 0.9)[0], 0.05) and np.allclose(b.band("x", 0.95)[1], 0.975)
    with pytest.raises(ValueError, match="keep_draws"):
        b.band("x", 0.8)
    b.draws = {"x": np.tile(np.linspace(0, 1, 101), (5, 1))}
    lo, hi = b.band("x", 0.8)
    assert np.allclose(lo, 0.1) and np.allclose(hi, 0.9)


def test_flow_memory_detection_follows_alpha():
    from fgta_wq.memory import FlowMemory
    fm = FlowMemory(taus=np.ones(1), profile=np.zeros(1), gain=3.0, p_value=0.08, tau=10.0, tau_ci=(5, 20),
                    ci_open=(False, False), coef=0.1, coef_se=0.05, log10=True)
    assert not fm.detected
    fm.alpha = 0.10
    assert fm.detected


def test_change_table_by_name():
    from fgta_wq.changes import ChangeTable
    ct = ChangeTable(["a", "b"], ["ra", "rb"])
    assert ct["b"] == "rb"


def test_direction_confidence_is_sign_symmetric():
    """The same evidence for a rise and a fall gives the same confidence in direction."""
    from fgta_wq.trend import _p_increase
    tb = np.random.default_rng(3).standard_normal(199)
    tb = np.concatenate([tb, -tb])                  # a symmetric null
    for t in (0.0, 0.7, 2.5, 50.0):
        assert np.isclose(_p_increase(tb, t), 1.0 - _p_increase(tb, -t))
    assert _p_increase(tb, 50.0) == 1.0 - 0.5 / (tb.size + 1)


def test_fixcheck_fall_uses_the_test_rank_rule():
    """smallest_fall's critical value is SignalTest.critical's, and its power rank is SignalTest.mdt's."""
    pytest.importorskip("pandas")
    from fgta_wq import fixcheck
    from fgta_wq.trend import _critical
    rng = np.random.default_rng(5)
    t_b = np.arange(96) * 30.4
    y_b = 0.1 * rng.standard_normal(96)
    t_a = t_b[-1] + 30.4 * np.arange(1, 49)
    f = fixcheck.smallest_fall(t_b, y_b, t_a, B=99, seed=2)
    assert np.isfinite(f) and f > 0
    tb = rng.standard_normal(99)
    a = np.sort(np.abs(tb))[::-1]
    assert _critical(tb, 0.05) == a[4]              # (1 + 4) / 100 <= 0.05 < (1 + 5) / 100


# ----------------------------------------------------------------------------- two-site comparison
def _site(beta, seed, years=15, b=0.3, nug=0.25):
    rng = np.random.default_rng(seed)
    nd = int((years + 3) * 365.25)
    lq = simulate_daily(0.9, nd, rng)
    lq = (lq - lq.mean()) / lq.std()
    t = np.unique(np.rint(1100 + np.arange(years * 12) * 30.44 + rng.uniform(-8, 8, years * 12)).astype(int))
    x = simulate_daily(beta, nd, rng)[t]
    y = 0.3 * np.sin(2 * np.pi * t / 365.25) + b * lq[t] / np.log(10) + x / x.std() * np.sqrt(1 - nug) \
        + np.sqrt(nug) * rng.standard_normal(t.size)
    return dict(t_days=t.astype(float), y=y, q_day=np.arange(nd), q=np.exp(lq))


def test_failed_persistence_test_still_reproducible_for_validation():
    from fgta_wq.compare import _design, _persistence_difference
    a, b = _site(0.2, 2, years=25, b=0.0), _site(1.6, 3, years=25, b=0.6)
    engs = []
    for s in (a, b):
        t, X0, xc = _design(s, True)
        engs.append(FractalEngine(t, np.asarray(s["y"], float), X0, xc[:, None]))
    pr = _persistence_difference(engs[0], engs[1], B=49, rng=1)
    assert pr.delta < 0 and pr.delta_ci[0] <= pr.delta <= pr.delta_ci[1]


def test_haar_variance_matches_simulation():
    from fgta_wq.compare import _haar_var
    from fgta_wq.covariance import acf_row, simulate_daily
    rng, L = np.random.default_rng(4), 365
    x = np.array([simulate_daily(1.0, 2 * L, rng) for _ in range(1500)])
    v = np.var(x[:, :L].mean(axis=1) - x[:, L:].mean(axis=1))
    assert abs(v / _haar_var(acf_row(1.0), L) - 1) < 0.15


def test_failed_wander_test_still_reproducible_for_validation():
    from fgta_wq.compare import _design, _wander_difference
    a, b = _site(1.0, 4, years=20), _site(1.0, 5, years=20)
    engs = []
    for s in (a, b):
        t, X0, xc = _design(s, True)
        engs.append(FractalEngine(t, np.asarray(s["y"], float), X0, xc[:, None]))
    w = _wander_difference(engs[0], engs[1], B=49, rng=1, alpha=0.1)
    assert w.wander[0] > 0 and 0 < w.p_value <= 1 and w.ratio_ci[0] < w.ratio_ci[1]
    assert np.allclose(w.interval(0.9), w.ratio_ci)


def test_common_period_cuts_both_records_and_needs_ten_years():
    from fgta_wq.compare import _common_period
    a, b = _site(1.0, 6, years=20), _site(1.0, 7, years=20)
    b = dict(b, t_days=b["t_days"] + 365.25 * 8)
    ca, cb = _common_period(a, b)
    lo, hi = max(a["t_days"].min(), b["t_days"].min()), min(a["t_days"].max(), b["t_days"].max())
    assert ca["t_days"].min() >= lo and cb["t_days"].max() <= hi and ca["y"].size == ca["t_days"].size
    with pytest.raises(ValueError):
        _common_period(a, dict(b, t_days=b["t_days"] + 365.25 * 5))


def test_compare_sites_shows_trends_side_by_side():
    from fgta_wq.compare import compare_sites
    a, b = _site(1.0, 8, years=20), _site(1.0, 9, years=20)
    r = compare_sites(a, b, B=49, rng=0, memory=False, trend_model="measured", alpha=0.1)
    assert r.trend.model == "measured" and r.trend.level == 0.9
    assert np.allclose(r.trend.interval(0.9), r.trend.trend_ci)
    assert "Not tested for a difference" in r.trend.statement()


def test_failed_trend_test_still_reproducible_for_validation():
    from fgta_wq.compare import _trend_difference, _trend_engine
    a, b = _site(1.0, 10, years=20), _site(1.0, 11, years=20)
    r = _trend_difference(_trend_engine(a, "flow"), _trend_engine(b, "flow"), B=49, rng=1, alpha=0.1)
    assert r.delta_ci[0] <= r.delta <= r.delta_ci[1] and np.allclose(r.interval(0.9), r.delta_ci)


def test_common_design_uses_shared_years_and_coarsest_grid():
    from fgta_wq.compare import _common_design
    yr = 365.25
    monthly = np.round((np.arange(240) + 0.5) * yr / 12)                 # 20 years, one sample a month
    quarterly = np.round(10 * yr + (np.arange(40) + 0.5) * yr / 4)       # the last 10 years, one a quarter
    daily = np.arange(int(10 * yr) + 1, int(20 * yr))
    cd = _common_design({"m": monthly, "q": quarterly, "d": daily})
    assert cd.years == tuple(range(10, 20)) and cd.per_year == 4
    assert cd.site_per_year == {"m": 12, "q": 4, "d": 24}
    assert all(cd.keep[s].size == 40 for s in "mqd")
    mid = (np.arange(40) + 0.5) * yr / 4 + 10 * yr                     # kept samples are nearest each cell's middle
    assert np.all(np.abs(daily[cd.keep["d"]] - mid) <= 0.5 + 1e-9)
    with pytest.raises(ValueError, match="share 9 sampled calendar years"):
        _common_design({"m": monthly, "q": quarterly[quarterly < 19 * yr]})


def test_failed_group_test_matches_welch_and_permutes_sites():
    from scipy import stats
    from fgta_wq.compare import _group_difference
    rng = np.random.default_rng(5)
    x, y = rng.normal(1.0, 0.3, 5), rng.normal(1.3, 0.3, 5)
    vals = {f"s{i}": v for i, v in enumerate(np.r_[x, y])}
    grp = {f"s{i}": ("A" if i < 5 else "B") for i in range(10)}
    r = _group_difference(vals, grp)
    assert r.exact and r.n_perm == 252
    assert np.isclose(r.t, stats.ttest_ind(x, y, equal_var=False).statistic)
    assert r.delta_ci[0] <= r.delta <= r.delta_ci[1]
    two = _group_difference({"v1": vals, "v2": dict(vals)}, grp)
    assert np.isclose(two.t, 2 * r.t) and np.isclose(two.p_value, r.p_value)


def test_shift_profile_matches_brute_force():
    from fgta_wq.compare import _shift_profile
    rng = np.random.default_rng(3)
    pa, pb = rng.normal(size=7), rng.normal(size=7)
    ks, prof = _shift_profile(pa, pb)
    for k, v in zip(ks, prof):
        brute = max(pa[i + k] + pb[i] for i in range(7) if 0 <= i + k < 7)
        assert np.isclose(v, brute)


def test_compare_sites_identical_sites_show_no_difference():
    from fgta_wq.compare import compare_sites
    a = _site(1.0, 1)
    r = compare_sites(a, dict(a), B=49, rng=0, memory=False)
    assert r.persistence.beta[0] == r.persistence.beta[1] and r.persistence.beta_ci[0] == r.persistence.beta_ci[1]
    assert "Not tested for a difference" in r.persistence.statement()
    assert r.flow.delta == pytest.approx(0.0, abs=1e-12) and r.flow.p_value == 1.0
    assert "No difference" in r.statement()


def test_compare_sites_detects_clear_differences_and_interval_agrees_with_test():
    from fgta_wq.compare import compare_sites
    a, b = _site(0.2, 2, years=25, b=0.0), _site(1.6, 3, years=25, b=0.6)
    r = compare_sites(a, b, B=99, rng=1, memory=False)
    fl = r.flow
    assert not hasattr(r.persistence, "p_value")                    # beta is shown side by side, not tested
    assert fl.p_value <= 0.05 and fl.delta < 0 and fl.delta_ci[1] < 0
    assert abs(fl.elasticity[1] - 0.6) < 0.25 and abs(fl.elasticity[0]) < 0.25


def test_compare_sites_memory_not_tested_without_stores():
    from fgta_wq.compare import compare_sites
    r = compare_sites(_site(1.0, 4), _site(1.0, 5), B=19, B_memory=19, rng=2)
    assert r.memory is not None
    if not all(m.detected for m in r.memory.memory):
        assert not r.memory.tested and np.isnan(r.memory.p_value)
        assert "not compared" in r.memory.statement()


def test_compare_sites_measured_design_without_flow():
    from fgta_wq.compare import compare_sites
    a, b = _site(1.0, 6), _site(1.0, 7)
    for s in (a, b):
        s.pop("q"); s.pop("q_day")
    r = compare_sites(a, b, B=19, rng=3)
    assert r.flow is None and r.memory is None and r.persistence.design == "measured"


def _twenty_rivers(seed=5, years=12):
    from fgta_wq.covariance import simulate_daily
    out, nd = {}, int(years * 365.25)
    for j in range(20):
        r = np.random.default_rng([seed, j])
        t = np.unique(np.clip(np.arange(years * 12) * 30.4375 + 14 + r.integers(-5, 6, years * 12), 0, nd - 1).astype(int))
        x = simulate_daily(1.0, nd, r)
        out[f"r{j}"] = (t.astype(float), 0.15 * (x / x.std())[t] + 0.05 * r.standard_normal(t.size))
    return out


def test_step_against_rivers_is_the_validated_method():
    """Same p, change and phi as the study's own code (validation/simulation/comparison_rivers.py); a shared step
    changes nothing; a large step at the river alone is found."""
    import importlib.util
    import pathlib
    import sys

    import fgta_wq as fw
    sim = pathlib.Path(__file__).resolve().parents[1] / "validation" / "simulation"
    sys.path.insert(0, str(sim))
    try:
        spec = importlib.util.spec_from_file_location("comparison_rivers", sim / "comparison_rivers.py")
        cr = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cr)
    finally:
        sys.path.remove(str(sim))
    R, t0 = _twenty_rivers(), 2200
    river, others = R.pop("r0"), R
    a = fw.step_against_rivers(river, others, t0, B=39, rng=1)
    assert np.isclose(a.p, float(cr.p_perm(a.steps, a.sds)))
    _, d, _, phi = cr.compare(a.steps, a.sds)
    assert np.isclose(a.change, d) and np.isclose(a.phi, phi)
    rng = np.random.default_rng(1)
    row = cr.step_change(river[0], river[1], cr.design(river[0]), t0, rng, B_test=39)
    assert np.isclose(row["b"], a.steps[0]) and np.isclose(row["s"], a.sds[0]) and np.isclose(row["p0"], a.own_test.p_boot)

    def add(rec, d):
        return rec[0], rec[1] + d * (rec[0] >= t0)
    shared = fw.step_against_rivers(add(river, -0.3), {k: add(v, -0.3) for k, v in others.items()}, t0, B=39, rng=1)
    assert np.isclose(shared.p, a.p) and np.isclose(shared.change, a.change)
    found = fw.step_against_rivers(add(river, -1.0), others, t0, B=39, rng=1)
    assert np.isclose(found.change, a.change - 1.0) and np.isclose(found.p, 1 / 20)
    assert "changed more than comparable rivers did" in found.summary() and "level 0.05" in found.summary()


def test_step_against_rivers_refuses_too_few_or_unusable_rivers():
    import fgta_wq as fw
    R, t0 = _twenty_rivers(), 2200
    river, others = R.pop("r0"), R
    few = dict(list(others.items())[:9])
    with pytest.raises(ValueError, match="at least 19"):
        fw.step_against_rivers(river, few, t0)
    with pytest.raises(ValueError, match="level 0.05 needs 19"):
        fw.step_against_rivers(river, few, t0, min_rivers=5)
    with pytest.raises(ValueError, match="level 0.01 needs 99"):
        fw.step_against_rivers(river, others, t0, alpha=0.01)
    ok = fw.step_against_rivers(river, few, t0, min_rivers=9, alpha=0.1, B=19, rng=1)
    assert "level 0.1" in ok.summary() and len(ok.names) == 10
    t, y = others["r3"]
    with pytest.raises(ValueError, match="r3"):
        fw.step_against_rivers(river, {**others, "r3": (t[t < t0 + 300], y[t < t0 + 300])}, t0)


def test_bend_test_finds_both_slopes_and_checks_its_date():
    from fgta_wq import bend_test
    rng = np.random.default_rng(5)
    t = np.round(np.arange(240) * 30.4375)
    t0 = 3650.0
    yr = (t - t0) / 365.25
    X0 = np.column_stack([np.ones(t.size), harmonics(t, 2)])
    e = 0.1 * rng.standard_normal(t.size)
    r = bend_test(t, e - 0.08 * np.minimum(yr, 0) + 0.02 * np.maximum(yr, 0), X0, t0, B=99, rng=1)
    assert r.bend.p_boot <= 0.05 and abs(r.bend.estimate - 0.10) < 0.02
    assert abs(r.recent.estimate - 0.02) < 0.015
    # adding a level, a straight trend or a bend at t0 shifts the estimates and changes nothing else
    q = bend_test(t, e + 3 - 0.01 * yr + 0.05 * np.maximum(yr, 0), X0, t0, B=99, rng=1)
    p = bend_test(t, e, X0, t0, B=99, rng=1)
    assert np.isclose(q.bend.estimate - p.bend.estimate, 0.05) and np.isclose(q.recent.estimate - p.recent.estimate, 0.04)
    assert np.isclose(q.bend.ci(0.8)[1] - q.bend.ci(0.8)[0], p.bend.ci(0.8)[1] - p.bend.ci(0.8)[0])
    assert "80% CI" in r.summary(level=0.8) and "does not forecast" in r.summary()
    with pytest.raises(ValueError):
        bend_test(t, e, X0, t[-1] + 10, B=19)
    with pytest.raises(ValueError):
        bend_test(t, e, np.column_stack([X0, yr]), t0, B=19)
    with pytest.warns(UserWarning, match="validated"):
        bend_test(t, e, X0, t[20], B=19, rng=0)
    bend_test(t, e, X0, t[40], B=19, rng=0, min_share=0.1)
