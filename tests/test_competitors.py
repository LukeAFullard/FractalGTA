"""Unit verification tests for Stage 1 benchmark competitors (Oracle GLS, A2 REML, MK, fGn-GLS)."""

from __future__ import annotations

import numpy as np

from benchmarks.competitors import (
    fit_hamed_rao_mk,
    fit_lennartz_bunde_dfa2,
    fit_oracle_gls,
    fit_reml_regime_selection,
    fit_seasonal_mann_kendall,
    fit_self_normalized_wilcoxon,
    fit_stationary_fgn_gls,
)
from benchmarks.generators import exact_fgn_fbm_ou_cov, make_core_masks


def test_competitors_run_cleanly_on_valid_domains() -> None:
    rng = np.random.default_rng(404)
    t = make_core_masks()["regular_monthly"][:80]
    s = (t - t.mean()) / 365.25

    # Generate stationary beta=0.4 exact fGn + strong positive ramp
    C, _ = exact_fgn_fbm_ou_cov(t, beta=0.4)
    L = np.linalg.cholesky(C)
    y = 1.5 * s + L @ rng.normal(size=t.size)

    # 1. Oracle GLS
    res_o = fit_oracle_gls(t, y, s, cov_true=C, harmonics=1)
    assert res_o["ci_95_low"] < res_o["theta_hat"] < res_o["ci_95_high"]
    assert res_o["p_value"] < 0.05

    # 2. A2 REML Regime Selection
    res_r = fit_reml_regime_selection(t, y, s, harmonics=1)
    assert res_r["regime"] in ("beta_lt_1", "beta_eq_1", "beta_gt_1")
    assert float(res_r["ci_95_low"]) < float(res_r["theta_hat"]) < float(res_r["ci_95_high"])

    # 3. Seasonal Mann-Kendall & Hamed-Rao MK
    res_smk = fit_seasonal_mann_kendall(t, y)
    res_hr = fit_hamed_rao_mk(t, y, harmonics=1)
    assert res_smk["p_value"] < 0.05 and res_smk["z_stat"] > 0.0
    assert res_hr["p_value"] < 0.05 and res_hr["z_stat"] > 0.0

    # 4. Stationary fGn-GLS
    res_fgn = fit_stationary_fgn_gls(t, y, s, harmonics=1)
    assert 0.02 <= res_fgn["beta_hat"] <= 0.98
    assert res_fgn["p_value"] < 0.05

    # 5. Lennartz & Bunde (2011) DFA2 & Betken (2016) Self-Normalized Wilcoxon
    res_dfa = fit_lennartz_bunde_dfa2(t, y, harmonics=1, n_surrogates=99, rng=rng)
    assert 0.02 <= res_dfa["beta_hat"] <= 1.98
    assert res_dfa["p_value"] < 0.05

    y_step = 4.0 * (t >= t[40]).astype(np.float64) + L @ rng.normal(size=t.size)
    res_snw = fit_self_normalized_wilcoxon(t, y_step, harmonics=1, n_surrogates=99, rng=rng)
    assert res_snw["p_value"] < 0.05


def test_stage1_mc_runner_smoke() -> None:
    from benchmarks.run_stage1_mc import evaluate_cell_cpu, summarize_stage1_gates

    t = make_core_masks()["regular_monthly"][:60]
    cell = evaluate_cell_cpu(
        "regular_monthly", t, dgp="dgp2_fgn_fbm_ou", beta=0.5, n_reps=2,
        run_fgta_mode_a=True, run_competitors=True,
    )
    assert "fgta_mode_a" in cell["methods"]
    assert "oracle_gls" in cell["methods"]
    assert "reml_regime_selection" in cell["methods"]
    assert "stationary_fgn_gls" in cell["methods"]
    assert "seasonal_mk" in cell["methods"]
    assert "lennartz_bunde_dfa2" in cell["methods"]
    summ = summarize_stage1_gates({cell["key"]: cell})
    assert summ["n_interior_cells"] == 1

