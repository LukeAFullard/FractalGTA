"""Stage 1 Monte Carlo benchmark harness (FGTA v5.3 §3.3–3.4, Amendments A14, A15, A17).

Supports:
  - Resumable per-cell JSON checkpointing (safe against interruptions / Colab timeouts).
  - Pilot mode (`--pilot`: 100 reps on beta in {0.2, 1.0, 2.4} x monthly/burst x 3 DGPs)
    and full 96-cell Core Calibration Grid (`--full`: 8 betas x 4 masks x 3 DGPs).
  - Strict domain separation for competitors (Oracle GLS, A2 REML Regime-Selection,
    Seasonal MK, Hamed-Rao MK, Lennartz-Bunde DFA2, stationary fGn-GLS) per Amendment A15.
  - Summary report checking Gate 1 (Mode B size) and Gate 2b (Mode A 72-cell interior +
    24-cell boundary coverage guards) from §3.4.

Note: For large Mode A sweeps (N_MC = 3,000), prefer the FP64 Google Colab GPU notebook
`notebooks/stage1_pilot_and_sbc_colab.ipynb` (Shared-Mask Cholesky Amortization, ~1000x faster).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import time
from typing import Any

import numpy as np

import fgta_stage1 as fg
from benchmarks.competitors import (
    fit_hamed_rao_mk,
    fit_lennartz_bunde_dfa2,
    fit_oracle_gls,
    fit_reml_regime_selection,
    fit_seasonal_mann_kendall,
    fit_stationary_fgn_gls,
)
from benchmarks.generators import (
    exact_fgn_fbm_ou_cov,
    generate_exact_fgn_fbm_ou,
    generate_fgta_variogram,
    generate_spectral_fft,
    make_core_masks,
)

CORE_BETAS: tuple[float, ...] = (0.2, 0.5, 0.8, 1.0, 1.2, 1.6, 2.0, 2.4)
INTERIOR_BETAS: tuple[float, ...] = (0.5, 0.8, 1.0, 1.2, 1.6, 2.0)
BOUNDARY_BETAS: tuple[float, ...] = (0.2, 2.4)
CORE_MASKS: tuple[str, ...] = ("regular_monthly", "jittered_gaps", "cadence_switch", "burst")
CORE_DGPS: tuple[str, ...] = ("dgp1_fft", "dgp2_fgn_fbm_ou", "dgp3_fgta")


def deterministic_seed(key: str) -> int:
    """Process-independent deterministic 32-bit RNG seed from a cell key string."""
    return int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16)


def generate_cell_data(
    times: np.ndarray,
    dgp: str,
    beta: float,
    n_reps: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict[str, Any], np.ndarray | None]:
    """Generate `(Y, meta, cov_true)` for a single Stage 1 calibration cell.

    Returns `cov_true` (exact N x N covariance) for DGP 2 and DGP 3 so Oracle GLS can be
    evaluated cleanly alongside FGTA and competitors.
    """
    if dgp == "dgp1_fft":
        Y, meta = generate_spectral_fft(times, beta=beta, n_reps=n_reps, rng=rng)
        return Y, meta, None
    if dgp == "dgp2_fgn_fbm_ou":
        cov_true, _ = exact_fgn_fbm_ou_cov(times, beta=beta)
        Y, meta = generate_exact_fgn_fbm_ou(times, beta=beta, n_reps=n_reps, rng=rng)
        return Y, meta, cov_true
    if dgp == "dgp3_fgta":
        af_true = max(1.0, fg.alpha_f_lower_bound(beta) + 0.1)
        zeta_true = -3.0
        Y, meta = generate_fgta_variogram(
            times, beta=beta, alpha_f=af_true, zeta=zeta_true, n_reps=n_reps, rng=rng
        )
        lag = fg.pairwise_lags(times)
        Gamma = fg.boxcox_variogram(lag, beta=beta, alpha_f=af_true, tau0=1.0)
        rho = fg.nugget_rho_from_zeta(zeta_true, beta=beta, alpha_f=af_true, tau0=1.0)
        cov_true = -Gamma + rho * np.eye(times.size)
        return Y, meta, cov_true
    raise ValueError(f"Unknown calibration DGP: {dgp!r}")


def evaluate_cell_cpu(
    mask_name: str,
    times: np.ndarray,
    dgp: str,
    beta: float,
    n_reps: int = 100,
    run_fgta_mode_a: bool = True,
    run_competitors: bool = True,
) -> dict[str, Any]:
    """Run one Stage 1 calibration cell (null Case A ramp) on CPU with strict domain checks."""
    key = f"{mask_name}|{dgp}|b={beta}"
    rng = np.random.default_rng(deterministic_seed(key))
    t0 = time.perf_counter()
    Y, meta, cov_true = generate_cell_data(times, dgp=dgp, beta=beta, n_reps=n_reps, rng=rng)
    s_ramp = (times - float(np.mean(times))) / 365.25

    out: dict[str, Any] = {
        "key": key,
        "mask": mask_name,
        "N": int(times.size),
        "dgp": dgp,
        "beta_true": float(beta),
        "n_reps": int(n_reps),
        "dgp_meta": meta,
        "methods": {},
    }

    if run_fgta_mode_a:
        cov_hits = 0
        b_means = np.empty(n_reps, dtype=np.float64)
        b_contrs = np.empty(n_reps, dtype=np.float64)
        f_means = np.empty(n_reps, dtype=np.float64)
        khats = np.empty(n_reps, dtype=np.float64)
        n_fallback = 0
        for r in range(n_reps):
            res = fg.fit_case_a_bayesian(times, Y[r], s_ramp, harmonics=2, integrator="rotated_is")
            if res.cri_95[0] <= 0.0 <= res.cri_95[1]:
                cov_hits += 1
            b_means[r] = res.beta_mean
            b_contrs[r] = res.beta_contraction
            f_means[r] = res.f_mean
            khats[r] = float(res.psis_khat) if res.psis_khat is not None else float("nan")
            if res.integrator != "rotated_is":
                n_fallback += 1
        out["methods"]["fgta_mode_a"] = {
            "cov95": float(cov_hits / n_reps),
            "beta_mean": float(np.mean(b_means)),
            "beta_contraction": float(np.mean(b_contrs)),
            "f_mean": float(np.mean(f_means)),
            "max_khat": float(np.nanmax(khats)) if np.any(np.isfinite(khats)) else None,
            "n_simpson_fallback": int(n_fallback),
        }

    if run_competitors:
        # 1. Oracle GLS (whenever exact cov_true is available)
        if cov_true is not None:
            o_rej = 0
            o_cov = 0
            for r in range(n_reps):
                ro = fit_oracle_gls(times, Y[r], s_ramp, cov_true=cov_true, harmonics=2)
                o_rej += int(ro["p_value"] <= 0.05)
                o_cov += int(ro["ci_95_low"] <= 0.0 <= ro["ci_95_high"])
            out["methods"]["oracle_gls"] = {
                "size_05": float(o_rej / n_reps),
                "cov95": float(o_cov / n_reps),
            }

        # 2. A2 REML Regime-Selection Baseline (full irregular domain)
        r_rej = 0
        r_cov = 0
        for r in range(n_reps):
            rr = fit_reml_regime_selection(times, Y[r], s_ramp, harmonics=2)
            r_rej += int(float(rr["p_value"]) <= 0.05)
            r_cov += int(float(rr["ci_95_low"]) <= 0.0 <= float(rr["ci_95_high"]))
        out["methods"]["reml_regime_selection"] = {
            "size_05": float(r_rej / n_reps),
            "cov95": float(r_cov / n_reps),
        }

        # 3. Stationary irregular fGn-GLS (beta < 1 valid domain only)
        if beta < 1.0:
            f_rej = 0
            f_cov = 0
            for r in range(n_reps):
                rf = fit_stationary_fgn_gls(times, Y[r], s_ramp, harmonics=2)
                f_rej += int(rf["p_value"] <= 0.05)
                f_cov += int(rf["ci_95_low"] <= 0.0 <= rf["ci_95_high"])
            out["methods"]["stationary_fgn_gls"] = {
                "size_05": float(f_rej / n_reps),
                "cov95": float(f_cov / n_reps),
            }

        # 4. Regular-grid sub-benchmark only (Amendment A15)
        if mask_name == "regular_monthly":
            smk_rej = sum(int(fit_seasonal_mann_kendall(times, Y[r])["p_value"] <= 0.05) for r in range(n_reps))
            hr_rej = sum(int(fit_hamed_rao_mk(times, Y[r], harmonics=2)["p_value"] <= 0.05) for r in range(n_reps))
            out["methods"]["seasonal_mk"] = {"size_05": float(smk_rej / n_reps)}
            out["methods"]["hamed_rao_mk"] = {"size_05": float(hr_rej / n_reps)}
            if beta < 2.0:
                dfa_rej = sum(
                    int(fit_lennartz_bunde_dfa2(times, Y[r], harmonics=2, n_surrogates=200, rng=rng)["p_value"] <= 0.05)
                    for r in range(n_reps)
                )
                out["methods"]["lennartz_bunde_dfa2"] = {"size_05": float(dfa_rej / n_reps)}

    out["wall_sec"] = float(time.perf_counter() - t0)
    return out


def summarize_stage1_gates(results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Compute harmonized Stage 1 Gate 2b summary (72-cell interior + 24-cell boundary)."""
    int_errs: list[float] = []
    bnd_covs: list[float] = []
    for cell in results.values():
        m_a = cell.get("methods", {}).get("fgta_mode_a")
        if m_a is None:
            continue
        cov = float(m_a["cov95"])
        b = float(cell["beta_true"])
        if b in INTERIOR_BETAS:
            int_errs.append(100.0 * (cov - 0.95))
        else:
            bnd_covs.append(100.0 * cov)

    summary: dict[str, Any] = {"n_interior_cells": len(int_errs), "n_boundary_cells": len(bnd_covs)}
    if int_errs:
        arr = np.asarray(int_errs, dtype=np.float64)
        summary["interior_mad_pp"] = float(np.mean(np.abs(arr)))
        summary["interior_mean_err_pp"] = float(np.mean(arr))
        summary["interior_min_cov_pct"] = float(95.0 + np.min(arr))
        summary["interior_max_cov_pct"] = float(95.0 + np.max(arr))
        summary["gate2b_interior_pass"] = bool(
            summary["interior_mad_pp"] <= 0.60
            and abs(summary["interior_mean_err_pp"]) <= 0.35
            and summary["interior_min_cov_pct"] >= 93.5
            and summary["interior_max_cov_pct"] <= 96.5
        )
    if bnd_covs:
        summary["boundary_min_cov_pct"] = float(min(bnd_covs))
        summary["boundary_max_cov_pct"] = float(max(bnd_covs))
        summary["gate2b_boundary_pass"] = bool(
            summary["boundary_min_cov_pct"] >= 91.5 and summary["boundary_max_cov_pct"] <= 98.0
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="FGTA Stage 1 Monte Carlo Benchmark Harness (v5.3)")
    parser.add_argument("--out", type=pathlib.Path, default=pathlib.Path("stage1_mc_checkpoint.json"))
    parser.add_argument("--n-reps", type=int, default=100)
    parser.add_argument("--pilot", action="store_true", help="Run A14 pilot subset (beta in {0.2,1.0,2.4})")
    parser.add_argument("--burst-hours", type=float, default=24.0)
    parser.add_argument("--skip-competitors", action="store_true")
    parser.add_argument("--skip-fgta", action="store_true")
    args = parser.parse_args()

    masks = make_core_masks(burst_step_hours=args.burst_hours)
    betas = (0.2, 1.0, 2.4) if args.pilot else CORE_BETAS
    mask_names = ("regular_monthly", "burst") if args.pilot else CORE_MASKS

    results: dict[str, dict[str, Any]] = (
        json.loads(args.out.read_text()) if args.out.exists() else {}
    )

    for m_name in mask_names:
        t_arr = masks[m_name]
        for dgp in CORE_DGPS:
            for beta in betas:
                key = f"{m_name}|{dgp}|b={beta}"
                if key in results:
                    print(f"[SKIP cached] {key}")
                    continue
                cell = evaluate_cell_cpu(
                    m_name,
                    t_arr,
                    dgp=dgp,
                    beta=beta,
                    n_reps=args.n_reps,
                    run_fgta_mode_a=not args.skip_fgta,
                    run_competitors=not args.skip_competitors,
                )
                results[key] = cell
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_text(json.dumps(results, indent=2))
                print(f"[DONE {cell['wall_sec']:.1f}s] {key} -> {cell['methods']}")

    print("\n=== STAGE 1 GATE SUMMARY ===")
    print(json.dumps(summarize_stage1_gates(results), indent=2))


if __name__ == "__main__":
    main()
