"""Simulation benchmark comparing REML-Bochner GP, MAD-Haar, M^2NuFFT, and Regularized SF."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import csv
from dataclasses import dataclass
import json
from multiprocessing import Pool
from pathlib import Path
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fgta_scaling import (
    DAYS_PER_YEAR,
    F_REF_DAY,
    compute_empirical_sf,
    compute_irregular_multitaper_psd,
    compute_mad_haar_curve,
    estimate_mad_haar,
    estimate_multitaper_nufft,
    estimate_regularized_sf,
    estimate_reml_bochner_gp,
    eval_psd,
    make_irregular_mask,
    ols_residuals,
    simulate_continuous_psd,
)

DEFAULT_OUTPUT_DIR = Path(
    os.environ.get(
        "FGTA_SCALING_OUTPUT_DIR",
        str(Path(__file__).resolve().parents[1] / "outputs" / "scaling_benchmark"),
    )
)
ARTIFACT_DIR = DEFAULT_OUTPUT_DIR
SCRATCH_DIR = ARTIFACT_DIR / "scratch"

METHODS = ["reml_bochner_gp", "mad_haar", "multitaper_nufft", "regularized_sf"]
METHOD_LABELS = {
    "reml_bochner_gp": "REML-Bochner GP",
    "reml_bochner_gp_t": "REML-Bochner GP (t)",
    "mad_haar": "MAD-Haar",
    "multitaper_nufft": "M²NuFFT",
    "regularized_sf": "Reg. SF Inv.",
}
METHOD_COLORS = {
    "reml_bochner_gp": "#1f77b4",
    "reml_bochner_gp_t": "#17becf",
    "mad_haar": "#ff7f0e",
    "multitaper_nufft": "#2ca02c",
    "regularized_sf": "#d62728",
}


@dataclass(frozen=True)
class RegimeSpec:
    name: str
    model: str
    beta1: float
    beta2: float | None = None
    f_break_yr: float | None = None
    nugget_30d_frac: float = 0.08
    outlier_frac: float = 0.0
    outlier_scale_sd: float = 4.0


CORE_REGIMES = [
    RegimeSpec("single_b10", "single", 1.0),
    RegimeSpec("convex_04_18", "convex", 0.4, 1.8, 1.0 / 1.5),
    RegimeSpec("concave_18_05", "concave", 1.8, 0.5, 1.0 / 1.5),
]
CORE_MASKS = ["short_4yr", "med_10yr_gapped", "cadence_switch_15yr", "long_30yr_jitter"]

EXTENDED_REGIMES = [
    RegimeSpec("single_b05", "single", 0.5),
    RegimeSpec("single_b16", "single", 1.6),
    RegimeSpec("single_b12_highnug", "single", 1.2, nugget_30d_frac=0.45),
    RegimeSpec("convex_08_22", "convex", 0.8, 2.2, 1.0 / 2.0),
    RegimeSpec("convex_underresolved", "convex", 0.3, 1.7, 1.0 / 6.0),
]
EXTENDED_MASKS = ["med_10yr_gapped", "long_30yr_jitter"]

OUTLIER_REGIMES = [
    RegimeSpec("outlier_single_b10", "single", 1.0, outlier_frac=0.03, outlier_scale_sd=4.0),
    RegimeSpec(
        "outlier_convex_04_18", "convex", 0.4, 1.8, 1.0 / 1.5, outlier_frac=0.03, outlier_scale_sd=4.0
    ),
]


def _run_one_task(task: tuple) -> list[dict]:
    cell_id, mask_kind, regime, rep, seed, run_student_t = task
    rng = np.random.default_rng(seed)
    t = make_irregular_mask(mask_kind, rng)
    sim = simulate_continuous_psd(
        t,
        model=regime.model,
        beta1=regime.beta1,
        rng=rng,
        beta2=regime.beta2,
        f_break_yr=regime.f_break_yr,
        nugget_30d_frac=regime.nugget_30d_frac,
        outlier_frac=regime.outlier_frac,
        outlier_scale_sd=regime.outlier_scale_sd,
    )
    y = sim["y"]
    span_yr = float((t[-1] - t[0]) / DAYS_PER_YEAR)

    estimators = [
        ("reml_bochner_gp", lambda: estimate_reml_bochner_gp(t, y)),
        ("mad_haar", lambda: estimate_mad_haar(t, y)),
        ("multitaper_nufft", lambda: estimate_multitaper_nufft(t, y)),
        ("regularized_sf", lambda: estimate_regularized_sf(t, y)),
    ]
    if run_student_t:
        estimators.append(
            ("reml_bochner_gp_t", lambda: estimate_reml_bochner_gp(t, y, robust_t_df=4.0))
        )

    rows = []
    for m_name, fn in estimators:
        res = fn()
        rows.append(
            {
                "cell_id": cell_id,
                "mask_kind": mask_kind,
                "regime": regime.name,
                "rep": rep,
                "n_obs": int(t.size),
                "span_yr": round(span_yr, 3),
                "true_model": regime.model,
                "true_beta1": regime.beta1,
                "true_beta2": regime.beta2 if regime.beta2 is not None else "",
                "true_f_break_yr": regime.f_break_yr if regime.f_break_yr is not None else "",
                "nugget_30d_frac": regime.nugget_30d_frac,
                "outlier_frac": regime.outlier_frac,
                "method": m_name,
                "selected_model": res.selected_model,
                "beta_single": res.beta_single,
                "beta_low": res.beta_low,
                "beta_high": res.beta_high,
                "f_break_yr": res.f_break_yr if res.f_break_yr is not None else "",
                "period_break_yr": res.period_break_yr if res.period_break_yr is not None else "",
                "kozlowski_ratio": res.kozlowski_ratio if res.kozlowski_ratio is not None else "",
                "break_resolvable": int(res.break_resolvable),
                "nugget_fraction": res.nugget_fraction if res.nugget_fraction is not None else "",
                "delta_evidence": res.delta_evidence,
                "runtime_sec": res.runtime_sec,
            }
        )
    return rows


def run_timing_sanity() -> None:
    """Verify single-series execution times at N=48, 100, 350 and check FBR on single_b10."""
    print("=== Timing Sanity Check ===")
    rng = np.random.default_rng(2026)
    for mk in ("short_4yr", "med_10yr_gapped", "long_30yr_jitter"):
        t = make_irregular_mask(mk, rng)
        y = simulate_continuous_psd(t, "convex", 0.4, rng, beta2=1.8, f_break_yr=0.67)["y"]
        r_gp = estimate_reml_bochner_gp(t, y)
        r_haar = estimate_mad_haar(t, y)
        r_mt = estimate_multitaper_nufft(t, y)
        r_sf = estimate_regularized_sf(t, y)
        print(
            f"  {mk:18s} (N={t.size:3d}): "
            f"GP={r_gp.runtime_sec:.3f}s (cond={r_gp.diagnostics['max_cond_pocon']:.1e}, nodes={r_gp.diagnostics['n_bochner_nodes']}) | "
            f"Haar={r_haar.runtime_sec:.3f}s | MT={r_mt.runtime_sec:.3f}s | SF={r_sf.runtime_sec:.3f}s"
        )


def summarize_rows(rows: list[dict]) -> dict:
    """Aggregate per-cell performance metrics."""
    grouped: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        grouped.setdefault((row["cell_id"], row["method"]), []).append(row)

    summary = {}
    for (cell_id, method), items in sorted(grouped.items()):
        n = len(items)
        t_mod = items[0]["true_model"]
        t_b1 = float(items[0]["true_beta1"])
        t_b2 = None if items[0]["true_beta2"] == "" else float(items[0]["true_beta2"])
        t_fb = None if items[0]["true_f_break_yr"] == "" else float(items[0]["true_f_break_yr"])

        sel = [it["selected_model"] for it in items]
        break_rate = float(np.mean([s != "single" for s in sel]))
        correct_topo_rate = float(np.mean([s == t_mod for s in sel]))
        resolvable_rate = float(np.mean([it["break_resolvable"] == 1 for it in items]))

        b_single = np.array([float(it["beta_single"]) for it in items])
        b_low = np.array([float(it["beta_low"]) for it in items])
        b_high = np.array([float(it["beta_high"]) for it in items])
        rt = np.array([float(it["runtime_sec"]) for it in items])

        rec = {
            "cell_id": cell_id,
            "mask_kind": items[0]["mask_kind"],
            "regime": items[0]["regime"],
            "method": method,
            "n_reps": n,
            "true_model": t_mod,
            "break_rate": break_rate,
            "correct_topo_rate": correct_topo_rate,
            "resolvable_rate": resolvable_rate,
            "beta_single_bias": float(np.mean(b_single - t_b1)) if t_mod == "single" else None,
            "beta_single_rmse": float(np.sqrt(np.mean((b_single - t_b1) ** 2))) if t_mod == "single" else None,
            "beta_low_mae_all": float(np.mean(np.abs(b_low - t_b1))),
            "beta_low_rmse_all": float(np.sqrt(np.mean((b_low - t_b1) ** 2))),
            "mean_runtime_sec": float(np.mean(rt)),
        }
        if t_b2 is not None and t_fb is not None:
            rec["beta_high_mae_all"] = float(np.mean(np.abs(b_high - t_b2)))
            rec["beta_high_rmse_all"] = float(np.sqrt(np.mean((b_high - t_b2) ** 2)))
            # Conditional errors on runs that detected the correct break topology
            hits = [it for it in items if it["selected_model"] == t_mod]
            if hits:
                hb1 = np.array([float(it["beta_low"]) for it in hits])
                hb2 = np.array([float(it["beta_high"]) for it in hits])
                hfb = np.array([float(it["f_break_yr"]) for it in hits])
                rec["cond_beta_low_mae"] = float(np.mean(np.abs(hb1 - t_b1)))
                rec["cond_beta_high_mae"] = float(np.mean(np.abs(hb2 - t_b2)))
                rec["cond_log10_fb_mae"] = float(np.mean(np.abs(np.log10(hfb / t_fb))))
                rec["cond_log10_fb_bias"] = float(np.mean(np.log10(hfb / t_fb)))
        summary[f"{cell_id}__{method}"] = rec
    return summary


def make_figures(rows: list[dict]) -> None:
    """Generate 3 publication-quality summary & diagnostic PNG figures."""
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5})

    # --- Figure 1: False-Break Rate (Unbroken) & Break Detection Power (Convex/Concave) ---
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.5), constrained_layout=True)

    # Panel A: False-Break Rate on core single_b10 across 4 masks
    ax = axes[0, 0]
    x = np.arange(len(CORE_MASKS))
    w = 0.19
    for idx, m in enumerate(METHODS):
        vals = []
        for mk in CORE_MASKS:
            sub = [r for r in rows if r["regime"] == "single_b10" and r["mask_kind"] == mk and r["method"] == m]
            vals.append(100.0 * np.mean([r["selected_model"] != "single" for r in sub]))
        ax.bar(x + (idx - 1.5) * w, vals, width=w, color=METHOD_COLORS[m], label=METHOD_LABELS[m])
    ax.axhline(5.0, color="black", linestyle="--", linewidth=1.0, label="5% nominal target")
    ax.set_xticks(x)
    ax.set_xticklabels(["4 yr\n(N=48)", "10 yr gapped\n(N~96)", "15 yr switch\n(N=120)", "30 yr jitter\n(N~342)"])
    ax.set_ylabel("False-Break Rate (%)")
    ax.set_ylim(0, 100)
    ax.set_title("A. Unbroken 1/f (beta=1.0): False-Break Rate")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: False-Break Rate on Stress Single Regimes (med_10yr & long_30yr)
    ax = axes[0, 1]
    stress_labels = [
        ("single_b05", "med_10yr_gapped", "b=0.5\n10yr"),
        ("single_b05", "long_30yr_jitter", "b=0.5\n30yr"),
        ("single_b16", "med_10yr_gapped", "b=1.6\n10yr"),
        ("single_b16", "long_30yr_jitter", "b=1.6\n30yr"),
        ("single_b12_highnug", "med_10yr_gapped", "b=1.2 HiNug\n10yr"),
        ("single_b12_highnug", "long_30yr_jitter", "b=1.2 HiNug\n30yr"),
    ]
    x2 = np.arange(len(stress_labels))
    for idx, m in enumerate(METHODS):
        vals = []
        for reg, mk, _ in stress_labels:
            sub = [r for r in rows if r["regime"] == reg and r["mask_kind"] == mk and r["method"] == m]
            vals.append(100.0 * np.mean([r["selected_model"] != "single" for r in sub]))
        ax.bar(x2 + (idx - 1.5) * w, vals, width=w, color=METHOD_COLORS[m])
    ax.axhline(5.0, color="black", linestyle="--", linewidth=1.0)
    ax.set_xticks(x2)
    ax.set_xticklabels([s[2] for s in stress_labels], fontsize=8)
    ax.set_ylabel("False-Break Rate (%)")
    ax.set_ylim(0, 100)
    ax.set_title("B. Stress Traps (Aliasing, Non-Stat., High Nugget): False Breaks")
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Convex Break Correct-Topology Detection Power
    ax = axes[1, 0]
    for idx, m in enumerate(METHODS):
        vals = []
        for mk in CORE_MASKS:
            sub = [r for r in rows if r["regime"] == "convex_04_18" and r["mask_kind"] == mk and r["method"] == m]
            vals.append(100.0 * np.mean([r["selected_model"] == "convex" for r in sub]))
        ax.bar(x + (idx - 1.5) * w, vals, width=w, color=METHOD_COLORS[m])
    ax.set_xticks(x)
    ax.set_xticklabels(["4 yr\n(N=48)", "10 yr gapped\n(N~96)", "15 yr switch\n(N=120)", "30 yr jitter\n(N~342)"])
    ax.set_ylabel("Correct Convex Detection (%)")
    ax.set_ylim(0, 105)
    ax.set_title("C. Convex Break (0.4 -> 1.8, P_b=1.5 yr): Detection Power")
    ax.grid(axis="y", alpha=0.25)

    # Panel D: Concave Break Correct-Topology Detection Power
    ax = axes[1, 1]
    for idx, m in enumerate(METHODS):
        vals = []
        for mk in CORE_MASKS:
            sub = [r for r in rows if r["regime"] == "concave_18_05" and r["mask_kind"] == mk and r["method"] == m]
            vals.append(100.0 * np.mean([r["selected_model"] == "concave" for r in sub]))
        ax.bar(x + (idx - 1.5) * w, vals, width=w, color=METHOD_COLORS[m])
    ax.set_xticks(x)
    ax.set_xticklabels(["4 yr\n(N=48)", "10 yr gapped\n(N~96)", "15 yr switch\n(N=120)", "30 yr jitter\n(N~342)"])
    ax.set_ylabel("Correct Concave Detection (%)")
    ax.set_ylim(0, 105)
    ax.set_title("D. Concave Break (1.8 -> 0.5, P_b=1.5 yr): Detection Power")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("False-Break Calibration vs. Bilinear Break Detection Power on Irregular Monthly Masks", fontsize=12)
    fig.savefig(ARTIFACT_DIR / "benchmark_fbr_power.png", dpi=180)
    plt.close(fig)

    # --- Figure 2: Single-beta Errors, Bilinear Slope Errors, Break Freq Errors, Outlier Robustness ---
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.5), constrained_layout=True)

    # Panel A: Unbroken beta_single error across single regimes (30 yr)
    ax = axes[0, 0]
    single_regs = [("single_b05", "b=0.5"), ("single_b10", "b=1.0"), ("single_b12_highnug", "b=1.2 HiNug"), ("single_b16", "b=1.6")]
    positions = []
    data_box = []
    colors_box = []
    tick_pos = []
    tick_lbl = []
    pos = 0.0
    for reg, lbl in single_regs:
        start_p = pos
        for m in METHODS:
            sub = [r for r in rows if r["regime"] == reg and r["mask_kind"] == "long_30yr_jitter" and r["method"] == m]
            t_b = float(sub[0]["true_beta1"])
            errs = [float(r["beta_single"]) - t_b for r in sub]
            data_box.append(errs)
            positions.append(pos)
            colors_box.append(METHOD_COLORS[m])
            pos += 0.25
        tick_pos.append(0.5 * (start_p + pos - 0.25))
        tick_lbl.append(lbl)
        pos += 0.4
    bp = ax.boxplot(data_box, positions=positions, widths=0.2, patch_artist=True, showfliers=False)
    for patch, col in zip(bp["boxes"], colors_box):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
    for med in bp["medians"]:
        med.set_color("black")
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0)
    ax.set_xticks(tick_pos)
    ax.set_xticklabels(tick_lbl)
    ax.set_ylabel("beta_single Error (Est - True)")
    ax.set_title("A. Unbroken Single-Slope Bias & Spread (30-yr Irregular)")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Bilinear slope MAE (beta_low and beta_high) on long_30yr (convex_04_18 & concave_18_05)
    ax = axes[0, 1]
    bi_cats = [
        ("convex_04_18", "beta_low", "Convex\nb_low"),
        ("convex_04_18", "beta_high", "Convex\nb_high"),
        ("concave_18_05", "beta_low", "Concave\nb_low"),
        ("concave_18_05", "beta_high", "Concave\nb_high"),
    ]
    xb = np.arange(len(bi_cats))
    for idx, m in enumerate(METHODS):
        maes = []
        for reg, key, _ in bi_cats:
            t_key = "true_beta1" if key == "beta_low" else "true_beta2"
            sub = [r for r in rows if r["regime"] == reg and r["mask_kind"] == "long_30yr_jitter" and r["method"] == m]
            maes.append(np.mean([abs(float(r[key]) - float(r[t_key])) for r in sub]))
        ax.bar(xb + (idx - 1.5) * w, maes, width=w, color=METHOD_COLORS[m], label=METHOD_LABELS[m])
    ax.set_xticks(xb)
    ax.set_xticklabels([c[2] for c in bi_cats])
    ax.set_ylabel("Mean Absolute Error |Est - True|")
    ax.set_ylim(0.0, 1.28)
    ax.set_title("B. Bilinear Slope MAE (30-yr Irregular, All Runs)")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Break frequency error log10(f_b_hat / f_b_true) on 30-yr convex_04_18 & convex_08_22 & concave_18_05
    ax = axes[1, 0]
    fb_regs = [("convex_04_18", "Convex 0.4->1.8"), ("convex_08_22", "Convex 0.8->2.2"), ("concave_18_05", "Concave 1.8->0.5")]
    pos = 0.0
    d_fb, p_fb, c_fb, tp_fb, tl_fb = [], [], [], [], []
    for reg, lbl in fb_regs:
        sp = pos
        for m in METHODS:
            sub = [
                r
                for r in rows
                if r["regime"] == reg
                and r["mask_kind"] == "long_30yr_jitter"
                and r["method"] == m
                and r["selected_model"] != "single"
                and r["f_break_yr"] != ""
            ]
            errs = [np.log10(float(r["f_break_yr"]) / float(r["true_f_break_yr"])) for r in sub]
            d_fb.append(errs if errs else [np.nan])
            p_fb.append(pos)
            c_fb.append(METHOD_COLORS[m])
            pos += 0.25
        tp_fb.append(0.5 * (sp + pos - 0.25))
        tl_fb.append(lbl)
        pos += 0.4
    bp2 = ax.boxplot(d_fb, positions=p_fb, widths=0.2, patch_artist=True, showfliers=False)
    for patch, col in zip(bp2["boxes"], c_fb):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
    for med in bp2["medians"]:
        med.set_color("black")
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0)
    ax.set_xticks(tp_fb)
    ax.set_xticklabels(tl_fb)
    ax.set_ylabel("log10(f_b_est / f_b_true) [decades]")
    ax.set_title("C. Break Frequency Accuracy (Conditional on Break Detection)")
    ax.grid(axis="y", alpha=0.25)

    # Panel D: Outlier Stress Test (3% +/- 4 sigma spikes) comparing GP vs GP(Student-t) vs Competitors
    ax = axes[1, 1]
    out_methods = ["reml_bochner_gp", "reml_bochner_gp_t", "mad_haar", "multitaper_nufft", "regularized_sf"]
    xo = np.arange(len(out_methods))
    fbr_out = []
    pow_out = []
    for m in out_methods:
        s1 = [r for r in rows if r["regime"] == "outlier_single_b10" and r["method"] == m]
        s2 = [r for r in rows if r["regime"] == "outlier_convex_04_18" and r["method"] == m]
        fbr_out.append(100.0 * np.mean([r["selected_model"] != "single" for r in s1]))
        pow_out.append(100.0 * np.mean([r["selected_model"] == "convex" for r in s2]))
    ax.bar(xo - 0.18, fbr_out, width=0.35, color="#e377c2", label="False-Break Rate on Single (lower=better)")
    ax.bar(xo + 0.18, pow_out, width=0.35, color="#17becf", label="Convex Power (higher=better)")
    ax.axhline(5.0, color="black", linestyle="--", linewidth=0.9)
    ax.set_xticks(xo)
    ax.set_xticklabels([METHOD_LABELS[m] for m in out_methods], rotation=15, fontsize=8.5)
    ax.set_ylabel("Rate (%)")
    ax.set_ylim(0, 122)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_title("D. 3% (+/-4 SD) Flood-Spike Outlier Stress Test (30-yr)")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Slope Accuracy, Break Localization, and Flood-Spike Outlier Robustness", fontsize=12)
    fig.savefig(ARTIFACT_DIR / "benchmark_accuracy.png", dpi=180)
    plt.close(fig)

    # --- Figure 3: Representative 30-yr Case Diagnostics (Convex 0.4->1.8 & Concave 1.8->0.5) ---
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.0), constrained_layout=True)
    cases = [
        ("Convex Break (beta: 0.4 -> 1.8, P_b=1.5 yr)", "convex", 0.4, 1.8, 1.0 / 1.5, 9001),
        ("Concave Break (beta: 1.8 -> 0.5, P_b=1.5 yr)", "concave", 1.8, 0.5, 1.0 / 1.5, 9002),
    ]
    for row_idx, (title, mod, b1, b2, fb_yr, seed) in enumerate(cases):
        rng = np.random.default_rng(seed)
        t = make_irregular_mask("long_30yr_jitter", rng)
        sim = simulate_continuous_psd(t, mod, b1, rng, beta2=b2, f_break_yr=fb_yr, nugget_30d_frac=0.08)
        y = sim["y"]
        r_ols = ols_residuals(t, y)

        r_gp = estimate_reml_bochner_gp(t, y)
        r_haar = estimate_mad_haar(t, y)
        r_mt = estimate_multitaper_nufft(t, y)
        r_sf = estimate_regularized_sf(t, y)

        # Col 0: Normalized PSD comparison
        ax = axes[row_idx, 0]
        f_yr, psd_mt, _, _ = compute_irregular_multitaper_psd(t, r_ols)
        f_yr_plt = f_yr * DAYS_PER_YEAR
        f_grid_day = np.geomspace(1.0 / (30.0 * DAYS_PER_YEAR), 6.0 / DAYS_PER_YEAR, 150)
        f_grid_yr = f_grid_day * DAYS_PER_YEAR
        s_true = eval_psd(f_grid_day, mod, b1, b2, fb_yr / DAYS_PER_YEAR)
        # Scale MT PSD to match S_true at 1 yr^-1 for visual slope/break shape comparison
        idx_1yr = int(np.argmin(np.abs(f_yr_plt - 1.0)))
        ax.loglog(f_yr_plt, psd_mt / psd_mt[idx_1yr], ".", color="#2ca02c", alpha=0.55, markersize=4, label="M²NuFFT data")
        ax.loglog(f_grid_yr, s_true, "k-", linewidth=2.2, label="True PSD")
        s_gp = eval_psd(
            f_grid_day,
            r_gp.selected_model,
            r_gp.beta_low,
            None if r_gp.selected_model == "single" else r_gp.beta_high,
            None if r_gp.f_break_yr is None else r_gp.f_break_yr / DAYS_PER_YEAR,
        )
        s_mt_fit = eval_psd(
            f_grid_day,
            r_mt.selected_model,
            r_mt.beta_low,
            None if r_mt.selected_model == "single" else r_mt.beta_high,
            None if r_mt.f_break_yr is None else r_mt.f_break_yr / DAYS_PER_YEAR,
        )
        ax.loglog(f_grid_yr, s_gp, "--", color=METHOD_COLORS["reml_bochner_gp"], linewidth=2.0,
                  label=f"GP ({r_gp.selected_model}: {r_gp.beta_low:.2f}->{r_gp.beta_high:.2f})")
        ax.loglog(f_grid_yr, s_mt_fit, ":", color=METHOD_COLORS["multitaper_nufft"], linewidth=2.0,
                  label=f"MT ({r_mt.selected_model}: {r_mt.beta_low:.2f}->{r_mt.beta_high:.2f})")
        ax.axvline(fb_yr, color="black", linestyle=":", alpha=0.5)
        ax.set_xlabel("Frequency (yr^-1)")
        ax.set_ylabel("Normalized PSD")
        ax.set_title(f"{title}\nSpectral Domain")
        ax.legend(frameon=False, fontsize=7.5)
        ax.grid(True, which="both", alpha=0.2)

        # Col 1: MAD-Haar curve
        ax = axes[row_idx, 1]
        taus, mad_raw, _, _ = compute_mad_haar_curve(t, r_ols)
        taus_yr = taus / DAYS_PER_YEAR
        ax.loglog(taus_yr, mad_raw, "o-", color=METHOD_COLORS["mad_haar"], markersize=4,
                  label=f"MAD-Haar ({r_haar.selected_model}: {r_haar.beta_low:.2f}->{r_haar.beta_high:.2f})")
        tau_b_true = 0.742 / fb_yr
        ax.axvline(tau_b_true, color="black", linestyle=":", alpha=0.6, label=f"True Haar break ~{tau_b_true:.2f} yr")
        if r_haar.f_break_yr is not None:
            ax.axvline(0.742 / r_haar.f_break_yr, color=METHOD_COLORS["mad_haar"], linestyle="--", alpha=0.8)
        ax.set_xlabel("Haar Timescale tau (yr)")
        ax.set_ylabel("MAD-Haar Amplitude")
        ax.set_title("Real-Space MAD-Haar Fluctuations")
        ax.legend(frameon=False, fontsize=7.5)
        ax.grid(True, which="both", alpha=0.2)

        # Col 2: Empirical SF & GP Break-Frequency Posterior Weights
        ax = axes[row_idx, 2]
        lags, sf_obs, _ = compute_empirical_sf(t, r_ols)
        ax.loglog(lags / DAYS_PER_YEAR, sf_obs, "s-", color=METHOD_COLORS["regularized_sf"], markersize=4,
                  label=f"Reg. SF ({r_sf.selected_model}: {r_sf.beta_low:.2f}->{r_sf.beta_high:.2f})")
        ax.set_ylim(float(np.min(sf_obs)) * 0.88, float(np.max(sf_obs)) * 1.45)
        ax.set_xlabel("Lag Delta (yr)")
        ax.set_ylabel("2nd-Order SF")
        ax2 = ax.twinx()
        fb_grid_yr = r_gp.diagnostics["fb_grid_yr"]
        post_w = r_gp.diagnostics["conv_post_weights"] if mod == "convex" else r_gp.diagnostics["conc_post_weights"]
        ax2.plot(1.0 / fb_grid_yr, post_w, "^--", color=METHOD_COLORS["reml_bochner_gp"], alpha=0.75,
                 label="GP P(P_b | data)")
        ax2.set_ylim(0.0, max(float(np.max(post_w)), 1e-6) * 1.32)
        ax2.set_ylabel("GP Posterior Mass on P_b", color=METHOD_COLORS["reml_bochner_gp"])
        ax.axvline(1.0 / fb_yr, color="black", linestyle=":", alpha=0.6)
        ax.set_title(f"SF Inversion & GP Break Posterior (log BF={r_gp.delta_evidence:.1f})")
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, frameon=False, fontsize=7.5, loc="upper left", ncol=2)
        ax.grid(True, which="both", alpha=0.2)

    fig.suptitle("Representative 30-Year Irregular Monthly Diagnostics Across All 4 Estimators", fontsize=12)
    fig.savefig(ARTIFACT_DIR / "benchmark_case_diagnostics.png", dpi=180)
    plt.close(fig)


_INT_COLS = {"rep", "n_obs", "break_resolvable"}
_FLOAT_COLS = {
    "span_yr",
    "true_beta1",
    "true_beta2",
    "true_f_break_yr",
    "nugget_30d_frac",
    "outlier_frac",
    "beta_single",
    "beta_low",
    "beta_high",
    "f_break_yr",
    "period_break_yr",
    "kozlowski_ratio",
    "nugget_fraction",
    "delta_evidence",
    "runtime_sec",
}


def _normalize_csv_row(raw: dict[str, str]) -> dict:
    row: dict = {}
    for k, v in raw.items():
        if k in _INT_COLS:
            row[k] = int(v) if v != "" else ""
        elif k in _FLOAT_COLS:
            row[k] = float(v) if v != "" else ""
        else:
            row[k] = v
    return row


def _load_checkpoint_csv(csv_path: Path) -> tuple[list[dict], set[tuple[str, int]]]:
    rows: list[dict] = []
    completed: set[tuple[str, int]] = set()
    with csv_path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for raw in reader:
            row = _normalize_csv_row(raw)
            rows.append(row)
            completed.add((str(row["cell_id"]), int(row["rep"])))
    return rows, completed


def _flush_checkpoint_csv(csv_path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    tmp_path = csv_path.with_suffix(".csv.tmp")
    fieldnames = list(rows[0].keys())
    with tmp_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    tmp_path.replace(csv_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--sanity-only", action="store_true")
    parser.add_argument("--skip-sanity", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--finalize-only", action="store_true")
    parser.add_argument("--max-batch", type=int, default=190)
    parser.add_argument("--reps", type=int, default=20)
    parser.add_argument("--long-reps", type=int, default=15)
    parser.add_argument("--outlier-reps", type=int, default=15)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    global ARTIFACT_DIR, SCRATCH_DIR
    ARTIFACT_DIR = args.output_dir
    SCRATCH_DIR = ARTIFACT_DIR / "scratch"
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    if not args.skip_sanity and not args.finalize_only:
        run_timing_sanity()
    if args.sanity_only:
        return

    all_tasks = []
    seed_counter = 10000
    for mk in CORE_MASKS:
        n_rep = args.long_reps if mk == "long_30yr_jitter" else args.reps
        for reg in CORE_REGIMES:
            cid = f"{reg.name}__{mk}"
            for rep in range(n_rep):
                seed_counter += 1
                all_tasks.append((cid, mk, reg, rep, seed_counter, False))

    for mk in EXTENDED_MASKS:
        n_rep = args.long_reps if mk == "long_30yr_jitter" else args.reps
        for reg in EXTENDED_REGIMES:
            cid = f"{reg.name}__{mk}"
            for rep in range(n_rep):
                seed_counter += 1
                all_tasks.append((cid, mk, reg, rep, seed_counter, False))

    for reg in OUTLIER_REGIMES:
        cid = f"{reg.name}__long_30yr_jitter"
        for rep in range(args.outlier_reps):
            seed_counter += 1
            all_tasks.append((cid, "long_30yr_jitter", reg, rep, seed_counter, True))

    csv_path = SCRATCH_DIR / "benchmark_runs.csv"
    all_rows: list[dict] = []
    completed_keys: set[tuple[str, int]] = set()
    if (args.resume or args.finalize_only) and csv_path.exists():
        all_rows, completed_keys = _load_checkpoint_csv(csv_path)
        print(
            f"Loaded {len(all_rows)} rows ({len(completed_keys)} series) from {csv_path}",
            flush=True,
        )

    pending_tasks = [t for t in all_tasks if (t[0], t[3]) not in completed_keys]
    if args.finalize_only:
        batch_tasks = []
    elif args.max_batch > 0:
        batch_tasks = pending_tasks[: args.max_batch]
    else:
        batch_tasks = pending_tasks

    if batch_tasks:
        print(
            f"Running batch of {len(batch_tasks)}/{len(pending_tasks)} pending series "
            f"(total target={len(all_tasks)}) across {args.workers} workers...",
            flush=True,
        )
        t0 = time.perf_counter()
        with Pool(processes=args.workers) as pool:
            for done_idx, chunk in enumerate(pool.imap_unordered(_run_one_task, batch_tasks, chunksize=1), 1):
                all_rows.extend(chunk)
                if chunk:
                    completed_keys.add((str(chunk[0]["cell_id"]), int(chunk[0]["rep"])))
                if done_idx % 10 == 0 or done_idx == len(batch_tasks):
                    _flush_checkpoint_csv(csv_path, all_rows)
                if done_idx % 25 == 0 or done_idx == len(batch_tasks):
                    elapsed = time.perf_counter() - t0
                    print(
                        f"  completed batch {done_idx}/{len(batch_tasks)} "
                        f"(overall {len(completed_keys)}/{len(all_tasks)}) in {elapsed:.1f}s",
                        flush=True,
                    )

    expected_keys = {(t[0], t[3]) for t in all_tasks}
    remaining = len(expected_keys - completed_keys)
    if remaining > 0:
        print(
            f"Checkpoint saved to {csv_path}. {remaining} series remaining; "
            f"re-run with --resume --skip-sanity.",
            flush=True,
        )
        return

    _flush_checkpoint_csv(csv_path, all_rows)
    summary = summarize_rows(all_rows)
    json_path = SCRATCH_DIR / "benchmark_summary.json"
    json_path.write_text(json.dumps(summary, indent=2))

    make_figures(all_rows)
    print(f"Saved CSV -> {csv_path}")
    print(f"Saved JSON -> {json_path}")
    print(f"Saved 3 PNG figures -> {ARTIFACT_DIR}")


if __name__ == "__main__":
    main()
