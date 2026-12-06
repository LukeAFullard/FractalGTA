"""Resumable Monte Carlo experiment runners used by the Colab notebooks.

Each experiment is a function `one_rep(cell, rep) -> dict` plus a list of cells. `run_cells`
executes all (cell, rep) pairs that are not yet in the output CSV, appending rows as it goes, so a
Colab session that disconnects can be resumed by re-running the same cell. Seeds are derived from
(cell, rep), so results are reproducible and independent of execution order or `n_jobs`.

Set OMP_NUM_THREADS=1 before importing numpy (the notebooks do this). For N ~ 150, multithreaded
BLAS is about 10x slower per likelihood evaluation than single-threaded (audit, plan A15).
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from typing import Callable, Iterable

import numpy as np

from fgta_stage1 import (
    build_contrast_space,
    build_nuisance_design,
    fit_broken_scaling,
    fit_case_a_bayesian,
    fit_case_a_frequentist,
    fit_case_b_frequentist,
    fit_scaling,
    gls_theta_se,
    ou_mixture_weights,
    projected_cov_boxcox,
    trend_se_across_beta,
)
from fgta_stage1.scaling import OUMixtureBasis
from fgta_stage1.variograms import pairwise_lags

from . import competitors as C
from . import generators as G
from .beta_estimators import deseasonalize, haar_fluctuation_slope, lomb_scargle_slope


# --------------------------------------------------------------------------------------------
# Infrastructure
# --------------------------------------------------------------------------------------------

def cell_key(cell: dict) -> str:
    return json.dumps(cell, sort_keys=True)


def rep_seed(cell: dict, rep: int, salt: str = "") -> int:
    h = hashlib.sha256(f"{salt}|{cell_key(cell)}|{rep}".encode()).hexdigest()
    return int(h[:15], 16)


def _done_pairs(out_csv: str) -> set[tuple[str, int]]:
    if not os.path.exists(out_csv):
        return set()
    with open(out_csv, newline="") as fh:
        return {(row["cell"], int(row["rep"])) for row in csv.DictReader(fh)}


def _append_rows(out_csv: str, rows: list[dict]) -> None:
    if not rows:
        return
    new = not os.path.exists(out_csv)
    fields = list(rows[0].keys())
    if not new:
        with open(out_csv, newline="") as fh:
            fields = next(csv.reader(fh))
    with open(out_csv, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerows(rows)


def _run_one(args: tuple) -> dict:
    func, cell, rep = args
    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            out = func(cell, rep)
            out["error"] = ""
        except Exception as exc:  # recorded, not fatal: a failed fit is itself a result
            out = {"error": f"{type(exc).__name__}: {exc}"[:200]}
    row = {"cell": cell_key(cell), "rep": rep, **cell, **out, "seconds": round(time.time() - t0, 2)}
    return row


def run_cells(
    func: Callable[[dict, int], dict],
    cells: Iterable[dict],
    n_rep: int,
    out_csv: str,
    n_jobs: int = 1,
    chunk: int = 8,
    progress: bool = True,
) -> None:
    """Run func(cell, rep) for every cell and rep 0..n_rep-1 not already in out_csv."""
    cells = list(cells)
    done = _done_pairs(out_csv)
    todo = [(func, c, r) for c in cells for r in range(n_rep) if (cell_key(c), r) not in done]
    total = len(cells) * n_rep
    if progress:
        print(f"{total - len(todo)}/{total} already done; running {len(todo)} -> {out_csv}")
    t_start = time.time()
    for i in range(0, len(todo), chunk * max(1, n_jobs)):
        batch = todo[i : i + chunk * max(1, n_jobs)]
        if n_jobs > 1:
            with ProcessPoolExecutor(max_workers=n_jobs) as ex:
                rows = list(ex.map(_run_one, batch))
        else:
            rows = [_run_one(a) for a in batch]
        _append_rows(out_csv, rows)
        if progress:
            n_done = i + len(batch)
            el = time.time() - t_start
            eta = el / n_done * (len(todo) - n_done)
            print(f"  {n_done}/{len(todo)}  elapsed {el / 60:.1f} min  eta {eta / 60:.1f} min", flush=True)


def load(out_csv: str):
    """Load results as a pandas DataFrame (pandas is available on Colab)."""
    import pandas as pd

    return pd.read_csv(out_csv)


# --------------------------------------------------------------------------------------------
# Experiment 01: beta recovery (synthetic, known beta)
# --------------------------------------------------------------------------------------------

def beta_recovery_rep(cell: dict, rep: int) -> dict:
    """One series of known beta; estimate beta by FGTA ML (optional profile CI), Lomb-Scargle, Haar.

    cell keys: dgp ('spectral' | 'fgn_fbm' | 'ou'), mask, beta, nugget (noise SD added, relative to
    the unit-SD signal), profile (bool), dt (high-frequency cutoff, days).
    """
    rng = np.random.default_rng(rep_seed(cell, rep, "beta"))
    t = G.make_mask(cell["mask"], rng=rng)
    y = G.generate(cell["dgp"], t, cell["beta"], rng=rng, dt=cell.get("dt", 1.0 / 24.0))
    if cell.get("nugget", 0.0) > 0:
        y = y + cell["nugget"] * rng.normal(size=t.size)
    grid = np.linspace(0.02, 2.9, 15) if cell.get("profile", False) else np.array([])
    fs = fit_scaling(t, y, profile_grid=grid)
    yd = deseasonalize(t, y)
    out = {
        "n": t.size,
        "fgta_beta": fs["beta_hat"],
        "fgta_alpha_f": fs["alpha_f_hat"],
        "fgta_f": fs["f_hat"],
        "fgta_ci_lo": fs["beta_ci_95"][0],
        "fgta_ci_hi": fs["beta_ci_95"][1],
        "fgta_ci_hits_bound": fs["ci_hits_bound"],
        "ls_beta": lomb_scargle_slope(t, yd)["beta_hat"],
        "haar_beta": haar_fluctuation_slope(t, yd)["beta_hat"],
    }
    if cell.get("bayes", False):
        ramp = (t - t.mean()) / 365.25
        b = fit_case_a_bayesian(t, y, ramp, n_gl_coarse=5, n_gl_fine=9)
        out.update(bayes_beta_mean=b.beta_mean, bayes_beta_lo=b.beta_cri_95[0], bayes_beta_hi=b.beta_cri_95[1])
    return out


def beta_recovery_cells(
    betas=(0.3, 0.6, 0.9, 1.0, 1.2, 1.5, 1.8, 2.2),
    dgps=("spectral", "fgn_fbm", "ou"),
    masks=("monthly", "jittered_gaps", "cadence_switch"),
    nugget: float = 0.0,
    profile: bool = False,
) -> list[dict]:
    """Valid generator domains: fGn/fBm excludes beta = 1; the OU superposition needs beta < 2."""
    cells = []
    for d in dgps:
        for m in masks:
            for b in betas:
                if d == "fgn_fbm" and abs(b - 1.0) < 1e-9:
                    continue
                if d == "ou" and b >= 1.95:
                    continue
                cells.append({"dgp": d, "mask": m, "beta": b, "nugget": nugget, "profile": profile})
    return cells


# --------------------------------------------------------------------------------------------
# Experiment 02: scale-dependent beta (broken power law) with a known (oracle) covariance
# --------------------------------------------------------------------------------------------

def break_rep(cell: dict, rep: int) -> dict:
    """Null (theta = 0) ramp test when the true spectrum is broken; compare single-beta FGTA, oracle,
    OU-GLS, Mann-Kendall and (optionally) the broken OU-mixture fit.

    cell keys: mask, beta_hi, beta_lo, tau_c (days), fit_broken (bool).
    The DGP is the OU mixture with normalize=False, so its covariance is known exactly (oracle).
    """
    rng = np.random.default_rng(rep_seed(cell, rep, "break"))
    t = G.make_mask(cell["mask"], rng=rng)
    span = float(t.max() - t.min())
    lam_max = np.pi * 24.0  # 1-hour cutoff
    lam_min = 2.0 * np.pi / (100.0 * span)
    y = G.ou_superposition(t, cell["beta_hi"], cell["beta_lo"], cell["tau_c"], lam_min=lam_min,
                           lam_max=lam_max, rng=rng, normalize=False)
    ramp = (t - t.mean()) / 365.25
    X0 = build_nuisance_design(t, harmonics=2)
    cs0 = build_contrast_space(X0)
    z0, s0 = cs0.Q.T @ y, cs0.Q.T @ ramp

    # Oracle: true covariance shape (OU mixture), sigma^2 profiled.
    from fgta_stage1.scaling import ou_mixture_rates

    lam = ou_mixture_rates(lam_min, lam_max, 8)
    v = ou_mixture_weights(lam, cell["beta_hi"], cell["beta_lo"], cell["tau_c"])
    lag = np.abs(t[:, None] - t[None, :])
    E = sum(vk * np.exp(-lk * lag) for lk, vk in zip(lam, v))
    V_or = cs0.Q.T @ E @ cs0.Q
    oracle = gls_theta_se(0.5 * (V_or + V_or.T), z0, s0)

    # FGTA single-beta: frequentist Case A (LR vs chi2_1; one warp-speed bootstrap draw).
    # pinned to the M0 null so notebook 02 results stay reproducible (plan A17)
    fa = fit_case_a_frequentist(t, y, ramp, n_boot=1, rng=rng, null_params="m0")
    V_fg = projected_cov_boxcox(lag, cs0.Q, fa.beta_hat_m1, fa.alpha_f_hat_m1, fa.zeta_hat_m1)
    fg_plug = gls_theta_se(V_fg, z0, s0)

    ou = C.ou_gls_trend(t, y, ramp)
    out = {
        "n": t.size,
        "oracle_theta": oracle["theta_hat"],
        "oracle_se": oracle["se"],
        "fgta_beta_m0": fa.beta_hat_m0,
        "fgta_theta": fa.theta_hat,
        "fgta_se_plugin": fg_plug["se"],
        "fgta_lr": fa.lr_stat,
        "fgta_lr_boot": float(fa.lr_boot_draws[0]),
        "ougls_theta": ou["theta_hat"],
        "ougls_se": ou["se"],
        "ougls_p": ou["p_value"],
        "mk_p": C.mann_kendall(t, y)["p_value"],
        "sk_p": C.seasonal_kendall(t, y)["p_value"],
    }
    if cell.get("fit_broken", False):
        br = fit_broken_scaling(t, y, signal=ramp, per_decade=4)
        bb = br["broken"]
        basis: OUMixtureBasis = br["basis"]
        vb = ou_mixture_weights(basis.lam, bb["beta_hi"], bb["beta_lo"], bb["tau_c"])
        rho = float(np.exp(bb["zeta"]) * np.sum(vb * (-np.expm1(-basis.lam * 30.0))))
        brk = gls_theta_se(basis.cov(vb, rho), z0, s0)
        out.update(
            broken_beta_hi=bb["beta_hi"], broken_beta_lo=bb["beta_lo"], broken_tau_c=bb["tau_c"],
            broken_theta=brk["theta_hat"], broken_se=brk["se"], lr_break=br["lr_break"],
            single_ou_beta=br["single"]["beta"],
        )
    return out


def break_cells(
    masks=("monthly", "burst"),
    scenarios=(
        (1.0, 1.0, 365.25),   # no break (control)
        (1.5, 0.5, 365.25),   # flattening below 1/yr (persistence lost at long scales)
        (0.5, 1.5, 365.25),   # steepening below 1/yr (extra long-memory power)
        (1.5, 0.5, 30.0),     # flattening below 1/month
        (0.5, 1.5, 30.0),     # steepening below 1/month
    ),
    fit_broken: bool = False,
) -> list[dict]:
    return [
        {"mask": m, "beta_hi": hi, "beta_lo": lo, "tau_c": tc, "fit_broken": fit_broken}
        for m in masks
        for hi, lo, tc in scenarios
    ]


# --------------------------------------------------------------------------------------------
# Experiment 03: calibration pilot (size, coverage, Case B intervals; warp-speed bootstrap)
# --------------------------------------------------------------------------------------------

def calib_case_a_rep(cell: dict, rep: int) -> dict:
    """Case A ramp/step: FGTA frequentist LR with one warp-speed draw, plus competitors.

    cell keys: dgp, mask, beta, theta (true effect in units of the noise SD), signal ('ramp'|'step'),
    bayes (bool: also run Mode A, slow).
    """
    rng = np.random.default_rng(rep_seed(cell, rep, "calA"))
    t = G.make_mask(cell["mask"], rng=rng)
    e = G.generate(cell["dgp"], t, cell["beta"], rng=rng)
    if cell.get("signal", "ramp") == "ramp":
        s = (t - t.mean()) / 365.25
        s = s / (s.max() - s.min())  # theta = total change over the record
    else:
        s = (t >= np.median(t)).astype(float)
    y = cell["theta"] * s + e
    both = bool(cell.get("null_both", False))
    allnull = bool(cell.get("null_all", False))        # also the M1-REML null (notebook 05 follow-up)
    fa = fit_case_a_frequentist(t, y, s, n_boot=1, rng=rng,
                                null_params="all" if allnull else ("both" if both else "m0"))
    both = both or allnull
    ou = C.ou_gls_trend(t, y, s)
    cs0 = build_contrast_space(build_nuisance_design(t, harmonics=2))
    V1 = projected_cov_boxcox(pairwise_lags(t), cs0.Q, fa.beta_hat_m1, fa.alpha_f_hat_m1, fa.zeta_hat_m1)
    se1 = gls_theta_se(V1, cs0.Q.T @ y, cs0.Q.T @ s)["se"]  # plug-in SE at the M1 fit (studentized roots)
    out = {
        "n": t.size,
        "fgta_theta": fa.theta_hat,
        "fgta_se": se1,
        "fgta_lr": fa.lr_stat,
        "fgta_lr_boot": float(fa.lr_boot_draws[0]),
        "fgta_lr_boot_m1": float(fa.lr_boot_draws_m1[0]) if both else np.nan,
        "fgta_theta_boot": float(fa.theta_boot_draws[0]),
        "fgta_beta_m0": fa.beta_hat_m0,
        "fgta_beta_m1": fa.beta_hat_m1,
        "fgta_lr_boot_m1r": float(fa.lr_boot_draws_m1r[0]) if allnull else np.nan,
        "fgta_beta_m1r": fa.beta_hat_m1r if allnull else np.nan,
        "ougls_p": ou["p_value"],
        "ougls_theta": ou["theta_hat"],
        "ougls_se": ou["se"],
        "mk_p": C.mann_kendall(t, y)["p_value"],
        "sk_p": C.seasonal_kendall(t, y)["p_value"],
    }
    if cell.get("bayes", False):
        b = fit_case_a_bayesian(t, y, s, n_gl_coarse=5, n_gl_fine=9)
        out.update(
            bayes_lo=b.cri_95[0], bayes_hi=b.cri_95[1], bayes_median=b.theta_median,
            bayes_p_tail=b.p_tail, bayes_beta_mean=b.beta_mean, bayes_converged=b.quad_converged,
        )
    return out


def calib_case_b_rep(cell: dict, rep: int) -> dict:
    """Case B unknown-date step: one warp-speed draw for the sup-LR null and the post-selection CI.

    cell keys: dgp, mask, beta, theta (true step), t0_frac (true date as a fraction of the span),
    n_boot (1 = warp speed; >1 = full per-replicate bootstrap, slow).
    """
    rng = np.random.default_rng(rep_seed(cell, rep, "calB"))
    t = G.make_mask(cell["mask"], rng=rng)
    e = G.generate(cell["dgp"], t, cell["beta"], rng=rng)
    t0 = float(t.min() + cell.get("t0_frac", 0.5) * (t.max() - t.min()))
    y = cell["theta"] * (t >= t0) + e
    fb = fit_case_b_frequentist(t, y, top_k=5, n_boot=int(cell.get("n_boot", 1)), rng=rng)
    out = {
        "n": t.size,
        "sup_lr": fb["sup_lr"],
        "theta_hat": fb["theta_hat_cond_t0"],
        "t0_hat": fb["t0_hat"],
        "t0_true": t0,
        "sup_lr_boot0": float(fb["sup_lr_boot_draws"][0]),
        "theta_boot0": float(fb["theta_boot_draws"][0]),
        "p_value_boot": fb["p_value_boot"],
        "ci_pct_lo": fb["ci_95_post_selection"][0],
        "ci_pct_hi": fb["ci_95_post_selection"][1],
        "ci_basic_lo": fb["ci_95_post_selection_basic"][0],
        "ci_basic_hi": fb["ci_95_post_selection_basic"][1],
    }
    return out


# --------------------------------------------------------------------------------------------
# Experiment 01b: beta with and without a fitted trend (trend / persistence confounding)
# --------------------------------------------------------------------------------------------

def beta_trend_confounding_rep(cell: dict, rep: int) -> dict:
    """Estimate beta under M0 (no trend term) and under M1 (ramp fitted), with a true ramp theta.

    A real trend left out of the model is absorbed as extra low-frequency power (beta too high
    under M0). A fitted ramp can absorb genuine low-frequency noise (beta too low under M1). The
    audit saw beta_M1 fall more than 0.5 below beta_M0 in 15% of null replicates (monthly, beta = 1).
    cell keys: dgp, mask, beta, theta (total change over the record, in noise SDs).
    """
    rng = np.random.default_rng(rep_seed(cell, rep, "conf"))
    t = G.make_mask(cell["mask"], rng=rng)
    ramp = (t - t.mean()) / (t.max() - t.min())
    y = cell["theta"] * ramp + G.generate(cell["dgp"], t, cell["beta"], rng=rng)
    f0 = fit_scaling(t, y, profile_grid=np.array([]))
    f1 = fit_scaling(t, y, signal=ramp, profile_grid=np.array([]))
    return {"beta_m0": f0["beta_hat"], "beta_m1": f1["beta_hat"], "f_m0": f0["f_hat"], "f_m1": f1["f_hat"]}


# --------------------------------------------------------------------------------------------
# A16: tau0 sensitivity and sampling (aliasing) for beta < 1; MK and FGTA size when beta < 1
# --------------------------------------------------------------------------------------------

MONTH = 365.25 / 12.0


def _fgn_or_ou(t: np.ndarray, beta: float, dt: float, rng: np.random.Generator) -> np.ndarray:
    if abs(beta - 1.0) < 1e-9:  # fGn/fBm are degenerate at beta = 1
        return G.ou_superposition(t, 1.0, rng=rng, lam_max=np.pi / dt)
    return G.fractional_gaussian(t, beta, dt=dt, rng=rng)


def beta_tau0_rep(cell: dict, rep: int) -> dict:
    """Regular monthly record of exact fGn/fBm; FGTA beta at several fixed tau0, plus the oracle.

    cell keys: beta, n, sampling ('monthly' = no variability faster than the sampling interval;
    'hourly' = 1/f^beta continues to 1 h and aliases into the monthly samples), tau0s (tuple).
    The oracle (exact ML for the true model family) is computed for 'monthly' only.
    """
    from .beta_estimators import fgn_exact_ml_beta

    rng = np.random.default_rng(rep_seed(cell, rep, "tau0"))
    dt = MONTH if cell["sampling"] == "monthly" else 1.0 / 24.0
    t = G.mask_regular_monthly(cell["n"])
    y = G.fractional_gaussian(t, cell["beta"], dt=dt, rng=rng)
    out: dict = {}
    best = (-np.inf, np.nan)
    for tau0 in cell["tau0s"]:
        if tau0 == "free":  # A16 prototype: tau0 estimated below the sampling interval
            f = fit_scaling(t, y, tau0="free", profile_grid=np.array([]))
            out["beta_tau0_free"], out["f_tau0_free"] = f["beta_hat"], f["f_hat"]
            out["tau0_hat_free"], out["tau0_free_at_bound"] = f["tau0_hat"], f["tau0_at_bound"]
            continue
        f = fit_scaling(t, y, tau0=float(tau0), profile_grid=np.array([]))
        out[f"beta_tau0_{tau0:g}"] = f["beta_hat"]
        out[f"f_tau0_{tau0:g}"] = f["f_hat"]
        if f["loglik"] > best[0]:
            best = (f["loglik"], f["beta_hat"])
    out["beta_tau0_best"] = best[1]
    out["beta_oracle"] = (fgn_exact_ml_beta(y, cell["beta"] > 1.0) if cell["sampling"] == "monthly"
                          else np.nan)
    return out


def beta_tau0_cells(betas=(0.4, 0.8, 1.6), ns=(150, 360), samplings=("monthly", "hourly"),
                    tau0s=(1.0, 30.0, 365.0)) -> list[dict]:
    return [{"beta": b, "n": n, "sampling": s, "tau0s": tuple(tau0s)}
            for b in betas for n in ns for s in samplings]


def summarize_beta_tau0(df):
    """Bias and SD of beta for each tau0 (and the oracle), by cell."""
    df = df[df["error"].fillna("") == ""]
    cols = [c for c in df.columns if (c.startswith("beta_tau0_") or c == "beta_oracle") and df[c].notna().any()]
    g = df.groupby(["beta", "n", "sampling"])
    bias = g[cols].mean().sub(g[cols].mean().index.get_level_values("beta"), axis=0)
    sd = g[cols].std()
    return bias.add_prefix("bias_").join(sd.add_prefix("sd_")).join(g.size().rename("n_rep"))


def null_size_rep(cell: dict, rep: int) -> dict:
    """No trend: false-positive rates of MK, SK, OU-GLS and two FGTA plug-in tests, plus diagnostics.

    cell keys: beta, n, sampling ('monthly' | 'hourly', as in beta_tau0_rep). FGTA tests: `plugin`
    (Wald t-test at the joint ML beta) and `worstcase` (rejects only if every beta in the 95%
    profile interval rejects, i.e. uses the least favourable SE). Diagnostics: lag-1
    autocorrelation of the deseasonalised series, the beta interval, and se_ratio (max/min trend SE
    across the beta interval, from trend_se_across_beta).
    """
    from scipy import stats

    from .beta_estimators import deseasonalize

    rng = np.random.default_rng(rep_seed(cell, rep, "size"))
    dt = MONTH if cell["sampling"] == "monthly" else 1.0 / 24.0
    t = G.mask_regular_monthly(cell["n"])
    y = _fgn_or_ou(t, cell["beta"], dt, rng)
    s = (t - t.mean()) / 365.25
    yd = deseasonalize(t, y)
    ts = trend_se_across_beta(t, y, s)
    sc = ts["scaling"]
    crit = stats.t.ppf(0.975, int(sc["m"]) - 1)
    cs = build_contrast_space(build_nuisance_design(t, harmonics=2))
    V = projected_cov_boxcox(pairwise_lags(t), cs.Q, sc["beta_hat"], sc["alpha_f_hat"], sc["zeta_hat"])
    g = gls_theta_se(V, cs.Q.T @ y, cs.Q.T @ s)
    tt = np.abs(ts["theta"] / ts["se"])[ts["in_ci"]]
    return {
        "lag1_acf": float(np.corrcoef(yd[1:], yd[:-1])[0, 1]),
        "beta_hat": sc["beta_hat"], "beta_ci_lo": sc["beta_ci_95"][0], "beta_ci_hi": sc["beta_ci_95"][1],
        "se_ratio": ts["se_ratio_in_ci"],
        "rej_mk": bool(C.mann_kendall(t, y)["p_value"] < 0.05),
        "rej_sk": bool(C.seasonal_kendall(t, y)["p_value"] < 0.05),
        "rej_ougls": bool(C.ou_gls_trend(t, y, s)["p_value"] < 0.05),
        "rej_fgta_plugin": bool(abs(g["theta_hat"] / g["se"]) > crit),
        "rej_fgta_worstcase": bool(tt.size > 0 and tt.min() > crit),
    }


def null_size_cells(betas=(0.4, 0.8, 1.0, 1.2), n=150, samplings=("monthly", "hourly")) -> list[dict]:
    return [{"beta": b, "n": n, "sampling": s} for b in betas for s in samplings]


def summarize_null_size(df):
    """Rejection rates (%) at nominal 5% and median diagnostics, by cell."""
    df = df[df["error"].fillna("") == ""].copy()
    g = df.groupby(["beta", "sampling"])
    out = g[["lag1_acf", "beta_hat", "se_ratio"]].median()
    out["beta_ci_width"] = g["beta_ci_hi"].median() - g["beta_ci_lo"].median()
    for c in [c for c in df.columns if c.startswith("rej_")]:
        out[c + "_pct"] = 100.0 * g[c].apply(lambda s: s.astype(str).str.lower().eq("true").mean())
    out["n_rep"] = g.size()
    out["mc_se_pct_at_5"] = 100.0 * np.sqrt(0.05 * 0.95 / out["n_rep"])
    return out


# --------------------------------------------------------------------------------------------
# Break-test calibration: parametric bootstrap of the break LR under the single-slope fit
# --------------------------------------------------------------------------------------------

def _break_lr_one(args: tuple) -> float:
    t, yb, per_decade = args
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(fit_broken_scaling(t, yb, per_decade=per_decade)["lr_break"])


def break_lr_bootstrap(
    t: np.ndarray,
    y: np.ndarray,
    n_boot: int = 99,
    per_decade: int = 3,
    seed: int = 0,
    n_jobs: int = 1,
    progress: bool = True,
) -> dict:
    """p-value for a scaling break: simulate from the fitted single-slope OU mixture, refit both models.

    Each refit costs about 2 s at N ~ 260 and 8-20 s at N ~ 520 (one core), so n_boot = 49 at N ~ 520
    takes 5-15 min serially. Use n_jobs > 1 to run draws in parallel; progress is printed as it goes.
    """
    rng = np.random.default_rng(seed)
    t = np.asarray(t, dtype=float)
    t_start = time.time()
    obs = fit_broken_scaling(t, y, per_decade=per_decade)
    basis: OUMixtureBasis = obs["basis"]
    sg = obs["single"]
    v = ou_mixture_weights(basis.lam, sg["beta"])
    rho = float(np.exp(sg["zeta"]) * np.sum(v * (-np.expm1(-basis.lam * 30.0))))
    V = basis.cov(v, rho)
    z0 = obs["z0"]
    from scipy import linalg

    c = linalg.cho_factor(V, lower=True)
    sigma2 = float(z0 @ linalg.cho_solve(c, z0)) / z0.size
    L = np.linalg.cholesky(V)
    Q = build_contrast_space(build_nuisance_design(t, harmonics=2)).Q
    # back to data space (Q^T Q = I); nuisance terms are irrelevant on contrasts
    jobs = [(t, Q @ (np.sqrt(sigma2) * (L @ rng.normal(size=z0.size))), per_decade) for _ in range(n_boot)]
    if progress:
        print(f"observed fit done in {time.time() - t_start:.0f} s (N = {t.size}); running {n_boot} bootstrap refits"
              f" on {max(1, n_jobs)} worker(s)", flush=True)
    lr = np.empty(n_boot)
    step = max(1, n_boot // 10)
    if n_jobs > 1:
        with ProcessPoolExecutor(max_workers=n_jobs) as ex:
            for i, val in enumerate(ex.map(_break_lr_one, jobs)):
                lr[i] = val
                if progress and ((i + 1) % step == 0 or i + 1 == n_boot):
                    el = time.time() - t_start
                    print(f"  {i + 1}/{n_boot}  elapsed {el / 60:.1f} min", flush=True)
    else:
        for i, a in enumerate(jobs):
            lr[i] = _break_lr_one(a)
            if progress and ((i + 1) % step == 0 or i + 1 == n_boot):
                el = time.time() - t_start
                print(f"  {i + 1}/{n_boot}  elapsed {el / 60:.1f} min", flush=True)
    return {
        "lr_obs": obs["lr_break"],
        "p_value": float((1 + np.sum(lr >= obs["lr_break"])) / (1 + n_boot)),
        "lr_boot": lr,
        "fit": {k: obs[k] for k in ("single", "broken", "lr_break", "delta_aic")},
    }


# --------------------------------------------------------------------------------------------
# Summaries (pandas)
# --------------------------------------------------------------------------------------------

def mc_se(p: float, n: int) -> float:
    return float(np.sqrt(max(p * (1 - p), 1e-12) / max(n, 1)))


def summarize_beta(df):
    """Bias, RMSE and (if present) profile-interval coverage of each beta estimator, by cell."""
    import pandas as pd

    rows = []
    for key, g in df[df["error"].fillna("") == ""].groupby(["dgp", "mask", "beta"]):
        b = key[2]
        r = {"dgp": key[0], "mask": key[1], "beta": b, "n_rep": len(g)}
        for est in ("fgta", "ls", "haar"):
            e = g[f"{est}_beta"] - b
            r[f"{est}_bias"] = e.mean()
            r[f"{est}_rmse"] = float(np.sqrt(np.mean(e ** 2)))
        if g["fgta_ci_lo"].notna().any():
            ok = g["fgta_ci_lo"].notna()
            r["fgta_ci_cover"] = float(np.mean((g.loc[ok, "fgta_ci_lo"] <= b) & (b <= g.loc[ok, "fgta_ci_hi"])))
            r["fgta_ci_width"] = float(np.mean(g.loc[ok, "fgta_ci_hi"] - g.loc[ok, "fgta_ci_lo"]))
            r["fgta_ci_hits_bound"] = float(np.mean(g.loc[ok, "fgta_ci_hits_bound"].astype(bool)))
        rows.append(r)
    return pd.DataFrame(rows)


def summarize_calib_a(df):
    """Warp-speed size/power of FGTA (pooled bootstrap critical value), chi2 reference, competitors."""
    import pandas as pd

    rows = []
    keys = [k for k in ("dgp", "mask", "beta", "theta", "signal") if k in df.columns]
    for key, g in df[df["error"].fillna("") == ""].groupby(keys):
        crit = float(np.quantile(g["fgta_lr_boot"], 0.95))
        r = dict(zip(keys, key if isinstance(key, tuple) else (key,)))
        n = len(g)
        r.update(
            n_rep=n,
            fgta_reject_warp=float(np.mean(g["fgta_lr"] > crit)),
            fgta_reject_chi2=float(np.mean(g["fgta_lr"] > 3.841458820694124)),
            ougls_reject=float(np.mean(g["ougls_p"] < 0.05)),
            mk_reject=float(np.mean(g["mk_p"] < 0.05)),
            sk_reject=float(np.mean(g["sk_p"] < 0.05)),
            mc_se_at_5pct=mc_se(0.05, n),
            fgta_beta_m0=float(g["fgta_beta_m0"].mean()),
        )
        if "bayes_lo" in g and g["bayes_lo"].notna().any():
            th = float(r["theta"])
            r["bayes_cover"] = float(np.mean((g["bayes_lo"] <= th) & (th <= g["bayes_hi"])))
        rows.append(r)
    return pd.DataFrame(rows)


def summarize_calib_b(df):
    """Case B: sup-LR warp-speed rejection rate and interval coverage.

    With n_boot = 1 (warp speed), intervals are formed from pooled sign-aligned roots
    sign(theta_hat) * (theta* - theta_hat). With n_boot > 1, the per-replicate intervals returned
    by the software are scored directly (preferred for the final answer).
    """
    import pandas as pd

    rows = []
    keys = [k for k in ("dgp", "mask", "beta", "theta", "t0_frac", "n_boot") if k in df.columns]
    for key, g in df[df["error"].fillna("") == ""].groupby(keys):
        r = dict(zip(keys, key if isinstance(key, tuple) else (key,)))
        th = float(r["theta"])
        n = len(g)
        r["n_rep"] = n
        r["mean_theta_hat"] = float(g["theta_hat"].mean())
        r["mean_abs_theta_hat"] = float(g["theta_hat"].abs().mean())
        r["t0_within_183d"] = float(np.mean(np.abs(g["t0_hat"] - g["t0_true"]) <= 183.0))
        if int(r.get("n_boot", 1)) <= 1:
            crit = float(np.quantile(g["sup_lr_boot0"], 0.95))
            r["reject_rate"] = float(np.mean(g["sup_lr"] > crit))
            sg = np.sign(g["theta_hat"]).replace(0, 1)
            d = sg * (g["theta_boot0"] - g["theta_hat"])
            ql, qh = np.quantile(d, [0.025, 0.975])
            lo_p = g["theta_hat"] + np.minimum(sg * ql, sg * qh)
            hi_p = g["theta_hat"] + np.maximum(sg * ql, sg * qh)
            lo_b = g["theta_hat"] - np.maximum(sg * ql, sg * qh)
            hi_b = g["theta_hat"] - np.minimum(sg * ql, sg * qh)
        else:
            r["reject_rate"] = float(np.mean(g["p_value_boot"] <= 0.05))
            lo_p, hi_p = g["ci_pct_lo"], g["ci_pct_hi"]
            lo_b, hi_b = g["ci_basic_lo"], g["ci_basic_hi"]
        r["cover_percentile"] = float(np.mean((lo_p <= th) & (th <= hi_p)))
        r["cover_basic"] = float(np.mean((lo_b <= th) & (th <= hi_b)))
        r["mc_se_at_95pct"] = mc_se(0.95, n)
        rows.append(r)
    return pd.DataFrame(rows)


def summarize_final_case_a(*dfs):
    """Final Case A table: size/power, size-adjusted power and interval coverage, by cell.

    Accepts one or more result frames (e.g. the size and power parts) and concatenates them.
    - `rej_m0` / `rej_m1`: FGTA warp-speed test with the null simulated from the M0 / M1 fit
      (m1 needs runs with null_both=True); `rej_chi2`: naive chi-square reference.
    - `adj_*`: size-adjusted power, using the 95% quantile of each statistic in the matching
      theta = 0 cell (same dgp, mask, beta, signal). Only available in simulation; it compares the
      statistics' detecting ability on equal terms.
    - `cov_fgta_pct` / `cov_fgta_basic`: FGTA percentile / basic 95% interval from pooled warp roots
      theta* - theta_hat; `cov_fgta_stud`: studentized roots (theta* - theta_hat) / SE, which
      removes the spread heterogeneity that pooling across replicates otherwise mixes in;
      `cov_fgta_wald`: plug-in theta_hat +- 1.96 SE at the M1 fit; `cov_ougls`: OU-GLS +- 1.96 SE.
    """
    import pandas as pd

    df = pd.concat(dfs, ignore_index=True)
    df = df[df["error"].fillna("") == ""].copy()
    if "fgta_lr_boot_m1" not in df:
        df["fgta_lr_boot_m1"] = np.nan
    keys = ["dgp", "mask", "beta", "signal"]
    nulls = {k: g for k, g in df[df["theta"] == 0].groupby(keys)}
    rows = []
    for key, g in df.groupby(keys + ["theta"]):
        th = float(key[-1])
        n = len(g)
        c0 = float(np.quantile(g["fgta_lr_boot"], 0.95))
        m1 = g["fgta_lr_boot_m1"].dropna()
        r = dict(zip(keys + ["theta"], key), n_rep=n,
                 rej_m0=float(np.mean(g["fgta_lr"] > c0)),
                 rej_m1=float(np.mean(g["fgta_lr"] > np.quantile(m1, 0.95))) if len(m1) else np.nan,
                 rej_chi2=float(np.mean(g["fgta_lr"] > 3.841458820694124)),
                 rej_ougls=float(np.mean(g["ougls_p"] < 0.05)),
                 rej_mk=float(np.mean(g["mk_p"] < 0.05)),
                 rej_sk=float(np.mean(g["sk_p"] < 0.05)))
        g0 = nulls.get(tuple(key[:-1]))
        if g0 is not None and len(g0) >= 50:
            r["adj_fgta"] = float(np.mean(g["fgta_lr"] > np.quantile(g0["fgta_lr"], 0.95)))
            r["adj_ougls"] = float(np.mean(g["ougls_p"] < np.quantile(g0["ougls_p"], 0.05)))
            r["adj_mk"] = float(np.mean(g["mk_p"] < np.quantile(g0["mk_p"], 0.05)))
        d = g["fgta_theta_boot"] - g["fgta_theta"]
        ql, qh = np.quantile(d, [0.025, 0.975])
        r["cov_fgta_pct"] = float(np.mean((g["fgta_theta"] + ql <= th) & (th <= g["fgta_theta"] + qh)))
        r["cov_fgta_basic"] = float(np.mean((g["fgta_theta"] - qh <= th) & (th <= g["fgta_theta"] - ql)))
        if "fgta_se" in g and g["fgta_se"].notna().all():
            # studentized warp roots: removes the spread heterogeneity between replicates
            u = (g["fgta_theta_boot"] - g["fgta_theta"]) / g["fgta_se"]
            ul, uh = np.quantile(u, [0.025, 0.975])
            r["cov_fgta_stud"] = float(np.mean((g["fgta_theta"] - uh * g["fgta_se"] <= th)
                                               & (th <= g["fgta_theta"] - ul * g["fgta_se"])))
            r["cov_fgta_wald"] = float(np.mean(np.abs(g["fgta_theta"] - th) <= 1.96 * g["fgta_se"]))
        r["cov_ougls"] = float(np.mean(np.abs(g["ougls_theta"] - th) <= 1.96 * g["ougls_se"]))
        r["median_beta_m0"] = float(g["fgta_beta_m0"].median())
        if "fgta_beta_m1" in g:
            r["median_beta_m1"] = float(g["fgta_beta_m1"].median())
        r["mc_se_size"] = mc_se(0.05, n)
        r["mc_se_cov"] = mc_se(0.95, n)
        rows.append(r)
    return pd.DataFrame(rows)


def summarize_final_case_b(df):
    """Final Case B table: summarize_calib_b plus coverage conditional on detection (warp speed)."""
    out = summarize_calib_b(df)
    extra = []
    keys = [k for k in ("dgp", "mask", "beta", "theta", "t0_frac", "n_boot") if k in df.columns]
    for key, g in df[df["error"].fillna("") == ""].groupby(keys):
        th = float(dict(zip(keys, key))["theta"])
        if int(dict(zip(keys, key)).get("n_boot", 1)) <= 1:
            rej = g["sup_lr"] > np.quantile(g["sup_lr_boot0"], 0.95)
            sg = np.sign(g["theta_hat"]).replace(0, 1)
            dd = sg * (g["theta_boot0"] - g["theta_hat"])
            ql, qh = np.quantile(dd, [0.025, 0.975])
            lo_p = g["theta_hat"] + np.minimum(sg * ql, sg * qh)
            hi_p = g["theta_hat"] + np.maximum(sg * ql, sg * qh)
            lo_b = g["theta_hat"] - np.maximum(sg * ql, sg * qh)
            hi_b = g["theta_hat"] - np.minimum(sg * ql, sg * qh)
        else:
            rej = g["p_value_boot"] <= 0.05
            lo_p, hi_p, lo_b, hi_b = g["ci_pct_lo"], g["ci_pct_hi"], g["ci_basic_lo"], g["ci_basic_hi"]
        cp = (lo_p <= th) & (th <= hi_p)
        cb = (lo_b <= th) & (th <= hi_b)
        extra.append({"n_detected": int(rej.sum()),
                      "cover_pct_given_detected": float(cp[rej].mean()) if rej.any() else np.nan,
                      "cover_basic_given_detected": float(cb[rej].mean()) if rej.any() else np.nan})
    import pandas as pd

    return pd.concat([out.reset_index(drop=True), pd.DataFrame(extra)], axis=1)


def summarize_break(df):
    """Scaling-break experiment: beta_hat, SE calibration ratios, and null rejection rates."""
    import pandas as pd

    rows = []
    for key, g in df[df["error"].fillna("") == ""].groupby(["mask", "beta_hi", "beta_lo", "tau_c"]):
        n = len(g)
        crit = float(np.quantile(g["fgta_lr_boot"], 0.95))
        r = dict(zip(["mask", "beta_hi", "beta_lo", "tau_c"], key))
        r.update(
            n_rep=n,
            fgta_beta=float(g["fgta_beta_m0"].mean()),
            # sd(theta_hat) / mean(SE): > 1 means intervals too narrow (anti-conservative)
            oracle_sd_over_se=float(g["oracle_theta"].std() / g["oracle_se"].mean()),
            fgta_sd_over_se=float(g["fgta_theta"].std() / g["fgta_se_plugin"].mean()),
            ougls_sd_over_se=float(g["ougls_theta"].std() / g["ougls_se"].mean()),
            fgta_se_over_oracle_se=float(g["fgta_se_plugin"].mean() / g["oracle_se"].mean()),
            fgta_reject_warp=float(np.mean(g["fgta_lr"] > crit)),
            fgta_reject_chi2=float(np.mean(g["fgta_lr"] > 3.841458820694124)),
            oracle_reject=float(np.mean(np.abs(g["oracle_theta"] / g["oracle_se"]) > 1.96)),
            ougls_reject=float(np.mean(g["ougls_p"] < 0.05)),
            mk_reject=float(np.mean(g["mk_p"] < 0.05)),
            sk_reject=float(np.mean(g["sk_p"] < 0.05)),
            mc_se_at_5pct=mc_se(0.05, n),
        )
        if "broken_beta_hi" in g and g["broken_beta_hi"].notna().any():
            r.update(
                broken_beta_hi=float(g["broken_beta_hi"].mean()),
                broken_beta_lo=float(g["broken_beta_lo"].mean()),
                broken_tau_c_median=float(g["broken_tau_c"].median()),
                broken_sd_over_se=float(g["broken_theta"].std() / g["broken_se"].mean()),
                mean_lr_break=float(g["lr_break"].mean()),
            )
        rows.append(r)
    return pd.DataFrame(rows)
