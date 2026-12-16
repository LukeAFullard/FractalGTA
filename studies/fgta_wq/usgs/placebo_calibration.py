"""Roadmap A1: are the trend tests calibrated on REAL rivers?

Simulation can only show calibration when the simulator is right. Here the data are the 77 real USGS series
and the test signal is a *placebo*: an independent synthetic daily 1/f^b series (b = 0.5, 1.0, 1.5), sampled
on the real grab dates. It cannot have any real relationship with the river, so the true coefficient is
zero and the rejection rate at 5% IS the false-positive rate, with no ground truth needed. A test whose noise
model misses the real rivers' persistence over-rejects, most of all for red (trend-like, b = 1.5) placebos:
this is Granger-Newbold spurious regression, met on real data.

Mean model for every test: level + 2 harmonics + log Q + (log Q)^2 + S90 + S1095 + linear trend (the full
sponge-normalised model used for the decomposition), then the placebo column.

Tests compared on identical (series, placebo) pairs:
  fgta_wq_boot  fgta_wq.signal_test, bootstrap p (B = 199), re-estimating beta and nugget per replicate
  fgta_wq_plug  the same fit, plug-in t-test (for reference)
  ols           OLS t-test
  wbt           OLS with moving-block bootstrap SE (~200-day blocks), WRTDS-bootstrap-like
  car1          REML GLS with continuous-time AR(1) + nugget, plug-in t-test (GAM/gamm-style errors)

Usage: python placebo_calibration.py OUTDIR CACHE [K_per_beta] [B]
Writes OUTDIR/placebo_rows.csv and prints the summary (save it as placebo_calibration_output.txt).
"""
from __future__ import annotations

import os
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "validation"))
import run_usgs_fgta_wq as ru  # noqa: E402
from benchmark_vs_standard import block_boot, car1  # noqa: E402
import fgta_wq as fw  # noqa: E402
from fgta_wq.design import harmonics, trend_column  # noqa: E402

PLACEBO_BETAS = (0.5, 1.0, 1.5)


def placebo(beta, t, rng):
    d = (t - t.min()).astype(int)
    x = fw.simulate_daily(beta, int(d.max()) + 1, rng)[d]
    return (x - x.mean()) / x.std()


def run_series(args):
    wq_site, q_site, label, sp, cache, K, B = args
    data = ru.load_series(wq_site, q_site, sp, cache)
    if data is None:
        return []
    g, t, y, feats, _, _ = data
    X0 = np.column_stack([np.ones(t.size), harmonics(t, 2), feats["flow"], feats["sponge"], trend_column(t)])
    rng = np.random.default_rng(zlib.crc32(f"placebo{label}{sp}".encode()))
    pls = [(b, k, placebo(b, t, rng)) for b in PLACEBO_BETAS for k in range(K)]
    base = fw.FractalEngine(t, y, X0, pls[0][2][:, None])
    rows = []
    for b, k, x1 in pls:
        r = fw.signal_test(t, y, X0, x1, B=B, rng=rng, ci=False, engine=base.with_signal(x1[:, None]))
        X = np.column_stack([X0, x1])
        j = X.shape[1] - 1
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        res = y - X @ coef
        dof = t.size - X.shape[1]
        se_ols = np.sqrt(res @ res / dof * np.linalg.inv(X.T @ X)[j, j])
        rows.append(dict(
            site=label, species=sp, N=t.size, placebo_beta=b, draw=k, beta_hat=r.fit_h1.beta,
            p_fgta_wq_boot=r.p_boot, p_fgta_wq_plug=r.p_plugin,
            p_ols=2 * stats.t.sf(abs(coef[j] / se_ols), dof),
            p_wbt=2 * stats.norm.sf(abs(coef[j] / block_boot(t, y, X, j, rng))),
            p_car1=car1(t, y, X, j)))
    return rows


METHODS = ["fgta_wq_boot", "fgta_wq_plug", "car1", "wbt", "ols"]


def cluster_ci(df, col, nboot=2000, seed=0):
    """95% CI for the rejection rate, resampling whole series (placebos on one series are not independent)."""
    rng = np.random.default_rng(seed)
    grp = df.groupby(["site", "species"])[col]
    s, n = grp.sum().to_numpy(), grp.size().to_numpy()
    idx = rng.integers(0, len(s), (nboot, len(s)))
    r = s[idx].sum(1) / n[idx].sum(1)
    return np.quantile(r, [0.025, 0.975])


def summarise(df):
    out = []
    for m in METHODS:
        df[f"rej_{m}"] = df[f"p_{m}"] < 0.05
    nser = df.groupby(["site", "species"]).ngroups
    out.append(f"# {len(df)} placebo tests on {nser} real USGS series; target rejection rate 5%")
    out.append(f"{'method':14s} {'all':>18s} " + " ".join(f"{'b=' + str(b):>7s}" for b in PLACEBO_BETAS))
    for m in METHODS:
        c = f"rej_{m}"
        lo, hi = cluster_ci(df, c)
        by = df.groupby("placebo_beta")[c].mean()
        out.append(f"{m:14s} {100 * df[c].mean():5.1f}% ({100 * lo:4.1f}-{100 * hi:4.1f}) "
                   + " ".join(f"{100 * by[b]:6.1f}%" for b in PLACEBO_BETAS))
    out.append("\n# by species (all placebo betas pooled)")
    out.append(f"{'species':8s} {'n':>4s} " + " ".join(f"{m:>13s}" for m in METHODS))
    for sp, d in df.groupby("species"):
        out.append(f"{sp:8s} {len(d):4d} " + " ".join(f"{100 * d[f'rej_{m}'].mean():12.1f}%" for m in METHODS))
    ks = stats.kstest(df["p_fgta_wq_boot"], "uniform")
    out.append(f"\n# fgta_wq bootstrap p-values vs Uniform(0,1): KS D={ks.statistic:.3f} (p={ks.pvalue:.3f}; "
               "placebos within a series are dependent, so read the KS p loosely)")
    q = np.quantile(df["p_fgta_wq_boot"], [0.05, 0.1, 0.25, 0.5])
    out.append("# p-value quantiles 5/10/25/50%: " + " ".join(f"{x:.3f}" for x in q) + "  (uniform: 0.05 0.10 0.25 0.50)")
    return "\n".join(out)


if __name__ == "__main__":
    outdir, cache = Path(sys.argv[1]), Path(sys.argv[2])
    K = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    B = int(sys.argv[4]) if len(sys.argv) > 4 else 199
    outdir.mkdir(parents=True, exist_ok=True)
    jobs = [(w, q, lab, sp, cache, K, B) for w, q, lab in ru.SITES for sp in ru.SPECIES]
    rows = []
    with ProcessPoolExecutor(4) as ex:
        for r in ex.map(run_series, jobs):
            rows.extend(r)
            if r:
                print(f"# done {r[0]['site']} {r[0]['species']} N={r[0]['N']}", file=sys.stderr, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(outdir / "placebo_rows.csv", index=False)
    print(summarise(df))
