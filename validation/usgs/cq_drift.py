"""Real data: has the concentration-discharge (C-Q) response changed over 1995-2025?

A pre-specified, date-free hypothesis that needs no external records: x1 = logQ x time (`fgta_wq.cq_drift`), tested
with the calibrated `signal_test` on top of the full sponge-normalised model (level, season, logQ, logQ^2, S90,
S1095, trend). A change in C-Q slope means the SOURCE mix changed (e.g. point-source dilution weakening, or
mobilisation strengthening), not just the weather.

The placebo study (placebo_calibration.py) puts this test's real-data false-positive rate at about 5%, so about 4 of
77 series are expected at p < 0.05 by chance.

Robustness (--robust): adds (log Q)^3, a storm-sample flag and log Q x season (cos, sin) to X0, so that C-Q
curvature, storm-targeted sampling that changes over time, or a seasonal C-Q response combined with shifting
sampling seasons cannot masquerade as a C-Q slope change.

Usage: python cq_drift.py OUTDIR CACHE [B] [--robust]   (prints the summary: save it as cq_drift_output.txt or
cq_drift_robust_output.txt)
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
import usgs_data as ud  # noqa: E402
import fgta_wq as fw  # noqa: E402
from fgta_wq.design import harmonics, trend_column  # noqa: E402


ROBUST = "--robust" in sys.argv


def run_series(args):
    wq_site, q_site, label, sp, cache, B = args
    data = ud.load_series(wq_site, q_site, sp, cache)
    if data is None:
        return None
    g, t, y, feats, _, _ = data
    logq = feats["flow"][:, 0]
    X0 = np.column_stack([np.ones(t.size), harmonics(t, 2), feats["flow"], feats["sponge"], trend_column(t)])
    if ROBUST:
        q3 = logq ** 3
        extra = [(q3 - q3.mean()) / q3.std(), logq[:, None] * harmonics(t, 1)]
        storm = g.storm.to_numpy().astype(float)
        if 0 < storm.mean() < 1:
            extra.append(storm - storm.mean())
        X0 = np.column_stack([X0] + extra)
    r = fw.signal_test(t, y, X0, fw.cq_drift(t, logq), B=B, rng=zlib.crc32(f"cq{label}{sp}".encode()))
    # C-Q slope (per SD of log Q) at the start and end of the record, from the same fit
    span = (t.max() - t.min()) / 365.25
    eng = fw.FractalEngine(t, y, np.column_stack([X0, fw.cq_drift(t, logq)]), None)
    f = eng.fit(False)
    from scipy.linalg import cho_factor, cho_solve
    from fgta_wq.covariance import cov_matrix, lag_matrix
    X = eng.X0
    K = cov_matrix(eng.betas[f.bi], lag_matrix(t), eng.M) / eng.sc[f.bi] + f.eta * np.eye(t.size)
    cf = cho_factor(K)
    b = np.linalg.solve(X.T @ cho_solve(cf, X), X.T @ cho_solve(cf, y))
    slope_mid = b[5]                      # logQ column (after level + 4 harmonics)
    return dict(site=label, species=sp, N=t.size, years=span, beta=r.fit_h1.beta,
                cq_slope_mid=slope_mid, cq_change_per_decade=10 * r.estimate,
                ci_lo_per_decade=10 * r.ci95[0], ci_hi_per_decade=10 * r.ci95[1],
                cq_slope_start=slope_mid - r.estimate * span / 2, cq_slope_end=slope_mid + r.estimate * span / 2,
                p_boot=r.p_boot, p_plugin=r.p_plugin, p_direction=r.p_direction, category=r.category)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    outdir, cache = Path(args[0]), Path(args[1])
    B = int(args[2]) if len(args) > 2 else 499
    outdir.mkdir(parents=True, exist_ok=True)
    jobs = [(w, q, lab, sp, cache, B) for w, q, lab in ud.SITES for sp in ud.SPECIES]
    with ProcessPoolExecutor(4) as ex:
        rows = [r for r in ex.map(run_series, jobs) if r is not None]
    df = pd.DataFrame(rows)
    df.to_csv(outdir / ("cq_drift_robust_rows.csv" if ROBUST else "cq_drift_rows.csv"), index=False)
    n = len(df)
    k = int((df.p_boot < 0.05).sum())
    print(f"# Gradual change in the C-Q slope, 1995-2025, {n} USGS series (calibrated bootstrap, B={B})"
          + (" -- ROBUST model: + (logQ)^3, storm flag, logQ x season" if ROBUST else ""))
    print(f"# p_boot < 0.05: {k}/{n}; expected by chance {0.05 * n:.1f}; binomial P(>= {k} | 5%) = "
          f"{stats.binom.sf(k - 1, n, 0.05):.2g}")
    print(f"# p_boot < 0.01: {(df.p_boot < 0.01).sum()}/{n} (expected {0.01 * n:.1f})")
    print("\n# by species: series with p_boot < 0.05 (of n), and median C-Q slope (log10 C per SD log Q)")
    for sp, d in df.groupby("species"):
        print(f"{sp:5s} {int((d.p_boot < 0.05).sum())}/{len(d)}  median slope {d.cq_slope_mid.median():+.3f}")
    print("\n# series with p_boot < 0.05 (slope = d log10 C / d SD(log Q); change per decade, 95% CI)")
    cols = ["site", "species", "cq_slope_start", "cq_slope_end", "cq_change_per_decade", "ci_lo_per_decade",
            "ci_hi_per_decade", "p_boot", "category"]
    sig = df[df.p_boot < 0.05].sort_values("p_boot")[cols]
    print(sig.to_string(index=False, float_format=lambda v: f"{v:+.3f}"))
