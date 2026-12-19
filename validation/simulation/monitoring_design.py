"""Monitoring design (fgta_wq.plan.detectable_trend): is the detectable trend it predicts for a planned schedule the
trend that the test really detects with 80% power?

For each design: the calibrated detectable trend (100 simulated records), then 300 new records generated
independently of the engine (Cholesky of the model covariance, beta off the engine's grid) with a decline of exactly
that size, each tested with signal_test (B = 199). Power should be 80% (Monte Carlo SE 2.3 points). The same with the
noise-known (exact GLS) value shows how optimistic a plan that ignores the estimation of the noise would be.
Noise: 1/f^beta plus a 25% white share, within-year SD 0.15 log10 units; season (2 harmonics) as nuisance.
Usage: python monitoring_design.py [records] [B]
"""
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import fgta_wq as fw
from fgta_wq.covariance import cov_matrix, lag_matrix
from fgta_wq.design import harmonics, trend_column
from fgta_wq.plan import NoiseModel, detectable_trend, sampling_days

DESIGNS = [  # (label, years, samples per year, beta)
    ("15 yr monthly, beta 0.55", 15, 12, 0.53),
    ("15 yr monthly, beta 0.95", 15, 12, 0.93),
    ("30 yr monthly, beta 0.95", 30, 12, 0.93),
    ("30 yr monthly, beta 1.4", 30, 12, 1.38),
    ("15 yr every 2 weeks, beta 0.95", 15, 26, 0.93),
]


def power_at(args):
    label, years, per_year, beta, theta, seed, B = args
    rng = np.random.default_rng(seed)
    t = sampling_days(years, per_year, jitter_days=3, missing=0.1, rng=1)
    nm = NoiseModel(beta, 0.25, 0.15)
    a, nug = nm.scales()
    L = np.linalg.cholesky(a * cov_matrix(beta, lag_matrix(t)) + nug * np.eye(t.size))
    X0 = np.column_stack([np.ones(t.size), harmonics(t, 2)])
    x1 = trend_column(t)
    y = L @ rng.standard_normal(t.size) - theta * x1
    return fw.signal_test(t, y, X0, x1, B=B, rng=rng, ci=False).p_boot <= 0.05


if __name__ == "__main__":
    R = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    B = int(sys.argv[2]) if len(sys.argv) > 2 else 199
    print(__doc__.split("Usage:")[0].rstrip())
    print(f"\n{'design':32s} {'n':>4s}  {'noise known':>12s} {'power':>6s}   {'calibrated':>11s} {'power':>6s}   "
          "reported by single records (median, IQR)")
    for i, (label, years, per_year, beta) in enumerate(DESIGNS):
        t = sampling_days(years, per_year, jitter_days=3, missing=0.1, rng=1)
        d = detectable_trend(t, NoiseModel(beta, 0.25, 0.15), calibrate=True, n_records=100, B=B, rng=100 + i)
        with ProcessPoolExecutor(4) as ex:
            pk = np.mean(list(ex.map(power_at, [(label, years, per_year, beta, d.mdt_exact, 10_000 * i + j, B)
                                                for j in range(R)])))
            pc = np.mean(list(ex.map(power_at, [(label, years, per_year, beta, d.mdt_calibrated, 20_000 + 10_000 * i + j, B)
                                                for j in range(R)])))
        lo, hi = d.mdt_reported_range
        print(f"{label:32s} {d.n:4d}  {fw.pct_per_decade(-d.mdt_exact):11.0f}% {100 * pk:5.1f}%   "
              f"{fw.pct_per_decade(-d.mdt_calibrated):10.0f}% {100 * pc:5.1f}%   "
              f"{fw.pct_per_decade(-d.mdt_reported):.0f}% ({fw.pct_per_decade(-hi):.0f}% to {fw.pct_per_decade(-lo):.0f}%)",
              flush=True)
