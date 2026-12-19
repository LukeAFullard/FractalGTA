"""The trend tests in common use, on the *same simulated records* as trend_calibration.py (same generator, same
seeds), so the fgta_wq rows can be read straight from trend_calibration_output.txt.

Each method is given the same mean model as fgta_wq (level + 2 harmonics [+ same-day Q, Q^2, S90, S1095]):
  OLS     OLS t-test on the trend (serial correlation ignored)
  WBT     OLS slope with a moving-block bootstrap SE (blocks of ~200 days, B = 200), as in the WRTDS bootstrap test
  SK      Seasonal Kendall (12 monthly seasons) on the residuals of the mean model without the trend
  HR-MK   Hamed and Rao (1998) modified Mann-Kendall on the same residuals (the usual autocorrelation-corrected MK,
          treating the irregular samples as an evenly spaced series)
  LTP-MK  Hamed (2008) Mann-Kendall under the scaling hypothesis (long-term persistence) on the same residuals, as
          in HKprocess::MannKendallLTP (again treating the samples as evenly spaced)
  CAR1    REML GLS with continuous-time AR(1) covariance + nugget and a plug-in t-test (the error model of GAM-based
          trend tools)
The methods are implemented in ../baselines.py.

Usage: python standard_methods.py [trials]
"""
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import stats

from fgta_wq.design import trend_column

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from baselines import block_boot, car1, hamed_ltp, hamed_rao, ols_fit, seasonal_kendall  # noqa: E402
from trend_calibration import gen  # noqa: E402

warnings.filterwarnings("ignore")
METHODS = ["OLS", "WBT", "SK", "HR-MK", "LTP-MK", "CAR1"]


def trial(args):
    dgp, seed, trend_sd = args
    t, y, X0, _ = gen(dgp, seed, trend_sd)
    X = np.column_stack([X0, trend_column(t)])
    j = X.shape[1] - 1
    rng = np.random.default_rng(seed + 1)
    b, cov, _ = ols_fit(X, y)
    p_ols = 2 * stats.t.sf(abs(b[j] / np.sqrt(cov[j, j])), len(y) - X.shape[1])
    p_wbt = 2 * stats.norm.sf(abs(b[j] / block_boot(t, y, X, j, rng)))
    _, _, r0 = ols_fit(X0, y)
    return [p_ols, p_wbt, seasonal_kendall(t, r0), hamed_rao(r0), hamed_ltp(r0), car1(t, y, X, j)]


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    NTR = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    scen = [(d, 0.0) for d in ["pure_b05", "pure_b10", "pure_b15", "ou2", "heavy_nugget", "storage_dom",
                                "storage_mod"]] + [("pure_b10", 1.0), ("storage_mod", 1.0)]
    print(f"# {NTR} records per row; same records as trend_calibration.py. Rejection rate at 5% "
          "(trend 0: false-positive rate; trend 1: raw power).")
    print(f"{'DGP':13s} {'trend':>5s} " + " ".join(f"{m:>6s}" for m in METHODS))
    for dgp, tr in scen:
        jobs = [(dgp, 10007 * i + (5 if tr else 0), tr) for i in range(NTR)]
        with ProcessPoolExecutor(int(os.environ.get("NWORK", 4))) as ex:
            R = np.array(list(ex.map(trial, jobs, chunksize=2)), dtype=float)
        rej = (R < 0.05).mean(0)
        print(f"{dgp:13s} {tr:5.1f} " + " ".join(f"{100 * x:5.1f}%" for x in rej), flush=True)
