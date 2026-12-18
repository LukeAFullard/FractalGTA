"""Trend tests and beta on left-censored records (values below a reporting limit): are the false-positive rate
and the bias unchanged at 30-50% censoring?

DGPs from trend_calibration.py (25 yr of monthly grabs, log scale). Reporting limits are set from quantiles of the
trend-free record, so a trend does not change where the limit sits:
  const 30%            one limit at the 30% quantile
  falling 45->15%      limit at the 45% quantile in the first half of the record, the 15% quantile after (a lab
                       that improves its method; about 30% censored overall). Naive methods turn this into a trend.
  falling 65->35%      the same, about 50% censored (beyond the 40% often used as an exclusion rule)
Methods, on the same records (x1 = linear trend, B bootstrap replicates):
  true        signal_test on the uncensored values (reference)
  half        substitute half the limit, then signal_test (baselines.half_limit)
  tobit       independent-errors Tobit conditional mean, then signal_test (baselines.tobit_impute)
  kriging     kriging imputation (fgta_wq.impute_censored), then signal_test
  kriging+cb  fgta_wq.censored_signal_test: replicates censored at the same limits and re-imputed (what fgta_wq uses)
Metrics: rejection rate at 5% (false-positive rate when there is no trend, power otherwise), mean slope error in SD
of y over the record (bias), 95% CI coverage, median beta (REML fit with the trend; compare with "true").
Usage: python censoring.py [records] [B]     (CACHE=DIR makes a run resumable; NWORK workers)
"""
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

warnings.filterwarnings("ignore")
import numpy as np

import fgta_wq as fw
from fgta_wq.censor import censored_signal_test, impute_censored
from fgta_wq.design import trend_column

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from baselines import half_limit, tobit_impute  # noqa: E402
from trend_calibration import gen  # noqa: E402

CACHE = os.path.join(os.environ["CACHE"], "censoring") if os.environ.get("CACHE") else None
METHODS = ["true", "half", "tobit", "kriging", "kriging+cb"]
# name: (dgp, censoring (q_first, q_second), trend in SD over the record)
SCEN = {
    "beta 1.0, const 30%, no trend": ("pure_b10", (0.30, 0.30), 0.0),
    "beta 1.0, falling 45->15%, no trend": ("pure_b10", (0.45, 0.15), 0.0),
    "beta 0.5, falling 45->15%, no trend": ("pure_b05", (0.45, 0.15), 0.0),
    "beta 1.5, falling 45->15%, no trend": ("pure_b15", (0.45, 0.15), 0.0),
    "storage_mod, falling 45->15%, no trend": ("storage_mod", (0.45, 0.15), 0.0),
    "beta 1.0, falling 65->35%, no trend": ("pure_b10", (0.65, 0.35), 0.0),
    "beta 1.0, const 30%, 1-SD trend": ("pure_b10", (0.30, 0.30), 1.0),
    "beta 1.0, falling 45->15%, 1-SD trend": ("pure_b10", (0.45, 0.15), 1.0),
}


def trial(args):
    name, seed, B = args
    key = "".join(ch if ch.isalnum() else "_" for ch in name)
    f_c = os.path.join(CACHE, f"{key}_{seed}_{B}.npy") if CACHE else None
    if f_c and os.path.exists(f_c):
        return np.load(f_c)
    dgp, (q1, q2), tr = SCEN[name]
    t, y0, X0, _ = gen(dgp, seed, 0.0)
    sd = y0.std()
    L = (t.max() - t.min()) / 365.25
    x1 = trend_column(t)
    slope = tr * sd / L                                       # per yr
    y = y0 + slope * (x1 - x1.mean())
    mid = t.min() + 0.5 * (t.max() - t.min())
    dl = np.where(t < mid, np.quantile(y0, q1), np.quantile(y0, q2))
    cens = y < dl
    yc = np.where(cens, dl, y)
    X = np.column_stack([X0, x1])
    out = []
    for m in METHODS:
        rs = np.random.default_rng(seed + 7)
        if m == "true":
            r = fw.signal_test(t, y, X0, x1, B=B, rng=rs)
        elif m in ("half", "tobit", "kriging"):
            yi = (half_limit(yc, cens, dl) if m == "half" else tobit_impute(yc, cens, X) if m == "tobit"
                  else impute_censored(t, yc, cens, dl, X)[0])
            r = fw.signal_test(t, yi, X0, x1, B=B, rng=rs)
        else:
            r = censored_signal_test(t, yc, cens, dl, X0, x1, B=B, rng=rs)
        out += [r.p_boot < 0.05, (r.estimate - slope) * L / sd, r.ci95[0] <= slope <= r.ci95[1], r.fit_h1.beta]
    out = np.array(out + [cens.mean()], float)
    if f_c:
        np.save(f_c, out)
    return out


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    NTR = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    B = int(sys.argv[2]) if len(sys.argv) > 2 else 199
    if CACHE:
        os.makedirs(CACHE, exist_ok=True)
    print(f"# {NTR} records per scenario; B = {B}; 25 yr monthly grabs; slope error in SD of y over the record")
    print(f"# per method: rejection at 5% | mean slope error | 95% CI coverage | median beta")
    print(f"{'scenario':40s} {'cens':>5s} " + " ".join(f"{m:>27s}" for m in METHODS))
    for sc in SCEN:
        jobs = [(sc, 10007 * i + 13, B) for i in range(NTR)]
        with ProcessPoolExecutor(int(os.environ.get("NWORK", 4))) as ex:
            R = np.array(list(ex.map(trial, jobs)), float)
        cells = []
        for k in range(len(METHODS)):
            rej, err, cov, beta = R[:, 4 * k], R[:, 4 * k + 1], R[:, 4 * k + 2], R[:, 4 * k + 3]
            cells.append(f"{rej.mean():.3f} {err.mean():+.3f} {cov.mean():.2f} {np.median(beta):.2f}")
        print(f"{sc:40s} {R[:, -1].mean():5.2f} " + " ".join(f"{c:>27s}" for c in cells), flush=True)
