"""Roadmap B3: is the unknown-date step scan (fgta_wq.step_scan) calibrated, how much power does not knowing the
date cost, and how well are the date and size recovered?

DGPs from trend_calibration.py (25 yr of monthly grabs with gaps; 1/f^beta + 25% nugget, or the flow-driven
storage_mod catchment, or a two-pool OU spectrum). Changes are in units of the SD of y:
  step   a level step of `size` SD at a fraction `at` of the record
  trend  a linear change of 1 SD over the record (no step)
X0 = intercept + 2 harmonics (+ flow terms for storage_mod), plus a trend column where marked "+trend in X0".
step_scan defaults: null replicates from the posterior of the no-step fit, interval replicates from the posterior
of the best-date fit. (An earlier run with the null taken from the best-date fit is kept in
b3_step_scan_h1null_output.txt: it over-rejected at beta 0.5 and 1.5.)
Per scenario (records as given, B = 199 null and 199 interval replicates, trim 15%):
  rej     share of records with p_boot < 0.05 (the false-positive rate when there is no step)
  known   for steps: rejection of the known-date test (signal_test with the true step column), same records
  |date err|  median |estimated - true date| in years (steps only)
  date cov    share of records whose 90% date interval contains the true date (steps only)
  size cov    share whose 90% size interval contains the true size (steps only)
  size bias   median (estimated - true size) / true size (steps only)
Usage: python b3_step_scan.py [records] [B]     (set B3_CACHE=DIR to make a run resumable)
"""
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

warnings.filterwarnings("ignore")
import numpy as np

import fgta_wq as fw
from fgta_wq.design import trend_column

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trend_calibration import gen  # noqa: E402

CACHE = os.environ.get("B3_CACHE")
# name: (dgp, change kind, size in SD, position, trend in X0, null kind)
SCEN = {
    "null, beta 0.5": ("pure_b05", None, 0, 0, False, "h0post"),
    "null, beta 1.0": ("pure_b10", None, 0, 0, False, "h0post"),
    "null, beta 1.5": ("pure_b15", None, 0, 0, False, "h0post"),
    "null, heavy-tailed nugget": ("heavy_nugget", None, 0, 0, False, "h0post"),
    "null, beta 1.0, +trend in X0": ("pure_b10", None, 0, 0, True, "h0post"),
    "null, storage_mod": ("storage_mod", None, 0, 0, False, "h0post"),
    "null, two-pool OU": ("ou2", None, 0, 0, False, "h0post"),
    "1-SD trend, no trend in X0": ("pure_b10", "trend", 1.0, 0, False, "h0post"),
    "1-SD trend, +trend in X0": ("pure_b10", "trend", 1.0, 0, True, "h0post"),
    "1-SD step at 40%": ("pure_b10", "step", 1.0, 0.4, False, "h0post"),
    "1-SD step at 80%": ("pure_b10", "step", 1.0, 0.8, False, "h0post"),
    "2-SD step at 40%": ("pure_b10", "step", 2.0, 0.4, False, "h0post"),
    "2-SD step at 40%, +trend in X0": ("pure_b10", "step", 2.0, 0.4, True, "h0post"),
    "1-SD step at 40%, beta 0.5": ("pure_b05", "step", 1.0, 0.4, False, "h0post"),
    "1-SD step at 40%, storage_mod": ("storage_mod", "step", 1.0, 0.4, False, "h0post"),
}


def trial(args):
    name, seed, B = args
    key = "".join(ch if ch.isalnum() else "_" for ch in name)
    f_c = os.path.join(CACHE, f"{key}_{seed}_{B}.npy") if CACHE else None
    if f_c and os.path.exists(f_c):
        return np.load(f_c)
    dgp, kind, size, at, trX0, null = SCEN[name]
    t, y, X0, _ = gen(dgp, seed, 0.0)
    sd = y.std()
    t_true = np.nan
    if kind == "trend":
        y = y + size * sd * (t - t.mean()) / (t.max() - t.min())
    elif kind == "step":
        t_true = t.min() + at * (t.max() - t.min())
        y = y + size * sd * (t >= t_true)
    if trX0:
        X0 = np.column_stack([X0, trend_column(t)])
    r = fw.step_scan(t, y, X0, B=B, rng=seed + 1, null=null, ci=kind == "step")
    out = [r.p_boot < 0.05, np.nan, np.nan, np.nan, np.nan, np.nan, r.fit_h1.beta]
    if kind == "step":
        k = fw.signal_test(t, y, X0, (t >= t_true).astype(float), B=B, rng=seed + 2, ci=False)
        # the true change point lies between two samples; any date in (prev, day] is the same step
        prev = t[t < t_true].max()
        nxt = t[t >= t_true].min()
        err = 0.0 if r.prev_day < t_true <= r.day else min(abs(r.day - nxt), abs(r.prev_day - prev)) / 365.25
        out[1:6] = [k.p_boot < 0.05, err, r.day_ci[0] <= nxt <= r.day_ci[1],
                    r.size_ci[0] <= size * sd <= r.size_ci[1], (r.size - size * sd) / (size * sd)]
    out = np.array(out, float)
    if f_c:
        np.save(f_c, out)
    return out


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    NTR = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    B = int(sys.argv[2]) if len(sys.argv) > 2 else 199
    if CACHE:
        os.makedirs(CACHE, exist_ok=True)
    print(f"# {NTR} records per scenario; B = {B}; trim 15%; 25 yr monthly grabs; sizes in SD of y; 90% intervals")
    print(f"{'scenario':32s} {'rej':>6s} {'(MC SE)':>8s} {'known':>6s} {'|date err| yr':>13s} {'date cov':>8s} "
          f"{'size cov':>8s} {'size bias':>9s} {'med beta':>8s}")
    for sc in SCEN:
        jobs = [(sc, 10007 * i + 3, B) for i in range(NTR)]
        with ProcessPoolExecutor(int(os.environ.get("NWORK", 4))) as ex:
            R = np.array(list(ex.map(trial, jobs)), float)
        m = R[:, 0].mean()
        f = lambda j, fmt: format(np.nanmedian(R[:, j]) if j in (2, 5) else np.nanmean(R[:, j]), fmt) \
            if np.isfinite(R[:, j]).any() else "-"
        print(f"{sc:32s} {m:6.3f} {f'({np.sqrt(m * (1 - m) / NTR):.3f})':>8s} {f(1, '6.3f'):>6s} {f(2, '13.2f'):>13s} "
              f"{f(3, '8.3f'):>8s} {f(4, '8.3f'):>8s} {f(5, '+9.2f'):>9s} {np.median(R[:, 6]):8.2f}", flush=True)
