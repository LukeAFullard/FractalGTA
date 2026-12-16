"""Is a human change easier to detect when its shape and date are specified in advance?

Same 1/f^1 + 25% nugget DGP as trend_calibration.py (pure_b10, 25 yr monthly grabs). The same total change
(1 SD of y over the record) is added as (a) a linear trend or (b) a step at a known date (mid-record, or
year 18). Each is tested with the matching column via the calibrated fgta_wq.signal_test (B=199).
Also: the false-positive rate of the step test with no change, and what happens when a step is tested
with a linear-trend column (wrong shape).

Usage: python step_vs_trend_power.py [trials]
"""
import os
import sys

import numpy as np
from concurrent.futures import ProcessPoolExecutor

import fgta_wq as fw
from fgta_wq.design import trend_column
from trend_calibration import gen


def run(args):
    kind, seed = args
    t, y, X0, _ = gen("pure_b10", seed, 0.0)
    sd = y.std()
    t0_mid = t.min() + 0.5 * (t.max() - t.min())
    t0_late = t.min() + 18 / 25 * (t.max() - t.min())
    lin = (t - t.mean()) / (t.max() - t.min())
    if kind == "trend":
        y2, x1 = y + sd * lin, trend_column(t)
    elif kind == "step_mid":
        y2, x1 = y + sd * (t >= t0_mid), (t >= t0_mid).astype(float)
    elif kind == "step_late":
        y2, x1 = y + sd * (t >= t0_late), (t >= t0_late).astype(float)
    elif kind == "step_null":
        y2, x1 = y, (t >= t0_mid).astype(float)
    elif kind == "step_as_trend":
        y2, x1 = y + sd * (t >= t0_mid), trend_column(t)
    r = fw.signal_test(t, y2, X0, x1, B=199, rng=seed, ci=False)
    return r.p_boot < 0.05


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 150
    print(f"# {n} trials each; pure 1/f^1 + 25% nugget, 25 yr monthly; total change = 1 SD of y")
    print(f"{'scenario':16s} {'rejection rate (p_boot<0.05)':>30s}")
    for kind in ["step_null", "trend", "step_mid", "step_late", "step_as_trend"]:
        with ProcessPoolExecutor(int(os.environ.get("NPROC", "1"))) as ex:
            rej = np.array(list(ex.map(run, [(kind, 10007 * i + 11) for i in range(n)])))
        m = rej.mean()
        print(f"{kind:16s} {100 * m:22.1f}% (MC SE {100 * np.sqrt(m * (1 - m) / n):.1f})", flush=True)
