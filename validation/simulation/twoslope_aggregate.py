"""Exploratory alternative to two slopes: test block means (weekly or 30-day) of a daily record with the default model.

Written after twoslope_calibration.py failed. Averaging over blocks removes the short periods where storms and
recessions steepen the spectrum, so a single power law needs to describe only the long periods, which are the ones
that carry a trend. Same records and seeds as the null rows of twoslope_calibration.py (twoslope_diagnose.gen).
A block is kept when at least half of its days have data; its time is the mean of its days.
--trend TREND adds a trend of TREND noise SD over the record (as the power rows of twoslope_calibration.py, with its
seeds); --nodaily skips the daily test. Interval widths are of the 95% interval for the slope per year.
Usage: python twoslope_aggregate.py OUT.csv N [--trend TREND] [--nodaily] noise [noise ...]
"""
import os
import sys
import zlib

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fgta_wq as fw  # noqa: E402
from fgta_wq.design import harmonics, trend_column  # noqa: E402
from twoslope_diagnose import gen  # noqa: E402

B = 199


def blocks(t, y, width):
    k = np.floor(t / width).astype(int)
    df = pd.DataFrame(dict(k=k, t=t, y=y)).groupby("k").agg(t=("t", "mean"), y=("y", "mean"), n=("y", "size"))
    df = df[df.n >= width / 2]
    return df.t.to_numpy(), df.y.to_numpy()


def trial(noise, seed, years=3.0, trend=0.0, daily=True):
    t, y, _, _ = gen(noise, seed, years)
    y = y + trend * (t - t.mean()) / (t.max() - t.min())
    out = dict(noise=noise, seed=seed, trend=trend)
    for name, width in (("daily", None), ("weekly", 7), ("monthly", 30))[0 if daily else 1:]:
        tt, yy = (t, y) if width is None else blocks(t, y, width)
        X0 = np.column_stack([np.ones(tt.size), harmonics(tt, 2)])
        r = fw.signal_test(tt, yy, X0, trend_column(tt), B=B, rng=seed)
        out[f"p_{name}"] = r.p_boot
        out[f"beta_{name}"] = r.fit_h1.beta
        out[f"n_{name}"] = tt.size
        lo, hi = r.ci(0.95)
        out[f"width_{name}"] = hi - lo
    return out


if __name__ == "__main__":
    outf, N = sys.argv[1], int(sys.argv[2])
    args, trend, daily = sys.argv[3:], 0.0, True
    if args[0] == "--trend":
        trend, args = float(args[1]), args[2:]
    if args[0] == "--nodaily":
        daily, args = False, args[1:]
    rows = []
    for noise in args:
        for i in range(N):
            rows.append(trial(noise, 1009 * i + zlib.crc32(f"{noise}{trend}".encode()) % 997, trend=trend, daily=daily))
            if len(rows) % 10 == 0:
                pd.DataFrame(rows).to_csv(outf, index=False)
                print(len(rows), flush=True)
    pd.DataFrame(rows).to_csv(outf, index=False)
