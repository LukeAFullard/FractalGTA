"""Departures seen in real records that the noise model does not include: is the trend test still calibrated, and
how much power is lost?

Same records as trend_calibration.py (25 yr, ~255 irregular monthly grabs, 1/f^1 noise + season), with:
  white65 / white80 / white90   nugget (white) share of the noise variance 0.65 / 0.80 / 0.90 (the default
                                record has 0.25; the model's nugget share is capped at 0.8, so 0.9 is outside it)
  seas4 / seas20                noise SD varies smoothly over the year, max/min variance ratio 4 and 20 (one
                                peak per year; real records show 4-20x in 10 of 12 checked)
  dips5 / dips10                one-sided dips: 5% of samples lowered by 3 SD, or 10% by 2 SD (dilution or
                                sampling problems; not symmetric, so not covered by the heavy-tailed-nugget check)
  base                          the default record (trend_calibration.py's pure_b10)
Each null row is run with the default test and with the robust noise option (noise="robust", null="h1post").
Power rows: a trend of 1 SD over the record, default test.
Usage: python stress_tests.py [trials] [B]
"""
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import fgta_wq as fw
from fgta_wq.design import harmonics, trend_column

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trend_calibration as tc  # noqa: E402

WHITE = {"base": 0.25, "white65": 0.65, "white80": 0.80, "white90": 0.90}
SEAS = {"seas4": 4.0, "seas20": 20.0}
DIPS = {"dips5": (0.05, 3.0), "dips10": (0.10, 2.0)}
VARIANTS = {"default": {}, "robust": {"noise": "robust", "null": "h1post"}}


def gen(dgp, seed, trend_sd):
    rng = np.random.default_rng(seed)
    nd = int((tc.YRS + tc.BURN) * 365.25)
    t = tc.mask(rng)
    x = fw.simulate_daily(1.0, nd, rng)[t]
    x = x / x.std()
    w = WHITE.get(dgp, 0.25)
    e = np.sqrt(1 - w) * x + np.sqrt(w) * rng.standard_normal(t.size)
    if dgp in SEAS:
        amp = np.log(SEAS[dgp]) / 4                      # log SD = amp * sin: variance ratio exp(4 amp)
        s = np.exp(amp * np.sin(2 * np.pi * t / 365.25 + rng.uniform(0, 2 * np.pi)))
        e = e * s / np.sqrt(np.mean(s ** 2))
    if dgp in DIPS:
        p, k = DIPS[dgp]
        e = e - k * (rng.random(t.size) < p)
    y = e + 0.6 * np.sin(2 * np.pi * t / 365.25)
    sd = y.std()
    y = y + trend_sd * sd * (t - t.mean()) / (t.max() - t.min())
    X0 = np.column_stack([np.ones(t.size), harmonics(t, 2)])
    return t.astype(float), y, X0, trend_sd * sd / ((t.max() - t.min()) / 365.25)


def trial(args):
    dgp, seed, trend_sd, var, B = args
    t, y, X0, true_slope = gen(dgp, seed, trend_sd)
    r = fw.signal_test(t, y, X0, trend_column(t), B=B, rng=seed, ci=True, **VARIANTS[var])
    return [r.p_boot < 0.05, r.p_plugin < 0.05, r.ci95[0] <= true_slope <= r.ci95[1], r.fit_h1.beta,
            r.fit_h1.nugget_fraction]


if __name__ == "__main__":
    NTR = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    B = int(sys.argv[2]) if len(sys.argv) > 2 else 199
    rows = [(d, 0.0, v) for d in ["base", "white65", "white80", "white90", "seas4", "seas20", "dips5", "dips10"]
            for v in VARIANTS] + [(d, 1.0, "default") for d in ["base", "white80", "seas20", "dips5"]]
    print(f"{NTR} records per row, B = {B}; trend 0 rows give false positives (target 5%), trend 1 rows give power")
    print(f"{'record':8s} {'trend':>5s} {'test':8s} {'rejects':>8s} (95% MC)  {'plug-in':>7s}  CI95 cover  median beta  nugget share")
    for dgp, tr, var in rows:
        jobs = [(dgp, 10007 * i + (5 if tr else 0), tr, var, B) for i in range(NTR)]
        with ProcessPoolExecutor(int(os.environ.get("NWORK", 4))) as ex:
            R = np.array(list(ex.map(trial, jobs, chunksize=2)), dtype=float)
        rej = R[:, 0].mean()
        h = 1.96 * np.sqrt(rej * (1 - rej) / NTR)
        print(f"{dgp:8s} {tr:5.1f} {var:8s} {rej:8.1%} ({max(rej - h, 0):.1%}-{rej + h:.1%})  {R[:, 1].mean():7.1%}  "
              f"{R[:, 2].mean():10.1%}  {np.median(R[:, 3]):11.2f}  {np.median(R[:, 4]):12.2f}", flush=True)
