"""Calibration and power of the two-slope noise option (noise="twoslope") on simulated dense records.

Written, with its criterion, before the first run. Revised before that run, when the option was rebuilt: the
two-slope family is now 238 shapes, evaluated one at a time, of which the engine keeps those holding all but 0.1% of
the posterior weight (at most 40); the criterion is unchanged.
Records: 3 years of daily values with about 10% of days missing in 6 gaps (sensor outages); an annual cycle; noise of
unit variance; design intercept + 2 harmonics; tested column: linear trend.
Noises (spectrum shape; white share):
  pl10        1/f^1.0 at all periods; 25% white                      (the single-slope model is right)
  ts_typical  f^-2.5 at periods shorter than 14 d, 1/f^1.0 beyond; 10% white
  ts_flat     f^-2.0 below 30 d, f^-0.5 beyond; 10% white
  ts_offgrid  f^-2.2 below 20 d, f^-1.2 beyond; 10% white         (exponents and break between grid points)
  ts_steep    f^-2.5 below 7 d, f^-1.5 beyond; 10% white
Tests: default (single power law, null "h1") and noise="twoslope" (null "h1post"), B = 199, same records.
Criterion for noise="twoslope", every noise: false-positive rate at 5% at most 7.5%, and its exact binomial 95%
interval includes 5%.
Reported without a criterion: the default test's rates; power and median interval width (two-slope / default) for
a trend of 0.5 noise SD over the record in ts_typical and ts_offgrid; the median share of the two-slope posterior
weight held by the kept shapes.
Usage: python twoslope_calibration.py [null_trials] [power_trials] [B]
"""
import os
import sys
import zlib

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import stats

import fgta_wq as fw
import twoslope_engine as te
from fgta_wq.covariance import M_DEFAULT
from fgta_wq.design import harmonics, trend_column

YEARS = 3
NOISES = {"pl10": (None, 1.0, None, 0.25), "ts_typical": (14, 1.0, 2.5, 0.10), "ts_flat": (30, 0.5, 2.0, 0.10),
          "ts_offgrid": (20, 1.2, 2.2, 0.10), "ts_steep": (7, 1.5, 2.5, 0.10)}


def gen(noise, seed, trend_sd):
    per, b_lo, b_hi, white = NOISES[noise]
    rng = np.random.default_rng(seed)
    nd = int(YEARS * 365.25)
    f = np.fft.rfftfreq(M_DEFAULT, d=1.0)
    g = f[1:]
    S = np.zeros_like(f)
    S[1:] = g ** -b_lo if per is None else np.where(g >= 1.0 / per, g ** -b_hi, (1.0 / per) ** -b_hi * (g * per) ** -b_lo)
    z = (rng.standard_normal(S.size) + 1j * rng.standard_normal(S.size)) * np.sqrt(S / 2.0)
    z[0] = 0.0
    x = np.fft.irfft(z, n=M_DEFAULT)
    s0 = int(rng.integers(0, M_DEFAULT - nd))
    x = x[s0:s0 + nd]
    keep = np.ones(nd, bool)
    for _ in range(6):                                               # 6 outages, about 10% of days in all
        a = int(rng.integers(0, nd - 30))
        keep[a:a + int(rng.integers(5, 32))] = False
    t = np.flatnonzero(keep).astype(float)
    x = x[keep]
    x = x / x.std()
    e = np.sqrt(1 - white) * x + np.sqrt(white) * rng.standard_normal(t.size)
    y = e + 0.6 * np.sin(2 * np.pi * t / 365.25) + trend_sd * (t - t.mean()) / (t.max() - t.min())
    return t, y


def trial(args):
    noise, seed, trend_sd, B = args
    t, y = gen(noise, seed, trend_sd)
    X0 = np.column_stack([np.ones(t.size), harmonics(t, 2)])
    tr = trend_column(t)
    out = []
    for noise_kw in ("powerlaw", "twoslope"):
        eng = te.FractalEngine(t, y, X0, tr[:, None], noise=noise_kw)
        r = te.signal_test(t, y, X0, tr, B=B, rng=seed, engine=eng)
        out += [r.p_boot < 0.05, r.ci95[1] - r.ci95[0]]
    return out + [eng.extra_kept_mass]


if __name__ == "__main__":
    NULL = int(sys.argv[1]) if len(sys.argv) > 1 else 150
    POW = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    B = int(sys.argv[3]) if len(sys.argv) > 3 else 199
    print(f"# {YEARS}-year daily records, B = {B}; {NULL} records per null row, {POW} per power row")
    print(f"{'noise':11s} {'trend':>5s} {'default':>8s} {'two-slope':>10s} {'95% interval':>14s} {'criterion':>9s} "
          f"{'width ratio':>11s} {'kept weight':>11s}")
    rows = [(n, 0.0, NULL) for n in NOISES] + [(n, 0.5, POW) for n in ("ts_typical", "ts_offgrid")]
    with ProcessPoolExecutor(int(os.environ.get("NWORK", 4))) as ex:
        for noise, tsd, ntr in rows:
            jobs = [(noise, 1009 * i + zlib.crc32(f"{noise}{tsd}".encode()) % 997, tsd, B) for i in range(ntr)]
            R = np.array(list(ex.map(trial, jobs)), float)
            k = int(R[:, 2].sum())
            lo, hi = stats.binomtest(k, ntr).proportion_ci(0.95, method="exact")
            crit = "" if tsd else ("pass" if R[:, 2].mean() <= 0.075 and lo <= 0.05 <= hi else "FAIL")
            print(f"{noise:11s} {tsd:5.1f} {R[:, 0].mean():8.1%} {R[:, 2].mean():10.1%} {lo:6.1%}-{hi:6.1%} "
                  f"{crit:>9s} {np.median(R[:, 3] / R[:, 1]):11.2f} {np.median(R[:, 4]):11.3f}", flush=True)
