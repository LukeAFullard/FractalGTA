"""Roadmap B1: calibration and power of the pre-specified concentration-discharge (C-Q) change tests.

A change in how concentration responds to flow is a classic human signature: point sources dilute (negative C-Q
slope), so removing one flattens the slope. Review T4 found that a GRADUAL C-Q drift is flagged as a dated
'regime flip' 28% of the time by a plug-in test. This study checks the calibrated versions in fgta_wq.

DGP (as trend_calibration.py 'storage_mod', 25 yr monthly grabs): daily log Q ~ 1/f^0.9; concentration =
slope(t) * logQ + Gamma(2, mean 2 yr) storage of logQ + 1/f^1 noise + 50%-SD nugget + season.
  null   slope constant (0.3)
  drift  slope changes linearly from 0.45 to 0.15 over the record (no event)
  step   slope 0.45 before mid-record, 0.15 after (an event at the known date)
Model X0: level, 2 harmonics, logQ, logQ^2, S90, S1095, trend. Tests (calibrated signal_test, B=199):
  cq_drift            x1 = logQ x time                              (gradual C-Q change?)
  cq_step             x1 = logQ x step(mid), step(mid) added to X0  (C-Q change at the date?)
  cq_step|drift       as cq_step with cq_drift also in X0           (change AT the date beyond any drift?)

Usage: python b1_change_tests.py [trials]
"""
import sys

import numpy as np
from scipy.stats import gamma as gam
from concurrent.futures import ProcessPoolExecutor

import fgta_wq as fw
from fgta_wq.design import ewma, harmonics, trend_column

YRS, BURN = 25, 5


def gen(scen, seed):
    rng = np.random.default_rng(seed)
    nd = int((YRS + BURN) * 365.25)
    n = YRS * 12
    t = np.rint(15 + np.arange(n) * 365.25 / 12 + rng.uniform(-10, 10, n)).astype(int)
    t = np.unique(t[rng.random(n) > 0.15]) + int(BURN * 365.25)
    lq = fw.simulate_daily(0.9, nd, rng)
    lq = lq / lq.std()
    k = gam.pdf(np.arange(4 * 365), a=2.0, scale=365.0)
    G = np.convolve(lq, k / k.sum())[:nd]
    noise = fw.simulate_daily(1.0, nd, rng)
    noise = noise / noise.std()
    days = np.arange(nd)
    t_lo, t_hi = t.min(), t.max()
    mid = t_lo + 0.5 * (t_hi - t_lo)
    if scen == "null":
        slope = np.full(nd, 0.3)
    elif scen == "drift":
        slope = 0.45 - 0.30 * np.clip((days - t_lo) / (t_hi - t_lo), 0, 1)
    else:
        slope = np.where(days >= mid, 0.15, 0.45)
    c = slope * lq + 0.6 * G / G[t].std() + noise
    y = c[t]
    y = y + 0.5 * y.std() * rng.standard_normal(t.size) + 0.6 * np.sin(2 * np.pi * t / 365.25)
    q0 = lq[t]
    S = np.column_stack([ewma(lq, 90)[t], ewma(lq, 1095)[t]])
    S = (S - S.mean(0)) / S.std(0)
    tf = t.astype(float)
    X0 = np.column_stack([np.ones(t.size), harmonics(tf, 2), q0, q0 ** 2 - np.mean(q0 ** 2), S, trend_column(tf)])
    return tf, y, X0, q0, mid


def trial(args):
    scen, seed, B = args
    t, y, X0, q0, mid = gen(scen, seed)
    drift = fw.cq_drift(t, q0)
    x_step, nuis = fw.cq_step(t, q0, mid)
    sig = {"cq_drift": drift, "cq_step": (x_step, nuis), "cq_step|drift": (x_step, np.column_stack([nuis, drift]))}
    tab = fw.change_tests(t, y, X0, sig, B=B, rng=seed, ci=False)
    return [r.p_boot < 0.05 for r in tab.results] + [r.p_plugin < 0.05 for r in tab.results]


if __name__ == "__main__":
    NTR = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    B = 199
    print(f"# {NTR} trials per scenario, B={B}; rejection rate at 5% (bootstrap / plug-in)")
    print(f"{'truth':8s} {'cq_drift':>16s} {'cq_step':>16s} {'cq_step|drift':>16s}")
    for scen in ["null", "drift", "step"]:
        jobs = [(scen, 7727 * i + {"null": 1, "drift": 2, "step": 3}[scen], B) for i in range(NTR)]
        with ProcessPoolExecutor(4) as ex:
            R = np.array(list(ex.map(trial, jobs, chunksize=2)), dtype=float)
        m = R.mean(0) * 100
        print(f"{scen:8s} " + " ".join(f"{m[i]:6.1f}% / {m[i + 3]:5.1f}%" for i in range(3)), flush=True)
