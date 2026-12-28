"""Exploratory: long-period β from weekly and fortnightly samples. Haar variants and monthly means. (post hoc)

Written after the study 1 results had been read, to answer: would Haar, or a Haar fit restricted to long scales or
with two slopes, or fgta_wq's REML on calendar-month means, read the long-period β better than fgta_wq's REML on the
samples themselves when samples are a week or two apart? Exploratory only: nothing here changes the package, and any
change would need its own protocol and fresh records.

Estimators
  E1      fgta_wq REML on the samples (intercept only), as in study 1
  E1M     fgta_wq REML on calendar-month means of the samples, the averaging modelled exactly (monthly_signal_test,
          min_days = 3, intercept only; β read from its fit)
  H       Haar, all scales (E5 of study 1)
  H60     Haar, scales of 60 days and longer only (the reference's band)
  H2      Haar with two slopes: a break chosen by least squares, the long-scale slope reported

Designs
  sim     daily noises of long_record.py (single slopes and two slopes with breaks of 7-30 days), 10 years with
          outages, sampled weekly or fortnightly; truth = the long-period slope. 40 records per noise and design.
  real    the study 1 sensor subsamples (18 USGS sites): weekly, fortnightly (every other weekly sample),
          irregular (mean gap 15 days) and monthly; reference = Whittle β of the daily record at periods >= 60 days.

Usage: python -I haar_weekly_explore.py sim OUT.csv [jobs]
       python -I haar_weekly_explore.py real REALDIR OUT.csv [jobs]
       python -I haar_weekly_explore.py score SIM.csv REAL.csv study1_real_reference.csv
"""
from __future__ import annotations

import os
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "simulation"), str(HERE.parent.parent / "src")]

SIM_NOISES = ("pl10", "pl15", "ts_typical", "ts_flat", "ts_offgrid", "ts_steep", "smooth")
ESTS = ("E1", "E1M", "H", "H60", "H2")


def haar_curve(t, y, lo, hi, n=24):
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    o = np.argsort(t, kind="stable")
    t, y = t[o], y[o]
    cs = np.concatenate([[0.0], np.cumsum(y)])
    S, L = [], []
    for D in np.exp(np.linspace(np.log(lo), np.log(hi), n)):
        st = t[t + D <= t[-1]]
        i0 = np.searchsorted(t, st, "left")
        im = np.searchsorted(t, st + D / 2, "left")
        i1 = np.searchsorted(t, st + D, "left")
        n1, n2 = im - i0, i1 - im
        ok = (n1 > 0) & (n2 > 0)
        if ok.sum() < 10:
            continue
        m1 = (cs[im] - cs[i0])[ok] / n1[ok]
        m2 = (cs[i1] - cs[im])[ok] / n2[ok]
        S.append(np.sqrt(np.mean((m2 - m1) ** 2)))
        L.append(D)
    return np.log(np.array(L)), np.log(np.array(S))


def h_all(t, y):
    from beta_estimators import e5
    return e5(t, y)


def h60(t, y):
    span = np.ptp(t)
    lo = max(2 * span / (len(t) - 1), 60.0)
    x, s = haar_curve(t, y, lo, span / 3, 20)
    if len(x) < 5:
        raise ValueError("fewer than 5 scales")
    return float(1 + 2 * np.polyfit(x, s, 1)[0])


def h2(t, y):
    span = np.ptp(t)
    x, s = haar_curve(t, y, 2 * span / (len(t) - 1), span / 3, 30)
    best = None
    for k in range(4, len(x) - 4):              # at least 4 scales on each side
        a = np.polyfit(x[:k], s[:k], 1, full=True)
        b = np.polyfit(x[k:], s[k:], 1, full=True)
        sse = (a[1][0] if len(a[1]) else 0.0) + (b[1][0] if len(b[1]) else 0.0)
        if best is None or sse < best[0]:
            best = (sse, b[0][0])
    if best is None:
        raise ValueError("too few scales for two slopes")
    return float(1 + 2 * best[1])


def e1(t, y):
    from beta_estimators import e1 as _e1
    return _e1(t, y)


def e1m(t, y):
    from fgta_wq import monthly_signal_test
    t = np.asarray(t, np.int64)
    one = np.ones((len(t), 1))
    r = monthly_signal_test(t, np.asarray(y, float), one, (t - t.mean()) / 3652.5, origin="2000-10-01", min_days=3,
                            B=19, rng=np.random.default_rng(1))
    return float(r.fit_h1.beta)


FN = {"E1": e1, "E1M": e1m, "H": h_all, "H60": h60, "H2": h2}


def estimate(t, y):
    out = {}
    for e in ESTS:
        try:
            out[e] = FN[e](t, y)
        except Exception as ex:          # noqa: BLE001
            out[e] = np.nan
            out[e + "_error"] = repr(ex)[:120]
    return out


def _sim_one(job):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import long_record as lr
    noise, design, i = job
    kind, par, white = lr.NOISES[noise]
    t, y, _ = lr.gen(kind, par, white, zlib.crc32(f"haarweekly|{noise}|{i}".encode()), 10, 0.0)
    y = y - 0.6 * np.sin(2 * np.pi * t / 365.25)            # the generator's known annual cycle
    step = 7 if design == "weekly" else 14
    k = np.isin(t, np.arange(i % step, t.max() + 1, step))
    return dict(noise=noise, design=design, rep=i, truth=par[0], n=int(k.sum()), **estimate(t[k], y[k]))


def _real_one(job):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    key, t, y = job
    return dict(key=key, n=len(t), **estimate(t, y))


def run(jobs, fn, n):
    with ProcessPoolExecutor(n, max_tasks_per_child=20) as ex:
        return list(ex.map(fn, jobs, chunksize=1))


def score(sim_csv, real_csv, ref_csv):
    S = pd.read_csv(sim_csv)
    print("=== Simulation (truth known): long-period β from samples 7 or 14 days apart, 10-year records")
    for d, g in S.groupby("design"):
        print(f"\n  {d}: RMSE (bias) by noise; noise = slope below / above the break, break period (days)")
        rows = []
        for nz, h in g.groupby("noise", sort=False):
            rows.append([nz] + [f"{np.sqrt(np.nanmean((h[e] - h.truth) ** 2)):.2f} ({np.nanmean(h[e] - h.truth):+.2f})"
                                for e in ESTS])
        print(pd.DataFrame(rows, columns=["noise"] + list(ESTS)).to_string(index=False).replace("\n", "\n    ")
              .join(["    ", ""]))
        fails = {e: int(g[e].isna().sum()) for e in ESTS}
        print(f"    failures: {fails}")
    R = pd.read_csv(real_csv)
    p = R.key.str.split("_", expand=True)
    R["site"], R["scheme"] = p[1], p[2]
    ref = pd.read_csv(ref_csv, dtype={"site": str}).set_index("site").beta_ref
    R["truth"] = R.site.map(ref)
    print("\n=== Real sensor records (18 USGS sites): RMSE (bias) against the daily-record reference")
    rows = []
    for sc in ("weekly", "fortnightly", "irregular", "monthly"):
        h = R[R.scheme == sc]
        rows.append([sc, len(h)] + [f"{np.sqrt(np.nanmean((h[e] - h.truth) ** 2)):.2f} ({np.nanmean(h[e] - h.truth):+.2f})"
                                    if h[e].notna().any() else "-" for e in ESTS])
    print("    (E1M needs 3 or more samples in a month, so it gives no value for monthly samples)")
    print(pd.DataFrame(rows, columns=["scheme", "n"] + list(ESTS)).to_string(index=False).replace("\n", "\n    ")
          .join(["    ", ""]))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "sim":
        jl = [(nz, d, i) for nz in SIM_NOISES for d in ("weekly", "fortnightly") for i in range(40)]
        pd.DataFrame(run(jl, _sim_one, int(a[2]) if len(a) > 2 else 4)).to_csv(a[1], index=False)
    elif a[0] == "real":
        D = pd.read_csv(Path(a[1]) / "series.csv")
        jl = []
        for k, g in D.groupby("key"):
            t, y = g.t.to_numpy(float), g.y.to_numpy(float)
            jl.append((k, t, y))
            if "_weekly_" in k:                       # fortnightly: every other weekly sample, both phases
                for ph in (0, 1):
                    jl.append((k.replace("_weekly_", "_fortnightly_") + f"{ph}", t[ph::2], y[ph::2]))
        out = pd.DataFrame(run(jl, _real_one, int(a[3]) if len(a) > 3 else 4))
        out.to_csv(a[2], index=False)
    elif a[0] == "score":
        score(a[1], a[2], a[3])
