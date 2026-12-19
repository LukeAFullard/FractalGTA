"""Seasonal noise variance: how large is it in the real records, and how much power could modelling it add?

The trend test assumes the noise has the same variance all year. Part 1 measures the seasonal variance on the real
records; part 2 computes, exactly, the most a model of it could gain.

Part 1 (real records, usgs_data.load_series). Residuals of the flow- and storage-adjusted design with a trend (OLS),
and of the season-only design. By calendar quarter (DJF, MAM, JJA, SON):
  total   residual variance;
  fast    variance within one quarter of one year (deviations from that quarter's mean);
  slow    variance between years of a quarter's mean, minus the share of the fast part.
Ratios are noisiest quarter / quietest quarter (by total variance). "chance" is the median ratio for white noise with
the same number of samples per quarter.

Part 2 (exact GLS, no simulation). 25 years of irregular monthly samples, season (2 harmonics) as nuisance, linear
trend. The noise is 1/f^beta plus a nugget whose variance follows one annual cycle with the given max/min ratio
("fast part seasonal"), or the whole noise is scaled by that cycle ("all seasonal"). The table gives the detectable
trend when the seasonal variance is modelled exactly (true parameters, generalised least squares) divided by the
detectable trend when it is ignored (homoscedastic GLS, true variance of that estimator). This is an upper bound:
a real model would have to estimate the cycle.

Usage: python seasonal_variance.py CACHE_DIR [workers]
"""
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import fgta_wq as fw
from fgta_wq.covariance import cov_matrix, lag_matrix
from fgta_wq.design import harmonics, trend_column
from fgta_wq.engine import contrast_basis

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import usgs_data as ud  # noqa: E402


def quarter_stats(r, quarter, year):
    df = pd.DataFrame(dict(r=r, Q=quarter, Y=year))
    tot, fast, slow = [], [], []
    for q in range(4):
        s = df[df.Q == q]
        cells = s.groupby("Y").r
        cn = cells.size()
        dev = s.r - cells.transform("mean")
        f = float((dev ** 2).sum() / max((cn - 1).clip(lower=0).sum(), 1))
        tot.append(s.r.var())
        fast.append(f)
        slow.append(cells.mean().var() - f * np.mean(1.0 / cn))
    tot, fast, slow = map(np.array, (tot, fast, slow))
    hi, lo = tot.argmax(), tot.argmin()
    return dict(total=tot[hi] / tot[lo], fast=fast[hi] / fast[lo],
                slow_share=float(np.clip(slow, 0, None).sum() / tot.sum()))


def one(args):
    w, q, lab, sp, cache = args
    d = ud.load_series(w, q, sp, cache)
    if d is None:
        return None
    g, t, y, _, _, _ = d
    qd = ud.fetch_daily_q(q, ud.Q0, ud.WQ1, cache)
    qday = ((pd.to_datetime(qd["date"]) - ud.EPOCH).dt.days).to_numpy()
    F = fw.flow_features(qday, qd["q"].to_numpy(), t.astype(int), taus=(90.0, 1095.0), cq_drift=True)
    base = np.column_stack([np.ones(t.size), harmonics(t, 2)])
    dt = pd.to_datetime(g["date"])
    quarter, year = ((dt.dt.month % 12) // 3).to_numpy(), dt.dt.year.to_numpy()
    row = dict(site=lab, species=sp, n=int(t.size))
    for nm, X0 in (("sponge", np.column_stack([base, F["flow"], F["sponge"]])), ("raw", base)):
        X = np.column_stack([X0, trend_column(t)])
        r = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
        for k, v in quarter_stats(r, quarter, year).items():
            row[f"{nm}_{k}"] = v
    rng = np.random.default_rng(0)
    sims = []
    for _ in range(200):
        e = rng.standard_normal(t.size)
        v = [e[quarter == k].var() for k in range(4)]
        sims.append(max(v) / min(v))
    row["chance"] = float(np.median(sims))
    return row


def bound():
    rng = np.random.default_rng(1)
    n = 300
    t = np.rint(np.sort(np.arange(n) * 365.25 / 12 + rng.uniform(-3, 3, n)))
    t -= t.min()
    w = 2 * np.pi * t / 365.25
    U = contrast_basis(np.column_stack([np.ones(n), harmonics(t, 2)]))
    A = U.T @ (t / 3652.5)
    lags = lag_matrix(t)
    ratios = (2.0, 4.0, 20.0)
    out = [f"{'model':18s} beta  nugget   " + "   ".join(f"ratio {r:>4g}" for r in ratios)]
    for kind in ("fast part seasonal", "all seasonal"):
        for beta in (0.6, 1.0, 1.5):
            K = cov_matrix(beta, lags)
            K = K / K[0, 0]
            for f in (0.25, 0.5):
                eta = f / (1 - f)
                S0 = U.T @ (K + eta * np.eye(n)) @ U
                cells = []
                for ratio in ratios:
                    if kind == "fast part seasonal":
                        d = np.exp(0.5 * np.log(ratio) * np.cos(w))
                        Sig = K + eta * np.diag(d / d.mean())
                    else:
                        s = np.exp(0.25 * np.log(ratio) * np.cos(w))
                        s = s / np.sqrt(np.mean(s ** 2))
                        Sig = s[:, None] * (K + eta * np.eye(n)) * s[None, :]
                    S = U.T @ Sig @ U
                    v_opt = 1.0 / (A @ np.linalg.solve(S, A))
                    gv = np.linalg.solve(S0, A)
                    v_ign = (gv @ S @ gv) / (A @ gv) ** 2
                    cells.append(np.sqrt(v_opt / v_ign))
                out.append(f"{kind:18s} {beta:4.1f}  {f:6.2f}   " + "   ".join(f"{c:10.2f}" for c in cells))
    return "\n".join(out)


if __name__ == "__main__":
    cache = Path(sys.argv[1])
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    print(__doc__.split("Usage:")[0].rstrip())
    jobs = [(w, q, lab, sp, cache) for w, q, lab in ud.SITES for sp in ud.SPECIES]
    with ProcessPoolExecutor(workers) as ex:
        D = pd.DataFrame([r for r in ex.map(one, jobs) if r])
    print(f"\n## Part 1: {len(D)} real records, noisiest / quietest quarter")
    print("design                     total ratio: median (IQR)   >= 4x   fast ratio: median   slow share of variance")
    for nm, lab in (("sponge", "flow- and storage-adjusted"), ("raw", "season only")):
        tot = D[f"{nm}_total"]
        print(f"{lab:26s} {tot.median():8.2f} ({tot.quantile(.25):.2f}-{tot.quantile(.75):.2f})"
              f"      {int((tot >= 4).sum()):3d}    {D[f'{nm}_fast'].median():8.2f}"
              f"            {D[f'{nm}_slow_share'].median():.2f}")
    print(f"chance (white noise, same samples per quarter): median {D.chance.median():.2f}")
    print("\n## Part 2: detectable trend, seasonal variance modelled exactly / ignored (1.00 = no gain)")
    print(bound())
