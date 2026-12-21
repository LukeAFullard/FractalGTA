"""Exploratory: a trend p-value maximised over a confidence set for the noise shape (Berger & Boos 1994).

Written after twoslope_calibration.py failed and twoslope_diagnose.py showed why: in the two-slope family the
long-period slope, which sets the trend's standard error, is fixed by the few Fourier ordinates below the break,
so its sampling error passes straight into the SE and the posterior-weighted bootstrap does not undo it.
Berger & Boos (1994, JASA 89:1012-1016) give a p-value that is valid whatever the nuisance parameter: take a
1 - gamma confidence set C for it, compute the p-value at every value in C, report max p + gamma. Here the
nuisance parameter is the noise shape and nugget. Given a shape and nugget, the GLS t statistic of the trend on the
REML contrasts is exactly t-distributed with m - k degrees of freedom (Gaussian noise, scale profiled), so each p
is closed-form and no bootstrap is needed. C is the profile REML likelihood-ratio set
{2 (l_max - l) <= chi2_q(1 - gamma)} on the grid, q = number of free noise parameters besides the scale
(single power laws: slope, nugget = 2; with two-slope shapes: long slope, short slope, break, nugget = 4).
The matching interval is the union over C of the GLS intervals at level 1 - (alpha - gamma).
Records as twoslope_calibration.py (its seeds for null rows; trend in noise SD over the record).
Per record: default test p and interval width; Berger-Boos p and width for single power laws only ("pl") and
for single power laws plus the 238 two-slope shapes ("ts"), gamma = 0.001 and 0.01; size of C.
Usage: python twoslope_bergerboos.py OUT.csv N trend noise [noise ...]
"""
import os
import sys
import zlib

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.stats import chi2, t as tdist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fgta_wq as fw  # noqa: E402
from fgta_wq.covariance import lag_matrix  # noqa: E402
from twoslope_engine import TWO_SLOPE_SHAPES  # noqa: E402
from fgta_wq.design import harmonics, trend_column  # noqa: E402
from twoslope_diagnose import gen  # noqa: E402

B = 199
GAMMAS = (0.001, 0.01)
ALPHA = 0.05


def scan(eng, shapes, lags):
    """REML log-likelihood, trend estimate and SE for every (shape, nugget): arrays (ns, ne)."""
    ll, th, se = [], [], []
    for b, sp in shapes:
        lam, V, _ = eng._shape_eig(b, sp, lags, dense=False)
        l, t_, Gi, s2 = eng._ll_shape(lam, (V.T @ eng.z)[:, None], V.T @ eng.A, 1, None)
        ll.append(l[:, 0])
        th.append(t_[:, 0, 0])
        se.append(np.sqrt(s2[:, 0] * Gi[:, 0, 0]))
    return np.array(ll), np.array(th), np.array(se)


def bb(ll, th, se, df, q, gamma):
    inset = 2.0 * (ll.max() - ll) <= chi2.ppf(1.0 - gamma, q)
    p = 2.0 * tdist.sf(np.abs(th / se), df)
    c = tdist.ppf(1.0 - (ALPHA - gamma) / 2.0, df)
    lo, hi = (th - c * se)[inset].min(), (th + c * se)[inset].max()
    return min(1.0, p[inset].max() + gamma), hi - lo, int(inset.sum())


def trial(args):
    noise, seed, trend = args
    t, y, _, _ = gen(noise, seed, 3.0)
    y = y + trend * (t - t.mean()) / (t.max() - t.min())
    X0 = np.column_stack([np.ones(t.size), harmonics(t, 2)])
    tr = trend_column(t)
    eng = fw.FractalEngine(t, y, X0, tr[:, None])
    r0 = fw.signal_test(t, y, X0, tr, B=B, rng=seed, engine=eng)
    lo0, hi0 = r0.ci(0.95)
    lags = lag_matrix(t)
    pl = [(b, None) for b in eng.betas]
    ts = [(None, sp) for sp in TWO_SLOPE_SHAPES]
    l1, t1, s1 = scan(eng, pl, lags)
    l2, t2, s2 = scan(eng, ts, lags)
    df = eng.m0 - 1
    out = dict(noise=noise, seed=seed, trend=trend, p_default=r0.p_boot, width_default=hi0 - lo0,
               est=r0.estimate, beta_default=r0.fit_h1.beta)
    for fam, (ll, th, se, q) in {"pl": (l1, t1, s1, 2),
                                 "ts": (np.vstack([l1, l2]), np.vstack([t1, t2]), np.vstack([s1, s2]), 4)}.items():
        for g in GAMMAS:
            p, w, n = bb(ll, th, se, df, q, g)
            out[f"p_{fam}_{g}"], out[f"width_{fam}_{g}"], out[f"nset_{fam}_{g}"] = p, w, n
    out["d2"] = 2.0 * (l2.max() - l1.max())
    return out


if __name__ == "__main__":
    outf, N, trend = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
    jobs = [(nz, 1009 * i + zlib.crc32(f"{nz}{trend}".encode()) % 997, trend) for nz in sys.argv[4:] for i in range(N)]
    rows = []
    with ProcessPoolExecutor(int(os.environ.get("NWORK", 2)), max_tasks_per_child=1) as ex:
        for k, o in enumerate(ex.map(trial, jobs)):
            rows.append(o)
            if (k + 1) % 10 == 0:
                pd.DataFrame(rows).to_csv(outf, index=False)
                print(k + 1, "of", len(jobs), flush=True)
    pd.DataFrame(rows).to_csv(outf, index=False)
