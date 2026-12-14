"""Weighted average power (WAP) of `uniform_trend_test` against the EMW bound for its own weighting.

The test is tuned to an average over alternatives F (trend 0.5, 1 or 2 SD of the series per decade,
beta uniform on [0, 2], nugget fraction uniform). Elliott, Mueller & Watson (2015, Lemma 1): for any
weighting Lambda of the null grid, the Neyman-Pearson test of the Lambda-mixed null against F has
F-averaged power at least that of every test whose false-trend rate is at most alpha at every
node. Lambda = the test's own (approximately least favourable) weights gives the bound; the
test's F-averaged power is computed on the same draws from F. One sampling design per length
(emw_ceiling.design), cap 2.

Usage: python uniform_wap.py L SEED OUT.csv
"""
import os as _os, sys as _sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_v, "1")
_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..", ".."))
_sys.path[:0] = [_os.path.join(_ROOT, "src"), _ROOT, _os.path.dirname(__file__)]

import sys, time

import numpy as np
import pandas as pd
from scipy import special

from fgta_scaling import uniform_trend as U
from fgta_scaling.types import DAYS_PER_YEAR
from uniform_validate import null_draws, prepared

N_ALT = 8000


def main(L, seed, outp):
    t0 = time.time()
    prep = prepared(L, seed)
    eng, c = prep.eng, prep.caps[2.0]
    cv, Kc = c["cv"], c["Kc"]
    lam = c["loglam"][:Kc]
    # the components of F as in _Engine._alt_sum: (beta node, f node, trend SD) with their weights
    comps = []
    for i, st in enumerate(eng.stats):
        logw = np.log(st.fs * (1.0 - st.fs))
        for v in eng.alt["values"]:
            tau2 = (v / (10.0 * DAYS_PER_YEAR)) ** 2
            for j in range(st.fs.size):
                comps.append((i, j, tau2, logw[j] + eng.alt_logw_beta[i]))
    lw = np.array([x[3] for x in comps])
    rng = np.random.default_rng([seed, L, 99])
    pick = rng.choice(len(comps), size=N_ALT, p=np.exp(lw - special.logsumexp(lw)))
    T = []
    for idx in np.unique(pick):
        n = int(np.sum(pick == idx))
        i, j, tau2, _ = comps[idx]
        Z = null_draws(prep, eng.betas[i], eng.fs[j], n, rng) \
            + np.sqrt(tau2) * rng.standard_normal(n)[None, :] * eng.x[:, None]
        T.append(prep.stat_z(Z, 2.0))
    # With cap 2 the test statistic is the Neyman-Pearson statistic of F against the lambda-mixed
    # null; the test and the bound differ only in the critical value.
    T = np.concatenate(T)
    wap = float(np.mean(T >= cv))
    # size of the NP test under the lambda-mixed null, from the calibration bank (importance weights)
    base = special.logsumexp(eng.A1, axis=1) - eng.lprop
    Tb = U._bank_stat(eng.P0T, base, Kc, lam)
    w = np.exp(lam - special.logsumexp(lam))
    wmix = (w.astype(np.float32) @ eng.P0T[:Kc]).astype(np.float64)
    order = np.argsort(-Tb)
    size_curve = np.cumsum(wmix[order]) / eng.N
    j = int(np.searchsorted(size_curve, 0.05))
    bound = float(np.mean(T > Tb[order][j]))
    se = float(np.sqrt(wap * (1 - wap) / N_ALT))
    row = dict(L=L, seed=seed, wap=wap, bound=bound, se=se, n_alt=N_ALT, runtime=time.time() - t0)
    print(row, flush=True)
    pd.DataFrame([row]).to_csv(outp, index=False)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3])
