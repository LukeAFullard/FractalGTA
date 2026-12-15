"""Compare trend-test designs (150 trials, B=199):
 A map-t, null at H0 REML point | B bma-t, null at H0 REML point | C bma-t, null drawn from H0 posterior
 D bma-t vs t(df) plug-in      | E map-t vs t(df) plug-in (naive)"""
import os, sys
import numpy as np
from scipy import stats
from concurrent.futures import ProcessPoolExecutor
import fgta_wq as fw
from fgta_wq.design import trend_column
from trend_calibration import gen

def trial(args):
    dgp, seed, tr, B = args
    t, y, X0, _ = gen(dgp, seed, tr)
    rng = np.random.default_rng(seed)
    eng = fw.FractalEngine(t, y, X0, trend_column(t)[:, None])
    f0 = eng.fit(False)
    om = eng.refit_tstats(eng.z[:, None], stat="map")[0]
    ob = eng.refit_tstats(eng.z[:, None], stat="bma")[0]
    Z0 = eng.simulate_contrasts(f0.bi, f0.eta, f0.sigma2, None, B, rng)
    tm = eng.refit_tstats(Z0, stat="map")[:, 2]
    tb = eng.refit_tstats(Z0, stat="bma")[:, 2]
    Zp = eng.simulate_posterior(B, rng)
    tp = eng.refit_tstats(Zp, stat="bma")[:, 2]
    df = eng.m0 - 1
    pv = lambda tobs, tb: (1 + np.sum(np.abs(tb) >= abs(tobs))) / (len(tb) + 1)
    return [pv(om[2], tm), pv(ob[2], tb), pv(ob[2], tp), 2 * stats.t.sf(abs(ob[2]), df), 2 * stats.t.sf(abs(om[2]), df)]

if __name__ == "__main__":
    NTR = int(sys.argv[1]) if len(sys.argv) > 1 else 150
    B = 199
    print("DGP            trend    A:map/H0pt  B:bma/H0pt  C:bma/H0post  D:bma plug  E:map plug")
    for dgp, tr in [("pure_b05", 0), ("pure_b10", 0), ("pure_b15", 0), ("ou2", 0), ("storage_dom", 0), ("pure_b10", 1.0), ("pure_b05", 1.0)]:
        jobs = [(dgp, 10007 * i + (5 if tr else 0), tr, B) for i in range(NTR)]
        with ProcessPoolExecutor(4) as ex:
            R = np.array(list(ex.map(trial, jobs, chunksize=2)))
        print(f"{dgp:14s} {tr:4.1f}   " + "  ".join(f"{v:10.1%}" for v in (R < 0.05).mean(0)), flush=True)
