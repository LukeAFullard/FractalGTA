"""Second round: null simulated with NOISE parameters from the H1 (trend-included) fit, theta=0.
 F map-t, null at H1 REML point             (eta grid up to f=0.97)
 G bma-t, null from H1 posterior (theta=0)  (eta grid up to f=0.97)
 H map-t, null at H1 REML point             (eta capped at f=0.8)
 I bma-t, null at H1 REML point             (eta capped at f=0.8)
 E map plug-in (naive reference)"""
import sys
import numpy as np
from scipy import stats
from concurrent.futures import ProcessPoolExecutor
import fgta_wq as fw
from fgta_wq.design import trend_column
from fgta_wq.engine import ETA_GRID_DEFAULT
from trend_calibration import gen

ETA_CAP = ETA_GRID_DEFAULT[ETA_GRID_DEFAULT <= 4.0]

def pv(tobs, tb):
    return (1 + np.sum(np.abs(tb) >= abs(tobs))) / (len(tb) + 1)

def h1_null(eng, B, rng, stat, post):
    if post:
        ll, th, _, s2 = eng.loglik_grid(eng._rotate(eng.z[:, None]), True)
        w = eng.posterior_weights(ll)[..., 0].ravel(); ne = ll.shape[1]
        picks = rng.choice(w.size, size=B, p=w / w.sum())
        Z = np.column_stack([eng.simulate_contrasts(p // ne, eng.etas[p % ne], s2[p // ne, p % ne, 0], None, 1, rng)[:, 0] for p in picks])
    else:
        f1 = eng.fit(True)
        Z = eng.simulate_contrasts(f1.bi, f1.eta, f1.sigma2, None, B, rng)
    return eng.refit_tstats(Z, stat=stat)[:, 2]

def trial(args):
    dgp, seed, tr, B = args
    t, y, X0, _ = gen(dgp, seed, tr)
    rng = np.random.default_rng(seed)
    out = []
    e1 = fw.FractalEngine(t, y, X0, trend_column(t)[:, None])
    om = e1.refit_tstats(e1.z[:, None], stat="map")[0][2]
    ob = e1.refit_tstats(e1.z[:, None], stat="bma")[0][2]
    out.append(pv(om, h1_null(e1, B, rng, "map", False)))
    out.append(pv(ob, h1_null(e1, B, rng, "bma", True)))
    e2 = fw.FractalEngine(t, y, X0, trend_column(t)[:, None], eta_grid=ETA_CAP)
    om2 = e2.refit_tstats(e2.z[:, None], stat="map")[0][2]
    ob2 = e2.refit_tstats(e2.z[:, None], stat="bma")[0][2]
    out.append(pv(om2, h1_null(e2, B, rng, "map", False)))
    out.append(pv(ob2, h1_null(e2, B, rng, "bma", False)))
    out.append(2 * stats.t.sf(abs(om), e1.m0 - 1))
    return out

if __name__ == "__main__":
    NTR = int(sys.argv[1]) if len(sys.argv) > 1 else 150
    print("DGP            trend   F:map/H1pt  G:bma/H1post  H:map/H1pt cap  I:bma/H1pt cap  E:map plug")
    for dgp, tr in [("pure_b05", 0), ("pure_b10", 0), ("pure_b15", 0), ("ou2", 0), ("storage_dom", 0), ("pure_b10", 1.0)]:
        jobs = [(dgp, 10007 * i + (5 if tr else 0), tr, 199) for i in range(NTR)]
        with ProcessPoolExecutor(4) as ex:
            R = np.array(list(ex.map(trial, jobs, chunksize=2)))
        print(f"{dgp:14s} {tr:4.1f}   " + "  ".join(f"{v:12.1%}" for v in (R < 0.05).mean(0)), flush=True)
