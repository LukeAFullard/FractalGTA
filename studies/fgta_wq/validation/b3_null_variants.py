"""Roadmap B3, choice of null for fgta_wq.step_scan: false-positive rate of four null-noise sources on pure 1/f nulls.

Usage: python b3_null_variants.py RECORDS WORKERS pure_b05,pure_b15   (B3N_CACHE=DIR for the cache)
"""
import os, sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import fgta_wq as fw
from trend_calibration import gen
CACHE = os.environ.get("B3N_CACHE", "b3_null_variants_cache")

def trial(a):
    dgp, null, seed = a
    f = f"{CACHE}/{dgp}_{null}_{seed}.npy"
    if os.path.exists(f):
        return np.load(f)
    t, y, X0, _ = gen(dgp, seed, 0.0)
    r = fw.step_scan(t, y, X0, B=199, rng=seed + 1, null=null, ci=False)
    o = np.array([r.p_boot, r.fit_h1.beta])
    np.save(f, o)
    return o

if __name__ == "__main__":
    os.makedirs(CACHE, exist_ok=True)
    n = int(sys.argv[1]); nw = int(sys.argv[2])
    for dgp in sys.argv[3].split(","):
        for null in ("h1", "h1post", "h0", "h0post"):
            with ProcessPoolExecutor(nw) as ex:
                R = np.array(list(ex.map(trial, [(dgp, null, 10007 * i + 3) for i in range(n)])))
            m = (R[:, 0] < 0.05).mean()
            print(f"{dgp:9s} {null:7s} FPR {m:.3f} (MC SE {np.sqrt(m*(1-m)/n):.3f})", flush=True)
