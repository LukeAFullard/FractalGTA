"""Test 7: informative (storm-targeted) sampling. Sec 2.1 recommends retaining storm grab pairs <=14 d apart.
DGP: daily C = 0.6*logQ + 1/f^1 noise (+nugget); NO trend. Monthly grabs + storm grabs taken on flow peaks,
2/yr in years 0-12 and 8/yr in years 13-25 (program intensification). Compare with the same number of extra
grabs at random times. Report beta-hat and trend-test FPR (cosine GLS) with/without same-day logQ covariate."""
import numpy as np, sys
from scipy import stats
from common import simulate_daily, monthly_mask, design, REML, BETA_GRID
from glsmw import cosine_gls, reml_plugin

def run(mode, seed, YRS=25):
    rng = np.random.default_rng(seed)
    nd = int(YRS * 365.25)
    lq = simulate_daily(0.9, nd, rng)
    hf = lq - np.convolve(lq, np.ones(31) / 31, mode="same")      # quickflow-ish
    c = 0.6 * lq + 1.0 * hf * 2 + simulate_daily(1.0, nd, rng)
    t = monthly_mask(YRS, rng)
    if mode != "monthly":
        extra = []
        for yr in range(YRS):
            k = 2 if yr < 13 else 8
            d0, d1 = int(yr * 365.25), int((yr + 1) * 365.25)
            if mode == "storm":
                seg = hf[d0:d1]
                peaks = np.argsort(seg)[::-1]
                chosen = []
                for p in peaks:
                    if all(abs(p - q) > 10 for q in chosen): chosen.append(p)
                    if len(chosen) == k: break
                extra += [d0 + p for p in chosen]
            else:
                extra += list(rng.integers(d0, d1, k))
        t = np.unique(np.concatenate([t, extra]))
    y = c[t] + rng.normal(0, 0.4, t.size)
    X = design(t)[:, [0, 2, 3, 4, 5]]; tr = (t - t.mean()) / 365.25
    out = []
    for Xh in (X, np.column_stack([X, lq[t]])):
        b, e = reml_plugin(t, y, np.column_stack([Xh, tr]))
        tt, df, *_ = cosine_gls(t, y, tr, None, Xh, b, e, X_full=np.column_stack([Xh, tr]))
        out += [b, 2 * stats.t.sf(abs(tt), df)]
    return out

if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    for mode in ["monthly", "random", "storm"]:
        with ProcessPoolExecutor(4) as ex:
            r = np.array(list(ex.map(run, [mode] * n, range(n))))
        print(f"{mode:8s} no-Q: median beta={np.median(r[:,0]):.2f} FPR={np.mean(r[:,1]<.05)*100:5.1f}%   "
              f"with same-day Q: median beta={np.median(r[:,2]):.2f} FPR={np.mean(r[:,3]<.05)*100:5.1f}%"); sys.stdout.flush()
