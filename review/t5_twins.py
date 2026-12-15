"""Test 5: Native-control high-pass synthetic twins (Sec 2.3B, Gate 2 row 2).
20-yr regular monthly, 6 refs; shared 1/f^1 'climate' + local 1/f^0.7 at every site.
Scenarios:
  null        : no trends anywhere
  power       : target +1.0 SD trend
  regional    : no target-specific trend, but a regional +0.5 SD trend in ALL sites (target and refs)
  reftrend    : target null; refs (Native) share a +0.5 SD climate trend the target does NOT have
  onedisturbed: target null; one reference has a +1.0 SD local disturbance trend
Tests: raw target (cosine GLS) vs twin residual (cosine GLS)."""
import numpy as np, sys
from scipy import stats
from scipy.optimize import minimize
from common import simulate_daily, design
from glsmw import cosine_gls, reml_plugin

def weights(dy, dR, lam=1e-2):
    J = dR.shape[1]
    f = lambda w: np.sum((dy - dR @ w) ** 2) + lam * np.sum(w ** 2) * len(dy)
    r = minimize(f, np.full(J, 1 / J), method="SLSQP", bounds=[(0, 1)] * J,
                 constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}])
    return r.x

def run(scn, seed, J=6, YRS=20):
    rng = np.random.default_rng(seed)
    nd = int(YRS * 365.25)
    t = np.round(15 + np.arange(YRS * 12) * 365.25 / 12).astype(int)
    shared = simulate_daily(1.0, nd, rng)[t]
    a = rng.uniform(0.6, 1.2, J + 1)
    loc = np.array([simulate_daily(0.7, nd, rng)[t] for _ in range(J + 1)])
    sites = a[:, None] * shared[None, :] + 0.8 * loc
    sites += rng.normal(0, 0.3, sites.shape)          # nugget
    sd = sites[0].std()
    s = (t - t.mean()) / (t.max() - t.min())
    if scn == "power": sites[0] += 1.0 * sd * s
    if scn == "regional": sites += 0.5 * sd * s
    if scn == "reftrend": sites[1:] += 0.5 * sd * s
    if scn == "onedisturbed": sites[1] += 1.0 * sd * s
    y, R = sites[0], sites[1:].T
    w = weights(np.diff(y), np.diff(R, axis=0))
    yd = y - R @ w
    X = design(t)[:, [0, 2, 3, 4, 5]]; tr = (t - t.mean()) / 365.25
    out = []
    for v in (y, yd):
        b, e = reml_plugin(t, v, np.column_stack([X, tr]))
        tt, df, est, se = cosine_gls(t, v, tr, None, X, b, e, X_full=np.column_stack([X, tr]))
        out += [2 * stats.t.sf(abs(tt), df), se]
    return out + [w[0] if scn == "onedisturbed" else np.nan]

if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    for scn in ["null", "power", "regional", "reftrend", "onedisturbed"]:
        with ProcessPoolExecutor(4) as ex:
            res = np.array(list(ex.map(run, [scn] * n, range(n))))
        print(f"{scn:12s} raw rej={np.mean(res[:,0]<.05)*100:5.1f}%  twin rej={np.mean(res[:,2]<.05)*100:5.1f}%   "
              f"median SE raw={np.median(res[:,1]):.4f} twin={np.median(res[:,3]):.4f} ({(np.median(res[:,3]/res[:,1])-1)*100:+.1f}%)"
              + (f"   mean weight on disturbed ref={np.nanmean(res[:,4]):.2f}" if scn=='onedisturbed' else ""))
        sys.stdout.flush()
