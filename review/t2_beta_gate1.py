"""Test 2: re-run Gate 1 (25-yr monthly, +-10 d jitter, 15% gaps, 25% nugget).
Compare Lomb-Scargle slope, irregular Haar, alias-exact REML (free nugget),
and QA-anchored REML with (a) oracle anchor = true nugget and (b) realistic anchor
= only 40% of the true nugget (duplicates miss sub-daily/field variability)."""
import numpy as np, sys
from scipy.signal import lombscargle
from common import *

def ls_beta(t, y):
    yy = y - np.polyval(np.polyfit(t, y, 1), t)
    T = t.max() - t.min()
    f = np.geomspace(1 / T, 1 / 60, 40)
    p = lombscargle(t.astype(float), yy, 2 * np.pi * f)
    return -np.polyfit(np.log(f), np.log(p), 1)[0]

def haar_beta(t, y):
    yy = y - np.polyval(np.polyfit(t, y, 1), t)
    T = t.max() - t.min()
    scales = np.geomspace(90, T / 4, 12)
    H = []
    for tau in scales:
        flucts = []
        for a in np.arange(t.min(), t.max() - tau, tau / 4):
            l = yy[(t >= a) & (t < a + tau / 2)]; r = yy[(t >= a + tau / 2) & (t < a + tau)]
            if len(l) and len(r):
                flucts.append(r.mean() - l.mean())
        H.append(np.sqrt(np.mean(np.square(flucts))))
    h = np.polyfit(np.log(scales), np.log(H), 1)[0]
    return 1 + 2 * h

def one(beta, seed):
    rng = np.random.default_rng(seed)
    nd = int(25 * 365.25)
    x = simulate_daily(beta, nd, rng)
    t = monthly_mask(25, rng)
    sig = x[t]
    X = design(t)
    res = sig - X @ np.linalg.lstsq(X, sig, rcond=None)[0]
    nug_var = np.var(res) / 3.0           # nugget = 25% of total residual variance
    y = sig + rng.normal(0, np.sqrt(nug_var), t.size)
    r = REML(t, y, X)
    return dict(n=t.size, ls=ls_beta(t, y), haar=haar_beta(t, y), free=r.fit_free()[1],
                oracle=r.fit_anchored(nug_var)[1], real40=r.fit_anchored(0.4 * nug_var)[1])

if __name__ == "__main__":
    ntr = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    betas = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5]
    from concurrent.futures import ProcessPoolExecutor
    jobs = [(b, 1000 * i + int(b * 100)) for b in betas for i in range(ntr)]
    with ProcessPoolExecutor(4) as ex:
        out = list(ex.map(one, *zip(*jobs)))
    keys = ["ls", "haar", "free", "oracle", "real40"]
    est = {k: np.array([o[k] for o in out]).reshape(len(betas), ntr) for k in keys}
    B = np.array(betas)[:, None]
    print(f"N per series ~ {np.mean([o['n'] for o in out]):.0f}; trials per beta = {ntr}")
    print("estimator   meanRMSE  RMSE[.75-1.5]  bias[.75-1.5]  RMSE@1.0  RMSE@0.5")
    for k in keys:
        e = est[k]; rmse = np.sqrt(np.mean((e - B) ** 2, axis=1)); bias = np.mean(e - B, axis=1)
        print(f"{k:10s}  {rmse.mean():7.3f}  {np.sqrt(np.mean(rmse[3:]**2)):12.3f}  {bias[3:].mean():+12.3f}  {rmse[4]:8.3f}  {rmse[2]:8.3f}")
    print("\nper-beta bias / sd (free-nugget REML):")
    for i, b in enumerate(betas):
        e = est['free'][i]; print(f"  beta={b:4.2f}  bias={e.mean()-b:+.3f}  sd={e.std():.3f}  5-95%=[{np.percentile(e,5):.2f},{np.percentile(e,95):.2f}]")
    np.savez("t2_results.npz", betas=betas, **est)
