"""Test 3: Joint multi-scale storage (90d + 3yr) inside cosine GLS (Sec 2.3A, Gate 2 row 1).
Settings:
  'doc'      : concentration low-frequency variance dominated by a Gamma-filtered flow store (like the v4 gate)
  'realistic': storage explains a minority of low-freq variance (calibrated to the real-data -19% SE)
  'flowtrend': realistic, but log-flow itself has a drying trend (climate) -> collinearity
Tests: baseline (same-day Q), joint storage (S90,S1095 in the cosine GLS), naive two-step pre-adjustment.
Reports null FPR (many trials), power for a 1.0 SD trend, mean SE."""
import numpy as np, sys
from scipy import stats
from scipy.stats import gamma as gam
from common import simulate_daily, design, M
from glsmw import ewma, cosine_gls, reml_plugin

YRS, BURN = 25, 5
def gen(setting, seed, trend_sd):
    rng = np.random.default_rng(seed)
    nd = int((YRS + BURN) * 365.25)
    lq = simulate_daily(0.9, nd, rng)                     # daily log-flow
    if setting == "flowtrend":
        lq = lq + np.linspace(0, -1.0, nd)                 # 1 SD drying over 30 yr
    k = gam.pdf(np.arange(4 * 365), a=2.0, scale=365.0)    # Gamma TTD, mean 2 yr, 4 yr support
    G = np.convolve(lq, k / k.sum())[:nd]
    noise = simulate_daily(1.0, nd, rng)
    wG = {"doc": 2.5, "realistic": 0.6, "flowtrend": 0.6}[setting]
    c = 0.3 * lq + wG * G / G[BURN*365:].std() + noise
    t_all = np.arange(nd)
    off = int(BURN * 365.25)
    from common import monthly_mask
    t = monthly_mask(YRS, rng) + off
    y = c[t]
    base_sd = y.std()
    y = y + rng.normal(0, 0.5 * base_sd, t.size)          # nugget
    s = (t - t.mean()) / (t.max() - t.min())
    y = y + trend_sd * base_sd * s
    S90, S1095 = ewma(lq, 90)[t], ewma(lq, 1095)[t]
    q0 = lq[t]
    return t, y, q0, S90, S1095

def run(setting, seed, trend_sd):
    t, y, q0, S90, S1095 = gen(setting, seed, trend_sd)
    s = (t - t.mean()) / 365.25
    Xh = np.column_stack([design(t)[:, [0, 2, 3, 4, 5]], q0, q0 ** 2])   # intercept, harmonics, Q, Q^2
    Z = np.column_stack([S90 - S90.mean(), S1095 - S1095.mean()])
    out = {}
    # baseline
    b, e = reml_plugin(t, y, np.column_stack([Xh, s]))
    out["base"] = cosine_gls(t, y, s, None, Xh, b, e, X_full=np.column_stack([Xh, s]))
    # joint storage
    Xf = np.column_stack([Xh, s, Z])
    b2, e2 = reml_plugin(t, y, Xf)
    out["joint"] = cosine_gls(t, y, s, Z, Xh, b2, e2, X_full=Xf)
    # naive two-step: OLS-remove storage (no trend in that regression), then test with q-1 df
    A = np.column_stack([Xh, Z]); r = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
    b3, e3 = reml_plugin(t, r, np.column_stack([Xh, s]))
    out["naive"] = cosine_gls(t, r, s, None, Xh, b3, e3, X_full=np.column_stack([Xh, s]))
    out["beta"] = (b, b2)
    return out

def summarise(res, label):
    for k in ["base", "joint", "naive"]:
        tt = np.array([r[k][0] for r in res]); df = res[0][k][1]
        p = 2 * stats.t.sf(np.abs(tt), df)
        se = np.median([r[k][3] for r in res])
        rej = np.mean(p < 0.05); n = len(p)
        lo, hi = stats.beta.ppf([0.025, 0.975], rej * n + 0.5, n - rej * n + 0.5)
        print(f"  {label:6s} {k:6s} rej={rej*100:5.1f}%  (95% CI {lo*100:4.1f}-{hi*100:4.1f}, n={n})  median SE={se:.3f}  df={df}")
    bb = np.array([r["beta"] for r in res]); print(f"         median beta-hat base={np.median(bb[:,0]):.2f} joint={np.median(bb[:,1]):.2f}")

if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    n0 = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    n1 = n0 // 2
    for setting in ["doc", "realistic", "flowtrend"]:
        print(f"== setting: {setting}")
        with ProcessPoolExecutor(4) as ex:
            null = list(ex.map(run, [setting]*n0, range(n0), [0.0]*n0))
            alt = list(ex.map(run, [setting]*n1, range(10**6, 10**6+n1), [1.0]*n1))
        summarise(null, "NULL"); summarise(alt, "1.0SD")
        sys.stdout.flush()
