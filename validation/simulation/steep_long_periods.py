"""The noise shape the trend test cannot handle: a spectrum nearly flat at short periods that steepens beyond a few
years (docs/validation.md §12). How bad, where, and can a record warn that it has it?

Questions (written before the run):
  Q1. False positives of the default trend test (signal_test, null "h1", B = 199) against the break period
      (1, 2.5, 5, 10 yr) and the long-period exponent (1.4, 1.8), for 25 years of monthly samples; and for 50 years
      at a 2.5-yr break, exponent 1.8 (does a longer record help?).
  Q2. Can the record warn? Statistic: twice the gain in maximum REML log-likelihood (trend in the model) when the
      robust family's non-power-law shapes are added to the power-law grid. Threshold: its 95th percentile on pure
      power-law noise (beta 0.5, 1.0, 1.5 pooled, same record length), so 5% of power-law records are flagged.
      Reported: the share of bent-spectrum records flagged, and the false-positive rate among flagged and unflagged.
  Q3 (added after Q1 and Q2 were seen). Would the real-river placebo test (docs/validation.md §13) notice such
      rivers? For each 25-yr noise, the false-positive rate of the default test for independent 1/f^b placebo
      signals (b = 0.5, 1.0, 1.5, one of each per record, made as in validation/usgs/placebo_calibration.py).
Noise as in robust_noise.py: f^-0.3 at periods shorter than the break, f^-s beyond, scaled to unit variance; 75%
of the variance persistent, 25% white; an annual cycle; no trend.
Usage: python steep_long_periods.py [trials] [B]
       python steep_long_periods.py placebo [trials] [B]
       python steep_long_periods.py realplacebo     (pooled real-river placebo rates by placebo redness)
"""
import os, sys, zlib, warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import fgta_wq as fw
from fgta_wq.covariance import M_DEFAULT
from fgta_wq.design import harmonics, trend_column

BURN = 5


def mask(rng, yrs):
    n = yrs * 12
    t = np.rint(15 + np.arange(n) * 365.25 / 12 + rng.uniform(-10, 10, n)).astype(int)
    t = t[rng.random(n) > 0.15]
    return np.unique(t) + int(BURN * 365.25)


def spectrum(kind, par):
    f = np.fft.rfftfreq(M_DEFAULT, d=1.0)
    g = f[1:]
    S = np.zeros_like(f)
    if kind == "bent":
        per, s = par
        fb = 1.0 / (per * 365.25)
        S[1:] = np.where(g >= fb, g ** -0.3, fb ** -0.3 * (g / fb) ** -s)
    else:
        S[1:] = g ** -par
    return S


def gen(kind, par, yrs, seed):
    rng = np.random.default_rng(seed)
    nd = int((yrs + BURN) * 365.25)
    t = mask(rng, yrs)
    S = spectrum(kind, par)
    z = (rng.standard_normal(S.size) + 1j * rng.standard_normal(S.size)) * np.sqrt(S / 2.0)
    z[0] = 0.0
    x = np.fft.irfft(z, n=M_DEFAULT)
    s0 = int(rng.integers(0, M_DEFAULT - nd))
    x = x[s0:s0 + nd][t]
    x = x / x.std()
    y = np.sqrt(0.75) * x + np.sqrt(0.25) * rng.standard_normal(t.size) + 0.6 * np.sin(2 * np.pi * t / 365.25)
    X0 = np.column_stack([np.ones(t.size), harmonics(t, 2)])
    return t.astype(float), y, X0


def trial(args):
    kind, par, yrs, seed, B = args
    t, y, X0 = gen(kind, par, yrs, seed)
    x1 = trend_column(t)
    r = fw.signal_test(t, y, X0, x1, B=B, rng=seed)
    eng = fw.FractalEngine(t, y, X0, x1[:, None], noise="robust")
    ll = eng.loglik_grid(eng._rotate(eng.z[:, None]), True)[0][..., 0]          # (shapes, etas)
    lr = 2.0 * (ll[eng.n_pl:].max() - ll[:eng.n_pl].max())
    return r.p_boot < 0.05, max(lr, 0.0), r.fit_h1.beta


def placebo_trial(args):
    kind, par, yrs, seed, B = args
    t, y, X0 = gen(kind, par, yrs, seed)
    rng = np.random.default_rng([seed, 7])
    d = (t - t.min()).astype(int)
    out = []
    for b in (0.5, 1.0, 1.5):
        x = fw.simulate_daily(b, int(d.max()) + 1, rng)[d]
        r = fw.signal_test(t, y, X0, (x - x.mean()) / x.std(), B=B, rng=[seed, int(10 * b)])
        out.append(r.p_boot < 0.05)
    return out


def run(cells, NTR, B, fn=trial):
    out = {}
    with ProcessPoolExecutor(int(os.environ.get("NWORK", 4))) as ex:
        for c in cells:
            kind, par, yrs = c
            jobs = [(kind, par, yrs, 10007 * i + zlib.crc32(repr(c).encode()) % 9973, B) for i in range(NTR)]
            out[c] = np.array(list(ex.map(fn, jobs, chunksize=4)), float)
    return out


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "realplacebo":
    import pandas as pd
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    fs = ["usgs/trend_designs_placebo_rows.csv", "holdout/trend_designs_placebo_rows.csv",
          "nz/trend_designs_placebo_rows.csv", "nz/lawa/trend_designs_placebo_rows.csv"]
    D = pd.concat([pd.read_csv(os.path.join(root, f)).assign(src=f) for f in fs])
    D["rec"] = D.src + "|" + D.site + "|" + D.species.astype(str)
    D["rej"] = D.p_boot < 0.05
    rng = np.random.default_rng(0)
    print(f"# real-river placebo false-positive rate at 5%, pooled over {D.rec.nunique()} records "
          f"(95% interval: 2,000 record resamples)")
    for des in ("raw", "flow_drift", "sponge_drift"):
        for b in (0.5, 1.0, 1.5):
            g = D[(D.design == des) & (D.placebo_beta == b)].groupby("rec").rej.agg(["sum", "count"])
            sm, ct = g["sum"].values, g["count"].values
            bs = [sm[i].sum() / ct[i].sum() for i in (rng.integers(0, sm.size, sm.size) for _ in range(2000))]
            print(f"{des:13s} b = {b}: {sm.sum() / ct.sum():.1%} ({np.quantile(bs, .025):.1%}-"
                  f"{np.quantile(bs, .975):.1%}), {ct.sum()} tests")
    sys.exit()

if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "placebo":
    NTR = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    B = int(sys.argv[3]) if len(sys.argv) > 3 else 199
    cells = [("powerlaw", b, 25) for b in (0.5, 1.0, 1.5)] + [("bent", (per, s), 25) for s in (1.4, 1.8)
                                                             for per in (1.0, 2.5, 5.0, 10.0)]
    R = run(cells, NTR, B, placebo_trial)
    print(f"# Q3: {NTR} records per row, one placebo of each b per record, B = {B}; false-positive rate at 5%")
    print(f"{'noise':34s} {'all':>6s} {'b 0.5':>6s} {'b 1.0':>6s} {'b 1.5':>6s}")
    for c in cells:
        kind, par, yrs = c
        lab = f"power law, beta {par}" if kind == "powerlaw" else f"flat to {par[0]:g} yr, then f^-{par[1]:g}"
        r = R[c]
        print(f"{lab:34s} {r.mean():6.1%} " + " ".join(f"{r[:, k].mean():6.1%}" for k in range(3)), flush=True)
    sys.exit()

if __name__ == "__main__":
    NTR = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    B = int(sys.argv[2]) if len(sys.argv) > 2 else 199
    nulls = {yrs: [("powerlaw", b, yrs) for b in (0.5, 1.0, 1.5)] for yrs in (25, 50)}
    bent = [("bent", (per, s), 25) for s in (1.4, 1.8) for per in (1.0, 2.5, 5.0, 10.0)] + [("bent", (2.5, 1.8), 50)]
    R = run(nulls[25] + nulls[50] + bent, NTR, B)
    thr = {yrs: np.quantile(np.concatenate([R[c][:, 1] for c in nulls[yrs]]), 0.95) for yrs in (25, 50)}
    se = np.sqrt(0.05 * 0.95 / NTR)
    print(f"# {NTR} records per row, B = {B}; monthly samples (15% missing); Monte Carlo SE of a 5% rate {se:.1%}")
    print(f"# warning threshold (95th percentile of the statistic on power-law noise): 25 yr {thr[25]:.2f}, "
          f"50 yr {thr[50]:.2f}")
    print(f"{'noise':34s} {'years':>5s} {'false pos.':>10s} {'beta':>5s} {'warned':>7s} "
          f"{'FP if warned':>12s} {'FP if not':>9s}")
    for c in nulls[25] + nulls[50] + bent:
        kind, par, yrs = c
        r = R[c]
        w = r[:, 1] > thr[yrs]
        lab = (f"power law, beta {par}" if kind == "powerlaw"
               else f"flat to {par[0]:g} yr, then f^-{par[1]:g}")
        fpw = f"{r[w, 0].mean():.0%} ({w.sum()})" if w.any() else "-"
        fpn = f"{r[~w, 0].mean():.1%}" if (~w).any() else "-"
        print(f"{lab:34s} {yrs:5d} {r[:, 0].mean():10.1%} {np.median(r[:, 2]):5.2f} {w.mean():7.0%} "
              f"{fpw:>12s} {fpn:>9s}", flush=True)
