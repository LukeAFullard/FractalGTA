"""Why the two-slope option failed, when it works, and how to decide to use it: per-record diagnostics.

Exploratory, written after twoslope_calibration.py failed for ts_offgrid and ts_steep. The records are made as in
that script (3-year daily records with outages, an annual cycle, design intercept + 2 harmonics, tested column a
linear trend, no true trend); for its noises and 3-year records the seeds are those of its null rows, so the
two-slope p-values match. Extra noises:
  pl15     1/f^1.5 at all periods; 10% white          (single slope, steep: does a selection rule wrongly pick two?)
  smooth   f^-1.0 bending smoothly to f^-2.5 around 14 d, S = f^-1 (1 + (14 f)^2)^-0.75; 10% white
           (a bend with no sharp break, as real spectra are)
  steep0   as ts_steep with 1% white                   (does the nugget hide the short-period slope?)
Per record:
  - default test and noise="twoslope": p_boot; two-slope |t| and bootstrap critical value;
  - posterior means of the long-period slope b_lo, short-period slope b_hi and log10 break over the two-slope shapes,
    the posterior share of the two-slope family, the single power law's posterior-mean beta;
  - the share of the two-slope posterior weight held by the kept shapes;
  - SE ratio: the true SD of the posterior-averaged trend estimate (its weights held fixed, under the true noise
    covariance) over the SE the test reports. Above 1 the test claims too much;
  - ll_pl, ll_ts: the highest REML log-likelihood (with the trend column) among single power laws and among the
    two-slope shapes; m: the number of contrasts; frac_lo: the share of Fourier ordinates below the fitted break.
    For the selection rules AIC, BIC and mBIC.
Variants: base (as tested); nocap (no 40-shape limit); oracle (the true shape added to the two-slope family).
Spec: noise:variant[:years]
Usage: python twoslope_diagnose.py OUT.csv N spec [spec ...]
"""
import os
import sys
import zlib

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fgta_wq as fw  # noqa: E402
import twoslope_engine as fe  # noqa: E402
from fgta_wq.covariance import M_DEFAULT, lag_matrix  # noqa: E402
from twoslope_engine import TWO_SLOPE_SHAPES  # noqa: E402
from fgta_wq.design import harmonics, trend_column  # noqa: E402
from twoslope_calibration import NOISES  # noqa: E402

B = 199
# kind, params, white share
SPECS = {k: (("pl", (v[1],)) if v[0] is None else ("bpl", (v[1], v[2], v[0]))) + (v[3],) for k, v in NOISES.items()}
SPECS.update(pl15=("pl", (1.5,), 0.10), smooth=("smooth", (1.0, 2.5, 14.0), 0.10), steep0=("bpl", (1.5, 2.5, 7.0), 0.01))


def spectrum(noise):
    kind, par, _ = SPECS[noise]
    f = np.fft.rfftfreq(M_DEFAULT, d=1.0)
    g = f[1:]
    S = np.zeros_like(f)
    if kind == "pl":
        S[1:] = g ** -par[0]
    elif kind == "bpl":
        b_lo, b_hi, per = par
        S[1:] = np.where(g >= 1.0 / per, g ** -b_hi, (1.0 / per) ** -b_hi * (g * per) ** -b_lo)
    else:
        b_lo, b_hi, per = par
        S[1:] = g ** -b_lo * (1.0 + (per * g) ** 2) ** (-(b_hi - b_lo) / 2.0)
    return S


def gen(noise, seed, years):
    """As twoslope_calibration.gen (same draws for its noises), also returning x.std() and the white share."""
    white = SPECS[noise][2]
    rng = np.random.default_rng(seed)
    nd = int(years * 365.25)
    S = spectrum(noise)
    z = (rng.standard_normal(S.size) + 1j * rng.standard_normal(S.size)) * np.sqrt(S / 2.0)
    z[0] = 0.0
    x = np.fft.irfft(z, n=M_DEFAULT)
    s0 = int(rng.integers(0, M_DEFAULT - nd))
    x = x[s0:s0 + nd]
    keep = np.ones(nd, bool)
    for _ in range(int(round(6 * years / 3))):                      # outages: about 10% of days
        a = int(rng.integers(0, nd - 30))
        keep[a:a + int(rng.integers(5, 32))] = False
    t = np.flatnonzero(keep).astype(float)
    x = x[keep]
    sx = float(x.std())
    x = x / sx
    e = np.sqrt(1 - white) * x + np.sqrt(white) * rng.standard_normal(t.size)
    y = e + 0.6 * np.sin(2 * np.pi * t / 365.25)
    return t, y, sx, white


def trial(args):
    noise, variant, years, seed = args
    if variant == "nocap":
        fe.TWO_SLOPE_KEEP = (0.001, len(TWO_SLOPE_SHAPES) + 1)
    if variant == "oracle":
        b_lo, b_hi, per = SPECS[noise][1]
        fe.TWO_SLOPE_SHAPES = list(TWO_SLOPE_SHAPES) + [("bpl", (b_lo, b_hi, float(per)))]
    t, y, sx, white = gen(noise, seed, years)
    X0 = np.column_stack([np.ones(t.size), harmonics(t, 2)])
    tr = trend_column(t)
    r0 = fw.signal_test(t, y, X0, tr, B=B, rng=seed)
    eng = fe.FractalEngine(t, y, X0, tr[:, None], noise="twoslope")
    r = fe.signal_test(t, y, X0, tr, B=B, rng=seed, engine=eng)
    ll, _, _, _ = eng.loglik_grid(eng._rotate(eng.z[:, None]), True)
    ll = ll[..., 0]
    w = eng.posterior_weights(ll[..., None])[..., 0]               # (ns, ne)
    ws = w.sum(axis=1)
    npl = eng.n_pl
    par = np.array([sp[1] for sp in eng.extra_shapes])
    wx = ws[npl:]
    llmax = ll.max(axis=1)
    best = npl + int(np.argmax(llmax[npl:]))
    per_best = eng.extra_shapes[best - npl][1][2]
    out = dict(noise=noise, variant=variant, years=years, seed=seed, p_default=r0.p_boot, p=r.p_boot, t=abs(r.t),
               crit=r.critical(0.05), w_twoslope=float(wx.sum()), kept=len(eng.extra_shapes),
               kept_weight=eng.extra_kept_mass, b_lo=float(wx @ par[:, 0] / wx.sum()),
               b_hi=float(wx @ par[:, 1] / wx.sum()), log10_break=float(wx @ np.log10(par[:, 2]) / wx.sum()),
               beta_pl=float(ws[:npl] @ eng.betas / max(ws[:npl].sum(), 1e-300)), beta_default=r0.fit_h1.beta,
               ll_pl=float(llmax[:npl].max()), ll_ts=float(llmax[npl:].max()), m=eng.m0,
               frac_lo=float(min(1.0, 2.0 / per_best)), best_shape=eng.shape_label(best))
    c = np.zeros(eng.m0)                       # linear weights of the posterior-averaged estimate, contrast space
    for s in range(ws.size):
        if ws[s] < 1e-12:
            continue
        a = eng.At[s][:, 0]
        Wm = 1.0 / (eng.lam[s][:, None] + eng.etas[None, :])
        Q = a[:, None] * Wm
        c += eng.V[s] @ ((Q / (a[:, None] * Q).sum(axis=0)) @ w[s])
    acf = np.fft.irfft(spectrum(noise), n=M_DEFAULT) / M_DEFAULT  # covariance of the raw draws
    Sig = (1.0 - white) * acf[lag_matrix(t)] / sx ** 2 + white * np.eye(t.size)
    out["se_ratio"] = float(np.sqrt(c @ (eng.U0.T @ Sig @ eng.U0) @ c) / r.se)
    return out


if __name__ == "__main__":
    outf, N = sys.argv[1], int(sys.argv[2])
    jobs = []
    for spec in sys.argv[3:]:
        p = spec.split(":")
        noise, variant, years = p[0], p[1], float(p[2]) if len(p) > 2 else 3.0
        jobs += [(noise, variant, years, 1009 * i + zlib.crc32(f"{noise}0.0".encode()) % 997) for i in range(N)]
    rows = []
    with ProcessPoolExecutor(int(os.environ.get("NWORK", 4)), max_tasks_per_child=1) as ex:
        for k, o in enumerate(ex.map(trial, jobs)):
            rows.append(o)
            if (k + 1) % 10 == 0:
                pd.DataFrame(rows).to_csv(outf, index=False)
                print(k + 1, "of", len(jobs), flush=True)
    pd.DataFrame(rows).to_csv(outf, index=False)
