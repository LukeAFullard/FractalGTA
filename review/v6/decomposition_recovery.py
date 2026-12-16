"""Can the joint REML-GLS decomposition recover known components?
DGP (25 yr, ~255 irregular monthly grabs, 10 yr flow burn-in):
  y = season + flow (0.3 * same-day logQ) + sponge + trend + fractal (1/f^1) + nugget
  (the recovered fractal_slow is compared with the true fractal's >1 yr band)
  sponge 'exact' : 0.5*S90 + 0.6*S1095 (the model's own filters)
  sponge 'gamma' : Gamma(2, mean 2 yr) store of logQ (not spanned exactly by 90 d + 3 yr)
Recovery metric per component: R2 = 1 - var(est - true) / var(true) at the sample times.
Usage: python decomposition_recovery.py [trials]"""
import sys
import numpy as np
from scipy.stats import gamma as gam
from concurrent.futures import ProcessPoolExecutor
import fgta_wq as fw
from fgta_wq.design import ewma, harmonics

YRS, BURN = 25, 10

def trial(args):
    kind, seed, trend_sd = args
    rng = np.random.default_rng(seed)
    nd = int((YRS + BURN) * 365.25); off = int(BURN * 365.25)
    n = YRS * 12
    t = np.unique(np.rint(15 + np.arange(n) * 365.25 / 12 + rng.uniform(-10, 10, n)).astype(int)[rng.random(n) > 0.15]) + off
    lq = fw.simulate_daily(0.9, nd, rng); lq = (lq - lq[off:].mean()) / lq[off:].std()
    if kind == "exact":
        sp = 0.5 * ewma(lq, 90) / ewma(lq, 90)[t].std() + 0.6 * ewma(lq, 1095) / ewma(lq, 1095)[t].std()
    else:
        k = gam.pdf(np.arange(4 * 365), a=2.0, scale=365.0); G = np.convolve(lq, k / k.sum())[:nd]
        sp = 0.8 * G / G[t].std()
    fr = fw.simulate_daily(1.0, nd, rng); fr = 0.6 * fr / fr[t].std()
    F = np.fft.rfft(fr); F[np.fft.rfftfreq(nd) > 1 / 365.25] = 0
    fr_slow = np.fft.irfft(F, n=nd)            # true multi-year band (periods > 1 yr)
    true = {"seasonal": 0.5 * np.sin(2 * np.pi * t / 365.25), "flow": 0.3 * lq[t], "sponge": sp[t] - sp[t].mean(),
            "trend": trend_sd * (t - t.mean()) / (t.max() - t.min()), "fractal_slow": fr_slow[t] - fr_slow[t].mean()}
    nug = 0.35 * rng.standard_normal(t.size)
    y = 3.0 + sum(v for k, v in true.items() if k != "fractal_slow") + (fr[t] - fr[t].mean()) + nug
    feats = fw.flow_features(np.arange(nd), np.exp(lq), t, taus=(90.0, 1095.0), quadratic=False)
    d = fw.decompose(t.astype(float), y, {"flow": feats["flow"], "sponge": feats["sponge"]})
    out = []
    for k in ["flow", "sponge", "trend", "fractal_slow"]:
        e = d.components[k] - d.components[k].mean(); tr = true[k] - true[k].mean()
        out.append(1 - np.var(e - tr) / np.var(tr) if np.var(tr) > 0 else np.nan)
    slope_true = trend_sd / ((t.max() - t.min()) / 365.25)
    c, s, _ = d.coef["trend"]
    out += [abs(c[0] - slope_true) <= 1.96 * s[0], d.fit.beta, (c[0] - slope_true)]
    return out

if __name__ == "__main__":
    NTR = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    print("sponge   trend   R2 flow  R2 sponge  R2 trend  R2 fractal_slow (>1 yr band) | trend 95% cover  median beta  trend bias")
    for kind in ["exact", "gamma"]:
        with ProcessPoolExecutor(4) as ex:
            R = np.array(list(ex.map(trial, [(kind, 991 * i, 1.0) for i in range(NTR)])), dtype=float)
        md = np.nanmedian(R[:, :4], axis=0)
        print(f"{kind:7s}  1.0    {md[0]:7.2f}  {md[1]:9.2f}  {md[2]:8.2f}  {md[3]:10.2f} | {R[:,4].mean():14.0%}  {np.median(R[:,5]):11.2f}  {np.mean(R[:,6]):+.4f}", flush=True)
