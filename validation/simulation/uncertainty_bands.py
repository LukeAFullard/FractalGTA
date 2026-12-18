"""Do the decomposition / concentration / load bands of fgta_wq.decompose_bands cover the truth?

DGP (as decomposition_recovery.py, 25 yr of ~255 irregular monthly grabs, 10 yr flow burn-in), with the 1/f part drawn
on the model's own M grid so that its "slow" band (periods > 1 yr) has an exact truth:
  y = 3 + season + flow (0.3 * same-day ln Q) + sponge + trend (1 SD over the record) + fractal 1/f^1 (sd 0.6)
      + nugget (sd 0.35)            y is a natural-log concentration; daily load = Q * exp(latent daily conc)
  sponge 'exact' : 0.5*S90 + 0.6*S1095 (the model's own filters)
  sponge 'gamma' : Gamma(2, mean 2 yr) store of ln Q (NOT spanned by the 90 d + 3 yr filters: misspecified)
  fractal 'b15'  : as 'exact' but the fractal is 1/f^1.5 (redder; more slow wander for the trend to compete with)
Reported per quantity: coverage of the pointwise 90% band (share of days, or water years, whose truth lies inside),
averaged over records, and the median band width. Variants: theta="posterior" (beta, eta, sigma^2 integrated) and
theta="plugin" (fixed at the REML optimum).
Diagnostic: ORACLE=1 supplies the true beta and nugget ratio (sigma^2 still drawn), to separate estimation of the
noise parameters from the conditional simulation itself.
Usage: python uncertainty_bands.py [trials] [B]     (set CACHE=DIR to make a run resumable)
"""
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

warnings.filterwarnings("ignore")
import numpy as np
from scipy.stats import gamma as gam

import fgta_wq as fw
from fgta_wq.covariance import M_DEFAULT
from fgta_wq.design import ewma

YRS, BURN = 25, 10
QTY = ["flow", "sponge", "trend", "fractal_slow", "slow", "conc", "load", "annual load", "annual conc"]
CACHE = os.path.join(os.environ["CACHE"], "uncertainty_bands") if os.environ.get("CACHE") else None
ORACLE = os.environ.get("ORACLE") == "1"     # true beta and nugget ratio supplied (diagnostic)


def fractal_on_grid(beta, nd, rng, M=M_DEFAULT):
    f = np.fft.rfftfreq(M, d=1.0)
    S = np.zeros_like(f)
    S[1:] = f[1:] ** (-beta)
    z = (rng.standard_normal(f.size) + 1j * rng.standard_normal(f.size)) * np.sqrt(S / 2.0)
    z[0] = 0.0
    full = np.fft.irfft(z, n=M)
    slow = np.fft.irfft(z * (f <= 1 / 365.25), n=M)
    s0 = int(rng.integers(0, M - nd))
    return full[s0:s0 + nd], slow[s0:s0 + nd]


def trial(args):
    kind, seed, B = args
    f_c = os.path.join(CACHE, f"{kind}_{seed}_{B}{'_oracle' if ORACLE else ''}.npy") if CACHE else None
    if f_c and os.path.exists(f_c):
        return np.load(f_c)
    rng = np.random.default_rng(seed)
    nd = int((YRS + BURN) * 365.25)
    off = int(BURN * 365.25)
    n = YRS * 12
    t = np.unique(np.rint(15 + np.arange(n) * 365.25 / 12 + rng.uniform(-10, 10, n)).astype(int)[rng.random(n) > 0.15]) + off
    lq = fw.simulate_daily(0.9, nd, rng)
    lq = (lq - lq[off:].mean()) / lq[off:].std()
    if kind in ("exact", "b15"):
        e1, e2 = ewma(lq, 90), ewma(lq, 1095)
        sp = 0.5 * e1 / e1[t].std() + 0.6 * e2 / e2[t].std()
    else:
        k = gam.pdf(np.arange(4 * 365), a=2.0, scale=365.0)
        G = np.convolve(lq, k / k.sum())[:nd]
        sp = 0.8 * G / G[t].std()
    fr, frs = fractal_on_grid(1.5 if kind == "b15" else 1.0, nd, rng)
    a = 0.6 / fr[t].std()
    fr, frs = a * fr, a * frs
    day = np.arange(nd)
    seas = 0.5 * np.sin(2 * np.pi * day / 365.25)
    flow = 0.3 * lq
    tr = 1.0 * (day - t.mean()) / (t.max() - t.min())
    c_true = 3.0 + seas + flow + sp + tr + fr
    y = c_true[t] + 0.35 * rng.standard_normal(t.size)
    feats = fw.flow_features(day, np.exp(lq), t, taus=(90.0, 1095.0), quadratic=False)
    dd = np.arange(t.min(), t.max() + 1)
    q = np.exp(lq)
    daily = {"day": dd, "flow": feats["flow_daily"][dd], "sponge": feats["sponge_daily"][dd]}
    cen = lambda v: v[dd] - v[t].mean()
    truth = {"flow": cen(flow), "sponge": cen(sp), "trend": cen(tr), "fractal_slow": cen(frs),
             "slow": cen(tr) + cen(frs), "conc": c_true[dd], "load": q[dd] * np.exp(c_true[dd])}
    wy = fw.bands._water_years(dd, "1970-01-01")
    out = []
    variants = [("posterior", {}), ("plugin", {})]
    if ORACLE:
        # true noise: fractal cov = (a^2/M) acf_row(beta); model cov = sigma2 (acf_row/sc + eta I) -> eta = 0.1225 M/(a^2 sc)
        bt = 1.5 if kind == "b15" else 1.0
        e1 = fw.FractalEngine(t.astype(float), y, np.ones((t.size, 1)), None, betas=np.array([bt]))
        eta_true = 0.1225 * M_DEFAULT / (a ** 2 * e1.sc[0])
        variants = [("posterior", dict(betas=np.array([bt]), eta_grid=np.array([eta_true])))]
    for th, kw in variants:
        r = fw.decompose_bands(t.astype(float), y, {"flow": feats["flow"], "sponge": feats["sponge"]}, daily,
                               B=B, rng=seed + 1, theta=th, q=q[dd], log_base=np.e, **kw)
        for nm in QTY[:7]:
            lo, hi = r.band(nm, 0.9)
            v = truth[nm]
            w = np.median(hi - lo) if nm != "load" else np.median((hi - lo) / v)
            out += [np.mean((v >= lo) & (v <= hi)), w]
        yrs = r.annual["year"]
        Lt = np.array([truth["load"][wy == yv].sum() for yv in yrs])
        Ct = np.array([np.exp(c_true[dd][wy == yv]).mean() for yv in yrs])
        i5, i95 = r.probs.index(0.05), r.probs.index(0.95)
        for arr, tv in ((r.annual["load"], Lt), (r.annual["conc_mean"], Ct)):
            out += [np.mean((tv >= arr[i5]) & (tv <= arr[i95])), np.median((arr[i95] - arr[i5]) / tv)]
    out = np.array(out, float)
    if f_c:
        np.save(f_c, out)
    return out


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    NTR = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    B = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    if CACHE:
        os.makedirs(CACHE, exist_ok=True)
    nq = len(QTY)
    print(f"# {NTR} records per row, B = {B} draws. Coverage of the pointwise 90% band (target >= 0.90); "
          "median band width in y units (relative to the truth for loads and annual quantities)")
    for kind in ["exact", "b15", "gamma"]:
        jobs = [(kind, 7919 * i + 13, B) for i in range(NTR)]
        with ProcessPoolExecutor(int(os.environ.get("NWORK", 4))) as ex:
            R = np.array(list(ex.map(trial, jobs)), float).reshape(NTR, -1, nq, 2)
        for v, th in enumerate(("oracle (true beta, eta)",) if ORACLE else ("posterior", "plugin")):
            print(f"\n## sponge/fractal '{kind}', theta = {th}")
            print(f"{'quantity':14s} {'cover90':>8s} {'width':>8s}")
            for k, nm in enumerate(QTY):
                print(f"{nm:14s} {R[:, v, k, 0].mean():8.3f} {np.median(R[:, v, k, 1]):8.3f}")
        sys.stdout.flush()
