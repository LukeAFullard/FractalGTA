"""Are the flow-normalised (FN) flux and concentration changes from decompose_bands calibrated?

DGP as uncertainty_bands.py (25 yr of ~255 monthly grabs, 10 yr flow burn-in, y = natural-log concentration, 1/f residual on
the model's M grid, nugget sd 0.35), with a drifting C-Q slope as well as a trend:
  y = 3 + 0.5 sin(season) + (0.3 + drift * tt / span) * lnQ + sponge + trend * tt / span + fractal + nugget
The model uses flow_features(rich=True) + sponge + trend, flow-normalising flow and sponge.

True FN change: the smooth FN flux (and concentration) of the last vs the first full water year, computed with the
true coefficients and the same calendar-day flow sets the model uses (the fast-variance factor cancels in the ratio).
Reported per scenario (200 records, B = 200 draws; nominal coverage of an empirical 90% band at B = 200 is 0.891):
  cover     share of records whose true % change lies inside the 90% band
  excl0     share of records whose 90% band excludes zero change (a "detected" change; ~10% expected under no change)
  bias      median over records of ln(1 + estimated median change) - ln(1 + true change)   (log-ratio scale: a
            percent change has a skewed posterior)
  width     median width of the 90% band in ln(ratio) units (exp(width) = ratio of upper to lower band limit)
  annual    coverage of the water-year FN flux bands (slow 1/f included; truth adds the true slow band and fast factor)
Usage: python flow_normalised_change.py [trials] [B]     (set CACHE=DIR to make a run resumable)
"""
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

warnings.filterwarnings("ignore")
import numpy as np
from scipy.stats import gamma as gam

import fgta_wq as fw
from fgta_wq.bands import _water_years
from fgta_wq.covariance import M_DEFAULT, acf_row, acf_row_band
from fgta_wq.design import ewma

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from uncertainty_bands import fractal_on_grid  # noqa: E402

YRS, BURN = 25, 10
CACHE = os.path.join(os.environ["CACHE"], "flow_normalised_change") if os.environ.get("CACHE") else None
# name: (trend over record, C-Q drift over record, fractal beta, sponge kind)
SCEN = {"null": (0.0, 0.0, 1.0, "exact"), "trend": (-1.0, 0.0, 1.0, "exact"), "drift": (0.0, 0.3, 1.0, "exact"),
        "trend+drift": (-1.0, 0.3, 1.0, "exact"), "null_b15": (0.0, 0.0, 1.5, "exact"),
        "trend_b15": (-1.0, 0.0, 1.5, "exact"), "trend_gamma": (-1.0, 0.0, 1.0, "gamma")}


def calendar_groups(dd):
    dts = np.datetime64("1970-01-01", "D") + dd.astype("timedelta64[D]")
    mo = dts.astype("datetime64[M]").astype(int) % 12 + 1
    dom = (dts - dts.astype("datetime64[M]").astype("datetime64[D]")).astype(int) + 1
    key = mo * 100 + np.where((mo == 2) & (dom == 29), 28, dom)
    return [np.flatnonzero(key == k) for k in np.unique(key)]


def trial(args):
    scen, seed, B = args
    f_c = os.path.join(CACHE, f"{scen}_{seed}_{B}.npy") if CACHE else None
    if f_c and os.path.exists(f_c):
        return np.load(f_c)
    trend, drift, bt, sk = SCEN[scen]
    rng = np.random.default_rng(seed)
    nd = int((YRS + BURN) * 365.25)
    off = int(BURN * 365.25)
    n = YRS * 12
    t = np.unique(np.rint(15 + np.arange(n) * 365.25 / 12 + rng.uniform(-10, 10, n)).astype(int)[rng.random(n) > 0.15]) + off
    lq = fw.simulate_daily(0.9, nd, rng)
    lq = (lq - lq[off:].mean()) / lq[off:].std()
    if sk == "exact":
        e1, e2 = ewma(lq, 90), ewma(lq, 1095)
        sp = 0.5 * e1 / e1[t].std() + 0.6 * e2 / e2[t].std()
    else:
        k = gam.pdf(np.arange(4 * 365), a=2.0, scale=365.0)
        G = np.convolve(lq, k / k.sum())[:nd]
        sp = 0.8 * G / G[t].std()
    fr, frs = fractal_on_grid(bt, nd, rng)
    a = 0.6 / fr[t].std()
    fr, frs = a * fr, a * frs
    day = np.arange(nd)
    span = t.max() - t.min()
    tt = (day - t.mean()) / span                             # -0.5 .. 0.5 over the sampled record
    seas = 0.5 * np.sin(2 * np.pi * day / 365.25)
    beta_q = 0.3 + drift * tt
    c_true = 3.0 + seas + beta_q * lq + sp + trend * tt + fr
    y = c_true[t] + 0.35 * rng.standard_normal(t.size)
    feats = fw.flow_features(day, np.exp(lq), t, taus=(90.0, 1095.0), rich=True)
    d0 = int(t.min())
    dts0 = np.datetime64("1970-01-01", "D") + np.timedelta64(d0, "D")
    yr0 = dts0.astype("datetime64[Y]").astype(int) + 1970
    mo0 = dts0.astype("datetime64[M]").astype(int) % 12 + 1
    wy_start = int((np.datetime64(f"{yr0 - (0 if mo0 >= 10 else 1)}-10-01") - np.datetime64("1970-01-01")).astype(int))
    dd = np.arange(max(wy_start, 0), t.max() + 1)
    q = np.exp(lq)
    r = fw.decompose_bands(t.astype(float), y, {"flow": feats["flow"], "sponge": feats["sponge"]},
                           {"day": dd, "flow": feats["flow_daily"][dd], "sponge": feats["sponge_daily"][dd]},
                           B=B, rng=seed + 1, q=q[dd], log_base=np.e, flow_normalise=("flow", "sponge"),
                           block_names={"flow": feats["flow_names"], "sponge": feats["sponge_names"]})
    # truth: smooth FN flux / conc by water year with the true coefficients and the same calendar groups
    groups = calendar_groups(dd)
    fq_s, fc_s = np.empty(dd.size), np.empty(dd.size)
    for g in groups:
        src = dd[g]
        E = np.exp(beta_q[dd[g]][:, None] * lq[src][None, :] + sp[src][None, :])     # (target, source)
        fq_s[g] = np.exp(seas[dd[g]] + trend * tt[dd[g]]) * (E * q[src][None, :]).mean(axis=1)
        fc_s[g] = np.exp(seas[dd[g]] + trend * tt[dd[g]]) * E.mean(axis=1)
    wy = _water_years(dd, "1970-01-01")
    yrs = r.fn["year"]
    Fq = np.array([fq_s[wy == yv].mean() for yv in yrs])
    Fc = np.array([fc_s[wy == yv].mean() for yv in yrs])
    true_ch = {"flux": 100 * (Fq[-1] / Fq[0] - 1), "conc": 100 * (Fc[-1] / Fc[0] - 1)}
    # absolute annual FN flux incl. slow band: truth = smooth part x exp(slow) x E[exp(fast)] (+ fast lognormal factor)
    v_fast = a ** 2 / M_DEFAULT * (acf_row(bt)[0] - acf_row_band(bt, 1 / 365.25)[0])
    fq_a = fq_s * np.exp(3.0 + frs[dd] + 0.5 * v_fast)
    Fa = np.array([fq_a[wy == yv].mean() for yv in yrs])
    i5, i50, i95 = r.probs.index(0.05), r.probs.index(0.5), r.probs.index(0.95)
    out = []
    for k in ("flux", "conc"):
        b = r.fn[f"{k}_change_pct"]
        lt = np.log1p(true_ch[k] / 100)
        out += [b[i5] <= true_ch[k] <= b[i95], (b[i5] > 0) or (b[i95] < 0), np.log1p(b[i50] / 100) - lt,
                np.log1p(b[i95] / 100) - np.log1p(b[i5] / 100), true_ch[k]]
    A = r.fn["flux"]
    out += [np.mean((Fa >= A[i5]) & (Fa <= A[i95])), np.median((A[i95] - A[i5]) / Fa)]
    out = np.array(out, float)
    if f_c:
        np.save(f_c, out)
    return out


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    NTR = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    B = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    if CACHE:
        os.makedirs(CACHE, exist_ok=True)
    print(f"# {NTR} records per scenario, B = {B}. FN change = last vs first full water year of the smooth FN series "
          "(trend + C-Q drift). Nominal 90% coverage at this B: 0.891; excl0 should be ~0.10 when the true change is 0")
    print(f"{'scenario':12s} | {'FN flux: true':>13s} {'cover':>6s} {'excl0':>6s} {'bias':>6s} {'width':>6s} | "
          f"{'FN conc: true':>13s} {'cover':>6s} {'excl0':>6s} {'bias':>6s} {'width':>6s} | {'annual FN flux cover':>20s}")
    for sc in SCEN:
        jobs = [(sc, 6007 * i + 29, B) for i in range(NTR)]
        with ProcessPoolExecutor(int(os.environ.get("NWORK", 4))) as ex:
            R = np.array(list(ex.map(trial, jobs)), float)
        f = lambda j: (np.median(R[:, j + 4]), R[:, j].mean(), R[:, j + 1].mean(), np.median(R[:, j + 2]), np.median(R[:, j + 3]))
        a, c = f(0), f(5)
        print(f"{sc:12s} | {a[0]:+12.1f}% {a[1]:6.3f} {a[2]:6.3f} {a[3]:+6.2f} {a[4]:6.2f} | "
              f"{c[0]:+12.1f}% {c[1]:6.3f} {c[2]:6.3f} {c[3]:+6.2f} {c[4]:6.2f} | {R[:, 10].mean():20.3f}", flush=True)
