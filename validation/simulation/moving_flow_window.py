"""Generalised flow normalisation (a moving flow window): are its change bands, and the split of the change into a C-Q
part and a flow-regime part, calibrated when the flow regime itself changes?

DGP as flow_normalised_change.py (25 yr of ~255 monthly grabs, 10 yr flow burn-in, natural-log concentration, 1/f residual
with beta = 1, nugget sd 0.35, exact sponge), plus a trend in the flow regime: standardised log Q gets
qtrend * tt added (tt = -0.5 .. 0.5 over the sampled record), so later years are wetter. The sponge follows.
  y = 3 + 0.5 sin(season) + (0.3 + drift * tt) * lnQ + sponge + trend * tt + fractal + nugget
The model is fitted once per record (rich flow terms + sponge + trend) and flow-normalised with fn_window = 7
(EGRET windowSide 7: a 15-yr window) and, in the same draws, with every year (stationary FN).

Truths, from the true coefficients and the realised flows with the same calendar-day sets and windows:
  total  change of the smooth windowed FN flux (or conc), last vs first full water year
  C-Q    change of the smooth stationary FN (trend + C-Q drift only; EGRET's CQTC)
  flow   total / C-Q ratio (EGRET's QTC, multiplicative)
Reported per scenario (200 records, B = 200; nominal coverage of an empirical 90% band at B = 200 is 0.891):
  cover / excl0 / bias / width as in flow_normalised_change.py (for the flow part, excl0 is not a false-positive rate: the
  realised flow regime of the last window differs from the first in almost every record, imposed trend or not); "stat. FN" = the stationary change band read as if it were
  the total change (how wrong is ignoring the flow trend); annual = coverage of the windowed annual FN flux bands.
Usage: python moving_flow_window.py [trials] [B]     (set CACHE=DIR to make a run resumable)
"""
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

warnings.filterwarnings("ignore")
import numpy as np

import fgta_wq as fw
from fgta_wq.bands import _fn_window_years, _water_years
from fgta_wq.covariance import M_DEFAULT, acf_row, acf_row_band
from fgta_wq.design import ewma

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from uncertainty_bands import fractal_on_grid  # noqa: E402
from flow_normalised_change import calendar_groups  # noqa: E402

YRS, BURN, W = 25, 10, 7
CACHE = os.path.join(os.environ["CACHE"], "moving_flow_window") if os.environ.get("CACHE") else None
# name: (trend over record, C-Q drift over record, flow-regime trend over record in sd of log Q)
SCEN = {"no change": (0.0, 0.0, 0.0), "wetter": (0.0, 0.0, 0.8), "trend, wetter": (-1.0, 0.0, 0.8),
        "trend+drift, wetter": (-1.0, 0.3, 0.8), "trend+drift, drier": (-1.0, 0.3, -0.8)}


def trial(args):
    scen, seed, B = args
    f_c = os.path.join(CACHE, f"{scen.replace(' ', '_').replace(',', '')}_{seed}_{B}.npy") if CACHE else None
    if f_c and os.path.exists(f_c):
        return np.load(f_c)
    trend, drift, qtr = SCEN[scen]
    rng = np.random.default_rng(seed)
    nd = int((YRS + BURN) * 365.25)
    off = int(BURN * 365.25)
    n = YRS * 12
    t = np.unique(np.rint(15 + np.arange(n) * 365.25 / 12 + rng.uniform(-10, 10, n)).astype(int)[rng.random(n) > 0.15]) + off
    lq = fw.simulate_daily(0.9, nd, rng)
    lq = (lq - lq[off:].mean()) / lq[off:].std()
    day = np.arange(nd)
    span = t.max() - t.min()
    tt = (day - t.mean()) / span                             # -0.5 .. 0.5 over the sampled record
    lq = lq + qtr * np.clip(tt, -0.5, 0.5)                   # flow regime shifts across the sampled record only
    e1, e2 = ewma(lq, 90), ewma(lq, 1095)
    sp = 0.5 * e1 / e1[t].std() + 0.6 * e2 / e2[t].std()
    fr, frs = fractal_on_grid(1.0, nd, rng)
    a = 0.6 / fr[t].std()
    fr, frs = a * fr, a * frs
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
                           block_names={"flow": feats["flow_names"], "sponge": feats["sponge_names"]}, fn_window=W)
    # truths with the true coefficients: windowed and stationary smooth FN, same calendar groups and windows
    wy = _water_years(dd, "1970-01-01")
    lo_all, hi_all = _fn_window_years(wy, W, wy.min(), wy.max())
    sm = {k: np.empty(dd.size) for k in ("qw", "cw", "qs", "cs")}
    for g in calendar_groups(dd):
        src = dd[g]
        E = np.exp(beta_q[src][:, None] * lq[src][None, :] + sp[src][None, :])     # (target, source)
        lev = np.exp(seas[src] + trend * tt[src])
        inw = (wy[g][None, :] >= lo_all[g][:, None]) & (wy[g][None, :] <= hi_all[g][:, None])
        sm["qs"][g] = lev * (E * q[src][None, :]).mean(axis=1)
        sm["cs"][g] = lev * E.mean(axis=1)
        sm["qw"][g] = lev * (E * q[src][None, :] * inw).sum(axis=1) / inw.sum(axis=1)
        sm["cw"][g] = lev * (E * inw).sum(axis=1) / inw.sum(axis=1)
    yrs = r.fn["year"]
    Y = {k: np.array([v[wy == yv].mean() for yv in yrs]) for k, v in sm.items()}
    rat = lambda v: v[-1] / v[0]
    truth = {"flux": rat(Y["qw"]), "conc": rat(Y["cw"]), "flux_cq": rat(Y["qs"]),
             "flux_q": rat(Y["qw"]) / rat(Y["qs"]), "conc_q": rat(Y["cw"]) / rat(Y["cs"])}
    est = {"flux": "flux_change_pct", "conc": "conc_change_pct", "flux_cq": "flux_cq_change_pct",
           "flux_q": "flux_q_change_pct", "conc_q": "conc_q_change_pct"}
    v_fast = a ** 2 / M_DEFAULT * (acf_row(1.0)[0] - acf_row_band(1.0, 1 / 365.25)[0])
    Fa = np.array([(sm["qw"] * np.exp(3.0 + frs[dd] + 0.5 * v_fast))[wy == yv].mean() for yv in yrs])
    i5, i50, i95 = r.probs.index(0.05), r.probs.index(0.5), r.probs.index(0.95)
    out = []
    for k, ek in est.items():
        b = np.log1p(r.fn[ek] / 100)
        lt = np.log(truth[k])
        out += [b[i5] <= lt <= b[i95], (b[i5] > 0) or (b[i95] < 0), b[i50] - lt, b[i95] - b[i5], 100 * (truth[k] - 1)]
    b = np.log1p(r.fn["flux_cq_change_pct"] / 100)          # stationary FN band read as the total change
    out += [b[i5] <= np.log(truth["flux"]) <= b[i95]]
    A = r.fn["flux"]
    out += [np.mean((Fa >= A[i5]) & (Fa <= A[i95]))]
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
    print(f"# {NTR} records per scenario, B = {B}, window 2*{W}+1 = {2 * W + 1} water years of a 25-yr record. "
          "Changes are last vs first full water year of the smooth FN series. Nominal 90% coverage at this B: 0.891.\n"
          "# true = median true % change; cover / excl0 = share of records whose 90% band covers the truth / excludes 0; "
          "bias, width in ln(ratio) units")
    hdr = " ".join(f"| {nm:>29s}" for nm in ("total FN flux", "total FN conc", "C-Q part of FN flux",
                                              "flow part of FN flux", "flow part of FN conc"))
    print(f"{'':20s} {hdr} | stat. FN  annual")
    print(f"{'scenario':20s} " + " ".join("|   true cover excl0  bias width" for _ in range(5)) + " |    cover   cover")
    rows = []
    for sc in SCEN:
        jobs = [(sc, 6007 * i + 29, B) for i in range(NTR)]
        with ProcessPoolExecutor(int(os.environ.get("NWORK", 4))) as ex:
            R = np.array(list(ex.map(trial, jobs)), float)
        cells = []
        for j in range(0, 25, 5):
            cells.append(f"| {np.median(R[:, j + 4]):+6.1f} {R[:, j].mean():5.3f} {R[:, j + 1].mean():5.3f} "
                         f"{np.median(R[:, j + 2]):+5.2f} {np.median(R[:, j + 3]):5.2f}")
        print(f"{sc:20s} " + " ".join(cells) + f" |    {R[:, 25].mean():5.3f}   {R[:, 26].mean():5.3f}", flush=True)
        rows.append((sc, np.percentile(R[:, 19], [10, 25, 50, 75, 90])))
    print("\n# spread of the true flow part of the FN flux change across records (%): 1/f flows wander, so the flow regime "
          "of the last window differs from the first even with no imposed trend")
    for sc, pc in rows:
        print(f"{sc:20s} 10th {pc[0]:+6.1f}  25th {pc[1]:+6.1f}  median {pc[2]:+6.1f}  75th {pc[3]:+6.1f}  90th {pc[4]:+6.1f}")
