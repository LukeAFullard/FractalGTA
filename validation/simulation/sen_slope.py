"""Simulation of validation/simulation/SEN_SLOPE_PROTOCOL.md (stage 1): the Sen slope with persistence-calibrated
uncertainty (fgta_wq.sen_test), against the GLS slope (signal_test) and MannKS 0.8.0 as delivered.

Records: monthly grabs (day 15 +- 0-5 days) over 10 and 20 years of daily log10 concentration = trend + 0.10 cos +
0.08 sin (annual) [+ 0.25 x(d), standardised log Q from the storm-flow generator of load_bands_sim.py, flow model
only] + 1/f^beta noise with SD 0.15 within the record + a nugget making up 20% of the noise variance.
  families  G: Gaussian, beta 0.5 / 1.0 / 1.5;  T: beta 1, nugget t(3) scaled to the same variance;
            C: beta 1, Gaussian, 5% of grabs raised by 0.5 log10
  models    measured (records without a flow effect; design intercept + 2 harmonics) and flow-adjusted (records
            with one; + log Q, (log Q)^2, log Q x time, removed before the slope)
  trend     0 (300 records per cell) and -0.01 log10 per year (150 records per cell)
Per record: Sen and seasonal Sen slope on log10 values and on raw values (percent of median), from one set of
B = 499 replicates; signal_test (B = 199); MannKS trend_test / seasonal_trend_test with autocorr_method 'none' and
'yue_wang' (alpha = 0.1, 90% interval; Yue-Wang exists only in trend_test), and 'block_bootstrap' on the first 100 records of each cell.

Usage: python sen_slope.py run OUT_DIR [workers]
       python sen_slope.py score OUT_DIR > sen_slope_output.txt
"""
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import json
import warnings
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
CELLS = ([("G", b, L, m) for b in (0.5, 1.0, 1.5) for L in (10, 20) for m in ("measured", "flow")]
         + [(fam, 1.0, L, m) for fam in ("T", "C") for L in (10, 20) for m in ("measured", "flow")])
TRENDS = {0.0: 300, -0.01: 150}
SD_F, SD_E = 0.15, 0.075               # nugget variance 0.075^2 = 20% of 0.15^2 + 0.075^2
B, B_GLS, N_BB = 499, 199, 100
START = 11 * 365                       # 1981; flow burn-in of 4 years before
BURN = 4 * 365 + 1


def label(fam, beta, L, model, s, i):
    return f"{fam}_b{beta:.1f}_L{L}_{model}_s{s:+.3f}_{i:03d}"


def make(fam, beta, L, model, s, rng):
    import fgta_wq as fw
    from load_bands_sim import flow, window_var
    nd = int(round(L * 365.25))
    dd = np.arange(START, START + nd)
    mid = np.arange(L * 12) * 30.4375 + 14
    t = np.unique(dd[0] + np.clip(np.rint(mid + rng.integers(-5, 6, mid.size)).astype(int), 0, nd - 1))
    fr = fw.simulate_daily(beta, nd, rng)
    fr = (fr - fr.mean()) / np.sqrt(window_var(beta, nd)) * SD_F
    ang = 2 * np.pi * dd / 365.25
    c = s * (dd - dd.mean()) / 365.25 + 0.10 * np.cos(ang) + 0.08 * np.sin(ang) + fr
    q_all = flow(BURN + nd, rng)
    if model == "flow":
        lq = np.log(q_all[BURN:])
        c = c + 0.25 * (lq - lq.mean()) / lq.std()
    pos = t - dd[0]
    if fam == "T":
        nug = SD_E / np.sqrt(3.0) * rng.standard_t(3, pos.size)
    else:
        nug = SD_E * rng.standard_normal(pos.size)
    y = c[pos] + nug
    if fam == "C":
        y = y + 0.5 * (rng.random(pos.size) < 0.05)
    return t, y, np.arange(START - BURN, START + nd), q_all


def one(args):
    out, fam, beta, L, model, s, i = args
    lab = label(fam, beta, L, model, s, i)
    f = out / f"{lab}.json"
    if f.exists():
        return lab
    import pandas as pd
    import fgta_wq as fw
    import MannKS
    import sen_stage1 as s1                 # the stage-1 test, frozen (the package now has the revision)
    rng = np.random.default_rng(zlib.crc32(("sen " + lab).encode()))
    t, y, qd, q = make(fam, beta, L, model, s, rng)
    tr = fw.trend_column(t)
    X0 = np.column_stack([np.ones(t.size), fw.harmonics(t, 2)])
    adjust = None
    if model == "flow":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            F = fw.flow_features(qd, q, t, quadratic=True, cq_drift=True)
        X0 = np.column_stack([X0, F["flow"]])
        adjust = np.arange(5, X0.shape[1])
    res = dict(fam=fam, beta=beta, L=L, model=model, s=s, rec=i, n=int(t.size))
    dr = s1.sen_draws(t, y, X0, tr, adjust, B, zlib.crc32(("draws " + lab).encode()))
    true_pct = 100 * (10 ** s - 1)
    for seas in (False, True):
        for raw in (False, True):
            r = s1.sen_test(t, y, X0, tr, adjust=adjust, seasonal=seas, raw_percent=raw, draws=dr)
            lo, hi = r.ci(0.90)
            res[f"{'ssen' if seas else 'sen'}_{'raw' if raw else 'log'}"] = dict(
                est=r.estimate, p=r.p_boot, lo=lo, hi=hi, cd=1 - r.p_increase)
    res["true_pct"] = true_pct
    g = fw.signal_test(t, y, X0, tr, B=B_GLS, rng=zlib.crc32(("gls " + lab).encode()))
    lo, hi = g.ci(0.90)
    res["gls"] = dict(est=g.estimate, p=g.p_boot, lo=lo, hi=hi, cd=1 - g.p_increase)
    res["beta_hat"] = float(dr.fit.beta)
    dt = pd.to_datetime("1970-01-01") + pd.to_timedelta(t, unit="D")
    yr = 86400 * 365.25
    methods = ["none", "yue_wang"] + (["block_bootstrap"] if i < N_BB else [])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for am in methods:
            for seas in ((False,) if am == "yue_wang" else (False, True)):     # no Yue-Wang in the seasonal test
                kw = dict(alpha=0.1, autocorr_method=am, random_state=zlib.crc32(("mk " + lab).encode()) % 2**31)
                m = (MannKS.seasonal_trend_test(y, dt, season_type="month", **kw) if seas
                     else MannKS.trend_test(y, dt, **kw))
                res[f"mk_{am}_{'seas' if seas else 'plain'}"] = dict(
                    est=float(m.slope_per_second * yr), p=float(m.p), raw_lo=float(m.lower_ci), raw_hi=float(m.upper_ci), slope=float(m.slope),
                    sps=float(m.slope_per_second))
    f.write_text(json.dumps(res))
    return lab


def run(out, workers):
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(out, fam, b, L, m, s, i) for (fam, b, L, m) in CELLS for s, nrec in TRENDS.items() for i in range(nrec)]
    with ProcessPoolExecutor(workers) as ex:
        for k, lab in enumerate(ex.map(one, jobs, chunksize=4)):
            if k % 100 == 0:
                print(k, lab, flush=True)


def score(out):
    import pandas as pd
    print(__doc__.split("Usage:")[0].rstrip())
    rows = []
    for f in sorted(out.glob("*.json")):
        r = json.loads(f.read_text())
        base = {k: r[k] for k in ("fam", "beta", "L", "model", "s", "rec", "n")}
        for k in ("sen_log", "ssen_log", "gls"):
            v = r[k]
            rows.append(dict(base, method=k, est=v["est"], p=v["p"], lo=v["lo"], hi=v["hi"], truth=r["s"]))
        for k in ("sen_raw", "ssen_raw"):
            v = r[k]
            rows.append(dict(base, method=k, est=v["est"], p=v["p"], lo=v["lo"], hi=v["hi"], truth=r["true_pct"]))
        for k, v in r.items():
            if k.startswith("mk_"):
                scale = v["slope"] / v["sps"] if v["sps"] != 0 else np.nan      # MannKS interval units -> per second
                f_ = 86400 * 365.25 / scale if np.isfinite(scale) else np.nan
                rows.append(dict(base, method=k, est=v["est"], p=v["p"], lo=v["raw_lo"] * f_, hi=v["raw_hi"] * f_,
                                 truth=r["s"]))
    D = pd.DataFrame(rows)
    D["reject"] = D.p <= 0.05
    D["cover"] = (D.lo <= D.truth) & (D.truth <= D.hi)
    D["err"] = D.est - D.truth
    D.to_csv(HERE / "sen_slope_records.csv", index=False)
    keycols = ["fam", "beta", "L", "model"]
    crit = {"sen_log", "ssen_log", "sen_raw", "ssen_raw"}
    print(f"\nRecords: {D.drop_duplicates(keycols + ['s', 'rec']).shape[0]}")

    print("\nS1. False positives at alpha = 0.05 (no trend). Criterion 2.5-7.5% for the four Sen rows, families G and T.")
    N = D[D.s == 0]
    tab = N.pivot_table(index=keycols, columns="method", values="reject", aggfunc="mean") * 100
    order = ["sen_log", "ssen_log", "sen_raw", "ssen_raw", "gls", "mk_none_plain", "mk_none_seas", "mk_yue_wang_plain",
             "mk_yue_wang_seas", "mk_block_bootstrap_plain", "mk_block_bootstrap_seas"]
    tab = tab[[c for c in order if c in tab.columns]]
    print(tab.round(1).to_string())
    s1 = tab.loc[tab.index.get_level_values("fam").isin(["G", "T"]), sorted(crit)]
    s1_ok = bool(((s1 >= 2.5) & (s1 <= 7.5)).all().all())
    c1 = tab.loc[tab.index.get_level_values("fam") == "C", sorted(crit)]
    print(f"S1 (G and T): {'PASS' if s1_ok else 'FAIL'};  family C (reported): "
          f"{'within' if ((c1 >= 2.5) & (c1 <= 7.5)).all().all() else 'outside'} 2.5-7.5%")

    print("\nS2. Coverage of the true slope by the 90% interval (trend cells). Criterion 85-95% for sen_log and ssen_log, "
          "families G and T. Raw rows: coverage of the true percent change, reported.")
    T = D[D.s != 0]
    cov = T.pivot_table(index=keycols, columns="method", values="cover", aggfunc="mean") * 100
    cov = cov[[c for c in order if c in cov.columns]]
    print(cov.round(1).to_string())
    s2 = cov.loc[cov.index.get_level_values("fam").isin(["G", "T"]), ["sen_log", "ssen_log"]]
    s2_ok = bool(((s2 >= 85) & (s2 <= 95)).all().all())
    print(f"S2 (G and T): {'PASS' if s2_ok else 'FAIL'}")

    print("\nPoint estimates (trend cells, log10 slope): RMSE x 1000, and median 90% interval width x 1000")
    L_ = T[T.method.isin(["sen_log", "ssen_log", "gls"])].copy()
    L_["w"] = L_.hi - L_.lo
    rm = L_.groupby(keycols + ["method"]).apply(lambda g: pd.Series(
        {"rmse": 1000 * np.sqrt(np.mean(g.err ** 2)), "width": 1000 * g.w.median()}), include_groups=False)
    print(rm.unstack("method").round(2).to_string())
    W = D[(D.model == "measured")].pivot_table(index=keycols + ["s", "rec"], columns="method", values="est")
    rel = lambda a, b: np.abs(W[a] - W[b]) / np.maximum(np.abs(W[b]), 1e-300)
    s4 = max(rel("sen_log", "mk_none_plain").max(), rel("ssen_log", "mk_none_seas").max())
    print(f"\nS4 (simulated records, measured model): largest relative difference from MannKS {s4:.2e} "
          f"-> {'PASS' if s4 <= 1e-9 else 'FAIL'} ({len(W)} records, Sen and seasonal Sen)")
    print(f"\nDecision inputs: S1 {'pass' if s1_ok else 'FAIL'}, S2 {'pass' if s2_ok else 'FAIL'} "
          "(S3: real-data placebo; S4: compatibility, separate scripts)")


if __name__ == "__main__":
    cmd, out = sys.argv[1], Path(sys.argv[2])
    if cmd == "run":
        run(out, int(sys.argv[3]) if len(sys.argv) > 3 else 4)
    else:
        score(out)
