"""Trend tests on continuous sensor records (SENSOR_PROTOCOL.md).

Records: the high-frequency nitrate and turbidity-derived total-P records of McDowell et al. (2025) with at least 3
years of data, as prepared by high_frequency_loads.py prep (one table per record: time, c, q).

Per record (all on the daily series of complete days, log10 daily mean concentration):
  1. placebo test: 12 placebos (b = 0.5, 1.0, 1.5; 4 draws), signal_test B = 199, designs "raw" (intercept + 2
     harmonics) and "flow" (+ log Q, (log Q)^2, log Q x time from the day's mean discharge);
  2. the trend (flow design) from the daily series and from the 4 monthly midday-grab replicates: beta, 95% interval;
  3. diagnostics: load share and grab share of the top-10% flow days, residual SD ratio on those days, residual
     correlation at lags 1, 3, 7, 14 d against the correlation implied by the model fitted to the monthly grabs.
Usage: python sensor_trends.py run WORK [workers]
       python sensor_trends.py score WORK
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
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from high_frequency_loads import EPOCH, MIN_YEARS, daily_truth, grabs  # noqa: E402

B = 199
PLACEBO_BETAS, K = (0.5, 1.0, 1.5), 4
REPS = (5, 12, 19, 26)
LAGS = (1, 3, 7, 14)


def placebo(beta, t, rng):                     # as validation/usgs/placebo_calibration.py
    import fgta_wq as fw
    d = (t - t.min()).astype(int)
    x = fw.simulate_daily(beta, int(d.max()) + 1, rng)[d]
    return (x - x.mean()) / x.std()


def designs(t, full, qd):
    import fgta_wq as fw
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        F = fw.flow_features(full, qd, t.astype(int), taus=(90.0, 1095.0), cq_drift=True)
    one, H = np.ones((t.size, 1)), fw.harmonics(t.astype(float), 2)
    return {"raw": np.column_stack([one, H]), "flow": np.column_stack([one, H, F["flow"]])}


def daily_series(d):
    D = daily_truth(d)
    both = d.c.notna() & d.q.notna()
    day = ((d.time.dt.normalize() - EPOCH).dt.days).astype(int)
    D["c"] = d.c.where(both).groupby(day).mean()
    full = np.arange(D.index.min(), D.index.max() + 1)
    qd = D.q.reindex(full).interpolate(limit_direction="both").to_numpy()
    S = D[D.complete & (D.c > 0)]
    return D, S, full, qd


def run_one(args):
    work, name = args
    f = work / "sensor" / f"{name}.json"
    if f.exists():
        return name
    import fgta_wq as fw
    from fgta_wq.covariance import acf_row
    d = pd.read_csv(work / f"{name}.csv.gz", parse_dates=["time"])
    D, S, full, qd = daily_series(d)
    t = np.asarray(S.index, float)
    y = np.log10(S.c.to_numpy())
    X = designs(t, full, qd)
    tr = fw.trend_column(t)
    res = dict(record=name, n_daily=int(t.size), years=float((t.max() - t.min()) / 365.25))
    seed = zlib.crc32(name.encode())

    # 1. placebo test
    rng = np.random.default_rng(seed)
    pls = [(b, k, placebo(b, t, rng)) for b in PLACEBO_BETAS for k in range(K)]
    res["placebo"] = []
    for des, X0 in X.items():
        eng = fw.FractalEngine(t, y, X0, pls[0][2][:, None])
        for b, k, x in pls:
            r = fw.signal_test(t, y, X0, x, B=B, rng=[seed, int(10 * b), k], engine=eng.with_signal(x))
            res["placebo"].append(dict(design=des, placebo_beta=b, draw=k, p_boot=float(r.p_boot)))
        if des == "flow":                       # 2. daily trend, same engine
            r = fw.signal_test(t, y, X0, tr, B=B, rng=[seed, 99], engine=eng.with_signal(tr))
            res["daily"] = dict(beta=float(r.fit_h1.beta), lo=float(r.ci95[0]), hi=float(r.ci95[1]),
                                est=float(r.estimate), p=float(r.p_boot))
        del eng

    # 2. monthly grabs; 3c. model implied by the monthly fit (replicate day 12)
    res["monthly"] = []
    grab_days = []
    for k in REPS:
        g = grabs(d, "monthly", k)
        tm = ((g.time.dt.normalize() - EPOCH).dt.days).to_numpy().astype(int)
        keep = g.c.to_numpy() > 0
        tm, ym = tm[keep], np.log10(g.c.to_numpy()[keep])
        tm, first = np.unique(tm, return_index=True)
        ym = ym[first]
        grab_days += tm.tolist()
        tmf = tm.astype(float)
        Xm = designs(tmf, full, qd)["flow"]
        trm = fw.trend_column(tmf)
        eng = fw.FractalEngine(tmf, ym, Xm, trm[:, None])
        r = fw.signal_test(tmf, ym, Xm, trm, B=B, rng=[seed, k], engine=eng)
        res["monthly"].append(dict(rep=k, n=int(tm.size), beta=float(r.fit_h1.beta), lo=float(r.ci95[0]),
                                   hi=float(r.ci95[1]), est=float(r.estimate), p=float(r.p_boot)))
        if k == 12:
            fh = eng.fit(True)
            a = acf_row(float(eng.betas[fh.bi]), eng.M)
            den = a[0] + float(eng.etas[fh.ei]) * float(eng.sc[fh.bi])
            res["implied_corr"] = [float(a[L] / den) for L in LAGS]

    # 3. diagnostics on the daily series
    comp = D[D.complete]
    q90 = comp.q.quantile(0.9)
    top_days = set(comp.index[comp.q >= q90])
    res["load_share_top10"] = float(comp.load[comp.q >= q90].sum() / comp.load.sum())
    gd = [x for x in grab_days if x in comp.index]
    res["grab_share_top10"] = float(np.mean([x in top_days for x in gd])) if gd else float("nan")
    Xf = np.column_stack([X["flow"], tr])
    e = y - Xf @ np.linalg.lstsq(Xf, y, rcond=None)[0]
    top = np.array([x in top_days for x in S.index])
    res["resid_sd_ratio_top10"] = float(e[top].std() / e[~top].std())
    s = pd.Series(e, index=S.index.astype(int))
    v = float(np.mean(e ** 2))
    res["daily_corr"] = []
    for L in LAGS:
        a, b = s.reindex(s.index + L).to_numpy(), s.to_numpy()
        ok = np.isfinite(a)
        res["daily_corr"].append(float(np.mean(a[ok] * b[ok]) / v) if ok.sum() > 30 else float("nan"))
    f.write_text(json.dumps(res))
    return name


def run(work, workers):
    (work / "sensor").mkdir(exist_ok=True)
    S = pd.read_csv(work / "records.csv")
    S = S[S.years >= MIN_YEARS].sort_values("years", ascending=False)
    jobs = [(work, r) for r in S.record]
    with ProcessPoolExecutor(workers) as ex:
        for nm in ex.map(run_one, jobs):
            print("done", nm, flush=True)


def score(work):
    print(__doc__.split("Usage:")[0].rstrip())
    R = [json.loads(p.read_text()) for p in sorted((work / "sensor").glob("*.json"))]
    print(f"\nRecords: {len(R)} (" + ", ".join(f"{r['record']} {r['n_daily']} d" for r in R) + ")")
    rng = np.random.default_rng(0)
    P = pd.DataFrame([dict(record=r["record"], **p) for r in R for p in r["placebo"]])
    P["rej"] = P.p_boot < 0.05
    print("\n1. Placebo test: false-positive rate at 5% (95% interval, 2,000 record resamples)")
    for des in ("raw", "flow"):
        g = P[P.design == des].groupby("record").rej.agg(["sum", "count"])
        sm, ct = g["sum"].to_numpy(), g["count"].to_numpy()
        bs = [sm[i].sum() / ct[i].sum() for i in (rng.integers(0, sm.size, sm.size) for _ in range(2000))]
        lo, hi = np.quantile(bs, [0.025, 0.975])
        rate = sm.sum() / ct.sum()
        ok = rate <= 0.075 and lo <= 0.05 <= hi
        byb = " ".join(f"b {b}: {P[(P.design == des) & (P.placebo_beta == b)].rej.mean():.1%}" for b in PLACEBO_BETAS)
        print(f"  {des:5s} {rate:.1%} ({lo:.1%}-{hi:.1%}), {ct.sum()} tests; {byb}; P1 {'PASS' if ok else 'FAIL'}")
        by_sp = {sp: P[(P.design == des) & P.record.str.startswith(sp)].rej.mean() for sp in ("NO3", "TP")}
        print(f"        by constituent: nitrate {by_sp['NO3']:.1%}, TP {by_sp['TP']:.1%}")
    print("\n2. Trend from daily data against monthly grabs (flow design)")
    rows = []
    for r in R:
        wd = r["daily"]["hi"] - r["daily"]["lo"]
        wm = np.median([m["hi"] - m["lo"] for m in r["monthly"]])
        nm = np.median([m["n"] for m in r["monthly"]])
        rows.append(dict(record=r["record"], n_daily=r["n_daily"], n_monthly=int(nm), width_ratio=wd / wm,
                         white_ratio=np.sqrt(nm / r["n_daily"]), beta_daily=r["daily"]["beta"],
                         beta_monthly=np.median([m["beta"] for m in r["monthly"]])))
    T = pd.DataFrame(rows)
    print(T.round(2).to_string(index=False))
    print(f"  median width ratio (daily / monthly) {T.width_ratio.median():.2f}; independent errors would give "
          f"{T.white_ratio.median():.2f}; median beta daily - monthly {(T.beta_daily - T.beta_monthly).median():+.2f}")
    print("\n3. Load-band diagnostics (daily series)")
    rows = []
    for r in R:
        rows.append(dict(record=r["record"], load_top10=r["load_share_top10"], grabs_top10=r["grab_share_top10"],
                         sd_ratio_top10=r["resid_sd_ratio_top10"],
                         **{f"r{L}": c for L, c in zip(LAGS, r["daily_corr"])},
                         **{f"model_r{L}": c for L, c in zip(LAGS, r["implied_corr"])}))
    T = pd.DataFrame(rows)
    print(T.round(2).to_string(index=False))
    print("  medians: " + ", ".join(f"{c} {T[c].median():.2f}" for c in T.columns[1:]))


if __name__ == "__main__":
    cmd, work = sys.argv[1], Path(sys.argv[2])
    if cmd == "run":
        run(work, int(sys.argv[3]) if len(sys.argv) > 3 else 2)
    elif cmd == "score":
        score(work)
