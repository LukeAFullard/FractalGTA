"""Prediction and trend comparison with WRTDS and WRTDS-K (EGRET 3.0) on the USGS series.

Two questions:
1. Held-out prediction skill. Each series is cross-validated two ways:
     fold_random  5 folds of randomly chosen samples: interpolation between neighbouring samples
                  (the gap-filling / daily-estimation use case that WRTDS-K was built for)
     fold_year    5 folds of whole calendar years: every held-out year sits between training years, so the
                  prediction must come from the mean model and the long-memory residual, not from close neighbours
   Methods, all scored in log10 on held-out uncensored samples:
     WRTDS              weighted-regression surfaces (yHat)
     WRTDS-K            WRTDS + AR(1) residual kriging (rho = 0.9), log-space conditional mean
     fgta flow          REML-GLS with level, season, logQ, logQ^2, trend (the WRTDS covariates), no kriging
     fgta flow+krig     the same + kriged 1/f residual (fgta_wq.predict)
     fgta sponge+krig   + S90 and S1095 storage covariates
   Also the 90% prediction-interval coverage of each method.
2. Trend agreement: WRTDS flow-normalised concentration trend (OLS slope of log10 FNConc on water year) vs the
   fgta_wq flow-adjusted and flow- and storage-adjusted trends from ../usgs/results_rows.csv (site_reports.py).

DO is modelled in log10 here (WRTDS always works in log concentration); elsewhere fgta_wq models DO in mg/L.

Usage:
  python compare_prediction.py prep  WORKDIR CACHE          write per-series inputs (daily Q, samples, folds)
  python compare_prediction.py wrtds WORKDIR RSCRIPT [jobs]  run wrtds.R on every series
  python compare_prediction.py fgta  WORKDIR CACHE [jobs]    fgta_wq cross-validated predictions
  python compare_prediction.py score WORKDIR                 summary (save as prediction_output.txt),
                                                             prediction_rows.csv and trend_rows.csv
"""
from __future__ import annotations

import os
import subprocess
import sys
import warnings
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
USGS = HERE.parent / "usgs"
sys.path[:0] = [str(USGS), str(HERE.parent)]
import usgs_data as ud  # noqa: E402
import fgta_wq as fw  # noqa: E402
from fgta_wq.design import harmonics  # noqa: E402
from baselines import tobit_impute  # noqa: E402

T0 = 18000.0          # fixed time origin (days since 1970, mid-1999) so train and test trend columns agree
LN10 = np.log(10.0)


def series_list():
    return [(w, q, lab, sp) for w, q, lab in ud.SITES for sp in ud.SPECIES]


def prep_one(args):
    w, q, lab, sp, work, cache = args
    d = ud.load_series(w, q, sp, cache)
    if d is None:
        return None
    g = d[0]
    sdir = work / f"{lab}_{sp}"
    sdir.mkdir(parents=True, exist_ok=True)
    qd = ud.fetch_daily_q(q, ud.Q0, ud.WQ1, cache)
    qd[["date", "q"]].rename(columns={"q": "q_cfs"}).to_csv(sdir / "daily.csv", index=False)
    rng = np.random.default_rng(zlib.crc32(f"a4{lab}{sp}".encode()))
    n = len(g)
    fr = rng.permutation(np.arange(n) % 5)
    yrs = pd.to_datetime(g["date"]).dt.year.to_numpy()
    uy = np.unique(yrs)
    ymap = dict(zip(uy, rng.permutation(np.arange(uy.size) % 5)))
    s = pd.DataFrame({"date": pd.to_datetime(g["date"]).dt.strftime("%Y-%m-%d"), "value": g["value"],
                      "remark": np.where(g["censored"], "<", ""), "fold_random": fr,
                      "fold_year": [ymap[y] for y in yrs]})
    s.to_csv(sdir / "sample.csv", index=False)
    return sdir.name


def wrtds_one(args):
    rscript, sdir = args
    if (sdir / "wrtds_cv.csv").exists():
        return sdir.name, "cached"
    r = subprocess.run([rscript, str(HERE / "wrtds.R"), str(sdir), "100"], capture_output=True, text=True)
    return sdir.name, r.stdout.strip()[-80:] + r.stderr.strip()[-300:]


def fgta_one(args):
    sdir, cache = args
    if (sdir / "fgta_cv.csv").exists():
        return sdir.name
    lab, sp = sdir.name.rsplit("_", 1)
    w, q = next((w, q) for w, q, l in ud.SITES if l == lab)
    g, t, y, feats, _, _ = ud.load_series(w, q, sp, cache)
    samp = pd.read_csv(sdir / "sample.csv")
    assert len(samp) == t.size
    y_raw = np.log10(g["value"].to_numpy())
    cens = g["censored"].to_numpy()
    tt = ((t - T0) / 365.25)[:, None]
    Xf = np.column_stack([np.ones(t.size), harmonics(t, 2), feats["flow"], tt])
    Xs = np.column_stack([Xf, feats["sponge"]])
    out = []
    for scheme in ("fold_random", "fold_year"):
        for k in sorted(samp[scheme].unique()):
            te = samp[scheme].to_numpy() == k
            tr = ~te
            ytr = y_raw[tr]
            if cens[tr].any():
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    ytr = tobit_impute(ytr, cens[tr], Xf[tr][:, [0, 1, 2, 3, 4, 5, 7]])
            pf = fw.predict(t[tr], ytr, Xf[tr], t[te], Xf[te])
            ps = fw.predict(t[tr], ytr, Xs[tr], t[te], Xs[te])
            out.append(pd.DataFrame({"scheme": scheme, "fold": k, "date": samp["date"][te].to_numpy(),
                                     "flow_reg": pf.regression, "flow_reg_sd": pf.sd_regression,
                                     "flow_krig": pf.mean, "flow_krig_sd": pf.sd,
                                     "sponge_krig": ps.mean, "sponge_krig_sd": ps.sd, "beta": pf.fit.beta}))
    pd.concat(out).to_csv(sdir / "fgta_cv.csv", index=False)
    return sdir.name


def score(work: Path):
    res = pd.read_csv(USGS / "results_rows.csv").rename(columns={"what": "species"})
    rows, trend = [], []
    for sdir in sorted(p for p in work.iterdir() if p.is_dir()):
        fw_, ww = sdir / "fgta_cv.csv", sdir / "wrtds_cv.csv"
        if not (fw_.exists() and ww.exists()):
            continue
        lab, sp = sdir.name.rsplit("_", 1)
        a = pd.read_csv(ww)
        b = pd.read_csv(fw_)
        m = a.merge(b, on=["scheme", "fold", "date"])
        m = m[m.remark.fillna("") != "<"]
        y = np.log10(m.value)
        preds = {"WRTDS": (m.yHat / LN10, 1.645 * m.SE / LN10, None),
                 "WRTDS-K": (m.kLog / LN10, None, (m.kLog05 / LN10, m.kLog95 / LN10)),
                 "fgta flow": (m.flow_reg, 1.645 * m.flow_reg_sd, None),
                 "fgta flow+krig": (m.flow_krig, 1.645 * m.flow_krig_sd, None),
                 "fgta sponge+krig": (m.sponge_krig, 1.645 * m.sponge_krig_sd, None)}
        for scheme in ("fold_random", "fold_year"):
            s = (m.scheme == scheme).to_numpy()
            r = dict(site=lab, species=sp, scheme=scheme, n=int(s.sum()))
            for nm, (p, hw, iv) in preds.items():
                e = (y - p).to_numpy()[s]
                r[f"rmse {nm}"] = float(np.sqrt(np.mean(e ** 2)))
                if iv is not None:
                    lo, hi = iv[0].to_numpy()[s], iv[1].to_numpy()[s]
                    r[f"cov90 {nm}"] = float(np.mean((y.to_numpy()[s] >= lo) & (y.to_numpy()[s] <= hi)))
                else:
                    r[f"cov90 {nm}"] = float(np.mean(np.abs(e) <= hw.to_numpy()[s]))
            rows.append(r)
        ay = sdir / "wrtds_annual.csv"
        rr = res[(res.site == lab) & (res.species == sp)]
        if ay.exists() and len(rr):
            A = pd.read_csv(ay)
            if len(A) >= 10:
                if sp == "DO":
                    sl = np.polyfit(A.DecYear, A.FNConc, 1)[0] * 10
                else:
                    sl = (10 ** (10 * np.polyfit(A.DecYear, np.log10(A.FNConc), 1)[0]) - 1) * 100
                r0 = rr.iloc[0]       # site_report trends: % per decade (DO: mg/L per decade)
                trend.append(dict(site=lab, species=sp, wrtds_fn=sl, fgta_flow=r0.flow_trend,
                                  fgta_sponge=r0.sponge_trend, p_flow=r0.flow_p, p_sponge=r0.sponge_p,
                                  lo_flow=r0.flow_lo, hi_flow=r0.flow_hi))
    R = pd.DataFrame(rows)
    T = pd.DataFrame(trend)
    R.to_csv(HERE / "prediction_rows.csv", index=False)
    T.to_csv(HERE / "trend_rows.csv", index=False)
    meths = ["WRTDS", "WRTDS-K", "fgta flow", "fgta flow+krig", "fgta sponge+krig"]
    print(f"# Held-out skill on {R[['site','species']].drop_duplicates().shape[0]} series "
          f"(log10 RMSE; skill = 1 - MSE / MSE_WRTDS; 90% interval coverage)")
    for scheme in ("fold_random", "fold_year"):
        S = R[R.scheme == scheme]
        print(f"\n## {scheme} ({int(S.n.sum())} held-out samples)")
        print(f"{'method':18s} {'median RMSE':>11s} {'median skill':>12s} {'best in':>8s} {'beats WRTDS-K':>13s} {'cov90':>6s}")
        best = S[[f"rmse {m}" for m in meths]].idxmin(axis=1).str.replace("rmse ", "")
        for mth in meths:
            sk = 1 - S[f"rmse {mth}"] ** 2 / S["rmse WRTDS"] ** 2
            bk = np.mean(S[f"rmse {mth}"] < S["rmse WRTDS-K"])
            print(f"{mth:18s} {S[f'rmse {mth}'].median():11.4f} {sk.median():+12.3f} {np.sum(best == mth):5d}/{len(S):<3d}"
                  f" {bk:12.0%} {S[f'cov90 {mth}'].median():6.2f}")
        print("median skill by species (vs WRTDS): " + "; ".join(
            f"{sp} K {np.median(1 - g['rmse WRTDS-K']**2 / g['rmse WRTDS']**2):+.2f} / fgta "
            f"{np.median(1 - g['rmse fgta sponge+krig']**2 / g['rmse WRTDS']**2):+.2f}"
            for sp, g in S.groupby("species")))
    if len(T):
        from scipy.stats import spearmanr
        print(f"\n## Trend agreement ({len(T)} series; % per decade, DO in mg/L per decade)")
        for c in ("fgta_flow", "fgta_sponge"):
            rho = spearmanr(T.wrtds_fn, T[c]).correlation
            agree = np.mean(np.sign(T.wrtds_fn) == np.sign(T[c]))
            print(f"WRTDS FN vs {c:11s}: Spearman {rho:.2f}, sign agreement {agree:.0%}, "
                  f"median |difference| {np.median(np.abs(T.wrtds_fn - T[c])):.2f}")
        inside = np.mean((T.wrtds_fn >= T.lo_flow) & (T.wrtds_fn <= T.hi_flow))
        print(f"WRTDS FN trend inside the fgta flow-adjusted 95% CI: {inside:.0%}")
        sig = T[T.p_flow < 0.05]
        print(f"fgta flow-adjusted p < 0.05: {len(sig)} series; WRTDS FN sign agrees in "
              f"{np.mean(np.sign(sig.wrtds_fn) == np.sign(sig.fgta_flow)):.0%}")
        print(T.sort_values(["species", "site"]).to_string(index=False, float_format=lambda v: f"{v:+.2f}"))


if __name__ == "__main__":
    stage, work = sys.argv[1], Path(sys.argv[2])
    work.mkdir(parents=True, exist_ok=True)
    if stage == "prep":
        cache = Path(sys.argv[3])
        for s in series_list():
            print(prep_one((*s, work, cache)), flush=True)
    elif stage == "wrtds":
        rscript = sys.argv[3]
        jobs = int(sys.argv[4]) if len(sys.argv) > 4 else 3
        dirs = sorted(p for p in work.iterdir() if p.is_dir())
        with ProcessPoolExecutor(jobs) as ex:
            for nm, msg in ex.map(wrtds_one, [(rscript, d) for d in dirs]):
                print(nm, msg, flush=True)
    elif stage == "fgta":
        cache = Path(sys.argv[3])
        jobs = int(sys.argv[4]) if len(sys.argv) > 4 else 3
        dirs = sorted(p for p in work.iterdir() if p.is_dir())
        with ProcessPoolExecutor(jobs) as ex:
            for nm in ex.map(fgta_one, [(d, cache) for d in dirs]):
                print(nm, flush=True)
    elif stage == "score":
        score(work)
