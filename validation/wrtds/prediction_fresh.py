"""Arena D of the head-to-head (HEAD_TO_HEAD_PROTOCOL.md): held-out prediction on the 120 fresh templates.

The design of validation section 15 (compare_prediction.py), unchanged: 5 folds of random samples and 5 folds of whole
calendar years; WRTDS and WRTDS-K from wrtds.R (EGRET, its default windows); fgta_wq mean model, with kriged 1/f
residual, and with storage terms (fgta_wq.predict), all scored in log10 on held-out uncensored samples.
Samples: the templates' water years 1993-2012 (head_to_head.py); flow: NWIS daily discharge with 10 years of lead-in.

Usage (WD outside the repository):
  python -I prediction_fresh.py prep  W_H2H FLOWCACHE WD      per-template inputs and folds
  python -I prediction_fresh.py run   WD FLOWCACHE W_H2H [jobs] WRTDS / WRTDS-K and fgta_wq cross-validation
  python -I prediction_fresh.py score WD                      summary -> prediction_fresh_output.txt
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import subprocess  # noqa: E402
import sys  # noqa: E402
import warnings  # noqa: E402
import zlib  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from head_to_head import LEAD0, WIN0, WIN1, daily_flow, day  # noqa: E402

T0 = 18000.0
LN10 = np.log(10.0)
RSCRIPT = os.environ.get("RSCRIPT", "Rscript")
METHODS = ["WRTDS", "WRTDS-K", "fgta flow", "fgta flow+krig", "fgta sponge+krig"]


def prep(W: Path, cache: Path, WD: Path):
    T = pd.read_csv(W / "templates.csv", dtype=str)
    for t in T.itertuples():
        sd = WD / t.tid
        sd.mkdir(parents=True, exist_ok=True)
        r = pd.read_csv(W / "rec" / t.tid / "real.csv")
        q = daily_flow(cache, t.gauge)
        q = q[(q.date >= LEAD0) & (q.date <= WIN1)]
        pd.DataFrame({"date": q.date.dt.strftime("%Y-%m-%d"), "q_cfs": q.q}).to_csv(sd / "daily.csv", index=False)
        rng = np.random.default_rng(zlib.crc32(f"h2h D {t.tid}".encode()))
        n = len(r)
        fr = rng.permutation(np.arange(n) % 5)
        yrs = pd.to_datetime(r.date).dt.year.to_numpy()
        uy = np.unique(yrs)
        ymap = dict(zip(uy, rng.permutation(np.arange(uy.size) % 5)))
        pd.DataFrame({"date": r.date, "value": r.value, "remark": np.where(r.censored == 1, "<", ""),
                      "fold_random": fr, "fold_year": [ymap[y] for y in yrs]}).to_csv(sd / "sample.csv", index=False)


def wrtds_one(sd: Path):
    if (sd / "wrtds_cv.csv").exists():
        return
    with open(sd / "wrtds.log", "w") as fo:
        subprocess.run([RSCRIPT, str(HERE / "wrtds.R"), str(sd), "100"], stdout=fo, stderr=subprocess.STDOUT)


def fgta_one(args):
    sd, cache, gauge = args
    if (sd / "fgta_cv.csv").exists():
        return
    import fgta_wq as fw
    from fgta_wq.design import harmonics
    from baselines import tobit_impute
    samp = pd.read_csv(sd / "sample.csv")
    samp["remark"] = samp.remark.fillna("")
    t = day(pd.to_datetime(samp.date)).to_numpy()
    y_raw = np.log10(samp.value.to_numpy(float))
    cens = (samp.remark == "<").to_numpy()
    q = daily_flow(cache, gauge)
    q = q[(q.date >= LEAD0) & (q.date <= WIN1)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        feats = fw.flow_features(day(q.date).to_numpy(), q.q.to_numpy(float), t.astype(int), taus=(90.0, 1095.0))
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
    pd.concat(out).to_csv(sd / "fgta_cv.csv", index=False)


def run(WD: Path, cache: Path, W: Path, jobs: int = 4):
    T = pd.read_csv(W / "templates.csv", dtype=str)
    with ProcessPoolExecutor(jobs) as ex:
        list(ex.map(fgta_one, [(WD / t.tid, cache, t.gauge) for t in T.itertuples()], chunksize=1))
        list(ex.map(wrtds_one, [WD / t.tid for t in T.itertuples()], chunksize=1))


def score(WD: Path):
    print(__doc__.split("Usage")[0].strip())
    rows, failed = [], []
    for sd in sorted(p for p in WD.iterdir() if p.is_dir()):
        fa, wa = sd / "fgta_cv.csv", sd / "wrtds_cv.csv"
        if not (fa.exists() and wa.exists()):
            failed.append(sd.name)
            continue
        m = pd.read_csv(wa).merge(pd.read_csv(fa), on=["scheme", "fold", "date"])
        m = m[m.remark.fillna("") != "<"]
        y = np.log10(m.value)
        preds = {"WRTDS": (m.yHat / LN10, 1.645 * m.SE / LN10, None),
                 "WRTDS-K": (m.kLog / LN10, None, (m.kLog05 / LN10, m.kLog95 / LN10)),
                 "fgta flow": (m.flow_reg, 1.645 * m.flow_reg_sd, None),
                 "fgta flow+krig": (m.flow_krig, 1.645 * m.flow_krig_sd, None),
                 "fgta sponge+krig": (m.sponge_krig, 1.645 * m.sponge_krig_sd, None)}
        for scheme in ("fold_random", "fold_year"):
            s = (m.scheme == scheme).to_numpy()
            r = dict(tid=sd.name, scheme=scheme, n=int(s.sum()))
            for nm, (p, hw, iv) in preds.items():
                e = (y - p).to_numpy()[s]
                r[f"rmse {nm}"] = float(np.sqrt(np.mean(e ** 2)))
                if iv is not None:
                    lo, hi = iv[0].to_numpy()[s], iv[1].to_numpy()[s]
                    r[f"cov90 {nm}"] = float(np.mean((y.to_numpy()[s] >= lo) & (y.to_numpy()[s] <= hi)))
                else:
                    r[f"cov90 {nm}"] = float(np.mean(np.abs(e) <= hw.to_numpy()[s]))
            rows.append(r)
    R = pd.DataFrame(rows)
    R.to_csv(HERE / "prediction_fresh_rows.csv", index=False)
    print(f"\nTemplates scored: {R.tid.nunique()}; failed in either method (dropped): {len(failed)} {failed}")
    for scheme in ("fold_random", "fold_year"):
        S = R[R.scheme == scheme]
        print(f"\n## {scheme} ({int(S.n.sum())} held-out samples)")
        print(f"{'method':18s} {'median skill':>12s} {'best in':>9s} {'beats WRTDS-K':>13s} {'cov90':>6s}")
        best = S[[f"rmse {m}" for m in METHODS]].idxmin(axis=1).str.replace("rmse ", "")
        for mth in METHODS:
            sk = 1 - S[f"rmse {mth}"] ** 2 / S["rmse WRTDS"] ** 2
            bk = np.mean(S[f"rmse {mth}"] < S["rmse WRTDS-K"])
            print(f"{mth:18s} {sk.median():+12.3f} {np.sum(best == mth):5d}/{len(S):<3d} {bk:12.0%} "
                  f"{S[f'cov90 {mth}'].median():6.2f}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "prep":
        prep(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]))
    elif cmd == "run":
        run(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), int(sys.argv[5]) if len(sys.argv) > 5 else 4)
    elif cmd == "score":
        score(Path(sys.argv[2]))
