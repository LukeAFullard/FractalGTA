"""Richer flow terms for prediction: can a flexible mean plus the 1/f residual beat both WRTDS-K and fgta_wq?

compare_prediction.py shows that the plain fgta_wq mean (season, logQ, logQ^2, linear trend) predicts 7-12% worse
than the WRTDS weighted-regression surface, but that kriging the residual under the 1/f covariance (with the storage
covariates) more than makes up for it. Two ways to combine the two, on the same folds and samples:

  wrtdspy           Python replica of the WRTDS surface (tricube weights in time 7 yr, log Q 2, season 0.5 yr;
                    windows widened until >= 100 samples have weight; local regression on 1, t, log Q, sin, cos)
  wrtdspy+1/f       + the 1/f covariance fitted to the surface's jackknife residuals and kriged to the held-out day
                    (WRTDS-K does the same with an AR(1) covariance)
  rich+sponge+krig  fgta_wq GLS with a flexible parametric mean: season (2 harmonics), log Q, log Q^2, log Q^3,
                    log Q x season (1 harmonic), log Q x time, a natural cubic spline of time (4 df), S90, S1095,
                    and the kriged 1/f residual. Stays inside the calibrated GLS framework (tests, decomposition).

The replica ignores censoring (training values are Tobit-imputed as in compare_prediction.py) and is checked against
EGRET's own WRTDS predictions in the score output.

Ablation (which part of the rich mean matters): rich with a linear trend in place of the time spline (the design a
trend test can use), and rich without the sponge.

Usage:  python prediction_flow_terms.py run WORKDIR CACHE [jobs]      (WORKDIR as for compare_prediction.py)
        python prediction_flow_terms.py ablate WORKDIR CACHE [jobs]
        python prediction_flow_terms.py score WORKDIR   (save as prediction_flow_terms_output.txt)
"""
from __future__ import annotations

import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import compare_prediction as ac  # noqa: E402
import fgta_wq as fw  # noqa: E402
from fgta_wq.design import harmonics  # noqa: E402

LN10 = np.log(10.0)


def tricube(d, h):
    u = np.clip(np.abs(d) / h, 0, 1)
    return (1 - u ** 3) ** 3


def wrtds_surface(t_tr, q_tr, y_tr, t_new, q_new, jackknife=False, wy=7.0, wq=2.0, ws=0.5, min_obs=100):
    """WRTDS-style local weighted regression; t in decimal years, q = ln Q. Returns predictions at the new points
    (or jackknife fitted values at the training points)."""
    X_tr = np.column_stack([np.ones_like(t_tr), t_tr, q_tr, np.sin(2 * np.pi * t_tr), np.cos(2 * np.pi * t_tr)])
    out = np.empty(t_new.size)
    for k in range(t_new.size):
        dt, dq = t_tr - t_new[k], q_tr - q_new[k]
        ds = np.abs(dt - np.round(dt))
        hy, hq, hs = wy, wq, ws
        while True:
            w = tricube(dt, hy) * tricube(dq, hq) * tricube(ds, hs)
            if jackknife:
                w[k] = 0.0
            if np.sum(w > 0) >= min_obs or hy > 50:
                break
            hy, hq, hs = hy * 1.1, hq * 1.1, hs * 1.1
        sw = np.sqrt(w)
        b = np.linalg.lstsq(X_tr * sw[:, None], y_tr * sw, rcond=None)[0]
        out[k] = np.array([1.0, t_new[k], q_new[k], np.sin(2 * np.pi * t_new[k]), np.cos(2 * np.pi * t_new[k])]) @ b
    return out


def ns_basis(x, knots, bounds):
    """Natural cubic spline basis without intercept (Hastie, Tibshirani & Friedman eq. 5.4-5.5): interior knots plus
    the two boundary knots give len(knots) + 1 columns, linear beyond the boundaries."""
    xi = np.concatenate([[bounds[0]], knots, [bounds[1]]])
    K = xi.size
    d = lambda k: (np.maximum(x - xi[k], 0) ** 3 - np.maximum(x - xi[-1], 0) ** 3) / (xi[-1] - xi[k])
    return np.column_stack([x] + [d(k) - d(K - 2) for k in range(K - 2)])


def run_one(args):
    sdir, cache = args
    if (sdir / "hybrid_cv.csv").exists():
        return sdir.name
    lab, sp = sdir.name.rsplit("_", 1)
    w, q = next((w, q) for w, q, l in ac.ud.SITES if l == lab)
    g, t, y, feats, _, _ = ac.ud.load_series(w, q, sp, cache)
    samp = pd.read_csv(sdir / "sample.csv")
    y_raw = np.log10(g["value"].to_numpy())
    cens = g["censored"].to_numpy()
    lq = feats["flow"][:, 0]                                    # standardised log Q
    qd = ac.ud.fetch_daily_q(q, ac.ud.Q0, ac.ud.WQ1, cache)
    lnq = np.log(np.maximum(np.interp(t, ((pd.to_datetime(qd["date"]) - ac.ud.EPOCH).dt.days).to_numpy(),
                                      qd["q"].to_numpy()), 1e-3))
    ty = 1970.0 + t / 365.25
    tt = (t - ac.T0) / 365.25
    H2, H1 = harmonics(t, 2), harmonics(t, 1)
    bounds = (tt.min() - 0.1, tt.max() + 0.1)
    knots = list(np.quantile(tt, [0.25, 0.5, 0.75]))
    S = ns_basis(tt, knots, bounds)
    q3 = lq ** 3
    Xr = np.column_stack([np.ones(t.size), H2, feats["flow"], (q3 - q3.mean()) / q3.std(), lq[:, None] * H1,
                          lq * tt, S, feats["sponge"]])
    Xf = np.column_stack([np.ones(t.size), H2, feats["flow"], tt[:, None]])
    out = []
    for scheme in ("fold_random", "fold_year"):
        for k in sorted(samp[scheme].unique()):
            te = samp[scheme].to_numpy() == k
            tr = ~te
            ytr = y_raw[tr]
            if cens[tr].any():
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    ytr = ac.tobit_impute(ytr, cens[tr], Xf[tr][:, [0, 1, 2, 3, 4, 5, 7]])
            yl = ytr * LN10                                      # WRTDS works in natural log
            hat_new = wrtds_surface(ty[tr], lnq[tr], yl, ty[te], lnq[te]) / LN10
            hat_jk = wrtds_surface(ty[tr], lnq[tr], yl, ty[tr], lnq[tr], jackknife=True) / LN10
            res = ytr - hat_jk
            one_tr, one_te = np.ones((tr.sum(), 1)), np.ones((te.sum(), 1))
            pk = fw.predict(t[tr], res, one_tr, t[te], one_te)
            pr = fw.predict(t[tr], ytr, Xr[tr], t[te], Xr[te])
            out.append(pd.DataFrame({"scheme": scheme, "fold": k, "date": samp["date"][te].to_numpy(),
                                     "wrtdspy": hat_new, "wrtdspy_1f": hat_new + pk.mean, "wrtdspy_1f_sd": pk.sd,
                                     "rich_krig": pr.mean, "rich_krig_sd": pr.sd}))
    pd.concat(out).to_csv(sdir / "hybrid_cv.csv", index=False)
    return sdir.name


def ablate_one(args):
    """Which part of the rich mean carries its gain? Same folds, two cut-down designs:
    rich_lin   the time spline replaced by a linear trend (the design a trend test can use)
    rich_nosp  rich without the sponge covariates S90, S1095"""
    sdir, cache = args
    if (sdir / "hybrid_ablate.csv").exists():
        return sdir.name
    lab, sp = sdir.name.rsplit("_", 1)
    w, q = next((w, q) for w, q, l in ac.ud.SITES if l == lab)
    g, t, y, feats, _, _ = ac.ud.load_series(w, q, sp, cache)
    samp = pd.read_csv(sdir / "sample.csv")
    y_raw = np.log10(g["value"].to_numpy())
    cens = g["censored"].to_numpy()
    lq = feats["flow"][:, 0]
    tt = (t - ac.T0) / 365.25
    H2, H1 = harmonics(t, 2), harmonics(t, 1)
    S = ns_basis(tt, list(np.quantile(tt, [0.25, 0.5, 0.75])), (tt.min() - 0.1, tt.max() + 0.1))
    q3 = lq ** 3
    base = [np.ones(t.size), H2, feats["flow"], (q3 - q3.mean()) / q3.std(), lq[:, None] * H1, lq * tt]
    designs = {"rich_lin": np.column_stack(base + [tt, feats["sponge"]]),
               "rich_nosp": np.column_stack(base + [S])}
    Xf = np.column_stack([np.ones(t.size), H2, feats["flow"], tt[:, None]])
    out = []
    for scheme in ("fold_random", "fold_year"):
        for k in sorted(samp[scheme].unique()):
            te = samp[scheme].to_numpy() == k
            tr = ~te
            ytr = y_raw[tr]
            if cens[tr].any():
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    ytr = ac.tobit_impute(ytr, cens[tr], Xf[tr][:, [0, 1, 2, 3, 4, 5, 7]])
            d = {"scheme": scheme, "fold": k, "date": samp["date"][te].to_numpy()}
            for nm, X in designs.items():
                d[nm] = fw.predict(t[tr], ytr, X[tr], t[te], X[te]).mean
            out.append(pd.DataFrame(d))
    pd.concat(out).to_csv(sdir / "hybrid_ablate.csv", index=False)
    return sdir.name


def score(work: Path):
    rows = []
    for sdir in sorted(p for p in work.iterdir() if p.is_dir()):
        files = [sdir / f for f in ("wrtds_cv.csv", "fgta_cv.csv", "hybrid_cv.csv")]
        if not all(f.exists() for f in files):
            continue
        lab, sp = sdir.name.rsplit("_", 1)
        m = pd.read_csv(files[0]).merge(pd.read_csv(files[1]), on=["scheme", "fold", "date"]) \
            .merge(pd.read_csv(files[2]), on=["scheme", "fold", "date"])
        if (sdir / "hybrid_ablate.csv").exists():
            m = m.merge(pd.read_csv(sdir / "hybrid_ablate.csv"), on=["scheme", "fold", "date"])
        m = m[m.remark.fillna("") != "<"]
        y = np.log10(m.value).to_numpy()
        P = {"WRTDS": m.yHat / LN10, "WRTDS-K": m.kLog / LN10, "fgta sponge+krig": m.sponge_krig,
             "wrtdspy": m.wrtdspy, "wrtdspy+1/f": m.wrtdspy_1f, "rich+sponge+krig": m.rich_krig}
        if "rich_lin" in m:
            P.update({"rich, linear trend": m.rich_lin, "rich, no sponge": m.rich_nosp})
        for scheme in ("fold_random", "fold_year"):
            s = (m.scheme == scheme).to_numpy()
            r = dict(site=lab, species=sp, scheme=scheme, n=int(s.sum()),
                     cov90_rich=float(np.mean(np.abs(y[s] - m.rich_krig.to_numpy()[s]) <= 1.645 * m.rich_krig_sd.to_numpy()[s])),
                     cov90_hyb=float(np.mean(np.abs(y[s] - m.wrtdspy_1f.to_numpy()[s]) <= 1.645 * m.wrtdspy_1f_sd.to_numpy()[s])),
                     r_replica=float(np.corrcoef(m.wrtdspy.to_numpy()[s], (m.yHat / LN10).to_numpy()[s])[0, 1]))
            for nm, p in P.items():
                r[f"rmse {nm}"] = float(np.sqrt(np.mean((y[s] - p.to_numpy()[s]) ** 2)))
            rows.append(r)
    R = pd.DataFrame(rows)
    R.to_csv(HERE / "prediction_flow_terms_rows.csv", index=False)
    meths = ["WRTDS", "WRTDS-K", "fgta sponge+krig", "wrtdspy", "wrtdspy+1/f", "rich+sponge+krig"]
    print(f"# Hybrids on {R[['site', 'species']].drop_duplicates().shape[0]} series (log10 RMSE; skill = 1 - MSE/MSE_WRTDS)")
    for scheme in ("fold_random", "fold_year"):
        S = R[R.scheme == scheme]
        best = S[[f"rmse {m}" for m in meths]].idxmin(axis=1).str.replace("rmse ", "")
        print(f"\n## {scheme}: replica vs EGRET WRTDS predictions, median r = {S.r_replica.median():.3f}")
        print(f"{'method':18s} {'median skill':>12s} {'best in':>8s} {'beats WRTDS-K':>13s} {'beats fgta s+k':>14s}")
        for mth in meths:
            sk = 1 - S[f"rmse {mth}"] ** 2 / S["rmse WRTDS"] ** 2
            print(f"{mth:18s} {sk.median():+12.3f} {np.sum(best == mth):5d}/{len(S):<3d} "
                  f"{np.mean(S[f'rmse {mth}'] < S['rmse WRTDS-K']):12.0%} {np.mean(S[f'rmse {mth}'] < S['rmse fgta sponge+krig']):13.0%}")
        for mth in [c[5:] for c in S.columns if c.startswith("rmse ") and c[5:] not in meths]:
            sk = 1 - S[f"rmse {mth}"] ** 2 / S["rmse WRTDS"] ** 2
            print(f"{'(ablation) ' + mth:30s} {sk.median():+.3f}; beats WRTDS-K {np.mean(S[f'rmse {mth}'] < S['rmse WRTDS-K']):.0%}"
                  f", beats fgta s+k {np.mean(S[f'rmse {mth}'] < S['rmse fgta sponge+krig']):.0%}"
                  f", beats full rich {np.mean(S[f'rmse {mth}'] < S['rmse rich+sponge+krig']):.0%}")
        print(f"90% coverage: rich+sponge+krig {S.cov90_rich.median():.2f}, wrtdspy+1/f {S.cov90_hyb.median():.2f}")
        print("median skill by species (vs WRTDS): " + "; ".join(
            f"{sp} hyb {np.median(1 - g['rmse wrtdspy+1/f']**2 / g['rmse WRTDS']**2):+.2f} / rich "
            f"{np.median(1 - g['rmse rich+sponge+krig']**2 / g['rmse WRTDS']**2):+.2f}" for sp, g in S.groupby("species")))


if __name__ == "__main__":
    stage, work = sys.argv[1], Path(sys.argv[2])
    if stage in ("run", "ablate"):
        cache = Path(sys.argv[3])
        jobs = int(sys.argv[4]) if len(sys.argv) > 4 else 3
        dirs = sorted(p for p in work.iterdir() if p.is_dir())
        with ProcessPoolExecutor(jobs) as ex:
            for nm in ex.map(run_one if stage == "run" else ablate_one, [(d, cache) for d in dirs]):
                print(nm, flush=True)
    else:
        score(work)
