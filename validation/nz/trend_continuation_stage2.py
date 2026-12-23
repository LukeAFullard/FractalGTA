"""A probability that a trend continues: stage 2 (validation/nz/TREND_CONTINUATION_STAGE2_PROTOCOL.md).

For each record-pair (window 1 -> window 2): P_F, the chance under fgta_wq's model (1/f noise conditioned on window
1 by kriging, the trend held but shrunk by an empirical-Bayes prior) that the window-2 Sen slope keeps the window-1
direction; P_K, the same under the Kendall test's independence model. Scored against continuation, with both
methods' C and a coin flip.

Usage
    python -I trend_continuation_stage2.py prep CSVDIR USCACHE OUT [workers]   window-1 statistics and outcomes
    python -I trend_continuation_stage2.py predict OUT [workers]                P_F, P_K (needs prep for all pairs)
    python -I trend_continuation_stage2.py score OUT SITES > lawa/trend_continuation_stage2_output.txt
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import json  # noqa: E402
import warnings  # noqa: E402
import zlib  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import chi2, norm  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "usgs"))

import kendall_placebo as K  # noqa: E402
import trend_continuation as tc  # noqa: E402

NSIM = 400
MIN_FRESH = 60
SEC_PER_YEAR = 365.25 * 86400.0


# ============================================================================ window-1 statistics
def design(t, origin):
    from fgta_wq.design import harmonics
    return np.column_stack([np.ones(len(t)), harmonics(t, 2), (t - origin) / 365.25])


def arrays(m, log10):
    t = ((m.time.dt.normalize() - tc.EPOCH).dt.days).to_numpy().astype(float)
    v = m.value.to_numpy(float)
    return t, (np.log10(v) if log10 else v), m.time.dt.month.to_numpy()


def lwp_sen(y, yr, mon):
    import fgta_wq as fw
    seas = K.is_seasonal(y, mon)
    return (fw.sen_slope(yr, y, mon) if seas else fw.sen_slope(yr, y)), seas


def mannks_var(y, time, seasonal):
    """Variance of the Sen slope (per year) from MannKS's rank-based 95% interval."""
    import MannKS as mk
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = (mk.seasonal_trend_test(y, time, period=12, season_type="month") if seasonal
             else mk.trend_test(y, time))
    lo, hi = r.lower_ci * SEC_PER_YEAR, r.upper_ci * SEC_PER_YEAR
    return float(((hi - lo) / (2 * 1.96)) ** 2), float(r.slope * SEC_PER_YEAR)


def gls_fit(t1, y1):
    """REML noise fit of window 1 (intercept, two harmonics, trend) at the grid optimum, as fgta_wq.predict."""
    from fgta_wq import FractalEngine
    from fgta_wq.covariance import cov_matrix, lag_matrix
    origin = t1.mean()
    X1 = design(t1, origin)
    eng = FractalEngine(t1, y1, X1, None)
    fit = eng.fit(False)
    b, sc = eng.betas[fit.bi], eng.sc[fit.bi]
    S11 = cov_matrix(b, lag_matrix(t1), eng.M) / sc + (fit.eta + 1e-9) * np.eye(t1.size)
    return dict(origin=origin, X1=X1, beta=float(b), sc=float(sc), eta=float(fit.eta), s2=float(fit.sigma2),
                M=eng.M, S11=S11)


def prep_pair(m1, m2, log10, seed, meta):
    t1, y1, mon1 = arrays(m1, log10)
    t2, y2, mon2 = arrays(m2, log10)
    yr1, yr2 = t1 / 365.25, t2 / 365.25
    s1, seas1 = lwp_sen(y1, yr1, mon1)
    p1, S1 = K.kendall_p(y1, yr1, mon1 if seas1 else None)
    v1, s1_mk = mannks_var(y1, m1.time.to_numpy(), seas1)
    s2, seas2 = lwp_sen(y2, yr2, mon2)
    F = tc.analyse(m1, log10, seed)                       # the stage-1 analysis of window 1 (same seed)
    g = gls_fit(t1, y1)
    Si = np.linalg.solve(g["S11"], g["X1"])
    A = np.linalg.inv(g["X1"].T @ Si)
    bhat = (A @ (Si.T @ y1))[-1]
    return dict(meta, n1=len(m1), n2=len(m2), seas1=bool(seas1), S1=S1, p1=p1, sen1=float(s1), sen1_mannks=s1_mk,
                v1=v1, seas2=bool(seas2), sen2=float(s2), F_est=F["F_raw_est"], F_C=F["F_raw_C"],
                gls_b=float(bhat), gls_var=float(g["s2"] * A[-1, -1]), beta=g["beta"], eta=g["eta"],
                t1=t1.tolist(), y1=y1.tolist(), t2=t2.tolist(), mon2=mon2.tolist())


def nz_pairs(csvdir: Path):
    for f in sorted(csvdir.glob("*.csv")):
        if f.stem.split("__")[-1] in tc.INDICATORS:
            yield f


def prep_nz_one(args):
    f, out = args
    f = Path(f)
    fo = out / "prep" / f"nz_{f.stem}.json"
    if fo.exists():
        return
    d = tc.nz_raw(f)
    ms = [None if d is None else tc.monthly(d, *tc.NZ_WINDOWS[w]) for w in (1, 2)]
    if any(m is None or len(m) < MIN_FRESH for m in ms):
        fo.write_text("null")
        return
    site, suffix = f.stem.split("__")
    which = "dev" if min(len(m) for m in ms) >= tc.MIN_MONTHS else "fresh"
    meta = dict(dataset="nz", set=which, record=f.stem, site=site, indicator=tc.INDICATORS[suffix], pair="1->2")
    seed = zlib.crc32(f"continuation nz {f.stem} 1".encode())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = prep_pair(ms[0], ms[1], True, seed, meta)
    fo.write_text(json.dumps(r))


def prep_us_one(args):
    w_site, q_site, lab, sp, cache, out = args
    import usgs_data as ud
    fo = out / "prep" / f"us_{lab}_{sp}.json"
    if fo.exists():
        return
    pcode, use_log = ud.SPECIES[sp]
    if not list(Path(cache).glob(f"wq_{w_site}_{pcode}_*")):
        fo.write_text("[]")
        return
    raw = ud.fetch_samples(w_site, pcode, ud.WQ0, ud.WQ1, Path(cache))
    res = []
    if len(raw):
        g, _, _ = ud.tidy_samples(raw)
        d = pd.DataFrame(dict(time=pd.to_datetime(g.date), value=g.value.astype(float),
                              censored=g.censored.astype(bool)))
        ms = {w: tc.monthly(d, *tc.US_WINDOWS[w]) for w in tc.US_WINDOWS}
        for w in (1, 2):
            a, b = ms[w], ms[w + 1]
            if a is None or b is None or min(len(a), len(b)) < tc.MIN_MONTHS:
                continue
            meta = dict(dataset="us", set="us", record=f"{lab}_{sp}", site=lab, indicator=sp, pair=f"{w}->{w + 1}")
            seed = zlib.crc32(f"continuation us {lab}_{sp} {w}".encode())
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res.append(prep_pair(a, b, use_log, seed, meta))
    fo.write_text(json.dumps(res))


def prep(csvdir: Path, uscache: Path, out: Path, workers=4):
    import usgs_data as ud
    (out / "prep").mkdir(parents=True, exist_ok=True)
    jobs = [(str(f), out) for f in nz_pairs(csvdir)]
    with ProcessPoolExecutor(workers) as ex:
        for n, _ in enumerate(ex.map(prep_nz_one, jobs, chunksize=4)):
            if n % 500 == 0:
                print("nz", n, flush=True)
    jobs = [(w, q, lab, sp, str(uscache), out) for w, q, lab in ud.SITES + ud.HOLDOUT_SITES for sp in ud.SPECIES]
    with ProcessPoolExecutor(workers) as ex:
        list(ex.map(prep_us_one, jobs))
    print("prep done", flush=True)


def load_prep(out: Path) -> list[dict]:
    rows = []
    for f in sorted((out / "prep").glob("*.json")):
        r = json.loads(f.read_text())
        if r is None:
            continue
        rows += r if isinstance(r, list) else [r]
    return rows


# ============================================================================ predictions
def tau2_tables(rows):
    """Empirical-Bayes prior variances per (dataset, indicator), from window-1 statistics only."""
    D = pd.DataFrame([{k: r[k] for k in ("dataset", "indicator", "gls_b", "gls_var", "sen1", "v1")} for r in rows])
    tF, tK = {}, {}
    for key, d in D.groupby(["dataset", "indicator"]):
        tF[key] = max(0.0, float(d.gls_b.var(ddof=1) - d.gls_var.mean())) if len(d) > 1 else 0.0
        tK[key] = max(0.0, float(d.sen1.var(ddof=1) - d.v1.mean())) if len(d) > 1 else 0.0
    return tF, tK


def batch_lwp_sen(Y, yr, mon):
    """LWP-rule Sen slope of each row of Y (Kruskal-Wallis across months at p < 0.05 -> seasonal Sen)."""
    B, n = Y.shape
    R = Y.argsort(axis=1).argsort(axis=1) + 1.0                     # ranks; simulated values have no ties
    months = np.unique(mon)
    H = np.zeros(B)
    for m in months:
        s = mon == m
        H += R[:, s].sum(axis=1) ** 2 / s.sum()
    H = 12.0 / (n * (n + 1)) * H - 3 * (n + 1)
    seasonal = chi2.sf(H, len(months) - 1) < 0.05 if len(months) > 1 else np.zeros(B, bool)
    i, j = np.triu_indices(n, 1)
    dx = yr[j] - yr[i]
    ok = dx != 0
    plain = np.median((Y[:, j[ok]] - Y[:, i[ok]]) / dx[ok], axis=1)
    same = ok & (mon[i] == mon[j])
    seas = np.median((Y[:, j[same]] - Y[:, i[same]]) / dx[same], axis=1) if same.any() else plain
    return np.where(seasonal, seas, plain)


def predict_one(args):
    r, tauF, tauK, out = args
    key = f"{r['dataset']}_{r['record']}_{r['pair'].replace('->', '_')}"
    fo = out / "pred" / f"{key}.json"
    if fo.exists():
        return
    from fgta_wq.covariance import cov_matrix, lag_matrix
    t1, y1 = np.array(r["t1"]), np.array(r["y1"])
    t2, mon2 = np.array(r["t2"]), np.array(r["mon2"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g = gls_fit(t1, y1)
    X1, X2 = g["X1"], design(t2, g["origin"])
    k21 = cov_matrix(g["beta"], lag_matrix(t2, t1), g["M"]) / g["sc"]
    S22 = cov_matrix(g["beta"], lag_matrix(t2), g["M"]) / g["sc"] + g["eta"] * np.eye(t2.size)
    S11i_k12 = np.linalg.solve(g["S11"], k21.T)
    S11i_X1 = np.linalg.solve(g["S11"], X1)
    S11i_y1 = np.linalg.solve(g["S11"], y1)
    cond = g["s2"] * (S22 - k21 @ S11i_k12)
    U = X2 - S11i_k12.T @ X1
    dir_F = np.sign(r["F_est"])
    yr2 = t2 / 365.25
    res = dict(key=key)
    for lab, tau2 in (("P_F", tauF), ("P_F0", 0.0)):
        P = np.zeros(X1.shape[1])
        cols = slice(None)
        if tau2 > 0:
            P[-1] = 1.0 / tau2
        else:
            cols = slice(0, X1.shape[1] - 1)                          # trend fixed at zero
        Xa, Ua, X2a = X1[:, cols], U[:, cols], X2[:, cols]
        prec = (X1[:, cols].T @ S11i_X1[:, cols]) / g["s2"] + np.diag(P[cols])
        Cov = np.linalg.inv(prec)
        th = Cov @ (X1[:, cols].T @ S11i_y1) / g["s2"]
        mean = X2a @ th + S11i_k12.T @ (y1 - Xa @ th)
        V = cond + Ua @ Cov @ Ua.T
        V = 0.5 * (V + V.T)
        w, Q = np.linalg.eigh(V)
        L = Q * np.sqrt(np.maximum(w, 0))
        rng = np.random.default_rng(zlib.crc32(f"stage2 {key} {lab}".encode()))
        Y = mean + rng.standard_normal((NSIM, t2.size)) @ L.T
        s = batch_lwp_sen(Y, yr2, mon2)
        res[lab] = float(np.mean(np.sign(s) == dir_F)) if dir_F != 0 else 0.5
        res[lab + "_mean_slope"] = float(np.mean(s))
    dir_K = np.sign(r["S1"])
    v1 = r["v1"]
    wK = tauK / (tauK + v1) if tauK + v1 > 0 else 0.0
    m2 = wK * r["sen1"]
    sd2 = np.sqrt(wK * v1 + v1)
    if dir_K == 0:
        pk = 0.5
    elif sd2 > 0:
        pk = float(norm.cdf(dir_K * m2 / sd2))
    else:                                                        # degenerate interval (heavy ties)
        pk = 1.0 if np.sign(m2) == dir_K else 0.5
    res.update(P_K=pk, P_K_mean_slope=float(m2), w_K=float(wK))
    fo.write_text(json.dumps(res))


def predict(out: Path, workers=4):
    (out / "pred").mkdir(parents=True, exist_ok=True)
    rows = load_prep(out)
    tF, tK = tau2_tables(rows)
    (out / "tau2.json").write_text(json.dumps({f"{a}|{b}": [tF[(a, b)], tK[(a, b)]] for a, b in tF}))
    jobs = [(r, tF[(r["dataset"], r["indicator"])], tK[(r["dataset"], r["indicator"])], out) for r in rows]
    with ProcessPoolExecutor(workers) as ex:
        for n, _ in enumerate(ex.map(predict_one, jobs, chunksize=2)):
            if n % 200 == 0:
                print("predict", n, flush=True)


# ============================================================================ scoring
FORECASTS = {"P_F (fgta_wq model)": ("P_F", "F"), "P_K (independence model)": ("P_K", "K"),
             "C of fgta_wq": ("F_C", "F"), "C of the Kendall test": ("K_C", "K"), "coin (0.5)": ("coin", "K")}


def table(out: Path, sites: Path | None):
    rows = load_prep(out)
    pred = {json.loads(f.read_text())["key"]: json.loads(f.read_text()) for f in (out / "pred").glob("*.json")}
    D = []
    for r in rows:
        key = f"{r['dataset']}_{r['record']}_{r['pair'].replace('->', '_')}"
        p = pred[key]
        D.append(dict({k: r[k] for k in ("dataset", "set", "record", "site", "indicator", "pair", "n1", "n2", "S1",
                                         "p1", "sen1", "sen1_mannks", "v1", "sen2", "F_est", "F_C", "gls_b",
                                         "gls_var", "beta", "eta")}, **p))
    D = pd.DataFrame(D)
    D["K_C"] = np.where(D.S1 == 0, 0.5, 1 - D.p1 / 2)
    D["coin"] = 0.5
    D["dir_K"], D["dir_F"] = np.sign(D.S1), np.sign(D.F_est)
    D["cont_K"] = (np.sign(D.sen2) == D.dir_K).astype(float)
    D["cont_F"] = (np.sign(D.sen2) == D.dir_F).astype(float)
    if sites is not None:
        S = pd.read_csv(sites, dtype=str).drop_duplicates("LAWASiteID").set_index("LAWASiteID").Region
        D["region"] = np.where(D.dataset == "nz", D.site.map(S), D.site)
    else:
        D["region"] = D.site
    return D


def brier(d, fc, which):
    return float(np.mean((d[fc] - d[f"cont_{which}"]) ** 2))


def boot(d, cluster, fn, n=2000, seed=1):
    groups = list(d.groupby(cluster).indices.values())
    rng = np.random.default_rng(seed)
    return np.array([fn(d.iloc[np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])])
                     for _ in range(n)])


def report(d, label, clusters, criteria=False):
    d = d[(d.dir_K != 0) & (d.dir_F != 0) & (d.sen2 != 0)]
    print(f"\n=== {label}: {len(d)} record-pairs at {d.site.nunique()} sites (window-1 direction and a non-zero "
          "window-2 Sen slope)")
    print(f"  {'forecast':28s} Brier   mean forecast  observed continuation")
    for nm, (fc, w) in FORECASTS.items():
        print(f"  {nm:28s} {brier(d, fc, w):.4f}   {d[fc].mean():.3f}          {d[f'cont_{w}'].mean():.3f}")
    print(f"  {'P_F, persistence only':28s} {brier(d, 'P_F0', 'F'):.4f}   {d.P_F0.mean():.3f}          "
          f"{d.cont_F.mean():.3f}")

    def diffs(x):
        b = brier(x, "P_F", "F")
        return [b - 0.25, b - brier(x, "F_C", "F"), b - brier(x, "P_K", "K")]
    est = diffs(d)
    names = ["H4  P_F minus coin", "H5  P_F minus C of fgta_wq", "H6  P_F minus P_K"]
    ints = {cl: np.percentile(boot(d, cl, diffs), [2.5, 97.5], axis=0) for cl in clusters}
    print("  Brier differences (negative favours P_F):")
    for j, nm in enumerate(names):
        cells = "; ".join(f"{cl} [{ints[cl][0, j]:+.4f}, {ints[cl][1, j]:+.4f}]" for cl in clusters)
        verdict = ""
        if criteria:
            verdict = "  -> holds" if est[j] < 0 and ints[clusters[0]][1, j] < 0 else "  -> does not hold"
        print(f"  {nm:30s} {est[j]:+.4f}   95%: {cells}{verdict}")
    print("  Reliability: observed continuation (n) by forecast bin")
    bins = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0001]
    labs = ["0.5-0.6", "0.6-0.7", "0.7-0.8", "0.8-0.9", "0.9-1.0"]
    for nm, (fc, w) in list(FORECASTS.items())[:4]:
        c = pd.cut(d[fc], bins, right=False, labels=labs)
        g = d.groupby(c, observed=False)[f"cont_{w}"].agg(["mean", "size"])
        low = int((d[fc] < 0.5).sum())
        print(f"    {nm:26s} " + "  ".join(f"{lb}: {100 * m:5.1f}% ({int(n):3d})" if n else f"{lb}:   -   (  0)"
                                           for lb, (m, n) in zip(labs, g.itertuples(index=False)))
              + (f"  below 0.5: {low}" if low else ""))
    lowb = pd.cut(d.P_F, [0, 0.3, 0.4, 0.5], right=False, labels=["below 0.3", "0.3-0.4", "0.4-0.5"])
    g = d.groupby(lowb, observed=False).cont_F.agg(["mean", "size"])
    print("    (read after the results) P_F below 0.5: " + "  ".join(
        f"{lb}: {100 * m:5.1f}% ({int(n):3d})" if n else f"{lb}:   -   (  0)"
        for lb, (m, n) in zip(g.index, g.itertuples(index=False))))
    x = d.sen1.to_numpy()
    print("  Carry-over (slope on the window-1 Sen slope): observed window-2 Sen slope %+.2f; predicted mean, "
          "fgta_wq model %+.2f, persistence only %+.2f, independence model %+.2f" % (
              np.polyfit(x, d.sen2, 1)[0], np.polyfit(x, d.P_F_mean_slope, 1)[0],
              np.polyfit(x, d.P_F0_mean_slope, 1)[0], np.polyfit(x, d.P_K_mean_slope, 1)[0]))


def score(out: Path, sites: Path):
    print(__doc__.split("Usage")[0].strip())
    D = table(out, sites)
    D.to_csv(HERE / "lawa" / "trend_continuation_stage2_rows.csv", index=False)
    tau = json.loads((out / "tau2.json").read_text())
    print("\nPrior variances tau^2 (log10 per year, squared): fgta_wq GLS model | independence model, and the "
          "median shrinkage weight w of each")
    for k, (a, b) in sorted(tau.items()):
        ds, ind = k.split("|")
        sel = (D.dataset == ds) & (D.indicator == ind)
        wF = a / (a + D.loc[sel, "gls_var"])
        print(f"  {ds} {ind:32s} {a:.2e} | {b:.2e}   w: {wF.median():.2f} | {D.loc[sel, 'w_K'].median():.2f}  "
              f"(n = {int(sel.sum())})")
    N = D[D.dataset == "nz"]
    dev = N[N.set == "dev"]
    S1 = pd.read_csv(HERE / "lawa" / "trend_continuation_rows.csv").set_index("record")
    j = dev.set_index("record").join(S1[["K_C", "Fraw_C", "sen2"]], rsuffix="_s1", how="outer")
    same = (np.isclose(j.K_C, j.K_C_s1) & np.isclose(j.F_C, j.Fraw_C) & np.isclose(j.sen2, j.sen2_s1)).sum()
    print(f"\nCheck against stage 1: {len(dev)} development records, {len(S1)} stage-1 records, {same} with the "
          "same Kendall C, fgta_wq C and window-2 Sen slope")
    report(N[N.set == "fresh"], "CONFIRMATORY: fresh New Zealand records (60-95 months in a window)",
           ["region", "site"], criteria=True)
    report(dev, "Development: the stage-1 New Zealand records", ["region", "site"])
    U = D[D.dataset == "us"]
    if len(U):
        report(U, "United States: the stage-1 record-pairs (intervals resample rivers)", ["region"])


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "prep":
        prep(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), int(sys.argv[5]) if len(sys.argv) > 5 else 4)
    elif cmd == "predict":
        predict(Path(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 4)
    else:
        score(Path(sys.argv[2]), Path(sys.argv[3]))
