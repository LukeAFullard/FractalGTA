"""Do trends found in one decade continue into the next? (validation/nz/TREND_CONTINUATION_PROTOCOL.md)

Each record is cut into windows of ten water years. In each window the Kendall test with LWP-TRENDS rules (K) and
fgta_wq's site_report (F) are run on monthly values. A window-1 trend "continues" if the window-2 Sen slope has the
same sign as its window-1 direction.

Usage
    python -I trend_continuation.py nz CSVDIR OUT [workers]          New Zealand: LAWA monitoring CSVs
    python -I trend_continuation.py usgs CACHE OUT [workers]         United States: USGS cache (validation/usgs)
    python -I trend_continuation.py score OUT SITES > lawa/trend_continuation_output.txt
        (SITES: the LAWA sites.csv of the download, for each site's region)

Correction after the first scoring, disclosed: the protocol resamples whole council areas because records in one
region share weather. The first scoring took the cluster from the file-name prefix, but two prefixes are not
councils: "nrwqn" (NIWA's national network, 102 records across 9 regions) and "LAWA". Clusters are now the regions
of sites.csv (9 North Island regions); the prefix intervals of the first scoring are still printed.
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "usgs"))

import kendall_placebo as K  # noqa: E402
import lawa_trend_comparison as L  # noqa: E402

B = 499
MIN_MONTHS = 96
EPOCH = pd.Timestamp("1970-01-01")
NZ_WINDOWS = {1: ("2005-07-01", "2015-06-30"), 2: ("2015-07-01", "2025-06-30")}
US_WINDOWS = {1: ("1995-10-01", "2005-09-30"), 2: ("2005-10-01", "2015-09-30"), 3: ("2015-10-01", "2025-09-30")}
INDICATORS = {v: k for k, v in L.INDICATORS.items()}          # file suffix -> LAWA indicator


# ============================================================================ data
def monthly(d: pd.DataFrame, a: str, b: str) -> pd.DataFrame | None:
    """One value per calendar month in [a, b] (the sample nearest the middle of the month, as lawa_trend_comparison);
    None if any sample in the window is censored."""
    d = d[(d.time >= a) & (d.time < pd.Timestamp(b) + pd.Timedelta(days=1))]
    if d.censored.any():
        return None
    d = d[d.value > 0].copy()
    m = d.time.dt.to_period("M")
    mid = m.dt.start_time + pd.to_timedelta((m.dt.days_in_month + 1) / 2 - 1, unit="D") + pd.Timedelta(hours=12)
    d["dist"] = (d.time - mid).abs()
    d["month"] = m
    return d.sort_values(["month", "dist", "time"]).drop_duplicates("month").sort_values("time").reset_index(drop=True)


def nz_raw(f: Path) -> pd.DataFrame | None:
    d = pd.read_csv(f)
    if "time" not in d or "value" not in d:
        return None
    d["time"] = pd.to_datetime(d.time, errors="coerce")
    d["value"] = pd.to_numeric(d.value, errors="coerce")
    d = d.dropna(subset=["time", "value"])
    c = d.censor if "censor" in d else pd.Series("", index=d.index)
    d["censored"] = c.fillna("").astype(str).str.strip() != ""
    return d[["time", "value", "censored"]]


# ============================================================================ one window
def analyse(d: pd.DataFrame, log10: bool, seed: int, flow=None) -> dict:
    """K and F on one window of monthly values."""
    import fgta_wq as fw
    t = ((d.time.dt.normalize() - EPOCH).dt.days).to_numpy().astype(float)
    v = d.value.to_numpy(float)
    y = np.log10(v) if log10 else v
    mon = d.time.dt.month.to_numpy()
    yr = t / 365.25
    seas = K.is_seasonal(y, mon)
    p, S = K.kendall_p(y, yr, mon if seas else None)
    sen = fw.sen_slope(yr, y, mon) if seas else fw.sen_slope(yr, y)
    out = dict(n=int(len(d)), seasonal=bool(seas), K_S=S, K_p=p, sen=float(sen))
    kw = dict(log10=log10, B=B, steps=False, flow_normalised=False, memory=False, washout=False, rng=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rep = fw.site_report(t, y, *(flow or ()), **kw)
    for k, r in rep.trends.items():
        out[f"F_{k}_est"] = float(r.estimate)
        out[f"F_{k}_C"] = float(r.p_direction)
        out[f"F_{k}_p"] = float(r.p_boot)
    out["errors"] = "; ".join(f"{k}: {e}" for k, e in rep.errors.items())
    return out


# ============================================================================ New Zealand
def nz_one(args):
    f, out = args
    fo = out / (Path(f).stem + ".json")
    if fo.exists():
        return
    site, suffix = Path(f).stem.split("__")
    res = dict(dataset="nz", record=Path(f).stem, site=site, cluster=site.split("-")[0],
               indicator=INDICATORS[suffix], windows={})
    d = nz_raw(Path(f))
    ms = {w: (None if d is None else monthly(d, *NZ_WINDOWS[w])) for w in NZ_WINDOWS}
    if any(m is None or len(m) < MIN_MONTHS for m in ms.values()):
        res["skip"] = True
    else:
        for w, m in ms.items():
            seed = zlib.crc32(f"continuation nz {res['record']} {w}".encode())
            res["windows"][w] = analyse(m, True, seed)
    fo.write_text(json.dumps(res))


def nz(csvdir: Path, out: Path, workers: int = 4):
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(str(f) for f in csvdir.glob("*.csv") if f.stem.split("__")[-1] in INDICATORS)
    print(f"{len(files)} files for the nine indicators", flush=True)
    with ProcessPoolExecutor(workers) as ex:
        for n, _ in enumerate(ex.map(nz_one, [(f, out) for f in files], chunksize=4)):
            if n % 200 == 0:
                print(n, flush=True)


# ============================================================================ United States
def us_one(args):
    w_site, q_site, lab, sp, cache, out = args
    fo = out / f"us_{lab}_{sp}.json"
    if fo.exists():
        return
    import usgs_data as ud
    pcode, use_log = ud.SPECIES[sp]
    res = dict(dataset="us", record=f"{lab}_{sp}", site=lab, cluster=lab, indicator=sp, windows={})
    raw = ud.fetch_samples(w_site, pcode, ud.WQ0, ud.WQ1, Path(cache)) if \
        list(Path(cache).glob(f"wq_{w_site}_{pcode}_*")) else []
    if len(raw) == 0:
        res["skip"] = True
        fo.write_text(json.dumps(res))
        return
    g, _, _ = ud.tidy_samples(raw)
    d = pd.DataFrame(dict(time=pd.to_datetime(g.date), value=g.value.astype(float), censored=g.censored.astype(bool)))
    qd = ud.fetch_daily_q(q_site, ud.Q0, ud.WQ1, Path(cache))
    qday = ((pd.to_datetime(qd.date) - EPOCH).dt.days).to_numpy()
    q = qd.q.to_numpy(float)
    for w, (a, b) in US_WINDOWS.items():
        m = monthly(d, a, b)
        if m is None or len(m) < MIN_MONTHS:
            continue
        seed = zlib.crc32(f"continuation us {res['record']} {w}".encode())
        res["windows"][w] = analyse(m, use_log, seed, flow=(qday, q))
    fo.write_text(json.dumps(res))


def us(cache: Path, out: Path, workers: int = 4):
    import usgs_data as ud
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(w, q, lab, sp, str(cache), out) for w, q, lab in ud.SITES + ud.HOLDOUT_SITES for sp in ud.SPECIES]
    with ProcessPoolExecutor(workers) as ex:
        list(ex.map(us_one, jobs))


# ============================================================================ scoring
CATS = ("very likely", "likely", "indeterminate")


def cat(C):
    return np.where(C > 0.90, "very likely", np.where(C > 0.67, "likely", "indeterminate"))


def pairs(out: Path, dataset: str, min_months=MIN_MONTHS) -> pd.DataFrame:
    rows = []
    for f in sorted(out.glob("*.json")):
        r = json.loads(f.read_text())
        if r["dataset"] != dataset or r.get("skip"):
            continue
        W = {int(k): v for k, v in r["windows"].items()}
        for w1 in sorted(W):
            if w1 + 1 not in W:
                continue
            a, b = W[w1], W[w1 + 1]
            if min(a["n"], b["n"]) < min_months:
                continue
            row = dict(record=r["record"], site=r["site"], cluster=r["cluster"], indicator=r["indicator"],
                       pair=f"{w1}->{w1 + 1}", n1=a["n"], n2=b["n"], sen1=a["sen"], sen2=b["sen"],
                       K_dir=np.sign(a["K_S"]), K_C=1 - a["K_p"] / 2, K_p2=b["K_p"], K_dir2=np.sign(b["K_S"]))
            for m in ("raw", "flow", "sponge"):
                if f"F_{m}_est" in a:
                    row.update({f"F{m}_dir": np.sign(a[f"F_{m}_est"]), f"F{m}_C": a[f"F_{m}_C"],
                                f"F{m}_est2": b[f"F_{m}_est"], f"F{m}_C2": b[f"F_{m}_C"]})
            rows.append(row)
    D = pd.DataFrame(rows)
    D.loc[D.K_dir == 0, "K_C"] = 0.5
    return D


def method_cols(D):
    m = {"K  Kendall, LWP rules": ("K_dir", "K_C")}
    names = {"raw": "F  fgta_wq, as measured", "flow": "F  fgta_wq, flow-adjusted",
             "sponge": "F  fgta_wq, flow + storage"}
    for k, lab in names.items():
        if f"F{k}_dir" in D:
            m[lab] = (f"F{k}_dir", f"F{k}_C")
    return m


def stats(D, dcol, ccol, outcome, k_match):
    """Per method: continuation by category, the gap among very likely, Brier, matched-selection rate."""
    d = D[(D[dcol] != 0) & (D[outcome] != 0)]
    cont = (np.sign(d[outcome]) == d[dcol]).to_numpy(float)
    C = d[ccol].to_numpy()
    c = cat(C)
    res = {"n": len(d)}
    for k in CATS:
        s = c == k
        res[f"n {k}"] = int(s.sum())
        res[f"cont {k}"] = cont[s].mean() if s.any() else np.nan
    vl = c == "very likely"
    res["meanC vl"] = C[vl].mean() if vl.any() else np.nan
    res["gap"] = res["meanC vl"] - res["cont very likely"]
    res["overall"] = cont.mean()
    res["brier"] = np.mean((C - cont) ** 2)
    top = np.argsort(-C, kind="stable")[:k_match]
    res["matched"] = cont[top].mean() if k_match else np.nan
    return res


def boot(D, cluster, fn, n=2000, seed=1):
    groups = {g: idx for g, idx in D.groupby(cluster).indices.items()}
    keys = list(groups)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        pick = rng.integers(0, len(keys), len(keys))
        idx = np.concatenate([groups[keys[j]] for j in pick])
        out.append(fn(D.iloc[idx]))
    return np.array(out)


def report(D, outcome, label, clusters, criteria=False):
    M = method_cols(D)
    base = D[(D.K_dir != 0) & (D[outcome] != 0)]
    f0 = [v for k, v in M.items() if k.startswith("F")][0]
    k_match = int((cat(base[f0[1]]) == "very likely").sum())
    print(f"\n=== {label}: {len(D)} record-pairs at {D.site.nunique()} sites; outcome {outcome}; "
          f"{int((D[outcome] == 0).sum())} left out with a window-2 slope of exactly zero")
    S = {name: stats(D, dc, cc, outcome, k_match) for name, (dc, cc) in M.items()}
    print(f"  {'method':28s} {'very likely':>16s} {'likely':>16s} {'indeterminate':>16s}  mean C (v.l.)   gap   "
          f"Brier  matched (k={k_match})")
    for name, s in S.items():
        cells = "".join(f"{100 * s['cont ' + k]:6.1f}% (n={s['n ' + k]:4d})" for k in CATS)
        print(f"  {name:28s} {cells}   {s['meanC vl']:.3f}   {100 * s['gap']:5.1f}  {s['brier']:.3f}  "
              f"{100 * s['matched']:5.1f}%")
    print(f"  overall continuation (all records with a direction): {100 * S[list(S)[0]]['overall']:.1f}%")
    kname = list(M)[0]
    fnames = [k for k in M if k.startswith("F")]

    def diffs(d):
        a = stats(d, *M[kname], outcome, k_match)
        v = [a["gap"]]
        for fn in fnames:
            b = stats(d, *M[fn], outcome, k_match)
            v += [b["gap"], b["cont very likely"] - a["cont very likely"], b["brier"] - a["brier"],
                  b["matched"] - a["matched"]]
        return v
    est = diffs(D)
    names = ["K gap (mean C - continuation, very likely)"]
    for fn in fnames:
        sh = fn.split("fgta_wq, ")[1]
        names += [f"F ({sh}) gap", f"F ({sh}) - K: continuation, very likely", f"F ({sh}) - K: Brier score",
                  f"F ({sh}) - K: matched selection"]
    ints = {}
    for cl in clusters:
        bs = boot(D, cl, diffs)
        ints[cl] = np.nanpercentile(bs, [2.5, 97.5], axis=0)
    for j, nm in enumerate(names):
        scale = 1 if "Brier" in nm else 100
        cells = "; ".join(f"{cl} [{scale * ints[cl][0, j]:.3g}, {scale * ints[cl][1, j]:.3g}]" for cl in clusters)
        print(f"  {nm:52s} {scale * est[j]:7.3g}   95%: {cells}")
    if criteria:
        lo, hi = ints[clusters[0]]
        h1 = lo[0] > 0
        h2 = est[2] > 0 and lo[2] > 0
        h3 = est[3] < 0 and hi[3] < 0          # F (first model) vs K: index 2 = continuation, 3 = Brier
        print("\n  Criteria (intervals resampling regions):")
        print(f"  H1 Kendall confidence overstates continuation: {'holds' if h1 else 'does not hold'}")
        print(f"  H2 fgta_wq's very likely trends continue more often: {'holds' if h2 else 'does not hold'}")
        print(f"  H3 fgta_wq's confidence is the better guide (Brier): {'holds' if h3 else 'does not hold'}")
    return S


def carry_over(D):
    print("\n  Carry-over (M5): slope of window-2 Sen slope on window-1 Sen slope, by indicator (1 = continues, "
          "0 = no carry-over)")
    for ind, d in D.groupby("indicator"):
        x, y = d.sen1.to_numpy(), d.sen2.to_numpy()
        b = np.polyfit(x, y, 1)[0] if len(d) > 2 and np.std(x) > 0 else np.nan
        r = pd.Series(x).corr(pd.Series(y), method="spearman")
        print(f"    {ind:32s} n={len(d):4d}  slope {b:+.2f}  rank correlation {r:+.2f}")
    x, y = D.sen1.to_numpy(), D.sen2.to_numpy()
    print(f"    {'all':32s} n={len(D):4d}  slope {np.polyfit(x, y, 1)[0]:+.2f}  rank correlation "
          f"{pd.Series(x).corr(pd.Series(y), method='spearman'):+.2f}")


def transitions(D, dcol, ccol, c2col, label):
    """Window-1 category (signed by direction) against the window-2 category of the same method."""
    def signed(direction, C):
        c = cat(C)
        lab = np.where(c == "indeterminate", "indeterminate",
                       np.where(direction > 0, c + " up", c + " down"))
        return lab
    w1 = signed(D[dcol].to_numpy(), D[ccol].to_numpy())
    if c2col == "K":
        C2 = 1 - D["K_p2"].to_numpy() / 2
        d2 = D["K_dir2"].to_numpy()
        C2 = np.where(d2 == 0, 0.5, C2)
    else:
        C2 = D[c2col].to_numpy()
        d2 = np.sign(D[c2col.replace("_C2", "_est2")].to_numpy())
    w2 = signed(d2, C2)
    order = ["very likely up", "likely up", "indeterminate", "likely down", "very likely down"]
    T = pd.crosstab(pd.Categorical(w1, order), pd.Categorical(w2, order), dropna=False)
    T.index.name, T.columns.name = f"{label}: window 1", "window 2"
    print("\n" + T.to_string())


def score(out: Path, sites: Path):
    print(__doc__.split("Usage")[0].strip())
    S = pd.read_csv(sites, dtype=str).drop_duplicates("LAWASiteID").set_index("LAWASiteID").Region

    def nzpairs(min_months=MIN_MONTHS):
        D = pairs(out, "nz", min_months)
        D["prefix"] = D.cluster
        D["cluster"] = D.site.map(S)
        assert D.cluster.notna().all(), "site without a region"
        return D
    N = nzpairs()
    N.to_csv(HERE / "lawa" / "trend_continuation_rows.csv", index=False)
    print(f"\nNew Zealand: {len(N)} records used (>= {MIN_MONTHS} months in each window, no non-detects); "
          f"median months {int(N.n1.median())} / {int(N.n2.median())}; {N.cluster.nunique()} regions")
    print("Window-1 trends rated very likely: K %d (%.0f%%), F %d (%.0f%%)" % (
        (cat(N.K_C) == "very likely").sum(), 100 * np.mean(cat(N.K_C) == "very likely"),
        (cat(N.Fraw_C) == "very likely").sum(), 100 * np.mean(cat(N.Fraw_C) == "very likely")))
    report(N, "sen2", "PRIMARY: New Zealand, outcome = window-2 Sen slope", ["cluster", "prefix", "site"], criteria=True)
    carry_over(N)
    print("\n--- Secondary analyses")
    report(N, "Fraw_est2", "New Zealand, outcome = window-2 fgta_wq estimate", ["cluster", "prefix", "site"])
    report(nzpairs(108), "sen2", "New Zealand, >= 108 months in each window", ["cluster", "prefix", "site"])
    print("\nBy indicator (outcome = window-2 Sen slope): continuation among very likely trends, and the gap")
    for ind, d in N.groupby("indicator"):
        S = {nm: stats(d, dc, cc, "sen2", 0) for nm, (dc, cc) in method_cols(d).items()}
        print(f"  {ind:32s} " + "   ".join(
            f"{nm.split()[0]}: {100 * s['cont very likely']:5.1f}% of {s['n very likely']:3d}, gap "
            f"{100 * s['gap']:5.1f}" for nm, s in S.items()))
    transitions(N, "K_dir", "K_C", "K", "K")
    transitions(N, "Fraw_dir", "Fraw_C", "Fraw_C2", "F as measured")

    U = pairs(out, "us")
    if len(U):
        U.to_csv(HERE.parent / "usgs" / "trend_continuation_rows.csv", index=False)
        print(f"\nUnited States: {len(U)} record-pairs ({', '.join(f'{k}: {v}' for k, v in U.pair.value_counts().sort_index().items())}; "
              "pairs 1->2 = 1995-2005 -> 2005-2015, 2->3 = 2005-2015 -> 2015-2025) at "
              f"{U.site.nunique()} rivers")
        report(U, "sen2", "United States, outcome = window-2 Sen slope (intervals resample rivers)", ["cluster"])
        for p, d in U.groupby("pair"):
            report(d, "sen2", f"United States, pair {p}", ["cluster"])
        carry_over(U)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "nz":
        nz(Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 4)
    elif cmd == "usgs":
        us(Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 4)
    else:
        score(Path(sys.argv[2]), Path(sys.argv[3]))
