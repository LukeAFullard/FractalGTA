"""Real placebos: GAMs and a structural model against fgta_wq (validation/nz/COMPETITORS_PROTOCOL.md).

Usage:
  python -I competitors.py prepare TRENDS.xlsx LAWA_CSV_DIR USGS_CACHE KENDALL_RUNS WORK
      writes WORK/data/chunk_NNN.csv (one fit per key: record, draw, c) and WORK/keys.csv
  Rscript --vanilla competitors_gam.R WORK/data/chunk_NNN.csv WORK/gam/chunk_NNN.csv     (G1, G2)
  python -I competitors.py gams WORK [workers]           runs the R script over all chunks
  python -I competitors.py py WORK KENDALL_RUNS [workers]  S1 and fgta_wq power fits
  python -I competitors.py score WORK KENDALL_RUNS       tables (stdout), rows CSV
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import json
import subprocess
import time as _time
import warnings
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import kendall_placebo as K  # noqa: E402
import lawa_trend_comparison as L  # noqa: E402

DRAWS = (0, 1)
CS = (0.0, 0.1, 0.2, 0.4)
CHUNK = 100                     # records per chunk


# ============================================================================ data
def versions(r, first, bank, gauges):
    """Yield (draw, c, frame) for one record: the placebo draw regenerated (must match the Kendall run)."""
    d = L.monthly(Path(r.file), int(r.TrendPeriod))
    period = int(r.TrendPeriod)
    y = np.log10(d.value.to_numpy())
    mon = d.time.dt.month.to_numpy()
    w0 = pd.Period(L.WINDOWS[period][0], "M")
    k = np.array([(p - w0).n for p in d.time.dt.to_period("M")])
    W = 12 * period
    doy = d.time.dt.dayofyear.to_numpy()
    dyear = d.time.dt.year.to_numpy() + (doy - 1) / 366
    cyear = dyear - (dyear.min() + dyear.max()) / 2
    years = int(d.time.dt.year.max() - d.time.dt.year.min() + 1)
    sy = float(np.std(y - pd.Series(y).groupby(mon).transform("mean").to_numpy(), ddof=1))
    for dr in DRAWS:
        rng = np.random.default_rng(zlib.crc32(f"kendall placebo {r.LAWASiteID} {r.Indicator} {period} {dr}".encode()))
        g = gauges[rng.integers(len(gauges))]
        s0 = int(rng.integers(0, len(K.SPAN) - W + 1))
        assert g == first["draws"][dr]["gauge"] and str(K.SPAN[s0]) == first["draws"][dr]["start"], "draw differs"
        seg = bank[g][s0:s0 + W]
        x = seg[k]
        z = (x - x.mean()) / x.std(ddof=1)
        for c in CS:
            yield dr, c, dict(y=y + c * sy * z, x=x, cyear=cyear, doy=doy, k=k, years=years, seg=seg, W=W)


def prepare(xlsx, csvdir, cache, kruns, work):
    (work / "data").mkdir(parents=True, exist_ok=True)
    T = L.rows(xlsx, csvdir)
    bank = K.placebo_bank(cache)
    gauges = sorted(bank)
    keys, buf, n_rec, chunk = [], [], 0, 0

    def flush():
        nonlocal buf, chunk
        if buf:
            pd.concat(buf).to_csv(work / "data" / f"chunk_{chunk:03d}.csv", index=False, float_format="%.10g")
            chunk += 1
            buf = []

    for i, r in T.iterrows():
        first = json.loads((kruns / f"{i:05d}.json").read_text())
        if "skip" in first:
            continue
        for dr, c, v in versions(r, first, bank, gauges):
            key = f"{i}_{dr}_{c}"
            buf.append(pd.DataFrame(dict(key=key, K=max(10, int(np.ceil(2 / 3 * v["years"]))), cyear=v["cyear"],
                                         doy=v["doy"], y=v["y"], x=v["x"])))
            keys.append(dict(key=key, i=i, draw=dr, c=c, site=r.LAWASiteID, indicator=r.Indicator,
                             period=int(r.TrendPeriod), n=len(v["y"]), seasonal=first["seasonal"],
                             ac12=first["draws"][dr]["ac12"]))
        n_rec += 1
        if n_rec % CHUNK == 0:
            flush()
    flush()
    pd.DataFrame(keys).to_csv(work / "keys.csv", index=False)
    print(f"records {n_rec}, fits per method {len(keys)}, chunks {chunk}")


# ============================================================================ G1, G2 (R)
def _gam_chunk(args):
    work, f = args
    out = work / "gam" / f.name
    if out.exists():
        return f.name
    tmp = out.with_suffix(".part")
    subprocess.run(["Rscript", "--vanilla", str(HERE / "competitors_gam.R"), str(f), str(tmp)], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    tmp.rename(out)
    return f.name


def gams(work, workers=4):
    (work / "gam").mkdir(exist_ok=True)
    files = sorted((work / "data").glob("chunk_*.csv"))
    with ProcessPoolExecutor(workers) as ex:
        for n, name in enumerate(ex.map(_gam_chunk, [(work, f) for f in files])):
            print(n, name, flush=True)


# ============================================================================ S1, fgta_wq power
def _py_record(args):
    work, kruns, i, file, period, site, ind, cache = args
    fo = work / "py" / f"{i:05d}.json"
    if fo.exists():
        return fo.name
    warnings.simplefilter("ignore")
    import fgta_wq as fw
    from fgta_wq.design import harmonics, trend_column
    from statsmodels.tsa.statespace.structural import UnobservedComponents
    first = json.loads((kruns / f"{i:05d}.json").read_text())
    bank = K.placebo_bank(Path(cache))
    r = pd.Series(dict(file=file, TrendPeriod=period, LAWASiteID=site, Indicator=ind))
    d = L.monthly(Path(file), period)
    t = ((d.time.dt.normalize() - L.EPOCH).dt.days).to_numpy()
    X0n = np.column_stack([np.ones(len(t)), harmonics(t, 2)])
    X0t = np.column_stack([X0n, trend_column(t)])
    res = []
    for dr, c, v in versions(r, first, bank, sorted(bank)):
        row = dict(key=f"{i}_{dr}_{c}")
        # S1: basic structural model on the monthly grid of the window, missing months as gaps
        grid = np.full(v["W"], np.nan)
        grid[v["k"]] = v["y"]
        t0 = _time.time()
        try:
            m = UnobservedComponents(grid, level="lltrend", seasonal=12, exog=v["seg"])
            f = m.fit(disp=False)
            pv = np.asarray(f.pvalues)[list(m.param_names).index("beta.x1")]
            row.update(s1_p=float(pv) if np.isfinite(pv) else None,
                       s1_converged=bool(f.mle_retvals.get("converged", False)))
        except Exception as e:  # noqa: BLE001
            row.update(s1_p=None, s1_converged=False, s1_error=type(e).__name__)
        row["s1_seconds"] = _time.time() - t0
        # fgta_wq power (c = 0 is taken from the Kendall placebo run)
        if c > 0:
            seed = zlib.crc32(f"competitors fgta {site} {ind} {period} {dr} {c}".encode())
            row["fgta_p"] = float(fw.signal_test(t, v["y"], X0n, v["x"], B=K.B, rng=seed).p_boot)
            row["fgta_trend_p"] = float(fw.signal_test(t, v["y"], X0t, v["x"], B=K.B, rng=seed + 1).p_boot)
        else:
            row["fgta_p"] = first["draws"][dr]["fgta_p"]
            row["fgta_trend_p"] = first["draws"][dr]["fgta_trend_p"]
        res.append(row)
    fo.write_text(json.dumps(res))
    return fo.name


def py(work, kruns, cache, xlsx, csvdir, workers=4):
    (work / "py").mkdir(exist_ok=True)
    T = L.rows(xlsx, csvdir)
    keys = pd.read_csv(work / "keys.csv")
    ids = sorted(keys.i.unique())
    jobs = [(work, kruns, i, str(T.loc[i, "file"]), int(T.loc[i, "TrendPeriod"]), T.loc[i, "LAWASiteID"],
             T.loc[i, "Indicator"], str(cache)) for i in ids]
    with ProcessPoolExecutor(workers) as ex:
        for n, name in enumerate(ex.map(_py_record, jobs, chunksize=2)):
            if n % 100 == 0:
                print(n, name, flush=True)


# ============================================================================ scoring
METHODS = {"G1 GAM, baytrends settings": "g1_p", "G2 GAM, AR(1) errors": "g2_p",
           "S1 structural model": "s1_p", "fgta_wq, no trend term": "fgta_p", "fgta_wq, trend term": "fgta_trend_p"}
FAIL = {"g1_p": "g1_ok", "g2_p": "g2_ok", "s1_p": "s1_converged"}


def score(work):
    print(__doc__.split("Usage")[0].strip())
    keys = pd.read_csv(work / "keys.csv")
    gam = pd.concat([pd.read_csv(f) for f in sorted((work / "gam").glob("chunk_*.csv"))])
    pyr = pd.DataFrame([x for f in sorted((work / "py").glob("*.json")) for x in json.loads(f.read_text())])
    D = keys.merge(gam, on="key", how="left").merge(pyr, on="key", how="left")
    assert len(D) == len(keys) and D.fgta_p.notna().all(), "runs incomplete"
    for col, ok in FAIL.items():
        D[ok] = D[ok].fillna(False).astype(bool) & D[col].notna()
    D["fgta_ok"] = True
    D.to_csv(HERE / "lawa" / "competitors_rows.csv", index=False)
    N = D[D.c == 0]
    print(f"\nRecords {N.i.nunique()} at {N.site.nunique()} sites; placebo tests per method {len(N)} (draws 0 and 1)")
    print("\nFailures (did not fit or did not converge), placebo tests:")
    for name, col in METHODS.items():
        ok = FAIL.get(col)
        if ok:
            print(f"  {name:28s} {int((~N[ok]).sum())} of {len(N)}")
    print("Median seconds per fit: G1 %.2f, G2 %.2f, S1 %.2f" % (D.g1_seconds.median(), D.g2_seconds.median(),
                                                                D.s1_seconds.median()))

    def rate(d, col, ok, count_fail, a=0.05, n=2000):
        sig = (d[col] < a) & d[ok] if count_fail else (d[col] < a)
        keep = d.index if count_fail else d.index[d[ok]]
        s = sig.loc[keep]
        groups = [g.to_numpy() for _, g in s.groupby(d.loc[keep, "site"])]
        rng = np.random.default_rng(1)
        bs = [np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))]).mean() for _ in range(n)]
        return 100 * s.mean(), 100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5)

    def cats(p):
        C = 1 - p / 2
        return 100 * np.mean(C > 0.90), 100 * np.mean((C > 0.67) & (C <= 0.90)), 100 * np.mean(C <= 0.67)

    for lab, d in (("all", N), ("10 years", N[N.period == 10]), ("20 years", N[N.period == 20])):
        print(f"\n=== Size, {lab}: {len(d)} placebo tests. False positives at alpha = 0.05 (95% interval, sites "
              "resampled), failures left out | failures counted as not significant; LAWA categories (expected 20/46/34)")
        for name, col in METHODS.items():
            ok = FAIL.get(col, "fgta_ok")
            r, lo, hi = rate(d, col, ok, False)
            r2, _, _ = rate(d, col, ok, True)
            v, li, ind = cats(d.loc[d[ok], col].to_numpy())
            print(f"  {name:28s} {r:5.1f}% [{lo:.1f}, {hi:.1f}] | {r2:5.1f}%   very likely {v:4.1f}%, likely {li:4.1f}%, "
                  f"indeterminate {ind:4.1f}%")
    N = N.assign(smooth=pd.qcut(N.ac12, 3, labels=["least smooth", "middle", "smoothest"]))
    print("\nSize by placebo smoothness (failures left out)")
    for s, d in N.groupby("smooth", observed=True):
        print(f"  {s:13s}: " + ", ".join(f"{name.split(' ')[0] if name[0] in 'GS' else name} "
                                         f"{100 * np.mean(d.loc[d[FAIL.get(col, 'fgta_ok')], col] < 0.05):.1f}%"
                                         for name, col in METHODS.items()))
    print("\nSize by indicator (%, failures left out)")
    print(pd.DataFrame({name: N.groupby("indicator").apply(lambda d, c=col: 100 * np.mean(
        d.loc[d[FAIL.get(c, 'fgta_ok')], c] < 0.05)) for name, col in METHODS.items()}).round(1).to_string())

    crit = {col: np.nanpercentile(N.loc[N[FAIL.get(col, "fgta_ok")], col], 5) for col in METHODS.values()}
    print("\n=== Power: share significant with a relation of c x (record SD) per placebo SD added. "
          "Raw (alpha = 0.05) | size-adjusted (p below the method's 5th percentile under the placebo)")
    for lab, sel in (("all", D.period > 0), ("10 years", D.period == 10), ("20 years", D.period == 20)):
        print(f"  -- {lab}")
        for name, col in METHODS.items():
            ok = FAIL.get(col, "fgta_ok")
            cells = []
            for c in CS[1:]:
                d = D[sel & (D.c == c) & D[ok]]
                cells.append(f"c={c}: {100 * np.mean(d[col] < 0.05):5.1f} | {100 * np.mean(d[col] < crit[col]):5.1f}")
            print(f"  {name:28s} " + "   ".join(cells))
    D = D.merge(N[["key", "smooth"]], on="key", how="left")
    D["smooth"] = D.groupby(["i", "draw"]).smooth.transform("first")
    print("\nSize-adjusted power by placebo smoothness, c = 0.2")
    for s, d in D[D.c == 0.2].groupby("smooth", observed=True):
        print(f"  {s:13s}: " + ", ".join(f"{name.split(' ')[0] if name[0] in 'GS' else name} "
                                         f"{100 * np.mean(d.loc[d[FAIL.get(col, 'fgta_ok')], col] < crit[col]):.1f}%"
                                         for name, col in METHODS.items()))

    print("\nCriteria")
    best = {c: max(100 * np.mean(D[(D.c == c)][col] < crit[col]) for col in ("fgta_p", "fgta_trend_p")) for c in CS[1:]}
    for name, col in list(METHODS.items())[:3]:
        ok = FAIL[col]
        r, lo, hi = rate(N, col, ok, False)
        h4 = 2.5 <= r <= 7.5 and lo <= 5 <= hi
        pw = {c: 100 * np.mean(D[(D.c == c) & D[ok]][col] < crit[col]) for c in CS[1:]}
        h5 = h4 and all(pw[c] >= best[c] - 2 for c in CS[1:])
        print(f"  {name:28s} H4 size {r:.1f}% [{lo:.1f}, {hi:.1f}] -> {'calibrated' if h4 else 'not calibrated'}; "
              f"H5 -> {'matches fgta_wq' if h5 else 'does not match'} (size-adjusted power "
              + ", ".join(f"{pw[c]:.1f} vs {best[c]:.1f}" for c in CS[1:]) + ")")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "prepare":
        prepare(*(Path(a) for a in sys.argv[2:7]))
    elif cmd == "gams":
        gams(Path(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 4)
    elif cmd == "py":
        py(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5]), Path(sys.argv[6]),
           int(sys.argv[7]) if len(sys.argv) > 7 else 4)
    else:
        score(Path(sys.argv[2]))
