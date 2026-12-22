"""Real placebos for Kendall tests and fgta_wq on New Zealand records (validation/nz/KENDALL_PLACEBO_PROTOCOL.md).

Every record of the LAWA trend comparison without censored values is tested against 4 segments of real US river
discharge (monthly mean log10 Q), with the Kendall test of LWP-TRENDS (seasonal if Kruskal-Wallis says so) and with
fgta_wq's signal_test (with and without a trend term).

Usage:
  python -I kendall_placebo.py check TRENDS.xlsx LAWA_CSV_DIR                 Kendall vs MannKS with x = time
  python -I kendall_placebo.py run TRENDS.xlsx LAWA_CSV_DIR USGS_CACHE OUT [workers]
  python -I kendall_placebo.py score OUT                                       tables (stdout), rows CSV
"""
from __future__ import annotations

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
from scipy.stats import kruskal, norm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lawa_trend_comparison as L  # noqa: E402

DRAWS = 4
B = 199
SPAN = pd.period_range("1990-01", "2024-12", freq="M")


# ============================================================================ placebos
_BANK: dict = {}


def placebo_bank(cache: Path) -> dict:
    """gauge -> monthly mean log10 Q on SPAN, for gauges with >= 25 days in every month (cached per process)."""
    if str(cache) in _BANK:
        return _BANK[str(cache)]
    out = _BANK.setdefault(str(cache), {})
    for f in sorted(cache.glob("dv_*_1985-01-01_2025-12-31.csv.gz")):
        q = pd.read_csv(f)
        q["date"] = pd.to_datetime(q.date)
        q = q[q.q > 0]
        g = q.groupby(q.date.dt.to_period("M")).q
        n, m = g.count().reindex(SPAN, fill_value=0), np.log10(q.q).groupby(q.date.dt.to_period("M")).mean().reindex(SPAN)
        if (n >= 25).all():
            out[f.name.split("_")[1]] = m.to_numpy(float)
    return out


def anomaly_ac12(x: np.ndarray, months: np.ndarray) -> float:
    """Lag-12 autocorrelation of the monthly anomalies (deseasonalised by calendar month)."""
    a = x - pd.Series(x).groupby(months).transform("mean").to_numpy()
    return float(np.corrcoef(a[:-12], a[12:])[0, 1])


# ============================================================================ Kendall (LWP rules)
def _var_s(y):
    n = len(y)
    _, t = np.unique(y, return_counts=True)
    return (n * (n - 1) * (2 * n + 5) - np.sum(t * (t - 1) * (2 * t + 5))) / 18.0


def kendall_p(y, x, seasons):
    """Two-sided p of the (seasonal) Kendall test of y against x, as MannKS / LWP-TRENDS: S and Var(S) summed over
    seasons (None: one season), ties correction for y, continuity correction. Also returns S."""
    groups = [np.arange(len(y))] if seasons is None else [np.flatnonzero(seasons == s) for s in np.unique(seasons)]
    S = V = 0.0
    for g in groups:
        if g.size < 2:
            continue
        i, j = np.triu_indices(g.size, 1)
        S += np.sum(np.sign(x[g][j] - x[g][i]) * np.sign(y[g][j] - y[g][i]))
        V += _var_s(y[g])
    if V <= 0:
        return 1.0, S
    z = (S - np.sign(S)) / np.sqrt(V) if S != 0 else 0.0
    return float(2 * norm.sf(abs(z))), float(S)


def is_seasonal(y, months):
    groups = [y[months == m] for m in np.unique(months) if (months == m).sum() > 0]
    if len(groups) < 2:
        return False
    try:
        return bool(kruskal(*groups).pvalue < 0.05)
    except ValueError:
        return False


# ============================================================================ the tests
def one(args):
    out, i, site, ind, period, f, cache = args
    fo = out / f"{i:05d}.json"
    if fo.exists():
        return fo.name
    warnings.simplefilter("ignore")
    import fgta_wq as fw
    from fgta_wq.design import harmonics, trend_column
    d = L.monthly(Path(f), period)
    res = dict(i=i, site=site, indicator=ind, period=period, n=int(len(d)))
    if (d.censor != "").any() or len(d) < 24:
        res["skip"] = "censored" if (d.censor != "").any() else "short"
        fo.write_text(json.dumps(res))
        return fo.name
    bank = placebo_bank(Path(cache))
    gauges = sorted(bank)
    t = ((d.time.dt.normalize() - L.EPOCH).dt.days).to_numpy()
    y = np.log10(d.value.to_numpy())
    mon = d.time.dt.month.to_numpy()
    w0 = pd.Period(L.WINDOWS[period][0], "M")
    k = np.array([(p - w0).n for p in d.time.dt.to_period("M")])           # month index in the window
    W = 12 * period
    seas = is_seasonal(y, mon)
    X0n = np.column_stack([np.ones(len(t)), harmonics(t, 2)])
    X0t = np.column_stack([X0n, trend_column(t)])
    res["seasonal"] = seas
    res["draws"] = []
    for dr in range(DRAWS):
        rng = np.random.default_rng(zlib.crc32(f"kendall placebo {site} {ind} {period} {dr}".encode()))
        g = gauges[rng.integers(len(gauges))]
        s0 = int(rng.integers(0, len(SPAN) - W + 1))
        seg = bank[g][s0:s0 + W]
        x = seg[k]
        ac = anomaly_ac12(seg, np.arange(W) % 12)
        pk, S = kendall_p(y, x, mon if seas else None)
        seed = zlib.crc32(f"kendall placebo fgta {site} {ind} {period} {dr}".encode())
        rn = fw.signal_test(t, y, X0n, x, B=B, rng=seed)
        rt = fw.signal_test(t, y, X0t, x, B=B, rng=seed + 1)
        res["draws"].append(dict(gauge=g, start=str(SPAN[s0]), ac12=ac, kendall_p=pk, kendall_S=S,
                                 fgta_p=float(rn.p_boot), fgta_trend_p=float(rt.p_boot),
                                 beta=float(rn.fit_h1.beta)))
    fo.write_text(json.dumps(res))
    return fo.name


def run(xlsx, csvdir, cache, out, workers=4):
    out.mkdir(parents=True, exist_ok=True)
    T = L.rows(xlsx, csvdir)
    print(f"rows: {len(T)}; placebo gauges: {len(placebo_bank(cache))}", flush=True)
    jobs = [(out, i, r.LAWASiteID, r.Indicator, int(r.TrendPeriod), str(r.file), str(cache)) for i, r in T.iterrows()]
    with ProcessPoolExecutor(workers) as ex:
        for n, name in enumerate(ex.map(one, jobs, chunksize=4)):
            if n % 200 == 0:
                print(n, name, flush=True)


def check(xlsx, csvdir, n=300):
    """With x = time the Kendall test must reproduce MannKS (protocol: within 1e-8)."""
    warnings.simplefilter("ignore")
    import MannKS as mk
    T = L.rows(xlsx, csvdir).sample(n, random_state=1)
    worst, used = 0.0, 0
    for r in T.itertuples():
        d = L.monthly(Path(r.file), int(r.TrendPeriod))
        if (d.censor != "").any() or len(d) < 24:
            continue
        y = np.log10(d.value.to_numpy())
        mon = d.time.dt.month.to_numpy()
        seas = is_seasonal(y, mon)
        x = ((d.time - L.EPOCH).dt.total_seconds()).to_numpy()
        p, _ = kendall_p(y, x, mon if seas else None)
        ref = (mk.seasonal_trend_test(y, d.time.to_numpy()) if seas else mk.trend_test(y, d.time.to_numpy())).p
        worst = max(worst, abs(p - float(ref)))
        used += 1
    print(f"Kendall vs MannKS with x = time: {used} records, largest |p difference| = {worst:.2e} -> "
          f"{'PASS' if worst <= 1e-8 else 'FAIL'}")


# ============================================================================ scoring
def score(out: Path):
    print(__doc__.split("Usage")[0].strip())
    R = [json.loads(f.read_text()) for f in sorted(out.glob("*.json"))]
    used = [r for r in R if "skip" not in r]
    print(f"\nRows: {len(R)}; used (no censored values): {len(used)}; skipped: "
          + ", ".join(f"{k} {v}" for k, v in pd.Series([r['skip'] for r in R if 'skip' in r]).value_counts().items()))
    D = pd.DataFrame([dict(site=r["site"], indicator=r["indicator"], period=r["period"], seasonal=r["seasonal"], **x)
                      for r in used for x in r["draws"]])
    tests = {"Kendall (LWP rules)": "kendall_p", "fgta_wq, no trend term": "fgta_p", "fgta_wq, trend term": "fgta_trend_p"}

    def rate(d, col, a=0.05, n=2000):
        groups = [g[col].to_numpy() < a for _, g in d.groupby("site")]
        rng = np.random.default_rng(1)
        bs = [np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]).mean() for _ in range(n)]
        return 100 * np.mean(d[col] < a), 100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5)

    def cats(p):
        C = 1 - p / 2
        return 100 * np.mean(C > 0.90), 100 * np.mean((C > 0.67) & (C <= 0.90)), 100 * np.mean(C <= 0.67)

    print(f"Placebo tests: {len(D)} ({D.site.nunique()} sites)")
    for lab, d in (("all", D), ("10 years", D[D.period == 10]), ("20 years", D[D.period == 20])):
        print(f"\n=== {lab}: {len(d)} placebo tests")
        print("  False positives at alpha = 0.05 (95% interval, sites resampled); LAWA categories under the placebo "
              "(expected: very likely 20%, likely 46%, indeterminate 34%)")
        for name, col in tests.items():
            r, lo, hi = rate(d, col)
            v, li, ind = cats(d[col].to_numpy())
            print(f"  {name:24s} {r:5.1f}% [{lo:.1f}, {hi:.1f}]   very likely {v:4.1f}%, likely {li:4.1f}%, "
                  f"indeterminate {ind:4.1f}%")
    D["smooth"] = pd.qcut(D.ac12, 3, labels=["least smooth", "middle", "smoothest"])
    print("\nBy placebo smoothness (terciles of the lag-12 autocorrelation of the placebo's monthly anomalies)")
    for s, d in D.groupby("smooth", observed=True):
        print(f"  {s:13s} (ac12 {d.ac12.min():+.2f} to {d.ac12.max():+.2f}): "
              + ", ".join(f"{name.split(',')[0] if 'Kendall' in name else name} {100 * np.mean(d[col] < 0.05):.1f}%"
                          for name, col in tests.items()))
    print("\nBy indicator: false positives (%)")
    g = D.groupby("indicator").agg(n=("kendall_p", "size"), **{name: (col, lambda s: 100 * np.mean(s < 0.05))
                                                             for name, col in tests.items()})
    print(g.round(1).to_string())
    r1, lo1, _ = rate(D, "kendall_p")
    h1 = r1 > 7.5 and lo1 > 5
    print(f"\nH1 (Kendall above 7.5%, interval above 5%): {'supported' if h1 else 'not supported'}")
    for name, col in list(tests.items())[1:]:
        r, lo, hi = rate(D, col)
        print(f"H2 {name}: {r:.1f}% [{lo:.1f}, {hi:.1f}] -> {'pass' if 2.5 <= r <= 7.5 and lo <= 5 <= hi else 'FAIL'}")
    D.to_csv(HERE / "lawa" / "kendall_placebo_rows.csv", index=False)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "check":
        check(Path(sys.argv[2]), Path(sys.argv[3]))
    elif cmd == "run":
        run(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5]),
            int(sys.argv[6]) if len(sys.argv) > 6 else 4)
    else:
        score(Path(sys.argv[2]))
