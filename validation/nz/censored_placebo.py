"""Real placebos for records with non-detects (validation/nz/CENSORED_PLACEBO_PROTOCOL.md).

Every record of the LAWA trend comparison with a censored value ("<" or ">") is tested against the 4 segments of real
US river discharge of the uncensored test (kendall_placebo.py), with the censored Kendall test of LWP-TRENDS
(MannKS's port of GetKendal; seasonal if MannKS's Kruskal-Wallis check says so) and with fgta_wq's
censored_signal_test (with and without a trend term).

Usage:
  python -I censored_placebo.py check TRENDS.xlsx LAWA_CSV_DIR                  censored Kendall vs MannKS, x = time
  python -I censored_placebo.py run TRENDS.xlsx LAWA_CSV_DIR USGS_CACHE OUT [workers]
  python -I censored_placebo.py score OUT > lawa/censored_placebo_output.txt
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
from scipy.stats import norm  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import kendall_placebo as KP  # noqa: E402
import lawa_trend_comparison as L  # noqa: E402

PRIMARY_MAX = 0.40
SMOOTH_CUTS = (-0.09, 0.06)          # tercile cut-offs of the uncensored test (kendall_placebo_output.txt)


def censored_frame(d):
    import MannKS as mk
    return mk.prepare_censored_data([f"{c}{v}" if c in ("<", ">") else f"{v}" for c, v in zip(d.censor, d.value)])


def censored_kendall_p(x, reg, seasons):
    """Two-sided p of the censored (seasonal) Kendall test of x (a MannKS censored frame) against reg: MannKS's
    censored S and Var(S) with reg in the place of time, summed over seasons (None: one season), continuity
    correction. Also returns S."""
    from MannKS._stats import _mk_score_and_var_censored, _z_score
    v, c, ct = x["value"].to_numpy(float), x["censored"].to_numpy(bool), x["cen_type"].to_numpy()
    groups = [np.arange(len(v))] if seasons is None else [np.flatnonzero(seasons == s) for s in np.unique(seasons)]
    S = V = 0.0
    for g in groups:
        if g.size < 2:
            continue
        s, var, _, _ = _mk_score_and_var_censored(v[g], reg[g], c[g], ct[g])
        S += s
        V += var
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        z = _z_score(S, V)
    return float(2 * norm.sf(abs(z))), float(S)


def records(xlsx: Path, csvdir: Path):
    T = L.rows(xlsx, csvdir)
    for i, r in T.iterrows():
        yield i, r.LAWASiteID, r.Indicator, int(r.TrendPeriod), str(r.file)


def check(xlsx, csvdir, n=300):
    """With time in the place of the placebo it must reproduce MannKS (protocol: within 1e-8)."""
    warnings.simplefilter("ignore")
    import MannKS as mk
    T = L.rows(xlsx, csvdir).sample(frac=1, random_state=3)
    worst, used, kinds = 0.0, 0, {"seasonal": 0, "not seasonal": 0, "with >": 0}
    for r in T.itertuples():
        d = L.monthly(Path(r.file), int(r.TrendPeriod))
        if not (d.censor != "").any() or len(d) < 24:
            continue
        x = censored_frame(d)
        tm = d.time.to_numpy()
        seas = bool(mk.check_seasonality(x, tm).is_seasonal)
        secs = ((d.time - L.EPOCH).dt.total_seconds()).to_numpy()
        p, _ = censored_kendall_p(x, secs, d.time.dt.month.to_numpy() if seas else None)
        ref = (mk.seasonal_trend_test(x, tm) if seas else mk.trend_test(x, tm)).p
        worst = max(worst, abs(p - float(ref)))
        used += 1
        kinds["seasonal" if seas else "not seasonal"] += 1
        kinds["with >"] += int((d.censor == ">").any())
        if used >= n:
            break
    print(f"Censored Kendall vs MannKS with x = time: {used} records ({kinds}), largest |p difference| = "
          f"{worst:.2e} -> {'PASS' if worst <= 1e-8 else 'FAIL'}")


def one(args):
    out, i, site, ind, period, f, cache = args
    fo = out / f"{i:05d}.json"
    if fo.exists():
        return fo.name
    warnings.simplefilter("ignore")
    import MannKS as mk
    import fgta_wq as fw
    from fgta_wq.design import harmonics, trend_column
    from fgta_wq.report import default_limits
    d = L.monthly(Path(f), period)
    nlt, ngt = int((d.censor == "<").sum()), int((d.censor == ">").sum())
    res = dict(i=i, site=site, indicator=ind, period=period, n=int(len(d)), n_lt=nlt, n_gt=ngt)
    if nlt + ngt == 0 or len(d) < 24:
        res["skip"] = "no censored values" if nlt + ngt == 0 else "short"
        fo.write_text(json.dumps(res))
        return fo.name
    bank = KP.placebo_bank(Path(cache))
    gauges = sorted(bank)
    t = ((d.time.dt.normalize() - L.EPOCH).dt.days).to_numpy()
    y = np.log10(d.value.to_numpy())                        # the limit for "<", the reported value for ">"
    cens = (d.censor == "<").to_numpy()
    dl = default_limits(t, y, cens)
    mon = d.time.dt.month.to_numpy()
    x = censored_frame(d)
    seas = bool(mk.check_seasonality(x, d.time.to_numpy()).is_seasonal)
    w0 = pd.Period(L.WINDOWS[period][0], "M")
    k = np.array([(p - w0).n for p in d.time.dt.to_period("M")])
    W = 12 * period
    X0n = np.column_stack([np.ones(len(t)), harmonics(t, 2)])
    X0t = np.column_stack([X0n, trend_column(t)])
    res["seasonal"] = seas
    res["draws"] = []
    for dr in range(KP.DRAWS):
        rng = np.random.default_rng(zlib.crc32(f"kendall placebo {site} {ind} {period} {dr}".encode()))
        g = gauges[rng.integers(len(gauges))]
        s0 = int(rng.integers(0, len(KP.SPAN) - W + 1))
        seg = bank[g][s0:s0 + W]
        reg = seg[k]
        ac = KP.anomaly_ac12(seg, np.arange(W) % 12)
        pk, S = censored_kendall_p(x, reg, mon if seas else None)
        seed = zlib.crc32(f"kendall placebo fgta {site} {ind} {period} {dr}".encode())
        if cens.any():
            rn = fw.censored_signal_test(t, y, cens, dl, X0n, reg, B=KP.B, rng=seed)
            rt = fw.censored_signal_test(t, y, cens, dl, X0t, reg, B=KP.B, rng=seed + 1)
        else:                                               # ">" only: fgta_wq has no right-censoring
            rn = fw.signal_test(t, y, X0n, reg, B=KP.B, rng=seed)
            rt = fw.signal_test(t, y, X0t, reg, B=KP.B, rng=seed + 1)
        res["draws"].append(dict(gauge=g, start=str(KP.SPAN[s0]), ac12=ac, kendall_p=pk, kendall_S=S,
                                 fgta_p=float(rn.p_boot), fgta_trend_p=float(rt.p_boot),
                                 beta=float(rn.fit_h1.beta)))
    fo.write_text(json.dumps(res))
    return fo.name


def run(xlsx, csvdir, cache, out, workers=4):
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(out, i, s, ind, p, f, str(cache)) for i, s, ind, p, f in records(xlsx, csvdir)]
    print(f"rows: {len(jobs)}; placebo gauges: {len(KP.placebo_bank(cache))}", flush=True)
    with ProcessPoolExecutor(workers) as ex:
        for n, name in enumerate(ex.map(one, jobs, chunksize=2)):
            if n % 200 == 0:
                print(n, name, flush=True)


# ============================================================================ scoring
TESTS = {"Kendall, censored (LWP rules)": "kendall_p", "fgta_wq, no trend term": "fgta_p",
         "fgta_wq, trend term": "fgta_trend_p"}


def rate(d, col, a=0.05, n=2000):
    groups = [g[col].to_numpy() < a for _, g in d.groupby("site")]
    rng = np.random.default_rng(1)
    bs = [np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]).mean() for _ in range(n)]
    return 100 * np.mean(d[col] < a), 100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5)


def cats(p):
    C = 1 - p / 2
    return 100 * np.mean(C > 0.90), 100 * np.mean((C > 0.67) & (C <= 0.90)), 100 * np.mean(C <= 0.67)


def block(lab, d):
    print(f"\n=== {lab}: {len(d)} placebo tests, {d.record.nunique()} records, {d.site.nunique()} sites")
    for name, col in TESTS.items():
        r, lo, hi = rate(d, col)
        v, li, ind = cats(d[col].to_numpy())
        print(f"  {name:30s} {r:5.1f}% [{lo:.1f}, {hi:.1f}]   very likely {v:4.1f}%, likely {li:4.1f}%, "
              f"indeterminate {ind:4.1f}%")


def score(out: Path):
    print(__doc__.split("Usage")[0].strip())
    R = [json.loads(f.read_text()) for f in sorted(out.glob("*.json"))]
    used = [r for r in R if "skip" not in r]
    print(f"\nRows: {len(R)}; used (a censored value, 24+ months): {len(used)}; skipped: "
          + ", ".join(f"{k} {v}" for k, v in pd.Series([r['skip'] for r in R if 'skip' in r]).value_counts().items()))
    D = pd.DataFrame([dict(record=r["i"], site=r["site"], indicator=r["indicator"], period=r["period"],
                           seasonal=r["seasonal"], n=r["n"], n_lt=r["n_lt"], n_gt=r["n_gt"], **x)
                      for r in used for x in r["draws"]])
    D["share"] = (D.n_lt + D.n_gt) / D.n
    D["band"] = pd.cut(D.share, [0, 0.05, 0.15, 0.40, 1.0], labels=["at most 5%", "5-15%", "15-40%", "above 40%"])
    P = D[D.share <= PRIMARY_MAX]
    print("False positives at alpha = 0.05 (95% interval, sites resampled); LAWA categories under the placebo "
          "(expected: very likely 20%, likely 46%, indeterminate 34%)")
    block("PRIMARY SET: at most 40% censored", P)
    block("  10 years", P[P.period == 10])
    block("  20 years", P[P.period == 20])
    for b in ["at most 5%", "5-15%", "15-40%", "above 40%"]:
        block(f"Censored share {b}", D[D.band == b])
    block("Primary set, '<' only", P[P.n_gt == 0])
    block("Primary set, any '>'", P[P.n_gt > 0])
    lo_c, hi_c = SMOOTH_CUTS
    P = P.assign(smooth=np.where(P.ac12 < lo_c, "least smooth", np.where(P.ac12 <= hi_c, "middle", "smoothest")))
    print("\nPrimary set by placebo smoothness (lag-12 autocorrelation of the placebo's anomalies, cut at "
          f"{lo_c:+.2f} and {hi_c:+.2f})")
    for s in ["least smooth", "middle", "smoothest"]:
        d = P[P.smooth == s]
        print(f"  {s:13s} n = {len(d):5d}: " + ", ".join(f"{nm} {100 * np.mean(d[c] < 0.05):.1f}%"
                                                         for nm, c in TESTS.items()))
    print("\nPrimary set by indicator: false positives (%)")
    g = P.groupby("indicator").agg(n=("kendall_p", "size"), **{nm: (c, lambda s: 100 * np.mean(s < 0.05))
                                                             for nm, c in TESTS.items()})
    print(g.round(1).to_string())
    r1, lo1, hi1 = rate(P, "kendall_p")
    print(f"\nH1 (censored Kendall above 7.5%, interval above 5%): {r1:.1f}% [{lo1:.1f}, {hi1:.1f}] -> "
          f"{'supported' if r1 > 7.5 and lo1 > 5 else 'not supported'}")
    for nm, c in list(TESTS.items())[1:]:
        r, lo, hi = rate(P, c)
        print(f"H2 {nm}: {r:.1f}% [{lo:.1f}, {hi:.1f}] -> {'pass' if 2.5 <= r <= 7.5 and lo <= 5 <= hi else 'FAIL'}")
    for nm, c in list(TESTS.items())[1:]:
        rs = {b: 100 * np.mean(D[(D.band == b)][c] < 0.05) for b in ["at most 5%", "5-15%", "15-40%"]}
        ok = all(v <= 7.5 for v in rs.values())
        print(f"H3 {nm}: " + ", ".join(f"{b} {v:.1f}%" for b, v in rs.items()) + f" -> {'pass' if ok else 'FAIL'}")
    D.to_csv(HERE / "lawa" / "censored_placebo_rows.csv", index=False)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "check":
        check(Path(sys.argv[2]), Path(sys.argv[3]))
    elif cmd == "run":
        run(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5]),
            int(sys.argv[6]) if len(sys.argv) > 6 else 4)
    else:
        score(Path(sys.argv[2]))
