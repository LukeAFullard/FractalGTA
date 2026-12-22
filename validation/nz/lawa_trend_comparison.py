"""LAWA's published river trends against fgta_wq on the same monthly values (validation/nz/LWP_COMPARISON_PROTOCOL.md).

Usage:
  python -I lawa_trend_comparison.py run TRENDS.xlsx LAWA_CSV_DIR OUT [workers]   one JSON per row in OUT/
  python -I lawa_trend_comparison.py score TRENDS.xlsx OUT                         tables (stdout), rows CSV

TRENDS.xlsx: LAWA river state and trend results (published 27 October 2026, sheet "Trend Results"; CC BY 4.0, data
sourced from LAWA and LAWA partner agencies). LAWA_CSV_DIR: one CSV per site and indicator (time, censor, value,
units), as prepared by lawa_data.py from the LAWA monitoring data.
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

INDICATORS = {                       # LAWA trend indicator -> monitoring-data file suffix
    "Total nitrogen": "Total_nitrogen", "Total oxidised nitrogen": "Total_oxidised_nitrogen",
    "Nitrate nitrogen": "Nitrate_nitrogen", "Dissolved inorganic nitrogen": "Dissolved_inorganic_nitrogen",
    "Total phosphorus": "Total_phosphorus", "Dissolved reactive phosphorus": "Dissolved_reactive_phosphorus",
    "E.coli": "E_coli", "Clarity (BDISC)": "Clarity_BDISC", "Turbidity (NTU)": "Turbidity_NTU",
}
INCREASE_IMPROVES = {"Clarity (BDISC)"}
WINDOWS = {10: ("2015-07-01", "2025-06-30"), 20: ("2005-07-01", "2025-06-30")}
B = 199
EPOCH = pd.Timestamp("1970-01-01")
LABELS = {2: "Very likely improving", 1: "Likely improving", 0: "Indeterminate", -1: "Likely degrading",
          -2: "Very likely degrading"}


def rows(xlsx: Path, csvdir: Path) -> pd.DataFrame:
    t = pd.read_excel(xlsx, "Trend Results")
    t = t[(t["Trend Score"] != -99) & t.TrendPeriod.isin(WINDOWS) & (t.TrendDataFrequency == "Monthly")
          & t.Indicator.isin(INDICATORS)].copy()
    t["file"] = [csvdir / f"{s}__{INDICATORS[i]}.csv" for s, i in zip(t.LAWASiteID, t.Indicator)]
    t = t[[f.exists() for f in t.file]]
    return t.reset_index(drop=True)


def monthly(f: Path, period: int) -> pd.DataFrame:
    """One value per calendar month in the window: the sample nearest the middle of the month."""
    d = pd.read_csv(f)
    d["time"] = pd.to_datetime(d.time, errors="coerce")
    d["value"] = pd.to_numeric(d.value, errors="coerce")
    d = d.dropna(subset=["time", "value"])
    a, b = WINDOWS[period]
    d = d[(d.time >= a) & (d.time <= pd.Timestamp(b) + pd.Timedelta(days=1))]
    d = d[d.value > 0].copy()
    m = d.time.dt.to_period("M")
    mid = m.dt.start_time + pd.to_timedelta((m.dt.days_in_month + 1) / 2 - 1, unit="D") + pd.Timedelta(hours=12)
    d["dist"] = (d.time - mid).abs()
    d["month"] = m
    d = d.sort_values(["month", "dist", "time"]).drop_duplicates("month").sort_values("time")
    d["censor"] = d.censor.fillna("").astype(str).str.strip()
    return d[["time", "censor", "value"]].reset_index(drop=True)


def category(p_improve: float) -> int:
    c = max(p_improve, 1 - p_improve)
    s = 2 if c > 0.90 else 1 if c > 0.67 else 0
    return s if p_improve >= 0.5 else -s


def one(args):
    out, i, site, ind, period, f = args
    fo = out / f"{i:05d}.json"
    if fo.exists():
        return fo.name
    warnings.simplefilter("ignore")
    import MannKS as mk
    import fgta_wq as fw
    from fgta_wq.design import harmonics, trend_column
    from fgta_wq.report import default_limits
    d = monthly(Path(f), period)
    res = dict(i=i, site=site, indicator=ind, period=period, n=int(len(d)), n_lt=int((d.censor == "<").sum()),
               n_gt=int((d.censor == ">").sum()))
    inc = ind in INCREASE_IMPROVES
    if len(d) < 24:
        res["error"] = "fewer than 24 monthly values"
        fo.write_text(json.dumps(res))
        return fo.name
    # reproduction of LWP-TRENDS with MannKS
    try:
        x = mk.prepare_censored_data([f"{c}{v}" if c in ("<", ">") else f"{v}" for c, v in zip(d.censor, d.value)])
        seas = bool(mk.check_seasonality(x, d.time.to_numpy()).is_seasonal)
        r = (mk.seasonal_trend_test(x, d.time.to_numpy()) if seas else mk.trend_test(x, d.time.to_numpy()))
        p_dec = float(r.Cd)
        res["lwp"] = dict(seasonal=seas, p_decrease=p_dec, slope=float(r.slope), p=float(r.p),
                          category=category(1 - p_dec if inc else p_dec))
    except Exception as e:                                      # noqa: BLE001
        res["lwp_error"] = repr(e)[:200]
    # fgta_wq
    try:
        t = ((d.time.dt.normalize() - EPOCH).dt.days).to_numpy()
        y = np.log10(d.value.to_numpy())
        cens = (d.censor == "<").to_numpy()
        X0 = np.column_stack([np.ones(len(t)), harmonics(t, 2)])
        tr = trend_column(t)
        seed = zlib.crc32(f"lwpcmp {site} {ind} {period}".encode())
        if cens.any():
            s = fw.censored_signal_test(t, y, cens, default_limits(t, y, cens), X0, tr, B=B, rng=seed)
        else:
            s = fw.signal_test(t, y, X0, tr, B=B, rng=seed)
        p_dec = 1.0 - float(s.p_increase)
        res["fgta"] = dict(p_decrease=p_dec, slope=float(s.estimate), p=float(s.p_boot), beta=float(s.fit_h1.beta),
                           nugget=float(s.fit_h1.nugget_fraction), category=category(1 - p_dec if inc else p_dec))
    except Exception as e:                                      # noqa: BLE001
        res["fgta_error"] = repr(e)[:200]
    fo.write_text(json.dumps(res))
    return fo.name


def run(xlsx: Path, csvdir: Path, out: Path, workers: int = 4):
    out.mkdir(parents=True, exist_ok=True)
    T = rows(xlsx, csvdir)
    print(f"rows: {len(T)}", flush=True)
    jobs = [(out, i, r.LAWASiteID, r.Indicator, int(r.TrendPeriod), str(r.file)) for i, r in T.iterrows()]
    with ProcessPoolExecutor(workers) as ex:
        for k, name in enumerate(ex.map(one, jobs, chunksize=4)):
            if k % 200 == 0:
                print(k, name, flush=True)


def score(xlsx: Path, out: Path):
    print(__doc__.split("Usage")[0].strip())
    recs = [json.loads(f.read_text()) for f in sorted(out.glob("*.json"))]
    R = pd.DataFrame(recs)
    t = pd.read_excel(xlsx, "Trend Results")
    t = t[(t["Trend Score"] != -99) & t.TrendPeriod.isin(WINDOWS) & (t.TrendDataFrequency == "Monthly")
          & t.Indicator.isin(INDICATORS)]
    key = t.set_index(["LAWASiteID", "Indicator", "TrendPeriod"])["Trend Score"]
    R["lawa"] = [int(key.get((s, i, p))) if (s, i, p) in key.index else np.nan
                 for s, i, p in zip(R.site, R.indicator, R.period)]
    ok = R.lwp.notna() & R.fgta.notna() & R.lawa.notna()
    print(f"\nRows: {len(R)}; with all three results: {int(ok.sum())}; fewer than 24 values: "
          f"{int(R.get('error', pd.Series(dtype=str)).notna().sum())}; MannKS errors: "
          f"{int(R.get('lwp_error', pd.Series(dtype=str)).notna().sum())}; fgta_wq errors: "
          f"{int(R.get('fgta_error', pd.Series(dtype=str)).notna().sum())}")
    R = R[ok].copy()
    R["rep"] = [d["category"] for d in R.lwp]
    R["fg"] = [d["category"] for d in R.fgta]
    R["beta"] = [d["beta"] for d in R.fgta]
    R["lawa"] = R.lawa.astype(int)
    order = [2, 1, 0, -1, -2]
    names = {2: "VL impr", 1: "L impr", 0: "Indet", -1: "L degr", -2: "VL degr"}
    for per in (10, 20, None):
        D = R if per is None else R[R.period == per]
        lab = "both periods" if per is None else f"{per} years"
        exact = (D.rep == D.lawa).mean()
        near = ((D.rep - D.lawa).abs() <= 1).mean()
        print(f"\n=== {lab}: {len(D)} rows. Reproduction vs LAWA: exact {100 * exact:.1f}%, within one category "
              f"{100 * near:.1f}%")
        share = pd.DataFrame({m: D[c].value_counts(normalize=True).reindex(order, fill_value=0) * 100
                              for m, c in (("LAWA", "lawa"), ("reproduction", "rep"), ("fgta_wq", "fg"))})
        share.index = [names[k] for k in share.index]
        print("Share of rows by category (%):\n" + share.round(1).to_string())
        ct = pd.crosstab(D.lawa.map(names), D.fg.map(names)).reindex(index=[names[k] for k in order],
                                                                    columns=[names[k] for k in order], fill_value=0)
        print("LAWA (rows) against fgta_wq (columns):\n" + ct.to_string())
        vl = D[D.lawa.abs() == 2]
        same = (np.sign(vl.fg) == np.sign(vl.lawa))
        print(f"Of LAWA's {len(vl)} 'very likely' calls, fgta_wq: very likely same direction "
              f"{100 * ((vl.fg == vl.lawa)).mean():.1f}%, likely same direction "
              f"{100 * ((vl.fg.abs() == 1) & same).mean():.1f}%, indeterminate {100 * (vl.fg == 0).mean():.1f}%, "
              f"opposite direction {100 * ((vl.fg != 0) & ~same).mean():.1f}%")
        both = D[(D.lawa != 0) & (D.fg != 0)]
        print(f"Direction disagreements among rows both call at least likely: "
              f"{int((np.sign(both.lawa) != np.sign(both.fg)).sum())} of {len(both)}")
    print("\nBy indicator (both periods): share 'very likely' (either direction), LAWA / fgta_wq, and median beta")
    g = R.groupby("indicator").agg(n=("lawa", "size"), lawa_vl=("lawa", lambda s: 100 * (s.abs() == 2).mean()),
                                   fgta_vl=("fg", lambda s: 100 * (s.abs() == 2).mean()),
                                   lawa_indet=("lawa", lambda s: 100 * (s == 0).mean()),
                                   fgta_indet=("fg", lambda s: 100 * (s == 0).mean()), beta=("beta", "median"))
    print(g.round(1).to_string())
    flat = R.drop(columns=["lwp", "fgta"]).assign(
        lwp_p_decrease=[d["p_decrease"] for d in R.lwp], lwp_seasonal=[d["seasonal"] for d in R.lwp],
        fgta_p_decrease=[d["p_decrease"] for d in R.fgta], fgta_slope=[d["slope"] for d in R.fgta],
        fgta_p=[d["p"] for d in R.fgta])
    flat.to_csv(Path(__file__).resolve().parent / "lawa" / "lwp_comparison_rows.csv", index=False)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), int(sys.argv[5]) if len(sys.argv) > 5 else 4)
    else:
        score(Path(sys.argv[2]), Path(sys.argv[3]))
