"""Roadmap B3, real data: abrupt level changes at unknown dates in the 77 USGS series (1995-2025).

fgta_wq.step_scan on the sponge-normalised model (level, season, logQ, logQ^2, S90, S1095), asked two ways:
  any      X0 without a trend column: any abrupt change (a gradual change also shows up as a mid-record "step")
  beyond   X0 with a trend column: an abrupt change beyond a linear trend (the question for a dated event)
B = 499 null replicates and 499 interval replicates; trim 15%.

Abrupt changes in grab-sample records are often analytical, not environmental (a new lab method or reporting limit).
For each series the script also lists the water years in which the median reporting (detection) limit changed by
more than a factor of 1.5, and flags detected steps within 1 year of such a change.

Usage: python step_scan_usgs.py OUTDIR CACHE [B]
"""
from __future__ import annotations

import os
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_usgs_fgta_wq as ru  # noqa: E402
import usgs_data as ud  # noqa: E402
import fgta_wq as fw  # noqa: E402
from fgta_wq.design import harmonics, trend_column  # noqa: E402


def dl_changes(wq_site, sp, cache):
    """Decimal years where the median detection limit (by year) changes by > x1.5 from the previous year."""
    pcode, _ = ru.SPECIES[sp]
    raw = ud.fetch_samples(wq_site, pcode, ru.WQ0, ru.WQ1, cache)
    if "DetectionLimit_MeasureA" not in raw.columns:
        return []
    d = pd.DataFrame({"date": pd.to_datetime(raw["Activity_StartDate"], errors="coerce"),
                      "dl": pd.to_numeric(raw["DetectionLimit_MeasureA"], errors="coerce")}).dropna()
    d = d[d.dl > 0]
    if d.empty:
        return []
    med = d.groupby(d.date.dt.year).dl.median()
    r = med / med.shift(1)
    return [int(y) for y, v in r.items() if np.isfinite(v) and (v > 1.5 or v < 1 / 1.5)]


def run_series(args):
    wq_site, q_site, label, sp, cache, B, out = args
    f = out / f"scan_{label}_{sp}.csv"
    if f.exists():
        return pd.read_csv(f).iloc[0].to_dict() if f.stat().st_size > 1 else None
    data = ru.load_series(wq_site, q_site, sp, cache)
    if data is None:
        f.write_text("")
        return None
    g, t, y, feats, _, _ = data
    base = np.column_stack([np.ones(t.size), harmonics(t, 2), feats["flow"], feats["sponge"]])
    row = dict(site=label, species=sp, N=t.size, years=(t.max() - t.min()) / 365.25,
               start=1970 + t.min() / 365.25, end=1970 + t.max() / 365.25,
               dl_change_years=" ".join(str(v) for v in dl_changes(wq_site, sp, cache)))
    yr = lambda d: 1970 + d / 365.25
    for tag, X0 in (("any", base), ("beyond", np.column_stack([base, trend_column(t)]))):
        r = fw.step_scan(t, y, X0, B=B, rng=zlib.crc32(f"b3{label}{sp}{tag}".encode()))
        row.update({f"{tag}_p": r.p_boot, f"{tag}_date": yr(0.5 * (r.prev_day + r.day)), f"{tag}_size": r.size,
                    f"{tag}_size_lo": r.size_ci[0], f"{tag}_size_hi": r.size_ci[1],
                    f"{tag}_date_lo": yr(r.day_ci[0]), f"{tag}_date_hi": yr(r.day_ci[1]), f"{tag}_t": r.t,
                    f"{tag}_beta": r.fit_h1.beta})
    pd.DataFrame([row]).to_csv(f, index=False)
    return row


if __name__ == "__main__":
    out, cache = Path(sys.argv[1]), Path(sys.argv[2])
    B = int(sys.argv[3]) if len(sys.argv) > 3 else 499
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(w, q, lab, sp, cache, B, out) for w, q, lab in ru.SITES for sp in ru.SPECIES]
    with ProcessPoolExecutor(int(os.environ.get("NWORK", 4))) as ex:
        rows = [r for r in ex.map(run_series, jobs) if r is not None]
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "step_scan_rows.csv", index=False)
    n = len(df)
    dl_of = lambda r: [int(v) for v in str(r.dl_change_years).split()] if isinstance(r.dl_change_years, str) else []

    def chance_near(r):
        """P(a date uniform over the middle 70% of the record lies within 1 yr of a reporting-limit change)."""
        a, b = r.start + 0.15 * (r.end - r.start), r.end - 0.15 * (r.end - r.start)
        g = np.linspace(a, b, 2001)
        return float(np.mean([any(abs(v - x) <= 1.0 for v in dl_of(r)) for x in g]))
    pct = lambda v, log: 100 * (10 ** v - 1) if log else v
    print(f"# Unknown-date step scan, {n} USGS series 1995-2025 (fgta_wq.step_scan, B = {B}, trim 15%); sizes are "
          "% change for log10 species, mg/L for DO; 90% intervals")
    for tag, lab in (("any", "any abrupt change (no trend in X0)"), ("beyond", "abrupt change beyond a linear trend")):
        k = int((df[f"{tag}_p"] < 0.05).sum())
        print(f"\n## {lab}: p_boot < 0.05 in {k}/{n} (expected by chance {0.05 * n:.1f}; binomial P = "
              f"{stats.binom.sf(k - 1, n, 0.05):.2g}); p < 0.01 in {int((df[f'{tag}_p'] < 0.01).sum())}")
        print("   by species: " + ", ".join(f"{sp} {int((d[f'{tag}_p'] < 0.05).sum())}/{len(d)}"
                                         for sp, d in df.groupby("species")))
        sig = df[df[f"{tag}_p"] < 0.05].sort_values(["species", f"{tag}_date"])
        for _, r in sig.iterrows():
            lg = r.species != "DO"
            near = [v for v in dl_of(r) if abs(v - r[f"{tag}_date"]) <= 1.0]
            print(f"   {r.site:12s} {r.species:5s} {r[f'{tag}_date']:7.1f} [{r[f'{tag}_date_lo']:.1f}, "
                  f"{r[f'{tag}_date_hi']:.1f}]  size {pct(r[f'{tag}_size'], lg):+7.1f} "
                  f"[{pct(r[f'{tag}_size_lo'], lg):+.1f}, {pct(r[f'{tag}_size_hi'], lg):+.1f}]  p {r[f'{tag}_p']:.3f}"
                  + (f"   reporting-limit change in {', '.join(map(str, near))}" if near else ""))
        if len(sig):
            obs = sum(any(abs(v - r[f"{tag}_date"]) <= 1.0 for v in dl_of(r)) for _, r in sig.iterrows())
            exp = sum(chance_near(r) for _, r in sig.iterrows())
            print(f"   steps within 1 yr of a reporting-limit change: {obs} of {len(sig)} (expected by chance {exp:.1f})")
