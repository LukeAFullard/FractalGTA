"""Roadmap C3, real data: what trend could each of the 77 USGS series (1995-2025) have detected, and which
"no significant trend" results actually rule out a meaningful change?

For each series and two trend models (flow-adjusted: season + same-day flow; sponge-normalised: + S90 + S1095),
`signal_test` (B = 499, bootstrap-t intervals) gives:
  slope, 95% CI, p_boot                   as in run_usgs_fgta_wq.py
  mdt80, mdt50                            minimum detectable trend at 80% / 50% power (alpha 0.05), from the
                                          record's own null replicates (SignalTest.mdt)
  max_consistent                          the largest |trend| inside the 95% CI
  category at margin m                    "detected" (p_boot < 0.05), "equivalent" (90% CI inside +-m: TOST at 5%,
                                          "no trend larger than m"), else "inconclusive"
Everything is also given at alpha = 0.10 (columns ending _a10: detection at p < 0.10, MDT at that level, equivalence
from the 80% interval), a level often used for water-quality trend reporting. Same replicates, so no extra cost.
Units: % per decade for log10 species (margins +-10% and +-25% per decade, symmetric in log: +10% / -9.1%), mg/L per
decade for DO (margins +-0.1 and +-0.25 mg/L per decade).

Usage: python mdt_usgs.py OUTDIR CACHE [B]     (resumable: one mdt_{site}_{species}.csv per series in OUTDIR)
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_usgs_fgta_wq as ru  # noqa: E402
import fgta_wq as fw  # noqa: E402
from fgta_wq.design import harmonics, trend_column  # noqa: E402

MARGINS = {"small": (10.0, 0.1), "moderate": (25.0, 0.25)}   # (% per decade for log10 species, mg/L per decade for DO)


def to_disp(b, use_log):
    """Coefficient per year -> % per decade (log10 species) or mg/L per decade."""
    return fw.pct_per_decade(b) if use_log else 10.0 * b


def margin_coef(name, use_log):
    pct, mgl = MARGINS[name]
    return np.log10(1 + pct / 100) / 10 if use_log else mgl / 10


def run_series(args):
    wq_site, q_site, label, sp, cache, B, out = args
    f = out / f"mdt_{label}_{sp}.csv"
    if f.exists():
        return pd.read_csv(f).iloc[0].to_dict() if f.stat().st_size > 1 else None
    data = ru.load_series(wq_site, q_site, sp, cache)
    if data is None:
        f.write_text("")
        return None
    g, t, y, feats, _, _ = data
    use_log = ru.SPECIES[sp][1]
    one, H, tr = np.ones((t.size, 1)), harmonics(t, 2), trend_column(t)
    designs = {"flow": np.column_stack([one, H, feats["flow"]]),
               "sponge": np.column_stack([one, H, feats["flow"], feats["sponge"]])}
    row = dict(site=label, species=sp, N=t.size, years=(t.max() - t.min()) / 365.25, log10=use_log)
    for name, X0 in designs.items():
        r = fw.signal_test(t, y, X0, tr, B=B, rng=zlib.crc32(f"c3{label}{sp}{name}".encode()))
        lo, hi = r.ci95
        d = lambda b: to_disp(b, use_log)
        row.update({f"{name}_slope": d(r.estimate), f"{name}_lo": d(lo), f"{name}_hi": d(hi), f"{name}_p": r.p_boot,
                    f"{name}_mdt80": d(r.mdt(0.8)), f"{name}_mdt80_down": d(-r.mdt(0.8)),
                    f"{name}_mdt50": d(r.mdt(0.5)), f"{name}_mdt80_a10": d(r.mdt(0.8, alpha=0.10)),
                    f"{name}_max_consistent": max(abs(d(lo)), abs(d(hi))),
                    f"{name}_beta": r.fit_h1.beta})
        for m in MARGINS:
            mc = margin_coef(m, use_log)
            for a, suf in ((0.05, ""), (0.10, "_a10")):
                cat = "detected" if r.p_boot < a else ("equivalent" if r.equivalence(mc, a) else "inconclusive")
                row[f"{name}_cat_{m}{suf}"] = cat
                row[f"{name}_power_{m}{suf}"] = r.power(mc, a)   # power against a trend of the margin's size
    pd.DataFrame([row]).to_csv(f, index=False)
    return row


if __name__ == "__main__":
    out, cache = Path(sys.argv[1]), Path(sys.argv[2])
    B = int(sys.argv[3]) if len(sys.argv) > 3 else 499
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(w, q, lab, sp, cache, B, out) for w, q, lab in ru.SITES for sp in ru.SPECIES]
    with ProcessPoolExecutor(int(os.environ.get("NWORK", 4))) as ex:
        rows = [r for r in ex.map(run_series, jobs) if r is not None]
    d = pd.DataFrame(rows)
    d.to_csv(HERE / "mdt_usgs_rows.csv", index=False)

    lg = d[d.log10.astype(bool)]
    print(f"# Minimum detectable trends and equivalence, {len(d)} USGS series 1995-2025 (fgta_wq.signal_test, "
          f"B = {B}); % per decade for log10 species, mg/L per decade for DO; alpha 0.05 unless stated")
    for name, lab in (("flow", "flow-adjusted"), ("sponge", "sponge-normalised")):
        print(f"\n## {lab} trend")
        for m, (pct, mgl) in MARGINS.items():
            c = d[f"{name}_cat_{m}"].value_counts()
            print(f"   margin {m} (+-{pct:g}%/decade, DO +-{mgl:g} mg/L/decade): detected {c.get('detected', 0)}, "
                  f"no trend larger than the margin (equivalence) {c.get('equivalent', 0)}, "
                  f"inconclusive {c.get('inconclusive', 0)}; median power against a trend of that size "
                  f"{d[f'{name}_power_{m}'].median():.2f}")
        print(f"   MDT80 (log10 species): median +{lg[f'{name}_mdt80'].median():.0f}%/decade "
              f"(10-90%: {lg[f'{name}_mdt80'].quantile(0.1):.0f}-{lg[f'{name}_mdt80'].quantile(0.9):.0f}); "
              f"MDT50 median +{lg[f'{name}_mdt50'].median():.0f}%")
        print(f"   {'species':8s} {'n':>3s} {'MDT80 median':>12s} {'range':>13s} {'MDT50':>7s} {'largest consistent':>18s}"
              f" {'det':>4s} {'eq10':>5s} {'eq25':>5s}")
        for sp, s in d.groupby("species", sort=False):
            u = "%" if s.log10.iloc[0] else " mg/L"
            print(f"   {sp:8s} {len(s):3d} {s[f'{name}_mdt80'].median():11.3g}{u:1s} "
                  f"{s[f'{name}_mdt80'].min():6.3g}-{s[f'{name}_mdt80'].max():<6.3g} {s[f'{name}_mdt50'].median():7.3g}"
                  f" {s[f'{name}_max_consistent'].median():18.3g} {(s[f'{name}_cat_small'] == 'detected').sum():4d}"
                  f" {(s[f'{name}_cat_small'] == 'equivalent').sum():5d} {(s[f'{name}_cat_moderate'] == 'equivalent').sum():5d}")
        print("   at alpha 0.10:")
        for m, (pct, mgl) in MARGINS.items():
            c = d[f"{name}_cat_{m}_a10"].value_counts()
            print(f"     margin {m}: detected {c.get('detected', 0)}, equivalence {c.get('equivalent', 0)}, "
                  f"inconclusive {c.get('inconclusive', 0)}; median power {d[f'{name}_power_{m}_a10'].median():.2f}")
        print(f"     MDT80 (log10 species): median +{lg[f'{name}_mdt80_a10'].median():.0f}%/decade "
              f"(10-90%: {lg[f'{name}_mdt80_a10'].quantile(0.1):.0f}-{lg[f'{name}_mdt80_a10'].quantile(0.9):.0f})")
        eq = d[d[f"{name}_cat_small"] == "equivalent"]
        if len(eq):
            print("   series shown to have no trend larger than +-10%/decade (DO +-0.1 mg/L): "
                  + ", ".join(f"{a} {b}" for a, b in zip(eq.site, eq.species)))
