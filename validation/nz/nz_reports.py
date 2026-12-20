"""Part 1 of PROTOCOL.md: site_report with its defaults on every selected New Zealand record, and the comparison
with the 77 US development records (validation/usgs/results_rows.csv).

Runs validation/usgs/site_reports.py unchanged on the NZ records (FGTA_SITES=nz), with NZ units: discharge in m3/s,
so the load factor is 86.4 (mg/L x m3/s -> kg/day); turbidity in NTU.
Usage: python nz_reports.py run CACHE [workers] [B]   |   python nz_reports.py compare
       FGTA_SITES=lawa python nz_reports.py run CACHE [workers] [B]   (the LAWA records; rows to lawa/)
       per-record output in $REPORT_OUT (default ./nz_reports_work)
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("FGTA_SITES", "nz")          # FGTA_SITES=lawa: the LAWA records (LAWA_PROTOCOL.md)
LAWA = os.environ["FGTA_SITES"] == "lawa"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "usgs"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

US_ROWS = HERE.parent / "usgs" / "results_rows.csv"
NZ_ROWS = HERE / ("lawa" if LAWA else "") / "results_rows.csv"


def run(cache, workers, B):
    os.environ["USGS_CACHE"] = str(cache)
    os.environ.setdefault("REPORT_OUT", str(HERE / "nz_reports_work"))
    import site_reports as sr
    import usgs_data as ud
    from concurrent.futures import ProcessPoolExecutor
    sr.UNITS.update(TURB="NTU")
    if LAWA:
        import lawa_data
        sr.UNITS.update(lawa_data.UNITS)
        sr.NUTRIENTS = ("NO3", "NH4", "TN", "TP", "DRP")
    sr.KG_DAY = 86.4
    sr.OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(w, q, lab, sp, B) for w, q, lab in ud.SITES for sp in ud.SPECIES if not ud.left_out(lab, sp, "report")]
    with ProcessPoolExecutor(workers) as ex:
        rows = [r for r in ex.map(sr.run, jobs, chunksize=1) if r is not None]
    pd.DataFrame([r for r in rows if "errors" not in r or r.get("N")]).to_csv(NZ_ROWS, index=False)
    print(f"# {len(rows)} reports; failed: {sum(1 for r in rows if not r.get('N'))}")


def q(x, p=(0.25, 0.5, 0.75)):
    x = pd.to_numeric(x, errors="coerce").dropna()
    return " / ".join(f"{v:.3g}" for v in np.quantile(x, p)) if len(x) else "-"


def compare():
    us, nz = pd.read_csv(US_ROWS), pd.read_csv(NZ_ROWS)
    sp = ["NO3", "NH4", "TP", "SRP", "TURB", "DO"]
    us = us[us.what.isin(sp)]
    for d in (us, nz):
        d["per_year"] = d.N / d.years
        d["mdt_ratio"] = d.sponge_mdt80 / d.raw_mdt80
    print(f"# New Zealand records: {len(nz)} from {nz.site.nunique()} gauges; US development records with the same "
          f"constituents: {len(us)} from {us.site.nunique()} sites. Quartiles 25 / 50 / 75%.")
    print(f"{'':34s} {'New Zealand':>24s} {'US':>24s}")
    for col, lab in [("N", "sample dates"), ("years", "years"), ("per_year", "samples per year"),
                     ("cens_frac", "share censored"), ("beta", "persistence beta"),
                     ("nugget_frac", "nugget share")]:
        print(f"{lab:34s} {q(nz[col]):>24s} {q(us[col]):>24s}")
    # detectable trends: %/decade for the logged constituents; DO (not logged) is in mg/L per decade
    a, b = nz[nz.what != "DO"], us[us.what != "DO"]
    for col, lab in [("raw_mdt80", "MDT80 as measured, %/decade"), ("sponge_mdt80", "MDT80 flow+storage, %/decade"),
                     ("mdt_ratio", "MDT ratio flow+storage / raw")]:
        print(f"{lab + ' (no DO)':34s} {q(a[col]):>24s} {q(b[col]):>24s}")
    a, b = nz[nz.what == "DO"], us[us.what == "DO"]
    for col, lab in [("raw_mdt80", "DO MDT80 as measured, mg/L/dec"), ("sponge_mdt80", "DO MDT80 flow+storage, mg/L/dec")]:
        print(f"{lab:34s} {q(a[col]):>24s} {q(b[col]):>24s}")
    print("\nShare of records with confidence in direction C > 0.90 (as measured / flow-adjusted / flow+storage):")
    for nm, d in (("New Zealand", nz), ("US", us)):
        print(f"  {nm:12s} " + " / ".join(f"{(pd.to_numeric(d[f'{k}_pdir'], errors='coerce') > 0.90).mean():.0%}"
                                          for k in ("raw", "flow", "sponge")))
    print("\nBy constituent, medians NZ vs US (MDT80 flow+storage in %/decade, DO in mg/L per decade):")
    for s in sp:
        a, b = nz[nz.what == s], us[us.what == s]
        print(f"  {s:5s} n {len(a):3d} vs {len(b):3d}; beta {a.beta.median():.2f} vs {b.beta.median():.2f}; "
              f"nugget {a.nugget_frac.median():.2f} vs {b.nugget_frac.median():.2f}; "
              f"years {a.years.median():.0f} vs {b.years.median():.0f}; samples/yr {a.per_year.median():.0f} vs "
              f"{b.per_year.median():.0f}; MDT80 {a.sponge_mdt80.median():.3g} vs {b.sponge_mdt80.median():.3g}")


if __name__ == "__main__":
    if sys.argv[1] == "compare":
        compare()
    else:
        run(Path(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 4,
            int(sys.argv[4]) if len(sys.argv) > 4 else 499)
