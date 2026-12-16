"""Roadmap C1 on real data: daily/annual loads with bands from fgta_wq.decompose_bands, against EGRET.

For the A4 series with a meaningful load (NO3, NH4, TP, SRP, SSC, DOC; not DO or turbidity):
  egret  full-record WRTDS and WRTDS-K annual fluxes (c1_egret_flux.R -> egret_flux.csv)
  fgta   decompose_bands with the recommended design (rich flow terms + sponge + trend), B = 200 draws, daily grid
         from the start of the first sample's water year to the last sample; load = 2.446576 * Q[cfs] * C[mg/L]
         (kg/day). Writes c1_bands.csv (water-year table) and c1_daily.npz (daily bands) per series.
  score  agreement of annual mean flux (kg/day) with WRTDS / WRTDS-K and band widths -> c1_loads_output.txt,
         c1_loads_rows.csv
Usage:  python c1_loads_usgs.py egret WORK RSCRIPT [jobs]
        python c1_loads_usgs.py fgta WORK CACHE [jobs]
        python c1_loads_usgs.py fgta_plain WORK CACHE [jobs]   (design sensitivity: plain flow terms)
        python c1_loads_usgs.py score WORK
"""
from __future__ import annotations

import os
import subprocess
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
import a4_compare as ac  # noqa: E402
import fgta_wq as fw  # noqa: E402

LOAD_SPECIES = ("NO3", "NH4", "TP", "SRP", "SSC", "DOC")
KG_DAY = 2.446576          # mg/L x ft^3/s -> kg/day


def series_dirs(work: Path):
    return sorted(p for p in work.iterdir() if p.is_dir() and p.name.rsplit("_", 1)[1] in LOAD_SPECIES)


def egret_one(args):
    sdir, rscript = args
    if not (sdir / "egret_flux.csv").exists():
        subprocess.run([rscript, str(HERE / "c1_egret_flux.R"), str(sdir), "200"], check=False,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return sdir.name


def fgta_one(args, rich=True):
    sdir, cache = args
    tag = "" if rich else "_plain"
    if (sdir / f"c1_bands{tag}.csv").exists():
        return sdir.name
    lab, sp = sdir.name.rsplit("_", 1)
    w, q = next((w, q) for w, q, l in ac.ru.SITES if l == lab)
    g, t, y, _, _, _ = ac.ru.load_series(w, q, sp, cache)
    qd = ac.ud.fetch_daily_q(q, ac.ru.Q0, ac.ru.WQ1, cache)
    qday = ((pd.to_datetime(qd["date"]) - ac.ru.EPOCH).dt.days).to_numpy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        feats = fw.flow_features(qday, qd["q"].to_numpy(), t.astype(int), taus=(90.0, 1095.0), rich=rich)
    full = feats["day"]
    lq10 = np.interp(full, qday, np.log10(qd["q"].to_numpy()))
    d0 = pd.Timestamp(ac.ru.EPOCH) + pd.Timedelta(days=int(t.min()))
    wy0 = pd.Timestamp(year=d0.year - (0 if d0.month >= 10 else 1), month=10, day=1)
    a = max(int((wy0 - ac.ru.EPOCH).days), int(full[0]))
    b = int(t.max())
    s = (full >= a) & (full <= b)
    daily = {"day": full[s], "flow": feats["flow_daily"][s], "sponge": feats["sponge_daily"][s]}
    r = fw.decompose_bands(t, y, {"flow": feats["flow"], "sponge": feats["sponge"]}, daily, B=200,
                           rng=abs(hash(sdir.name)) % 2**31, q=10 ** lq10[s], log_base=10.0, load_factor=KG_DAY)
    A = r.annual
    i = {p: r.probs.index(p) for p in (0.05, 0.5, 0.95)}
    tab = pd.DataFrame({"water_year": A["year"], "n_days": A["n_days"], "q_mean": A["q_mean"]})
    for k in ("load", "conc_mean", "conc_fw"):
        for p, nm in ((0.05, "lo"), (0.5, "med"), (0.95, "hi")):
            v = A[k][i[p]]
            tab[f"{k}_{nm}"] = v / A["n_days"] if k == "load" else v          # load as mean kg/day
    tab["beta"] = r.fit.beta
    tab.to_csv(sdir / f"c1_bands{tag}.csv", index=False)
    if not rich:
        return sdir.name
    keep = ["conc", "slow", "trend", "fractal_slow", "flow", "sponge", "seasonal", "load"]
    np.savez_compressed(sdir / "c1_daily.npz", day=r.day, probs=np.array(r.probs),
                        **{k: r.bands[k].astype(np.float32) for k in keep},
                        t=t, y=y, theta=r.theta_draws)
    return sdir.name


def fgta_plain_one(args):
    return fgta_one(args, rich=False)


def score(work: Path):
    rows, yrs = [], []
    for sdir in series_dirs(work):
        f1, f2 = sdir / "c1_bands.csv", sdir / "egret_flux.csv"
        if not (f1.exists() and f2.exists()):
            continue
        lab, sp = sdir.name.rsplit("_", 1)
        m = pd.read_csv(f1).merge(pd.read_csv(f2), on=["water_year"], suffixes=("", "_eg"))
        m = m[(m.n_days >= 365) & (m.n_days_eg >= 365) & np.isfinite(m.wrtds_flux)]
        if len(m) == 0:
            continue
        m["site"], m["species"] = lab, sp
        fp = sdir / "c1_bands_plain.csv"
        plain_ratio = np.nan
        if fp.exists():
            mp = m.merge(pd.read_csv(fp)[["water_year", "load_med"]], on="water_year", suffixes=("", "_plain"))
            plain_ratio = mp.load_med.sum() / mp.load_med_plain.sum()
        yrs.append(m)
        inside = lambda v: np.mean((v >= m.load_lo) & (v <= m.load_hi))
        rows.append(dict(site=lab, species=sp, years=len(m), beta=m.beta.iloc[0],
                         rel_width90=np.median((m.load_hi - m.load_lo) / m.load_med),
                         ratio_wrtds=np.median(m.load_med / m.wrtds_flux),
                         ratio_wrtdsk=np.median(m.load_med / m.wrtdsk_flux),
                         in_band_wrtds=inside(m.wrtds_flux), in_band_wrtdsk=inside(m.wrtdsk_flux),
                         r_log_wrtds=np.corrcoef(np.log(m.load_med), np.log(m.wrtds_flux))[0, 1],
                         r_log_wrtdsk=np.corrcoef(np.log(m.load_med), np.log(m.wrtdsk_flux))[0, 1],
                         total_ratio_wrtds=m.load_med.sum() / m.wrtds_flux.sum(),
                         total_ratio_wrtdsk=m.load_med.sum() / m.wrtdsk_flux.sum(),
                         total_ratio_plain=plain_ratio))
    R = pd.DataFrame(rows)
    R.to_csv(HERE / "c1_loads_rows.csv", index=False)
    Y = pd.concat(yrs)
    out = [f"# Water-year mean flux (kg/day): fgta_wq decompose_bands (rich flow + sponge, B = 200) vs EGRET WRTDS and "
           f"WRTDS-K; {len(R)} series, {len(Y)} series-years"]
    out.append(f"{'species':8s} {'n':>3s} {'fgta/WRTDS':>11s} {'fgta/WRTDS-K':>13s} {'r log (W)':>9s} {'r log (K)':>9s} "
               f"{'W in 90%':>8s} {'K in 90%':>8s} {'90% width':>9s}")
    for sp, d in list(R.groupby("species")) + [("all", R)]:
        out.append(f"{sp:8s} {len(d):3d} {d.total_ratio_wrtds.median():11.3f} {d.total_ratio_wrtdsk.median():13.3f} "
                   f"{d.r_log_wrtds.median():9.3f} {d.r_log_wrtdsk.median():9.3f} {d.in_band_wrtds.mean():8.0%} "
                   f"{d.in_band_wrtdsk.mean():8.0%} {d.rel_width90.median():9.2f}")
    out.append("\nfgta/WRTDS = median over series of (sum of fgta median annual fluxes / sum of WRTDS annual fluxes); "
               "r log = correlation of log annual fluxes across years within a series (median over series); "
               "'in 90%' = share of series-years where the EGRET flux lies inside the fgta 90% band; "
               "90% width = (95th - 5th percentile) / median of the fgta annual flux.")
    if R.total_ratio_plain.notna().any():
        lr = np.abs(np.log(R.total_ratio_plain))
        out.append(f"\n# design sensitivity: total flux with the rich flow terms / with the plain flow terms (log Q, (log Q)^2), "
                   f"same sponge and trend: median {R.total_ratio_plain.median():.3f}, IQR "
                   f"{R.total_ratio_plain.quantile(.25):.3f}-{R.total_ratio_plain.quantile(.75):.3f}; |change| > 10% in "
                   f"{int((lr > np.log(1.1)).sum())} of {len(R)} series, > 20% in {int((lr > np.log(1.2)).sum())}")
    out.append("\n# series with the largest disagreement (|log ratio| of total flux vs WRTDS-K)")
    R["lr"] = np.abs(np.log(R.total_ratio_wrtdsk))
    for _, r in R.sort_values("lr", ascending=False).head(8).iterrows():
        out.append(f"  {r.site:12s} {r.species:5s} fgta/WRTDS {r.total_ratio_wrtds:.2f}  fgta/WRTDS-K {r.total_ratio_wrtdsk:.2f}"
                   f"  in band W {r.in_band_wrtds:.0%} K {r.in_band_wrtdsk:.0%}  beta {r.beta:.2f}"
                   f"  rich/plain {r.total_ratio_plain:.2f}")
    return "\n".join(out)


if __name__ == "__main__":
    stage, work = sys.argv[1], Path(sys.argv[2])
    if stage == "score":
        print(score(work))
        sys.exit()
    arg = sys.argv[3]
    jobs = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    fn = {"egret": egret_one, "fgta": fgta_one, "fgta_plain": fgta_plain_one}[stage]
    with ProcessPoolExecutor(jobs) as ex:
        for nm in ex.map(fn, [(d, arg if stage == "egret" else Path(arg)) for d in series_dirs(work)]):
            print(nm, flush=True)
