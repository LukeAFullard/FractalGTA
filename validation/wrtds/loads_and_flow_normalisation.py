"""Daily and annual loads with bands (fgta_wq.decompose_bands) and flow-normalised change, against EGRET.

For the series of compare_prediction.py with a meaningful load (NO3, NH4, TP, SRP, SSC, DOC; not DO or turbidity),
in the same WORK directory:
  egret  full-record WRTDS and WRTDS-K annual fluxes (egret_flux.R -> egret_flux.csv)
  fgta   decompose_bands with the recommended design (rich flow terms + storage + trend), B = 200 draws, daily grid
         from the start of the first sample's water year to the last sample; load = 2.446576 * Q[cfs] * C[mg/L]
         (kg/day). Writes fgta_bands.csv (water-year table) and fgta_daily.npz (daily bands) per series, and the
         flow-normalised flux and concentration: fgta_fn.csv, fgta_fn_change.csv.
  score  agreement of annual mean flux (kg/day) with WRTDS / WRTDS-K and band widths -> loads_output.txt,
         loads_rows.csv
  score_fn  flow-normalised change against WRTDS -> flow_normalised_output.txt, flow_normalised_rows.csv
  egret_gfn / fgta_gfn / score_gfn   generalised flow normalisation (moving 15-yr flow window, windowSide 7):
         EGRET runSeries on the full-record surface (egret_gfn.R -> egret_gfn.csv) vs decompose_bands(fn_window=7)
         (fgta_gfn_change.csv): total FN change, its C-Q part (stationary FN) and flow-regime part
         -> moving_window_output.txt, moving_window_rows.csv
Usage:  python loads_and_flow_normalisation.py egret WORK RSCRIPT [jobs]
        python loads_and_flow_normalisation.py fgta WORK CACHE [jobs]
        python loads_and_flow_normalisation.py fgta_plain WORK CACHE [jobs]   (design sensitivity: plain flow terms)
        python loads_and_flow_normalisation.py score WORK
        python loads_and_flow_normalisation.py score_fn WORK
        python loads_and_flow_normalisation.py egret_gfn WORK RSCRIPT [jobs]
        python loads_and_flow_normalisation.py fgta_gfn WORK CACHE [jobs]
        python loads_and_flow_normalisation.py score_gfn WORK
"""
from __future__ import annotations

import os
import subprocess
import sys
import warnings
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import compare_prediction as ac  # noqa: E402
import fgta_wq as fw  # noqa: E402
from fgta_wq.bands import _water_years  # noqa: E402

LOAD_SPECIES = ("NO3", "NH4", "TP", "SRP", "SSC", "DOC")
KG_DAY = 2.446576          # mg/L x ft^3/s -> kg/day


def series_dirs(work: Path):
    return sorted(p for p in work.iterdir() if p.is_dir() and p.name.rsplit("_", 1)[1] in LOAD_SPECIES)


def egret_one(args):
    sdir, rscript = args
    if not (sdir / "egret_flux.csv").exists():
        subprocess.run([rscript, str(HERE / "egret_flux.R"), str(sdir), "200"], check=False,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return sdir.name


def prep_series(sdir, cache, rich=True):
    """Samples, flow features and the daily grid (start of the first sample's water year to the last sample)."""
    lab, sp = sdir.name.rsplit("_", 1)
    w, q = next((w, q) for w, q, l in ac.ud.SITES if l == lab)
    g, t, y, _, _, _ = ac.ud.load_series(w, q, sp, cache)
    qd = ac.ud.fetch_daily_q(q, ac.ud.Q0, ac.ud.WQ1, cache)
    qday = ((pd.to_datetime(qd["date"]) - ac.ud.EPOCH).dt.days).to_numpy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        feats = fw.flow_features(qday, qd["q"].to_numpy(), t.astype(int), taus=(90.0, 1095.0), rich=rich)
    full = feats["day"]
    lq10 = np.interp(full, qday, np.log10(qd["q"].to_numpy()))
    d0 = pd.Timestamp(ac.ud.EPOCH) + pd.Timedelta(days=int(t.min()))
    wy0 = pd.Timestamp(year=d0.year - (0 if d0.month >= 10 else 1), month=10, day=1)
    a = max(int((wy0 - ac.ud.EPOCH).days), int(full[0]))
    b = int(t.max())
    s = (full >= a) & (full <= b)
    daily = {"day": full[s], "flow": feats["flow_daily"][s], "sponge": feats["sponge_daily"][s]}
    return t, y, feats, daily, 10 ** lq10[s]


def fgta_one(args, rich=True):
    sdir, cache = args
    tag = "" if rich else "_plain"
    if (sdir / f"fgta_bands{tag}.csv").exists():
        return sdir.name
    t, y, feats, daily, qs = prep_series(sdir, cache, rich)
    r = fw.decompose_bands(t, y, {"flow": feats["flow"], "sponge": feats["sponge"]}, daily, B=200,
                           rng=zlib.crc32(sdir.name.encode()), q=qs, log_base=10.0, load_factor=KG_DAY,
                           flow_normalise=("flow", "sponge") if rich else (),
                           block_names={"flow": feats["flow_names"], "sponge": feats["sponge_names"]})
    A = r.annual
    i = {p: r.probs.index(p) for p in (0.05, 0.5, 0.95)}
    tab = pd.DataFrame({"water_year": A["year"], "n_days": A["n_days"], "q_mean": A["q_mean"]})
    for k in ("load", "conc_mean", "conc_fw"):
        for p, nm in ((0.05, "lo"), (0.5, "med"), (0.95, "hi")):
            v = A[k][i[p]]
            tab[f"{k}_{nm}"] = v / A["n_days"] if k == "load" else v          # load as mean kg/day
    tab["beta"] = r.fit.beta
    tab.to_csv(sdir / f"fgta_bands{tag}.csv", index=False)
    if not rich:
        return sdir.name
    F = r.fn
    fn = pd.DataFrame({"water_year": F["year"]})
    for k in ("flux", "conc"):
        for p, nm in ((0.05, "lo"), (0.5, "med"), (0.95, "hi")):
            fn[f"fn_{k}_{nm}"] = F[k][i[p]]
            fn[f"fn_{k}_smooth_rel_{nm}"] = F[f"{k}_smooth_rel"][i[p]]
    fn.to_csv(sdir / "fgta_fn.csv", index=False)
    ch = {"site": sdir.name.rsplit("_", 1)[0], "species": sdir.name.rsplit("_", 1)[1],
          "year0": int(F["year"][0]), "year1": int(F["year"][-1])}
    for k in ("flux", "conc"):
        for p, nm in ((0.05, "lo"), (0.5, "med"), (0.95, "hi")):
            ch[f"{k}_change_{nm}"] = float(F[f"{k}_change_pct"][i[p]])
            ch[f"{k}_per_decade_{nm}"] = float(F[f"{k}_change_per_decade_pct"][i[p]])
        ch[f"p_{k}_decrease"] = F[f"p_{k}_decrease"]
    pd.DataFrame([ch]).to_csv(sdir / "fgta_fn_change.csv", index=False)
    keep = ["conc", "slow", "trend", "fractal_slow", "flow", "sponge", "seasonal", "load"]
    np.savez_compressed(sdir / "fgta_daily.npz", day=r.day, probs=np.array(r.probs),
                        **{k: r.bands[k].astype(np.float32) for k in keep},
                        t=t, y=y, theta=r.theta_draws)
    return sdir.name


GFN_W = 7


def egret_gfn_one(args):
    sdir, rscript = args
    if not (sdir / "egret_gfn.csv").exists():
        subprocess.run([rscript, str(HERE / "egret_gfn.R"), str(sdir), str(GFN_W)], check=False,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return sdir.name


def fgta_gfn_one(args):
    """Same fit and draws as fgta_one (same seed), flow-normalised with a moving flow window."""
    sdir, cache = args
    if (sdir / "fgta_gfn_change.csv").exists():
        return sdir.name
    t, y, feats, daily, qs = prep_series(sdir, cache, True)
    r = fw.decompose_bands(t, y, {"flow": feats["flow"], "sponge": feats["sponge"]}, daily, B=200,
                           rng=zlib.crc32(sdir.name.encode()), q=qs, log_base=10.0, load_factor=KG_DAY,
                           flow_normalise=("flow", "sponge"), fn_window=GFN_W,
                           block_names={"flow": feats["flow_names"], "sponge": feats["sponge_names"]})
    F, i = r.fn, {p: r.probs.index(p) for p in (0.05, 0.5, 0.95)}
    fn = pd.DataFrame({"water_year": F["year"]})
    for k in ("flux", "conc"):
        for p, nm in ((0.05, "lo"), (0.5, "med"), (0.95, "hi")):
            fn[f"gfn_{k}_{nm}"] = F[k][i[p]]
            fn[f"st_{k}_{nm}"] = F[f"{k}_stationary"][i[p]]
    fn.to_csv(sdir / "fgta_gfn.csv", index=False)
    ch = {"site": sdir.name.rsplit("_", 1)[0], "species": sdir.name.rsplit("_", 1)[1],
          "year0": int(F["year"][0]), "year1": int(F["year"][-1])}
    for k in ("flux", "conc"):
        for part in ("", "cq_", "q_"):
            for p, nm in ((0.05, "lo"), (0.5, "med"), (0.95, "hi")):
                ch[f"{k}_{part}change_{nm}"] = float(F[f"{k}_{part}change_pct"][i[p]])
        ch[f"p_{k}_decrease"] = F[f"p_{k}_decrease"]
    wy = _water_years(daily["day"], "1970-01-01")
    lq = np.log(np.maximum(qs, 1e-9))
    ch["mean_logq_last_first_window"] = float(lq[(wy > ch["year1"] - 2 * GFN_W - 1) & (wy <= ch["year1"])].mean()
                                              - lq[(wy >= ch["year0"]) & (wy < ch["year0"] + 2 * GFN_W + 1)].mean())
    pd.DataFrame([ch]).to_csv(sdir / "fgta_gfn_change.csv", index=False)
    return sdir.name


def fgta_plain_one(args):
    return fgta_one(args, rich=False)


def score(work: Path):
    rows, yrs = [], []
    for sdir in series_dirs(work):
        f1, f2 = sdir / "fgta_bands.csv", sdir / "egret_flux.csv"
        if not (f1.exists() and f2.exists()):
            continue
        lab, sp = sdir.name.rsplit("_", 1)
        m = pd.read_csv(f1).merge(pd.read_csv(f2), on=["water_year"], suffixes=("", "_eg"))
        m = m[(m.n_days >= 365) & (m.n_days_eg >= 365) & np.isfinite(m.wrtds_flux)]
        if len(m) == 0:
            continue
        m["site"], m["species"] = lab, sp
        fp = sdir / "fgta_bands_plain.csv"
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
    R.to_csv(HERE / "loads_rows.csv", index=False)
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


def score_fn(work: Path):
    """Flow-normalised change (first to last full water year): fgta smooth FN change with 90% band vs WRTDS FN."""
    rows = []
    for sdir in series_dirs(work):
        f1, f2, f3 = sdir / "fgta_fn_change.csv", sdir / "egret_flux.csv", sdir / "wrtds_annual.csv"
        if not (f1.exists() and f2.exists() and f3.exists()):
            continue
        c = pd.read_csv(f1).iloc[0].to_dict()
        fn = pd.read_csv(sdir / "fgta_fn.csv")
        eg = pd.read_csv(f2)
        eg = eg[eg.n_days >= 365]
        wa = pd.read_csv(f3)
        wa["water_year"] = np.floor(wa.DecYear).astype(int)
        y0, y1 = max(c["year0"], eg.water_year.min()), min(c["year1"], eg.water_year.max())
        g = lambda d, col, y: float(d.loc[d.water_year == y, col].iloc[0]) if (d.water_year == y).any() else np.nan
        c["wrtds_flux_change"] = 100 * (g(eg, "wrtds_fnflux", y1) / g(eg, "wrtds_fnflux", y0) - 1)
        c["wrtds_conc_change"] = 100 * (g(wa, "FNConc", y1) / g(wa, "FNConc", y0) - 1)
        c["fgta_annual_flux_change"] = 100 * (g(fn, "fn_flux_med", y1) / g(fn, "fn_flux_med", y0) - 1)
        c["same_years"] = (y0 == c["year0"]) and (y1 == c["year1"])
        rows.append(c)
    R = pd.DataFrame(rows)
    R.to_csv(HERE / "flow_normalised_rows.csv", index=False)
    from scipy.stats import spearmanr
    out = [f"# Flow-normalised change, first to last full water year; {len(R)} series "
           f"({int(R.same_years.sum())} with identical first/last years in fgta and EGRET)"]
    for k in ("flux", "conc"):
        med, lo, hi, w = R[f"{k}_change_med"], R[f"{k}_change_lo"], R[f"{k}_change_hi"], R[f"wrtds_{k}_change"]
        ok = np.isfinite(w)
        det = (lo > 0) | (hi < 0)
        out.append(f"\n## FN {k}: fgta smooth change (trend + C-Q drift) vs WRTDS FN{k.capitalize()} change")
        out.append(f"Spearman r {spearmanr(med[ok], w[ok])[0]:.2f}; same sign {np.mean(np.sign(med[ok]) == np.sign(w[ok])):.0%}; "
                   f"WRTDS change inside the fgta 90% band in {np.mean((w[ok] >= lo[ok]) & (w[ok] <= hi[ok])):.0%}; "
                   f"median fgta 90% band width {np.median(np.log((1 + hi / 100) / (1 + lo / 100))):.2f} ln units")
        out.append(f"fgta 90% band excludes 0 in {int(det.sum())}/{len(R)} series "
                   f"({int((det & (hi < 0)).sum())} decreases, {int((det & (lo > 0)).sum())} increases); "
                   f"WRTDS has the same sign in {int((det & ok & (np.sign(med) == np.sign(w))).sum())} of them")
        out.append(f"median per-decade change: fgta {R[f'{k}_per_decade_med'].median():+.1f}%; "
                   f"by species: " + ", ".join(f"{sp} {d[f'{k}_per_decade_med'].median():+.1f}%"
                                               for sp, d in R.groupby('species')))
    a = R.fgta_annual_flux_change
    ok = np.isfinite(a) & np.isfinite(R.wrtds_flux_change)
    out.append(f"\nfgta annual FN flux series (slow 1/f included, like WRTDS), end-to-end change vs WRTDS: Spearman r "
               f"{spearmanr(a[ok], R.wrtds_flux_change[ok])[0]:.2f}")
    out.append("\n# series where the fgta 90% band for the FN flux or FN concentration change excludes 0")
    for _, r in R.iterrows():
        for k in ("flux", "conc"):
            if r[f"{k}_change_lo"] > 0 or r[f"{k}_change_hi"] < 0:
                out.append(f"  {r.site:12s} {r.species:5s} FN {k:4s} {r.year0}-{r.year1}: fgta {r[f'{k}_change_med']:+6.1f}% "
                           f"[{r[f'{k}_change_lo']:+.1f}, {r[f'{k}_change_hi']:+.1f}]  P(decrease) {r[f'p_{k}_decrease']:.2f}"
                           f"   WRTDS {r[f'wrtds_{k}_change']:+6.1f}%")
    return "\n".join(out)


def score_gfn(work: Path):
    """Generalised FN change (moving flow window) and its split, fgta vs EGRET runSeries(windowSide = GFN_W)."""
    from scipy.stats import spearmanr
    rows = []
    for sdir in series_dirs(work):
        f1, f2 = sdir / "fgta_gfn_change.csv", sdir / "egret_gfn.csv"
        if not (f1.exists() and f2.exists()):
            continue
        c = pd.read_csv(f1).iloc[0].to_dict()
        eg = pd.read_csv(f2)
        g = lambda col, y: float(eg.loc[eg.water_year == y, col].iloc[0]) if (eg.water_year == y).any() else np.nan
        y0, y1 = c["year0"], c["year1"]
        for k in ("flux", "conc"):
            tot = g(f"fn{k}_gfn", y1) / g(f"fn{k}_gfn", y0)
            cq = g(f"fn{k}_st", y1) / g(f"fn{k}_st", y0)
            c[f"egret_{k}_change"], c[f"egret_{k}_cq_change"] = 100 * (tot - 1), 100 * (cq - 1)
            c[f"egret_{k}_q_change"] = 100 * (tot / cq - 1)
        rows.append(c)
    R = pd.DataFrame(rows)
    R.to_csv(HERE / "moving_window_rows.csv", index=False)
    out = [f"# Generalised flow normalisation ({2 * GFN_W + 1}-yr moving flow window, EGRET windowSide {GFN_W}); "
           f"{len(R)} series; change = last vs first full water year.",
           "# total = windowed FN change; C-Q part = stationary FN change; flow part = total / C-Q part "
           "(EGRET's CQTC and QTC, as ratios)"]
    for k in ("flux", "conc"):
        for part, lab in (("", "total"), ("cq_", "C-Q part"), ("q_", "flow part")):
            med, lo, hi = R[f"{k}_{part}change_med"], R[f"{k}_{part}change_lo"], R[f"{k}_{part}change_hi"]
            e = R[f"egret_{k}_{part}change"]
            ok = np.isfinite(e)
            det = (lo > 0) | (hi < 0)
            out.append(f"FN {k:4s} {lab:9s}: Spearman r with EGRET {spearmanr(med[ok], e[ok])[0]:.2f}; same sign "
                       f"{np.mean(np.sign(med[ok]) == np.sign(e[ok])):.0%}; EGRET inside the fgta 90% band "
                       f"{np.mean((e[ok] >= lo[ok]) & (e[ok] <= hi[ok])):.0%}; fgta band excludes 0 in "
                       f"{int(det.sum())} ({int((det & (hi < 0)).sum())} down, {int((det & (lo > 0)).sum())} up), "
                       f"EGRET same sign in {int((det & ok & (np.sign(med) == np.sign(e))).sum())}; median |change| "
                       f"fgta {med.abs().median():.1f}%, EGRET {e.abs().median():.1f}%")
    dq = R.mean_logq_last_first_window
    out.append(f"\nflow regime: mean ln Q of the last minus the first {2 * GFN_W + 1}-yr window: median {dq.median():+.2f} "
               f"(IQR {dq.quantile(.25):+.2f} to {dq.quantile(.75):+.2f}); Spearman r with the fgta flow part of FN "
               f"flux {spearmanr(dq, R.flux_q_change_med)[0]:.2f}")
    sw = np.sign(R.flux_change_med) != np.sign(R.flux_cq_change_med)
    out.append(f"series where the windowed and stationary FN flux changes differ in sign: {int(sw.sum())}")
    out.append("\n# series where the fgta 90% band for the flow part of the FN flux change excludes 0")
    for _, r in R.iterrows():
        if r.flux_q_change_lo > 0 or r.flux_q_change_hi < 0:
            out.append(f"  {r.site:12s} {r.species:5s} {r.year0}-{r.year1}: total {r.flux_change_med:+6.1f}% "
                       f"= C-Q {r.flux_cq_change_med:+6.1f}% x flow {r.flux_q_change_med:+6.1f}% "
                       f"[{r.flux_q_change_lo:+.1f}, {r.flux_q_change_hi:+.1f}]   EGRET: total {r.egret_flux_change:+6.1f}%, "
                       f"C-Q {r.egret_flux_cq_change:+6.1f}%, flow {r.egret_flux_q_change:+6.1f}%")
    return "\n".join(out)


if __name__ == "__main__":
    stage, work = sys.argv[1], Path(sys.argv[2])
    if stage == "score":
        print(score(work))
        sys.exit()
    if stage == "score_fn":
        print(score_fn(work))
        sys.exit()
    if stage == "score_gfn":
        print(score_gfn(work))
        sys.exit()
    arg = sys.argv[3]
    jobs = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    fn = {"egret": egret_one, "fgta": fgta_one, "fgta_plain": fgta_plain_one, "egret_gfn": egret_gfn_one,
          "fgta_gfn": fgta_gfn_one}[stage]
    with ProcessPoolExecutor(jobs) as ex:
        for nm in ex.map(fn, [(d, arg if stage.startswith("egret") else Path(arg)) for d in series_dirs(work)]):
            print(nm, flush=True)
