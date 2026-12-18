"""Final results table: fgta_wq.site_report on every USGS series, with the final defaults.

Differences from the first 77-series table (usgs_fgta_wq_results.csv, kept as recorded):
  - censored values: kriging imputation and censoring-aware tests (C2) instead of Tobit imputation; the censoring
    cap rises from 40% to 60% (Kansas NH4, 58%, enters);
  - trend tests with log Q, (log Q)^2 and a drifting C-Q slope (trend_flow="drift", drift_design_usgs.py); the
    richer flow terms (rich=True) for flow normalisation;
  - every trend carries its minimum detectable trend and a detected / no-change / inconclusive category (C3,
    margin +-25% per decade, DO +-0.25 mg/L per decade), at alpha 0.05;
  - unknown-date step scan (B3), flow-normalised concentration and flux change (C1), catchment memory (C5).
Per series (resumable, OUT dir): a JSON row, the plain-English summary, the figure and the travel-time profiles
(for pooling) and the pickled report. Then final_usgs_table.md, final_usgs_rows.csv, final_usgs_reports.md and
final_usgs_output.txt (counts and a comparison
with the first table).
Usage: python final_usgs.py [workers] [B]   |   python final_usgs.py redraw       OUT: $FINAL_OUT (default scratch), data cache: $USGS_CACHE
"""
import json
import pickle
import os
import sys
import time
import traceback
import warnings
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_usgs_fgta_wq as ru  # noqa: E402
import usgs_data as ud  # noqa: E402
import fgta_wq as fw  # noqa: E402

DATA = Path(os.environ.get("USGS_CACHE", "/tmp/claude-0/s/424234741324/scratchpad/usgs/cache"))
OUT = Path(os.environ.get("FINAL_OUT", "/tmp/claude-0/s/424234741324/scratchpad/final_usgs"))
UNITS = {"NO3": "mg/L as N", "NH4": "mg/L as N", "TP": "mg/L as P", "SRP": "mg/L as P", "SSC": "mg/L",
         "TURB": "FNU", "DO": "mg/L", "DOC": "mg/L"}
NUTRIENTS = ("NO3", "NH4", "TP", "SRP")
KG_DAY = 2.446576            # mg/L x ft^3/s -> kg/day
MAX_CENS = 0.6


def load(wq_site, q_site, sp):
    """Samples with censored values at their limit, limits, storm flags and the daily flow record."""
    pcode, use_log = ru.SPECIES[sp]
    raw = ud.fetch_samples(wq_site, pcode, ru.WQ0, ru.WQ1, DATA)
    if len(raw) == 0:
        return None
    g, _, _ = ud.tidy_samples(raw)
    qd = ud.fetch_daily_q(q_site, ru.Q0, ru.WQ1, DATA)
    qd["date"] = pd.to_datetime(qd["date"])
    g["date"] = pd.to_datetime(g["date"])
    g = g[(g.date >= qd.date.min()) & (g.date <= qd.date.max())].reset_index(drop=True)
    if len(g) < 100 or g.censored.mean() > MAX_CENS:
        return None
    t = ((g["date"] - ru.EPOCH).dt.days).to_numpy().astype(float)
    v = g["value"].to_numpy().astype(float)
    y = np.log10(v) if use_log else v
    cens = g["censored"].to_numpy(bool)
    qday = ((qd["date"] - ru.EPOCH).dt.days).to_numpy()
    return t, y, cens, g["storm"].to_numpy(bool), qday, qd["q"].to_numpy(), use_log


def run(args):
    w, q, lab, sp, B = args
    f = OUT / f"{lab}_{sp}.json"
    if f.exists():
        return json.loads(f.read_text())
    d = load(w, q, sp)
    if d is None:
        f.write_text("null")
        return None
    t, y, cens, storm, qday, qv, use_log = d
    t0 = time.time()
    try:
        rep = fw.site_report(t, y, qday, qv, censored=cens if cens.any() else None, storm=storm, name=lab, what=sp,
                             units=UNITS[sp], log10=use_log, margin_pct_per_decade=25.0, margin_per_decade=0.25,
                             B=B, sources=sp in NUTRIENTS, washout=sp != "DO", load_factor=KG_DAY, flux_units="kg/day",
                             rng=zlib.crc32(f"{lab}_{sp}".encode()))
    except Exception:                                    # noqa: BLE001
        row = dict(site=lab, what=sp, errors="report failed: " + traceback.format_exc()[-300:])
        f.write_text(json.dumps(row))
        return row
    row = rep.row()
    row["seconds"] = round(time.time() - t0)
    (OUT / f"{lab}_{sp}.md").write_text(rep.summary() + "\n")
    (OUT / f"{lab}_{sp}.pkl").write_bytes(pickle.dumps(rep))          # redraw figures without re-running
    rep.figure(OUT / f"{lab}_{sp}.png", dpi=110)
    (OUT / f"{lab}_{sp}_ttd.json").write_text(json.dumps({k: p.to_dict() for k, p in rep.ttd.items()}))
    f.write_text(json.dumps(row))
    return row


def washout_columns(r):
    """Washout columns recomputed from the stored travel-time profiles (fgta_wq.report.washout_row)."""
    f = OUT / f"{r['site']}_{r['what']}_ttd.json"
    if not f.exists():
        return {}
    prof = {k: fw.TTDProfile.from_dict(v) for k, v in json.loads(f.read_text()).items()}
    out = {}
    for k, p in prof.items():
        out.update(fw.report.washout_row(k, fw.washout_envelope(p)))
    if "flow" in prof and pd.notna(r.get("flow_indep_share")):
        ps = (r["flow_indep_share"], r["flow_indep_lo"], r["flow_indep_hi"])
        out.update(fw.report.washout_row("two_speed", fw.washout_envelope(prof["flow"], point_share=ps)))
    return out


CAT = {"decrease": "down", "increase": "up", "no change > margin": "flat", "inconclusive": "?"}


def _f(v, fmt="+.0f"):
    return "" if pd.isna(v) else format(v, fmt)


def _wash(r):
    fast, slow = r.get("washout_flow_t50_fast"), r.get("washout_flow_t50_slow")
    if pd.isna(fast):
        return ""
    yr = lambda v: f"{v * 365.25:.0f} d" if v < 1 / 12 else (f"{v * 12:.0f} mo" if v < 1 else f"{v:.1f} yr")
    if r.get("washout_flow_open_slow") and fast < 1 / 365.25:
        return "unbounded"
    if r.get("washout_flow_open_slow"):
        return f">= {yr(fast)}"
    if r.get("washout_flow_open_fast"):
        return f"<= {yr(slow)}"
    return f"{yr(fast)} to {yr(slow)}"


def table_md(d):
    """One line per series: the final results table."""
    head = ("| Site | Species | N | Cens. | beta (95%) | Trend, flow+storage-adj. (95% CI) | Category: measured / flow / "
            "flow+storage | MDT80 | FN conc. change (90%) | Step (p) | Flow-memory half-life, d (95%) | "
            "Flow-indep. share (95%) | Zero-input half-time |")
    L = [head, "|" + "|".join(["---"] * (head.count("|") - 1)) + "|"]
    for _, r in d.sort_values(["site", "what"]).iterrows():
        u = "%" if str(r.trend_units).startswith("%") else ""
        cat = " / ".join(CAT.get(r[f"{k}_category"], "") for k in ("raw", "flow", "sponge"))
        mem = (f"{r.mem_half_life_d:.0f} ({max(r.mem_lo_d, 1):.0f}-{r.mem_hi_d:.0f})" if r.mem_p < 0.05
               else "none") if pd.notna(r.get("mem_p")) else ""
        fi = (f"{100 * r.flow_indep_share:.0f}% ({100 * r.flow_indep_lo:.0f}-{100 * r.flow_indep_hi:.0f})"
              if pd.notna(r.get("flow_indep_share")) else "")
        fn = (f"{r.fn_conc_change:+.0f}% ({r.fn_conc_lo90:+.0f}, {r.fn_conc_hi90:+.0f})"
              if pd.notna(r.get("fn_conc_change")) else "")
        step = (f"{r.step_day[:7]} ({r.step_p:.2f})" if r.step_p < 0.05 else f"none ({r.step_p:.2f})") \
            if pd.notna(r.get("step_p")) else ""
        L.append(f"| {r.site} | {r.what} | {r.N} | {100 * r.cens_frac:.0f}% | {r.beta:.2f} ({r.beta_lo:.2f} to {r.beta_hi:.2f}) "
                 f"| {r.sponge_trend:+.3g}{u} ({r.sponge_lo:+.3g}, {r.sponge_hi:+.3g}) | {cat} | "
                 f"{r.sponge_mdt80:.3g}{u} | {fn} | {step} | {mem} | {fi} | {_wash(r)} |")
    return "\n".join(L)


def report(rows):
    d = pd.DataFrame(rows)
    w = pd.DataFrame([washout_columns(r) for r in rows])
    d = pd.concat([d.drop(columns=[c for c in d if c.startswith("washout_")]), w], axis=1)
    d.to_csv(HERE / "final_usgs_rows.csv", index=False)
    (HERE / "final_usgs_table.md").write_text(
        "# Final results table: 10 USGS rivers x 8 species (fgta_wq.site_report)\n\n"
        "Trend units: % per decade (DO: mg/L per decade). Category: up / down = change detected (alpha 0.05); "
        "flat = no change larger than the margin (+-25% per decade; DO +-0.25 mg/L); ? = inconclusive. "
        "MDT80: change detectable with 80% power, flow- and storage-adjusted model. FN: flow-normalised "
        "concentration, first to last water year. Step: unknown-date step scan. Zero-input half-time: thought "
        "experiment from this site alone (>= : lower limit only, the slow end is open).\n\n" + table_md(d) + "\n")
    with open(HERE / "final_usgs_reports.md", "w") as fh:
        fh.write("# Standard site reports, USGS rivers (fgta_wq.site_report)\n\n")
        for _, r in d.iterrows():
            p = OUT / f"{r.site}_{r.what}.md"
            if p.exists():
                fh.write(p.read_text() + "\n")
    print(__doc__.split("Usage")[0])
    ok = d[d.errors.fillna("").str.len() == 0] if "errors" in d else d
    print(f"series: {len(d)} (parts with errors in {len(d) - len(ok)}); censoring-aware: "
          f"{int(d.censoring_aware.sum())}; median run time {d.seconds.median():.0f} s")
    print("\n## Trend categories (alpha 0.05, margin +-25% per decade; DO +-0.25 mg/L per decade)")
    for k in ("raw", "flow", "sponge"):
        print(f"{fw.report.MODEL_LABEL[k]:28s}", d[f"{k}_category"].value_counts().to_dict())
    print("\nby species, flow- and storage-adjusted model:")
    print(pd.crosstab(d.what, d.sponge_category).to_string())
    print("\nmedian minimum detectable trend (80% power):",
          {k: round(float(d.loc[d.trend_units.str.startswith('%'), f'{k}_mdt80'].median()), 1) for k in ('raw', 'flow', 'sponge')},
          "% per decade (log species)")
    print(f"median beta {d.beta.median():.2f}; beta CI width median {(d.beta_hi - d.beta_lo).median():.2f}")
    print("\n## Abrupt changes (step scan, p < 0.05):", int((d.step_p < 0.05).sum()), "series;",
          "beyond a linear trend:", int((d.beyond_trend_p < 0.05).sum()), f"(expected by chance ~{0.05 * len(d):.1f})")
    if "fn_conc_change" in d:
        fn = d.dropna(subset=["fn_conc_change"])
        print(f"\n## Flow-normalised change ({len(fn)} series): concentration decrease with P >= 0.95 in "
              f"{int((fn.fn_conc_pdecrease >= 0.95).sum())}, increase (P(decrease) <= 0.05) in "
              f"{int((fn.fn_conc_pdecrease <= 0.05).sum())}; flux decrease {int((fn.fn_flux_pdecrease >= 0.95).sum())}, "
              f"increase {int((fn.fn_flux_pdecrease <= 0.05).sum())}")
    print(f"\n## Memory: flow memory detected in {int((d.mem_p < 0.05).sum())}; slower memory in "
          f"{int((d.mem_slow_p < 0.05).sum())}; flow-independent share > 5% (lower limit) in "
          f"{int((d.flow_indep_lo > 0.05).sum())} of {int(d.flow_indep_share.notna().sum())} nutrient series")
    # comparison with the first table
    old = pd.read_csv(HERE / "usgs_fgta_wq_results.csv").rename(columns={"species": "what"})
    m = d.merge(old, on=["site", "what"], how="left", suffixes=("", "_old"))
    print("\n## Against the first table (same series)")
    for k in ("raw", "flow", "sponge"):
        sig_new = m[f"{k}_p"] < 0.05
        sig_old = m[f"p_{k}"] < 0.05
        both = m[f"p_{k}"].notna()
        print(f"{fw.report.MODEL_LABEL[k]:28s} significant now {int(sig_new[both].sum())}, before "
              f"{int(sig_old[both].sum())}; changed {int((sig_new != sig_old)[both].sum())}: "
              + ", ".join(f"{r.site} {r.what} ({r[f'p_{k}']:.3f} -> {r[f'{k}_p']:.3f})"
                          for _, r in m[both & (sig_new != sig_old)].iterrows()))
    new_series = m[m["p_flow"].isna()]
    if len(new_series):
        print("series not in the first table:", ", ".join(f"{r.site} {r.what}" for _, r in new_series.iterrows()))
    print(f"beta: median change {np.nanmedian(m.beta - m.beta_flow):+.2f} vs the first table's flow-adjusted beta")


def redraw(dpi=110):
    """Redraw every figure from the saved reports (no re-analysis): python final_usgs.py redraw"""
    for f in sorted(OUT.glob("*.pkl")):
        pickle.loads(f.read_bytes()).figure(f.with_suffix(".png"), dpi=dpi)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "redraw":
        redraw()
        sys.exit()
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    B = int(sys.argv[2]) if len(sys.argv) > 2 else 499
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(w, q, lab, sp, B) for w, q, lab in ru.SITES for sp in ru.SPECIES]
    with ProcessPoolExecutor(workers) as ex:
        rows = [r for r in ex.map(run, jobs, chunksize=1) if r is not None]
    report(rows)
