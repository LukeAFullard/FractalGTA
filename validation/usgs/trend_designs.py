"""Which flow terms for the trend tests? Calibration on real rivers (placebo test) and power, for seven designs.

Seven designs, all built with fgta_wq.flow_features exactly as site_report builds them (level + 2 harmonics + ...):
  raw            no flow terms                                          (site_report's 'as measured' model)
  flow           log Q, (log Q)^2                                       (plain)
  flow_drift     flow + log Q x centred time                            (site_report's flow-adjusted model)
  rich_flow      rich=True: + (log Q)^3, log Q x season, log Q x time
  sponge         flow + S90 + S1095
  sponge_drift   flow_drift + S90 + S1095                               (site_report's flow- and storage-adjusted model)
  rich_sponge    rich_flow + S90 + S1095

Stages (resumable per series in OUTDIR):
  trends   the trend test under every design on the same data, B and seed: estimate, SE, p, MDT80, beta
  placebo  the placebo test of placebo_calibration.py (12 independent synthetic 1/f^b covariates per series, true
           effect zero, the same placebos) with raw, flow_drift, sponge_drift and rich_flow as the mean model (+ trend)
Each design has its own seed, so a design added later leaves the others' results unchanged; a rerun computes only
the designs missing from a series' file.
  score    summary (save as trend_designs_output.txt); writes trend_designs_rows.csv, trend_designs_placebo_rows.csv

Usage: python trend_designs.py trends|placebo OUTDIR CACHE [B];   python trend_designs.py score OUTDIR
Records and y from usgs_data.load_series (at most 40% censored; non-detects Tobit-imputed).
"""
from __future__ import annotations

import json
import os
import sys
import warnings
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import placebo_calibration as pc  # noqa: E402
import usgs_data as ud  # noqa: E402
import fgta_wq as fw  # noqa: E402
from fgta_wq.design import harmonics, trend_column  # noqa: E402

DESIGNS = ["raw", "flow", "flow_drift", "rich_flow", "sponge", "sponge_drift", "rich_sponge"]
PLACEBO_DESIGNS = ["flow_drift", "sponge_drift", "rich_flow", "raw"]
REF = {"raw": "flow"}                      # comparison design for the MDT and SE ratios (else plain flow / sponge)
FLAGS = {"flow": {}, "flow_drift": {"cq_drift": True}, "rich_flow": {"rich": True}}


def load(w, q, sp, cache):
    data = ud.load_series(w, q, sp, cache)
    if data is None:
        return None
    g, t, y, _, _, _ = data
    qd = ud.fetch_daily_q(q, ud.Q0, ud.WQ1, cache)
    qday = ((pd.to_datetime(qd["date"]) - ud.EPOCH).dt.days).to_numpy()
    base = np.column_stack([np.ones(t.size), harmonics(t, 2)])
    X = {"raw": base}
    for nm, kw in FLAGS.items():
        F = fw.flow_features(qday, qd["q"].to_numpy(), t.astype(int), taus=(90.0, 1095.0), **kw)
        X[nm] = np.column_stack([base, F["flow"]])
        X[nm.replace("flow", "sponge")] = np.column_stack([base, F["flow"], F["sponge"]])
    return t, y, X, sp != "DO"


def trends_one(args):
    w, q, lab, sp, cache, outdir, B = args
    f = outdir / f"trend_{lab}_{sp}.json"
    row = json.loads(f.read_text()) if f.exists() else {}
    todo = [nm for nm in DESIGNS if f"p_{nm}" not in (row or {})]
    if row is None or not todo:
        return row
    d = load(w, q, sp, cache)
    if d is None:
        f.write_text("null")
        return None
    t, y, X, log10 = d
    tr = trend_column(t)
    row.update(site=lab, species=sp, N=int(t.size), log10=log10)
    for nm in todo:
        r = fw.signal_test(t, y, X[nm], tr, B=B, rng=np.random.default_rng(zlib.crc32(f"{lab}{sp}".encode())))
        row.update({f"slope_{nm}": r.estimate, f"se_{nm}": r.se, f"lo_{nm}": r.ci95[0], f"hi_{nm}": r.ci95[1],
                    f"p_{nm}": r.p_boot, f"mdt_{nm}": r.mdt(0.8), f"beta_{nm}": r.fit_h1.beta})
    f.write_text(json.dumps(row))
    return row


def placebo_one(args):
    w, q, lab, sp, cache, outdir, B = args
    f = outdir / f"placebo_{lab}_{sp}.json"
    rows = json.loads(f.read_text()) if f.exists() else None
    done = {r["design"] for r in rows or []}
    todo = [nm for nm in PLACEBO_DESIGNS if nm not in done]
    if (rows is not None and not rows) or not todo:      # [] marks a series that does not qualify
        return rows
    d = load(w, q, sp, cache)
    if d is None:
        f.write_text("[]")
        return []
    t, y, X, _ = d
    rng = np.random.default_rng(zlib.crc32(f"placebo{lab}{sp}".encode()))      # same placebos as placebo_calibration.py
    pls = [(b, k, pc.placebo(b, t, rng)) for b in pc.PLACEBO_BETAS for k in range(4)]
    rows = rows or []
    for nm in todo:
        X0 = np.column_stack([X[nm], trend_column(t)])
        base = fw.FractalEngine(t, y, X0, pls[0][2][:, None])
        brng = np.random.default_rng(zlib.crc32(f"boot{lab}{sp}{nm}".encode()))
        for b, k, x1 in pls:
            r = fw.signal_test(t, y, X0, x1, B=B, rng=brng, engine=base.with_signal(x1[:, None]))
            rows.append(dict(site=lab, species=sp, design=nm, N=int(t.size), placebo_beta=b, draw=k,
                             p_boot=r.p_boot, p_plug=r.p_plugin))
    f.write_text(json.dumps(rows))
    return rows


def score(outdir: Path):
    out = []
    T = pd.DataFrame([r for r in (json.loads(p.read_text()) for p in sorted(outdir.glob("trend_*.json"))) if r])
    if len(T):
        T.to_csv(ud.ROWS / "trend_designs_rows.csv", index=False)
        lg = T.log10.astype(bool)
        out.append(f"# Trend tests under seven flow designs, {len(T)} series ({int(lg.sum())} log10; MDT80 in % per "
                   f"decade for those)")
        out.append(f"{'design':14s} {'p<0.05':>7s} {'median MDT80':>13s} {'MDT vs plain':>13s} {'SE vs plain':>12s} "
                   f"{'median beta':>12s}")
        pct = lambda b: 100 * (10 ** (10 * b) - 1)
        for nm in DESIGNS:
            ref = REF.get(nm, "flow" if "flow" in nm else "sponge")
            out.append(f"{nm:14s} {int((T[f'p_{nm}'] < 0.05).sum()):4d}/{len(T)} "
                       f"{np.median(pct(T.loc[lg, f'mdt_{nm}'])):12.1f}% "
                       f"{(T.loc[lg, f'mdt_{nm}'] / T.loc[lg, f'mdt_{ref}']).median():13.2f} "
                       f"{(T[f'se_{nm}'] / T[f'se_{ref}']).median():12.2f} {T[f'beta_{nm}'].median():12.2f}")
        for a, b in [("raw", "flow_drift"), ("raw", "sponge_drift"), ("flow", "flow_drift"), ("rich_flow", "flow_drift"), ("sponge", "sponge_drift"),
                     ("rich_sponge", "sponge_drift")]:
            sa, sb = T[f"slope_{a}"], T[f"slope_{b}"]
            sig_a, sig_b = T[f"p_{a}"] < 0.05, T[f"p_{b}"] < 0.05
            z = (sb - sa) / T[f"se_{a}"]
            out.append(f"\n## {a} -> {b}")
            out.append(f"Spearman r of slopes {stats.spearmanr(sa, sb)[0]:.2f}; same sign "
                       f"{np.mean(np.sign(sa) == np.sign(sb)):.0%}; median |change| {np.median(np.abs(z)):.2f} SE; "
                       f"MDT smaller with {b} in {int((T.loc[lg, f'mdt_{b}'] < T.loc[lg, f'mdt_{a}']).sum())}/"
                       f"{int(lg.sum())}")
            out.append(f"significance: both {int((sig_a & sig_b).sum())}, only {a} {int((sig_a & ~sig_b).sum())}, "
                       f"only {b} {int((~sig_a & sig_b).sum())}, neither {int((~sig_a & ~sig_b).sum())}")
            for _, r in T[sig_a != sig_b].iterrows():
                out.append(f"  {r.site:12s} {r.species:5s} {a}: {r[f'slope_{a}']:+.4f} (p {r[f'p_{a}']:.3f})  "
                           f"{b}: {r[f'slope_{b}']:+.4f} (p {r[f'p_{b}']:.3f})")
    P = [r for p in sorted(outdir.glob("placebo_*.json")) for r in json.loads(p.read_text())]
    if P:
        P = pd.DataFrame(P)
        P.to_csv(ud.ROWS / "trend_designs_placebo_rows.csv", index=False)
        out.append(f"\n# Placebo test (the placebos of placebo_calibration.py), target 5%; "
                   f"{P.groupby(['site', 'species']).ngroups} series x 12 placebos per design")
        if not ud.NZ:     # the reference is from the US development records
            out.append("reference, plain sponge design (placebo_calibration.py): 5.3% (3.8-6.9)")
        for nm, D in P.groupby("design", sort=False):
            D = D.assign(r=D.p_boot < 0.05)
            lo, hi = pc.cluster_ci(D, "r")
            out.append(f"{nm:14s} bootstrap {100 * D.r.mean():.1f}% ({100 * lo:.1f}-{100 * hi:.1f}); by placebo b: "
                       + ", ".join(f"{b}: {100 * g.r.mean():.1f}%" for b, g in D.groupby("placebo_beta"))
                       + f"; plug-in {100 * (D.p_plug < 0.05).mean():.1f}%")
            out.append(f"{'':14s} by species: " + ", ".join(f"{sp} {100 * g.r.mean():.1f}%"
                                                            for sp, g in D.groupby("species")))
            out.append(f"{'':14s} p-value quantiles 5/10/25/50%: "
                       + " ".join(f"{x:.3f}" for x in np.quantile(D.p_boot, [0.05, 0.1, 0.25, 0.5])))
    return "\n".join(out)


if __name__ == "__main__":
    stage, outdir = sys.argv[1], Path(sys.argv[2])
    if stage == "score":
        print(score(outdir))
        sys.exit()
    cache = Path(sys.argv[3])
    B = int(sys.argv[4]) if len(sys.argv) > 4 else (299 if stage == "trends" else 199)
    outdir.mkdir(parents=True, exist_ok=True)
    jobs = [(w, q, lab, sp, cache, outdir, B) for w, q, lab in ud.SITES for sp in ud.SPECIES
            if not ud.left_out(lab, sp, stage)]
    fn = trends_one if stage == "trends" else placebo_one
    with ProcessPoolExecutor(int(os.environ.get("NWORK", 4))) as ex:
        for r in ex.map(fn, jobs):
            if r:
                rr = r[0] if isinstance(r, list) else r
                print(f"# done {rr['site']} {rr['species']}", file=sys.stderr, flush=True)
