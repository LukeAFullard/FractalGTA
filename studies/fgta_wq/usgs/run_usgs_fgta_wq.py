"""Real-data trial of fgta_wq on the notebook's 10 USGS rivers x 8 species (1995-2025 grabs,
daily discharge from 1985 for a 10-year storage burn-in).

For every series:
  * beta (alias-exact REML) under three mean models: raw (season), flow-adjusted (season + same-day Q),
    sponge-normalised (+ S90 + S1095); and flow-adjusted on routine (non-storm) samples only.
  * bootstrap-calibrated trend tests (B replicates) under the same three models.
  * a joint decomposition: level + seasonal + flow + sponge + trend + fractal + noise.

Usage: python run_usgs_fgta_wq.py OUTDIR [B] [CACHE] [--redo-decomposition]
(results are cached per series as row_*.json; --redo-decomposition recomputes only the decomposition)
"""
from __future__ import annotations

import json
import os
import zlib
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import usgs_data as ud  # noqa: E402
import fgta_wq as fw  # noqa: E402
from fgta_wq.design import harmonics, trend_column  # noqa: E402

SITES = [
    ("01491000", "01491000", "Choptank"), ("01578310", "01578310", "Susquehanna"),
    ("01594440", "01594440", "Patuxent"), ("01646580", "01646500", "Potomac"),
    ("01668000", "01668000", "Rappahannock"), ("01673000", "01673000", "Pamunkey"),
    ("01674500", "01674500", "Mattaponi"), ("02035000", "02035000", "James"),
    ("02041650", "02041650", "Appomattox"), ("06892350", "06892350", "Kansas"),
]
SPECIES = {"NO3": ("00631", True), "NH4": ("00608", True), "TP": ("00665", True), "SRP": ("00671", True),
           "SSC": ("80154", True), "TURB": ("63680", True), "DO": ("00300", False), "DOC": ("00681", True)}
WQ0, WQ1, Q0 = "1995-01-01", "2025-12-31", "1985-01-01"
EPOCH = pd.Timestamp("1970-01-01")


def load_series(wq_site, q_site, sp, cache):
    """Fetch (cached) and prepare one series. Returns None if it fails the inclusion rules (N >= 100,
    censoring <= 40%), else (samples table, t days, y (log10 unless DO, Tobit-imputed), flow features,
    replicate log10 variance, number of replicate pairs)."""
    pcode, use_log = SPECIES[sp]
    raw = ud.fetch_samples(wq_site, pcode, WQ0, WQ1, cache)
    if len(raw) == 0:
        return None
    g, rep_var, n_rep = ud.tidy_samples(raw)
    if len(g) < 100 or g.censored.mean() > 0.4:
        return None
    qd = ud.fetch_daily_q(q_site, Q0, WQ1, cache)
    qd["date"] = pd.to_datetime(qd["date"])
    qday = ((qd["date"] - EPOCH).dt.days).to_numpy()
    g["date"] = pd.to_datetime(g["date"])
    g = g[(g.date >= qd.date.min()) & (g.date <= qd.date.max())].reset_index(drop=True)
    t = ((g["date"] - EPOCH).dt.days).to_numpy().astype(float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        feats = fw.flow_features(qday, qd["q"].to_numpy(), t.astype(int), taus=(90.0, 1095.0))
    y = np.log10(g["value"].to_numpy()) if use_log else g["value"].to_numpy().astype(float)
    if g.censored.any():
        X = np.column_stack([np.ones(t.size), harmonics(t, 2), feats["flow"][:, :1], trend_column(t)])
        y = fw.tobit_impute(y, g.censored.to_numpy(), X)
    return g, t, y, feats, rep_var, n_rep


def run_one(args):
    wq_site, q_site, label, sp, B, cache, outdir = args
    pcode, use_log = SPECIES[sp]
    done = outdir / f"row_{label}_{sp}.json"
    decomp_only = False
    if done.exists():                       # resumable: one result file per series
        prev = json.loads(done.read_text())
        if prev is None or not REDO_DECOMP or "error" in prev:
            return prev
        decomp_only = True
    try:
        data = load_series(wq_site, q_site, sp, cache)
        if data is None:
            done.write_text(json.dumps(None))
            return None
        g, t, y, feats, rep_var, n_rep = data
        H = harmonics(t, 2)
        one = np.ones((t.size, 1))
        tr = trend_column(t)
        designs = {
            "raw": np.column_stack([one, H]),
            "flow": np.column_stack([one, H, feats["flow"]]),
            "sponge": np.column_stack([one, H, feats["flow"], feats["sponge"]]),
        }
        row = dict(site=label, species=sp, N=t.size, years=(t.max() - t.min()) / 365.25,
                   storm_frac=float(g.storm.mean()), cens_frac=float(g.censored.mean()), n_rep=n_rep)
        rng = np.random.default_rng(zlib.crc32(f"{label}{sp}".encode()))
        if decomp_only:
            row = {k: v for k, v in prev.items() if not k.startswith("share_")}
        for name, X0 in (designs.items() if not decomp_only else []):
            r = fw.signal_test(t, y, X0, tr, B=B, rng=rng)
            f = r.fit_h1
            row.update({f"beta_{name}": f.beta, f"beta_lo_{name}": f.beta_ci95[0], f"beta_hi_{name}": f.beta_ci95[1],
                        f"nug_{name}": f.nugget_fraction, f"slope_{name}": r.estimate, f"se_{name}": r.se,
                        f"lo_{name}": r.ci95[0], f"hi_{name}": r.ci95[1], f"p_{name}": r.p_boot,
                        f"pplug_{name}": r.p_plugin, f"pdir_{name}": r.p_direction, f"cat_{name}": r.category,
                        f"inc_{name}": r.p_increase >= 0.5})
        # routine-only beta (storm-targeted grabs removed), flow-adjusted model incl. trend
        m = ~g.storm.to_numpy()
        if m.sum() >= 80 and not decomp_only:
            Xr = np.column_stack([designs["flow"], tr])[m]
            fr = fw.estimate_beta(t[m], y[m], Xr)
            row.update(beta_routine=fr.beta, beta_lo_routine=fr.beta_ci95[0], beta_hi_routine=fr.beta_ci95[1], N_routine=int(m.sum()))
        if rep_var is not None and use_log and not decomp_only:
            fa = fw.estimate_beta(t, y, np.column_stack([designs["flow"], tr]), nugget_prior=(rep_var, 0.75))
            row.update(beta_qa=fa.beta, rep_var=rep_var)
        # decomposition
        day0, day1 = int(t.min()), int(t.max())
        dsel = (feats["day"] >= day0) & (feats["day"] <= day1)
        dec = fw.decompose(t, y, {"flow": feats["flow"], "sponge": feats["sponge"]},
                           block_names={"flow": feats["flow_names"], "sponge": feats["sponge_names"]},
                           daily={"day": feats["day"][dsel], "flow": feats["flow_daily"][dsel],
                                  "sponge": feats["sponge_daily"][dsel]})
        for k, v in dec.variance_share.items():
            row[f"share_{k}"] = v
        for k, (c, s, nm) in dec.coef.items():
            if k in ("flow", "sponge"):
                for ci, si, n_ in zip(c, s, nm):
                    row[f"coef_{n_}"] = ci
                    row[f"coefse_{n_}"] = si
        np.savez_compressed(outdir / f"dec_{label}_{sp}.npz", t=t, y=y, storm=g.storm.to_numpy(),
                            **{f"c_{k}": v for k, v in dec.components.items()},
                            **{f"d_{k}": v for k, v in dec.daily.items()}, use_log=use_log)
        row = {k: (v.item() if isinstance(v, np.generic) else v) for k, v in row.items()}
        done.write_text(json.dumps(row))
        return row
    except Exception as e:  # keep the batch going; report failures
        return dict(site=label, species=sp, error=repr(e)[:300])


REDO_DECOMP = "--redo-decomposition" in sys.argv

if __name__ == "__main__":
    sys.argv = [a for a in sys.argv if a != "--redo-decomposition"]
    outdir = Path(sys.argv[1]); outdir.mkdir(parents=True, exist_ok=True)
    B = int(sys.argv[2]) if len(sys.argv) > 2 else 299
    cache = Path(sys.argv[3]) if len(sys.argv) > 3 else outdir / "cache"
    # pre-fetch serially (be polite to the API), then analyse in parallel
    for wq_s, q_s, lab in SITES:
        ud.fetch_daily_q(q_s, Q0, WQ1, cache)
        for sp, (pc, _) in SPECIES.items():
            try:
                ud.fetch_samples(wq_s, pc, WQ0, WQ1, cache)
            except Exception as e:
                print(f"fetch failed {lab} {sp}: {e}", flush=True)
    jobs = [(w, q, lab, sp, B, cache, outdir) for w, q, lab in SITES for sp in SPECIES]
    rows = []
    with ProcessPoolExecutor(4) as ex:
        for r in ex.map(run_one, jobs):
            if r is not None:
                rows.append(r)
                print(r.get("site"), r.get("species"), "ERROR " + r["error"] if "error" in r else
                      f"N={r['N']} beta raw/flow/sponge={r['beta_raw']:.2f}/{r['beta_flow']:.2f}/{r['beta_sponge']:.2f} "
                      f"p flow={r['p_flow']:.3f} sponge={r['p_sponge']:.3f}", flush=True)
    pd.DataFrame(rows).to_csv(outdir / "usgs_fgta_wq_results.csv", index=False)
