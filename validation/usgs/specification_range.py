"""Do the conclusions depend on the analysis settings? The trend tests of site_report, rerun on the 77 records
with one reasonable alternative setting at a time.

Settings (reference = site_report's defaults):
  reference    2 seasonal harmonics; storage terms S90, S1095; log Q, (log Q)^2, log Q x time; nugget share
               prior Beta(1.2, 3) capped at 0.8; power-law noise; null at the H1 fit
  harm1/harm3  1 or 3 seasonal harmonics
  taus_short   storage terms S60, S730          (flow- and storage-adjusted model only)
  taus_long    storage terms S180, S1825        (flow- and storage-adjusted model only)
  noquad       no (log Q)^2 term                (models with flow terms only)
  flatprior    flat prior on the nugget share
  widenugget   nugget share allowed up to 0.97 (engine.ETA_GRID_WIDE)
  robust       robust noise family with the posterior null (noise="robust", null="h1post")
  outer_short  outer scale of the power law M = 32,768 days (90 years; at least twice the record span) instead of
               65,536
  outer_long   outer scale M = 262,144 days (718 years)
Models: as measured (raw), flow-adjusted (flow), flow- and storage-adjusted (sponge). Same seed per record in every
setting, B = 299 (as trend_designs.py).

Usage: python specification_range.py run OUTDIR CACHE [B];   python specification_range.py score OUTDIR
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
import usgs_data as ud  # noqa: E402
import fgta_wq as fw  # noqa: E402
from fgta_wq.design import harmonics, trend_column  # noqa: E402
from fgta_wq.engine import ETA_GRID_WIDE  # noqa: E402

MODELS = ["raw", "flow", "sponge"]
SPECS = {
    "reference": {},
    "harm1": {"K": 1}, "harm3": {"K": 3},
    "taus_short": {"taus": (60.0, 730.0), "only": ["sponge"]},
    "taus_long": {"taus": (180.0, 1825.0), "only": ["sponge"]},
    "noquad": {"quadratic": False, "only": ["flow", "sponge"]},
    "flatprior": {"engine": {"nugget_frac_prior": None}},
    "widenugget": {"engine": {"eta_grid": ETA_GRID_WIDE}},
    "robust": {"engine": {"noise": "robust"}, "null": "h1post"},
    "outer_short": {"engine": {"M": 32768}},
    "outer_long": {"engine": {"M": 262144}},
}


def designs(t, qday, qv, spec):
    K = spec.get("K", 2)
    base = np.column_stack([np.ones(t.size), harmonics(t, K)])
    F = fw.flow_features(qday, qv, t.astype(int), taus=spec.get("taus", (90.0, 1095.0)),
                         quadratic=spec.get("quadratic", True), cq_drift=True)
    return {"raw": base, "flow": np.column_stack([base, F["flow"]]),
            "sponge": np.column_stack([base, F["flow"], F["sponge"]])}


def run_one(args):
    w, q, lab, sp, cache, outdir, B = args
    f = outdir / f"{lab}_{sp}.json"
    row = json.loads(f.read_text()) if f.exists() else {}
    if row is None:
        return None
    data = ud.load_series(w, q, sp, cache)
    if data is None:
        f.write_text("null")
        return None
    _, t, y, _, _, _ = data
    qd = ud.fetch_daily_q(q, ud.Q0, ud.WQ1, cache)
    qday = ((pd.to_datetime(qd["date"]) - ud.EPOCH).dt.days).to_numpy()
    tr = trend_column(t)
    row.update(site=lab, species=sp, N=int(t.size), log10=sp != "DO")
    for nm, spec in SPECS.items():
        todo = [m for m in spec.get("only", MODELS) if f"p_{m}_{nm}" not in row]
        if not todo:
            continue
        X = designs(t, qday, qd["q"].to_numpy(), spec)
        for m in todo:
            r = fw.signal_test(t, y, X[m], tr, B=B, rng=np.random.default_rng(zlib.crc32(f"{lab}{sp}".encode())),
                               null=spec.get("null", "h1"), **spec.get("engine", {}))
            row.update({f"est_{m}_{nm}": r.estimate, f"se_{m}_{nm}": r.se, f"p_{m}_{nm}": r.p_boot,
                        f"mdt_{m}_{nm}": r.mdt(0.8), f"beta_{m}_{nm}": r.fit_h1.beta})
        f.write_text(json.dumps(row))
    return row


def score(outdir: Path):
    T = pd.DataFrame([r for r in (json.loads(p.read_text()) for p in sorted(outdir.glob("*.json"))) if r])
    T.to_csv(ud.ROWS / "specification_range_rows.csv", index=False)
    lg = T.log10.astype(bool)
    out = [f"# Trend conclusions under alternative settings, {len(T)} records ({int(lg.sum())} log10), alpha = 0.05",
           "Against the reference setting: rank correlation and sign agreement of the trend estimates; records whose"
           " significance changes (gained / lost); significant in both but opposite signs; median ratio of the"
           " detectable trend (log10 records); median change in beta."]
    for m in MODELS:
        ref_sig = T[f"p_{m}_reference"] < 0.05
        out.append(f"\n## {m}: {int(ref_sig.sum())} records significant with the reference setting")
        out.append(f"{'setting':11s} {'rank r':>6s} {'same sign':>9s} {'gained':>6s} {'lost':>5s} {'flipped':>7s} "
                   f"{'MDT ratio':>9s} {'d beta':>7s}")
        stable = ref_sig.copy()
        for nm, spec in SPECS.items():
            if nm == "reference" or m not in spec.get("only", MODELS):
                continue
            a, b = T[f"est_{m}_reference"], T[f"est_{m}_{nm}"]
            sig = T[f"p_{m}_{nm}"] < 0.05
            stable &= sig & (np.sign(a) == np.sign(b))
            out.append(f"{nm:11s} {stats.spearmanr(a, b)[0]:6.2f} {np.mean(np.sign(a) == np.sign(b)):9.0%} "
                       f"{int((sig & ~ref_sig).sum()):6d} {int((~sig & ref_sig).sum()):5d} "
                       f"{int((sig & ref_sig & (np.sign(a) != np.sign(b))).sum()):7d} "
                       f"{(T.loc[lg, f'mdt_{m}_{nm}'] / T.loc[lg, f'mdt_{m}_reference']).median():9.2f} "
                       f"{(T[f'beta_{m}_{nm}'] - T[f'beta_{m}_reference']).median():+7.2f}")
        cols = [f"p_{m}_{nm}" for nm, s in SPECS.items() if m in s.get("only", MODELS)]
        nsig = (T[cols] < 0.05).sum(axis=1)
        out.append(f"significant under every setting: {int(stable.sum())} of {int(ref_sig.sum())}; under at least "
                   f"one setting: {int((nsig > 0).sum())}; distribution of the number of settings (of {len(cols)}) "
                   f"giving p < 0.05: " + ", ".join(f"{k}: {v}" for k, v in nsig.value_counts().sort_index().items()))
        for _, r in T[(nsig > 0) & (nsig < len(cols))].iterrows():
            out.append(f"  {r.site:12s} {r.species:5s} p: " + " ".join(f"{r[c]:.3f}" for c in cols))
    return "\n".join(out)


if __name__ == "__main__":
    stage, outdir = sys.argv[1], Path(sys.argv[2])
    if stage == "score":
        print(score(outdir))
        sys.exit()
    cache = Path(sys.argv[3])
    B = int(sys.argv[4]) if len(sys.argv) > 4 else 299
    outdir.mkdir(parents=True, exist_ok=True)
    jobs = [(w, q, lab, sp, cache, outdir, B) for w, q, lab in ud.SITES for sp in ud.SPECIES]
    with ProcessPoolExecutor(int(os.environ.get("NWORK", 4))) as ex:
        for r in ex.map(run_one, jobs):
            if r:
                print(f"# done {r['site']} {r['species']}", file=sys.stderr, flush=True)
