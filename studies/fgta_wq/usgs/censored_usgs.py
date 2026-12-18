"""Roadmap C2, real data: trends in the censored USGS series with the censoring-aware test.

Series: every site x species with N >= 100 and at least 5% of samples below the reporting limit, including those
the original study excluded (> 40% censored). For each, flow-adjusted and sponge-normalised trend models
(as in run_usgs_fgta_wq.py) are tested three ways:
  old       independent-errors Tobit imputation on [1, season, logQ, trend], then signal_test
            (the original pipeline; numbers recomputed here with the same B for a like-for-like comparison)
  krig      kriging imputation (fgta_wq.impute_censored), then signal_test
  krig+cb   censored_signal_test(method="kriging"): bootstrap replicates censored at the same limits and re-imputed
Reporting limits are recorded only on censored samples. The limit in force at each sample date is taken from the
nearest censored sample in time; an uncensored value reported below that limit lowers the limit at its own date.
Also listed: the years in which the median limit changed by more than x1.5 (as in step_scan_usgs.py).

Usage: python censored_usgs.py OUTDIR CACHE [B]     (resumable: one cens_{site}_{species}.csv per series)
"""
from __future__ import annotations

import copy
import os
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
import run_usgs_fgta_wq as ru  # noqa: E402
import usgs_data as ud  # noqa: E402
from step_scan_usgs import dl_changes  # noqa: E402
import fgta_wq as fw  # noqa: E402
from fgta_wq.censor import censored_signal_test, impute_censored  # noqa: E402
from fgta_wq.design import harmonics, trend_column  # noqa: E402


def load_censored(wq_site, q_site, sp, cache):
    """Like run_usgs_fgta_wq.load_series, but keeps censored values at their limit, returns the limit per sample,
    and has no censoring cap. None if N < 100 or censoring < 5%."""
    pcode, use_log = ru.SPECIES[sp]
    raw = ud.fetch_samples(wq_site, pcode, ru.WQ0, ru.WQ1, cache)
    if len(raw) == 0:
        return None
    g, _, _ = ud.tidy_samples(raw)
    if len(g) < 100 or g.censored.mean() < 0.05:
        return None
    qd = ud.fetch_daily_q(q_site, ru.Q0, ru.WQ1, cache)
    qd["date"] = pd.to_datetime(qd["date"])
    qday = ((qd["date"] - ru.EPOCH).dt.days).to_numpy()
    g["date"] = pd.to_datetime(g["date"])
    g = g[(g.date >= qd.date.min()) & (g.date <= qd.date.max())].reset_index(drop=True)
    t = ((g["date"] - ru.EPOCH).dt.days).to_numpy().astype(float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        feats = fw.flow_features(qday, qd["q"].to_numpy(), t.astype(int), taus=(90.0, 1095.0))
    v = g["value"].to_numpy().astype(float)
    y = np.log10(v) if use_log else v
    cens = g["censored"].to_numpy(bool)
    tc, dc = t[cens], y[cens]
    j = np.abs(t[:, None] - tc[None, :]).argmin(axis=1)          # nearest censored sample in time
    dl = dc[j]
    dl = np.where(cens, y, np.minimum(dl, y))                     # a reported value below the limit lowers it
    return g, t, y, cens, dl, feats, use_log


def run_series(args):
    wq_site, q_site, label, sp, cache, B, out = args
    f = out / f"cens_{label}_{sp}.csv"
    if f.exists():
        return pd.read_csv(f).iloc[0].to_dict() if f.stat().st_size > 1 else None
    data = load_censored(wq_site, q_site, sp, cache)
    if data is None:
        f.write_text("")
        return None
    g, t, y, cens, dl, feats, use_log = data
    one, H, tr = np.ones((t.size, 1)), harmonics(t, 2), trend_column(t)
    designs = {"flow": np.column_stack([one, H, feats["flow"]]),
               "sponge": np.column_stack([one, H, feats["flow"], feats["sponge"]])}
    disp = (lambda b: fw.pct_per_decade(b)) if use_log else (lambda b: 10.0 * b)
    row = dict(site=label, species=sp, N=t.size, cens_frac=float(cens.mean()), log10=use_log,
               dl_change_years=" ".join(str(v) for v in dl_changes(wq_site, sp, cache)))
    X_old = np.column_stack([one, H, feats["flow"][:, :1], tr])
    y_old = fw.tobit_impute(y, cens, X_old)
    def on(eng, yy):                      # the engine's eigendecompositions with another data vector
        e = copy.copy(eng)
        e.y, e.z = yy, eng.U0.T @ yy
        return e

    for name, X0 in designs.items():
        X = np.column_stack([X0, tr])
        seed = zlib.crc32(f"c2{label}{sp}{name}".encode())
        eng_i = fw.FractalEngine(t, y, X)                       # imputation engine (full design)
        eng = fw.FractalEngine(t, y, X0, tr[:, None])           # test engine
        yk, fk = impute_censored(t, y, cens, dl, X, method="kriging", engine=eng_i)
        res = {"old": fw.signal_test(t, y_old, X0, tr, B=B, rng=seed, engine=on(eng, y_old)),
               "krig": fw.signal_test(t, yk, X0, tr, B=B, rng=seed, engine=on(eng, yk)),
               "krigcb": censored_signal_test(t, y, cens, dl, X0, tr, B=B, rng=seed, method="kriging",
                                              engines=(eng_i, on(eng, y)))}
        for k, r in res.items():
            row.update({f"{name}_{k}_slope": disp(r.estimate), f"{name}_{k}_lo": disp(r.ci95[0]),
                        f"{name}_{k}_hi": disp(r.ci95[1]), f"{name}_{k}_p": r.p_boot,
                        f"{name}_{k}_beta": r.fit_h1.beta})
    pd.DataFrame([row]).to_csv(f, index=False)
    return row


if __name__ == "__main__":
    out, cache = Path(sys.argv[1]), Path(sys.argv[2])
    B = int(sys.argv[3]) if len(sys.argv) > 3 else 499
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(w, q, lab, sp, cache, B, out) for w, q, lab in ru.SITES for sp in ru.SPECIES]
    with ProcessPoolExecutor(int(os.environ.get("NWORK", 4))) as ex:
        rows = [r for r in ex.map(run_series, jobs) if r is not None]
    d = pd.DataFrame(rows).sort_values("cens_frac")
    d.to_csv(HERE / "censored_usgs_rows.csv", index=False)
    print(f"# Censored USGS series (>= 5% below the reporting limit), B = {B}; slopes in % per decade (mg/L per decade "
          f"for DO); old = independent Tobit imputation + standard bootstrap; krig = kriging imputation; "
          f"krig+cb = censoring-aware bootstrap")
    for name in ("flow", "sponge"):
        print(f"\n## {name} model")
        print(f"   {'series':20s} {'cens':>5s} {'N':>5s} {'limit changes':>22s} | "
              f"{'old: slope [95% CI] p':>30s} | {'krig: slope p':>15s} | {'krig+cb: slope [95% CI] p':>30s} | "
              f"{'beta old/krig':>13s}")
        for _, r in d.iterrows():
            cell = lambda k: f"{r[f'{name}_{k}_slope']:+6.1f} [{r[f'{name}_{k}_lo']:+6.1f}, {r[f'{name}_{k}_hi']:+6.1f}] {r[f'{name}_{k}_p']:.3f}"
            print(f"   {r.site + ' ' + r.species:20s} {r.cens_frac:5.2f} {int(r.N):5d} {str(r.dl_change_years):>22s} | "
                  f"{cell('old'):>30s} | {r[f'{name}_krig_slope']:+6.1f} {r[f'{name}_krig_p']:.3f} | {cell('krigcb'):>30s} | "
                  f"{r[f'{name}_old_beta']:.2f}/{r[f'{name}_krigcb_beta']:.2f}")
        for k, lab in (("old", "old"), ("krig", "kriging"), ("krigcb", "kriging + censoring-aware bootstrap")):
            print(f"   p < 0.05 with {lab}: {(d[f'{name}_{k}_p'] < 0.05).sum()} of {len(d)}")
