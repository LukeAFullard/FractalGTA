"""Check R3 (and R4 on real records) of validation/simulation/SEN_SLOPE_REVISION_PROTOCOL.md: placebo test of the
studentised Sen test (withdrawn; frozen in validation/simulation/sen_revision.py) on real records with no non-detects.

Record sets (each the placebo set of its earlier test, usgs_data.left_out):
  usgs     the USGS development records (validation/usgs)              fresh for the Sen option
  holdout  the USGS holdout records (validation/holdout)               fresh
  nz       the records of the first New Zealand test (validation/nz)   fresh
  lawa     the LAWA placebo set of stage 1 (validation/nz/lawa)        seen; must pass too
Placebos: the 12 of placebo_calibration.py per record (b = 0.5, 1.0, 1.5; 4 each; the same series as the earlier
placebo tests), Sen and seasonal Sen of y against the placebo, B = 199 refitted replicates, three models: measured
(intercept + 2 harmonics), flow-adjusted (+ log Q, (log Q)^2, log Q x time) and storage-adjusted (+ storage terms of
90 and 1095 days); the trend column is in each design and is removed with the flow and storage terms.

Usage: python sen_placebo_revision.py run SET OUT CACHE [workers]
       python sen_placebo_revision.py score usgs=OUT1 holdout=OUT2 nz=OUT3 lawa=OUT4 > sen_placebo_revision_output.txt
"""
from __future__ import annotations

import json
import os
import sys
import warnings
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

SETS = {"usgs": "", "holdout": "holdout", "nz": "nz", "lawa": "lawa"}
FRESH = ("usgs", "holdout", "nz")
if len(sys.argv) > 2 and sys.argv[1] == "run":
    os.environ["FGTA_SITES"] = SETS[sys.argv[2]]
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
B = 199


def one(args):
    w, q, lab, sp, cache, out = args
    f = out / f"{lab}_{sp}.json"
    if f.exists():
        return json.loads(f.read_text())
    import MannKS
    import placebo_calibration as pc
    import usgs_data as ud
    import fgta_wq as fw
    sys.path.insert(0, str(HERE.parent / "simulation"))
    import sen_revision as srv              # the revised Sen test, frozen (withdrawn from the package)
    from fgta_wq.design import harmonics, trend_column
    from fgta_wq.sen import months, sen_slope
    data = ud.load_series(w, q, sp, cache)
    if data is None or data[0].censored.any():
        res = dict(site=lab, species=sp, skip="censored" if data is not None else "not in the placebo set")
        f.write_text(json.dumps(res))
        return res
    g, t, y, _, _, _ = data
    qd = ud.fetch_daily_q(q, ud.Q0, ud.WQ1, cache)
    qday = ((pd.to_datetime(qd["date"]) - ud.EPOCH).dt.days).to_numpy()
    base = np.column_stack([np.ones(t.size), harmonics(t, 2)])
    F = fw.flow_features(qday, qd["q"].to_numpy(), t.astype(int), taus=(90.0, 1095.0), cq_drift=True)
    X = {"measured": base, "flow": np.column_stack([base, F["flow"]]),
         "storage": np.column_stack([base, F["flow"], F["sponge"]])}
    tr = trend_column(t)
    res = dict(site=lab, species=sp, N=int(t.size), rows=[])
    dt = ud.EPOCH + pd.to_timedelta(t, unit="D")
    res["r4"] = dict(sen=sen_slope(t, y), mk=float(MannKS.trend_test(y, dt).slope_per_second * 86400),
                     ssen=sen_slope(t, y, months(t)),
                     mks=float(MannKS.seasonal_trend_test(y, dt, season_type="month").slope_per_second * 86400))
    rng = np.random.default_rng(zlib.crc32(f"placebo{lab}{sp}".encode()))       # the same placebos as before
    pls = [(b, k, pc.placebo(b, t, rng)) for b in pc.PLACEBO_BETAS for k in range(4)]
    for nm, X1 in X.items():
        X0 = np.column_stack([X1, tr])
        adjust = np.arange(5, X0.shape[1])            # flow / storage terms and the trend (last column)
        for b, k, x1 in pls:
            dr = srv.sen_draws(t, y, X0, x1, adjust, B, zlib.crc32(f"sen2{lab}{sp}{nm}{b}{k}".encode()))
            for seas in (False, True):
                r = srv.sen_test(t, y, X0, x1, adjust=adjust, seasonal=seas, draws=dr)
                res["rows"].append(dict(model=nm, estimator="seasonal_sen" if seas else "sen", placebo_beta=b,
                                        draw=k, p=r.p_boot))
    f.write_text(json.dumps(res))
    return res


def run(name, out, cache, workers):
    import usgs_data as ud
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(w, q, lab, sp, cache, out) for w, q, lab in ud.SITES for sp in ud.SPECIES
            if not ud.left_out(lab, sp, "placebo")]
    print(f"{name}: {len(jobs)} placebo-set candidates", flush=True)
    with ProcessPoolExecutor(workers) as ex:
        for i, r in enumerate(ex.map(one, jobs)):
            if i % 20 == 0:
                print(i, r["site"], r["species"], r.get("skip", r.get("N")), flush=True)


def gauge(site, name):
    return f"{name}:{site.rsplit('_', 1)[1] if name in ('nz', 'lawa') else site}"


def boot_rate(P, n=2000, seed=1):
    groups = [g.rej.to_numpy() for _, g in P.groupby("gauge")]
    rng = np.random.default_rng(seed)
    vals = [np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]).mean() for _ in range(n)]
    return np.quantile(vals, [0.025, 0.975])


def score(dirs):
    print(__doc__.split("Usage:")[0].rstrip())
    rows, r4 = [], []
    for name, d in dirs.items():
        R = [json.loads(p.read_text()) for p in sorted(Path(d).glob("*.json"))]
        used = [r for r in R if "skip" not in r]
        skips = pd.Series([r["skip"] for r in R if "skip" in r]).value_counts()
        print(f"\n{name}: {len(R)} candidates, {len(used)} used (no non-detects); skipped: "
              + (", ".join(f"{k} {v}" for k, v in skips.items()) or "none"))
        rows += [dict(set=name, site=r["site"], species=r["species"], gauge=gauge(r["site"], name), **x)
                 for r in used for x in r["rows"]]
        r4 += [r["r4"] for r in used]
    P = pd.DataFrame(rows)
    P["rej"] = P.p <= 0.05
    P.to_csv(HERE / "sen_placebo_revision_rows.csv", index=False)

    print("\nR3. Placebo false positives at alpha = 0.05 (target 5%; criterion 2.5-7.5%), 95% interval from resampling "
          "gauges")
    ok = True
    groups = [("fresh (pooled)", P[P.set.isin(FRESH)], True), ("lawa", P[P.set == "lawa"], True)] + \
             [(s, P[P.set == s], False) for s in FRESH]
    for title, Q, decides in groups:
        if not len(Q):
            print(f"  {title}: no records")
            ok &= not decides
            continue
        print(f"  {title} ({Q.drop_duplicates(['site', 'species']).shape[0]} records, {Q.gauge.nunique()} gauges)"
              + ("" if decides else ", reported"))
        for (m, e), g in Q.groupby(["model", "estimator"], sort=False):
            lo, hi = boot_rate(g)
            rate = 100 * g.rej.mean()
            if decides:
                ok &= 2.5 <= rate <= 7.5
            byb = ", ".join(f"b {b}: {100 * h.rej.mean():.1f}%" for b, h in g.groupby("placebo_beta"))
            print(f"    {m:9s} {e:13s} {rate:5.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]  ({byb}; {len(g)} tests)")
    print(f"R3: {'PASS' if ok else 'FAIL'}")
    S = pd.DataFrame(r4)
    rel = lambda a, b: (np.abs(S[a] - S[b]) / np.maximum(np.abs(S[b]), 1e-300)).max()
    worst = max(rel("sen", "mk"), rel("ssen", "mks"))
    print(f"\nR4 (real records): largest relative difference from MannKS {worst:.2e} over {len(S)} records -> "
          f"{'PASS' if worst <= 1e-9 else 'FAIL'}")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]), int(sys.argv[5]) if len(sys.argv) > 5 else 2)
    else:
        score(dict(a.split("=", 1) for a in sys.argv[2:]))
