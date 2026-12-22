"""Checks S3 and S4 of validation/simulation/SEN_SLOPE_PROTOCOL.md on real LAWA records.

Records: the LAWA placebo set (trend_designs.py placebo with FGTA_SITES=lawa: gauges not used in the first New
Zealand test, at most 40% non-detects), restricted to records with no non-detects (stage 1).

S3, placebo test (as placebo_calibration.py): 12 independent synthetic 1/f^b series per record (b = 0.5, 1.0, 1.5;
4 each; the same placebos as the earlier tests), sampled on the grab dates. The Sen slope and the seasonal Sen slope
(pairs within calendar months) of log10 concentration against the placebo, with fgta_wq.sen_test (B = 199), under
the three site_report models: measured (intercept + 2 harmonics), flow-adjusted (+ log Q, (log Q)^2, log Q x time)
and storage-adjusted (+ storage terms of 90 and 1095 days). The trend column is in each design (as in the earlier
placebo tests) and is removed with the flow and storage terms before the slope; the season stays in the data
(the seasonal slope blocks it). True slope 0: the rejection rate at 5% is the false-positive rate.
S4: the Sen and seasonal Sen slopes against time equal MannKS 0.8.0's on every record.

Usage: FGTA_SITES=lawa python sen_placebo.py run OUT CACHE [workers]
       FGTA_SITES=lawa python sen_placebo.py score OUT > lawa/sen_placebo_output.txt
"""
from __future__ import annotations

import json
import os
import sys
import warnings
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ["FGTA_SITES"] = "lawa"
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "usgs"))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "simulation"))
import placebo_calibration as pc  # noqa: E402
import usgs_data as ud  # noqa: E402
import fgta_wq as fw  # noqa: E402
import sen_stage1 as s1  # noqa: E402  (the stage-1 test, frozen; the package now has the revision)
from fgta_wq.design import harmonics, trend_column  # noqa: E402

MODELS = {"measured": None, "flow": {"cq_drift": True}, "storage": {"cq_drift": True}}
B = 199


def load(w, q, sp, cache):
    data = ud.load_series(w, q, sp, cache)
    if data is None:
        return None
    g, t, y, _, _, _ = data
    if g.censored.any():
        return "censored"
    qd = ud.fetch_daily_q(q, ud.Q0, ud.WQ1, cache)
    qday = ((pd.to_datetime(qd["date"]) - ud.EPOCH).dt.days).to_numpy()
    base = np.column_stack([np.ones(t.size), harmonics(t, 2)])
    F = fw.flow_features(qday, qd["q"].to_numpy(), t.astype(int), taus=(90.0, 1095.0), cq_drift=True)
    X = {"measured": base, "flow": np.column_stack([base, F["flow"]]),
         "storage": np.column_stack([base, F["flow"], F["sponge"]])}
    return t, y, X, sp != "DO"


def one(args):
    w, q, lab, sp, cache, out = args
    f = out / f"{lab}_{sp}.json"
    if f.exists():
        return json.loads(f.read_text())
    import MannKS
    d = load(w, q, sp, cache)
    if d is None or isinstance(d, str):
        res = dict(site=lab, species=sp, skip=d or "not in the placebo set")
        f.write_text(json.dumps(res))
        return res
    t, y, X, _ = d
    tr = trend_column(t)
    res = dict(site=lab, species=sp, N=int(t.size), rows=[])
    # S4: point estimates against time, ours vs MannKS
    from fgta_wq.sen import months, sen_slope
    dt = ud.EPOCH + pd.to_timedelta(t, unit="D")
    res["s4"] = dict(sen=sen_slope(t, y), mk=float(MannKS.trend_test(y, dt).slope_per_second * 86400),
                     ssen=sen_slope(t, y, months(t)),
                     mks=float(MannKS.seasonal_trend_test(y, dt, season_type="month").slope_per_second * 86400))
    rng = np.random.default_rng(zlib.crc32(f"placebo{lab}{sp}".encode()))       # the same placebos as before
    pls = [(b, k, pc.placebo(b, t, rng)) for b in pc.PLACEBO_BETAS for k in range(4)]
    for nm, X1 in X.items():
        X0 = np.column_stack([X1, tr])
        adjust = np.arange(5, X0.shape[1])            # flow / storage terms and the trend (last column)
        for b, k, x1 in pls:
            dr = s1.sen_draws(t, y, X0, x1, adjust, B, zlib.crc32(f"sen{lab}{sp}{nm}{b}{k}".encode()))
            for seas in (False, True):
                r = s1.sen_test(t, y, X0, x1, adjust=adjust, seasonal=seas, draws=dr)
                res["rows"].append(dict(model=nm, estimator="seasonal_sen" if seas else "sen", placebo_beta=b,
                                        draw=k, p=r.p_boot))
    f.write_text(json.dumps(res))
    return res


def run(out, cache, workers):
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(w, q, lab, sp, cache, out) for w, q, lab in ud.SITES for sp in ud.SPECIES
            if not ud.left_out(lab, sp, "placebo")]
    print(f"{len(jobs)} placebo-set candidates", flush=True)
    with ProcessPoolExecutor(workers) as ex:
        for i, r in enumerate(ex.map(one, jobs)):
            if i % 20 == 0:
                print(i, r["site"], r["species"], r.get("skip", r.get("N")), flush=True)


def boot_rate(P, n=2000, seed=1):
    gauges = P.site.str.rsplit("_", n=1).str[1]
    groups = [g.rej.to_numpy() for _, g in P.groupby(gauges)]
    rng = np.random.default_rng(seed)
    vals = [np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]).mean() for _ in range(n)]
    return np.quantile(vals, [0.025, 0.975])


def score(out):
    print(__doc__.split("Usage:")[0].rstrip())
    R = [json.loads(p.read_text()) for p in sorted(out.glob("*.json"))]
    used = [r for r in R if "skip" not in r]
    skips = pd.Series([r["skip"] for r in R if "skip" in r]).value_counts()
    print(f"\nPlacebo-set candidates: {len(R)}; used (no non-detects): {len(used)} records at "
          f"{len({r['site'].rsplit('_', 1)[1] for r in used})} gauges; skipped: "
          + ", ".join(f"{k} {v}" for k, v in skips.items()))
    print("By constituent: " + ", ".join(f"{k} {v}" for k, v in
                                          pd.Series([r["species"] for r in used]).value_counts().items()))
    P = pd.DataFrame([dict(site=r["site"], species=r["species"], **x) for r in used for x in r["rows"]])
    P["rej"] = P.p <= 0.05
    P.to_csv(HERE / "lawa" / "sen_placebo_rows.csv", index=False)
    print("\nS3. Placebo false positives at alpha = 0.05 (target 5%; criterion 2.5-7.5%), 95% interval from "
          "resampling gauges")
    ok = True
    for (m, e), g in P.groupby(["model", "estimator"], sort=False):
        lo, hi = boot_rate(g)
        rate = 100 * g.rej.mean()
        ok &= 2.5 <= rate <= 7.5
        byb = ", ".join(f"b {b}: {100 * h.rej.mean():.1f}%" for b, h in g.groupby("placebo_beta"))
        print(f"  {m:9s} {e:13s} {rate:5.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]  ({byb}; {len(g)} tests)")
    print(f"S3: {'PASS' if ok else 'FAIL'}")
    S = pd.DataFrame([r["s4"] for r in used])
    rel = lambda a, b: (np.abs(S[a] - S[b]) / np.maximum(np.abs(S[b]), 1e-300)).max()
    worst = max(rel("sen", "mk"), rel("ssen", "mks"))
    print(f"\nS4 (real records): largest relative difference from MannKS {worst:.2e} over {len(S)} records -> "
          f"{'PASS' if worst <= 1e-9 else 'FAIL'}")


if __name__ == "__main__":
    cmd, out = sys.argv[1], Path(sys.argv[2])
    if cmd == "run":
        run(out, Path(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 2)
    else:
        score(out)
