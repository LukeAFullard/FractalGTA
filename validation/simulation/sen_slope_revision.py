"""Simulation of validation/simulation/SEN_SLOPE_REVISION_PROTOCOL.md: the studentised Sen test (withdrawn;
frozen in sen_revision.py), on fresh records from the stage-1 generator (sen_slope.make; same 20 cells and 9,000 records,
seeds "sen2 " + label). Per record: Sen and seasonal Sen from one set of B = 499 refitted replicates (log10 slope;
raw percent-of-median estimate, whose p equals the log one), and signal_test (B = 199) for a paired comparison.

Usage: python sen_slope_revision.py run OUT_DIR [workers]
       python sen_slope_revision.py score OUT_DIR > sen_slope_revision_output.txt
"""
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import json
import warnings
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from sen_slope import CELLS, TRENDS, label, make  # noqa: E402

B, B_GLS = 499, 199


def one(args):
    out, fam, beta, L, model, s, i = args
    lab = label(fam, beta, L, model, s, i)
    f = out / f"{lab}.json"
    if f.exists():
        return lab
    import fgta_wq as fw
    import sen_revision as srv              # the revised Sen test, frozen (withdrawn from the package)
    rng = np.random.default_rng(zlib.crc32(("sen2 " + lab).encode()))
    t, y, qd, q = make(fam, beta, L, model, s, rng)
    tr = fw.trend_column(t)
    X0 = np.column_stack([np.ones(t.size), fw.harmonics(t, 2)])
    adjust = None
    if model == "flow":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            F = fw.flow_features(qd, q, t, quadratic=True, cq_drift=True)
        X0 = np.column_stack([X0, F["flow"]])
        adjust = np.arange(5, X0.shape[1])
    res = dict(fam=fam, beta=beta, L=L, model=model, s=s, rec=i, n=int(t.size), true_pct=100 * (10 ** s - 1))
    dr = srv.sen_draws(t, y, X0, tr, adjust, B, zlib.crc32(("sen2 draws " + lab).encode()))
    for seas in (False, True):
        r = srv.sen_test(t, y, X0, tr, adjust=adjust, seasonal=seas, draws=dr)
        lo, hi = r.ci(0.90)
        raw = srv.sen_test(t, y, X0, tr, adjust=adjust, seasonal=seas, raw_percent=True, draws=dr)
        res["ssen" if seas else "sen"] = dict(est=r.estimate, se=r.se, p=r.p_boot, lo=lo, hi=hi, cd=r.p_increase,
                                              raw_est=raw.estimate, raw_p=raw.p_boot)
    g = fw.signal_test(t, y, X0, tr, B=B_GLS, rng=zlib.crc32(("sen2 gls " + lab).encode()))
    lo, hi = g.ci(0.90)
    res["gls"] = dict(est=g.estimate, se=g.se, p=g.p_boot, lo=lo, hi=hi, cd=g.p_increase)
    res["beta_hat"] = float(dr.fit.beta)
    f.write_text(json.dumps(res))
    return lab


def run(out, workers):
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(out, fam, b, L, m, s, i) for (fam, b, L, m) in CELLS for s, nrec in TRENDS.items() for i in range(nrec)]
    with ProcessPoolExecutor(workers) as ex:
        for k, lab in enumerate(ex.map(one, jobs, chunksize=4)):
            if k % 200 == 0:
                print(k, lab, flush=True)


def score(out):
    import pandas as pd
    print(__doc__.split("Usage:")[0].rstrip())
    rows = []
    for f in sorted(out.glob("*.json")):
        r = json.loads(f.read_text())
        base = {k: r[k] for k in ("fam", "beta", "L", "model", "s", "rec", "n")}
        for k in ("sen", "ssen", "gls"):
            v = r[k]
            rows.append(dict(base, method=k, est=v["est"], p=v["p"], lo=v["lo"], hi=v["hi"], truth=r["s"],
                             raw_p=v.get("raw_p", np.nan)))
    D = pd.DataFrame(rows)
    D["reject"] = D.p <= 0.05
    D["cover"] = (D.lo <= D.truth) & (D.truth <= D.hi)
    D["width"] = D.hi - D.lo
    D.to_csv(HERE / "sen_slope_revision_records.csv", index=False)
    key = ["fam", "beta", "L", "model"]
    gt = lambda T: T.index.get_level_values("fam").isin(["G", "T"])
    print(f"\nRecords: {D.drop_duplicates(key + ['s', 'rec']).shape[0]} of 9000")
    same = (D.raw_p.isna() | (D.raw_p == D.p)).all()
    print(f"Raw percent-of-median rows: p identical to the log-scale p on every record: {bool(same)}")

    print("\nR1. False positives at alpha = 0.05 (no trend); criterion 2.5-7.5% for sen and ssen, families G and T. "
          "gls (signal_test) for comparison.")
    N = D[D.s == 0].pivot_table(index=key, columns="method", values="reject", aggfunc="mean")[["sen", "ssen", "gls"]] * 100
    print(N.round(1).to_string())
    r1 = N.loc[gt(N), ["sen", "ssen"]]
    r1_ok = bool(((r1 >= 2.5) & (r1 <= 7.5)).all().all())
    c1 = N.loc[~gt(N), ["sen", "ssen"]]
    print(f"R1 (G and T): {'PASS' if r1_ok else 'FAIL'}; family C (reported): "
          f"{'within' if ((c1 >= 2.5) & (c1 <= 7.5)).all().all() else 'outside'} 2.5-7.5%")

    print("\nR2. Coverage of the true slope by the 90% interval (trend -0.01 log10/yr); criterion 85-95% for sen and "
          "ssen, families G and T.")
    T = D[D.s != 0]
    C = T.pivot_table(index=key, columns="method", values="cover", aggfunc="mean")[["sen", "ssen", "gls"]] * 100
    print(C.round(1).to_string())
    r2 = C.loc[gt(C), ["sen", "ssen"]]
    r2_ok = bool(((r2 >= 85) & (r2 <= 95)).all().all())
    print(f"R2 (G and T): {'PASS' if r2_ok else 'FAIL'}")

    print("\nComparison with the GLS slope (trend cells): detection rate at alpha = 0.05 (%), and median 90% interval "
          "width relative to signal_test's on the same record")
    P = T.pivot_table(index=key, columns="method", values="reject", aggfunc="mean")[["sen", "ssen", "gls"]] * 100
    W = T.pivot_table(index=key + ["rec"], columns="method", values="width")
    ratio = pd.DataFrame({m: (W[m] / W["gls"]) for m in ("sen", "ssen")}).groupby(level=key).median()
    print(P.round(1).join(ratio.round(2), rsuffix="_width_vs_gls").to_string())
    print(f"\nDecision inputs: R1 {'pass' if r1_ok else 'FAIL'}, R2 {'pass' if r2_ok else 'FAIL'} (R3 real-data "
          "placebo and R4 compatibility: separate scripts)")


if __name__ == "__main__":
    cmd, out = sys.argv[1], Path(sys.argv[2])
    if cmd == "run":
        run(out, int(sys.argv[3]) if len(sys.argv) > 3 else 4)
    else:
        score(out)
