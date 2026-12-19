"""Monitoring design on real rivers: can the first half of a record predict the detectable trend of the whole record?

For every record spanning at least 20 years (usgs_data.load_series; season-only design, the 'as measured' model):
  1. the noise is estimated from the first half of the record only (NoiseModel.from_record; with the argument
     "fit", NoiseModel.from_fit on the trend test's fit, as in the first run of this check);
  2. fgta_wq.plan.detectable_trend predicts, on the whole record's actual sample days, the detectable trend (80%
     power, alpha 0.05) as the test would report it: median and spread over 50 simulated records;
  3. the whole record is tested (signal_test, B = 199) and its reported detectable trend compared with the prediction.
If the noise model and its estimate from half a record hold, the whole record's value falls inside the predicted
25-75% range for about half the records and inside the 10-90% range for about 80%.
Usage: python monitoring_design_check.py CACHE_DIR [workers] [record|fit]
"""
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import fgta_wq as fw
from fgta_wq.design import harmonics, trend_column
from fgta_wq.plan import NoiseModel, detectable_trend

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import usgs_data as ud  # noqa: E402


def design(t):
    return np.column_stack([np.ones(t.size), harmonics(t, 2)]), trend_column(t)


def one(args):
    w, q, lab, sp, cache, noise = args
    d = ud.load_series(w, q, sp, cache)
    if d is None:
        return None
    _, t, y, _, _, _ = d
    if (t.max() - t.min()) / 365.25 < 20:
        return None
    rng = np.random.default_rng(zlib.crc32(f"{lab}{sp}".encode()))
    half = t <= t.min() + (t.max() - t.min()) / 2
    X0h, x1h = design(t[half])
    if noise == "fit":       # the first run: the single REML optimum of the trend test's fit
        fit = fw.signal_test(t[half], y[half], X0h, x1h, B=199, rng=rng, ci=False).fit_h1
        nm = NoiseModel.from_fit(fit, t[half], X0h)
    else:
        nm = NoiseModel.from_record(t[half], y[half], X0h)
    p = detectable_trend(t, nm, calibrate=True, n_records=50, B=199, rng=rng)
    X0, x1 = design(t)
    full = fw.signal_test(t, y, X0, x1, B=199, rng=rng, ci=False)
    q10, q25, q75, q90 = np.quantile(p.mdt_records, [0.1, 0.25, 0.75, 0.9])
    act = full.mdt(0.8)
    return dict(site=lab, species=sp, n_half=int(half.sum()), n=int(t.size), beta_half=nm.beta,
                white_share=nm.white_share, beta_full=full.fit_h1.beta, exact=p.mdt_exact,
                predicted=p.mdt_reported, calibrated=p.mdt_calibrated, actual=act,
                in50=bool(q25 <= act <= q75), in80=bool(q10 <= act <= q90))


if __name__ == "__main__":
    cache = Path(sys.argv[1])
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    noise = sys.argv[3] if len(sys.argv) > 3 else "record"
    print(__doc__.split("Usage:")[0].rstrip())
    jobs = [(w, q, lab, sp, cache, noise) for w, q, lab in ud.SITES for sp in ud.SPECIES]
    with ProcessPoolExecutor(workers) as ex:
        D = pd.DataFrame([r for r in ex.map(one, jobs) if r])
    D.to_csv(Path(__file__).with_name("monitoring_design_check_rows.csv" if noise == "record"
                                      else f"monitoring_design_check_{noise}_rows.csv"), index=False)
    r = D.actual / D.predicted
    print(f"\n{len(D)} records; first half: median {D.n_half.median():.0f} samples, whole record {D.n.median():.0f}")
    print(f"whole record's detectable trend / predicted (median over simulated records): median {r.median():.2f}, "
          f"IQR {r.quantile(.25):.2f}-{r.quantile(.75):.2f}, rank correlation "
          f"{D.actual.corr(D.predicted, method='spearman'):.2f}")
    print(f"inside the predicted 25-75% range: {D.in50.mean():.0%} (target 50%); "
          f"inside the 10-90% range: {D.in80.mean():.0%} (target 80%)")
    print(f"noise-known value / predicted: median {(D.exact / D.predicted).median():.2f}")
    b = D.beta_full - D.beta_half
    print(f"beta, whole record minus first half: median {b.median():+.2f}, IQR {b.quantile(.25):+.2f} to "
          f"{b.quantile(.75):+.2f}")
    for lab, s in (("beta of first half < 0.8", D[D.beta_half < 0.8]), ("beta of first half >= 0.8", D[D.beta_half >= 0.8])):
        rr = s.actual / s.predicted
        print(f"  {lab:26s} ({len(s):2d}): ratio median {rr.median():.2f}; inside 25-75%: {s.in50.mean():.0%}, "
              f"10-90%: {s.in80.mean():.0%}")
