"""Exploratory: is the noise spectrum of continuous sensor data bilinear on a log-log plot (SENSOR_PROTOCOL.md,
follow-up)? Single power law against a two-slope (broken) power law on the daily sensor series, by REML.

Per record (flow-adjusted design, trend as the tested column, REML with the noise variance profiled out and the
nugget on the package's grid, no prior): the maximum log-likelihood of each noise shape, the best single power law
(beta -0.2 to 3.0), the best two-slope shape, and the plug-in standard error of the trend under each; and the same
single-power-law fit on the 4 monthly midday-grab replicates.
Usage: python sensor_spectra.py run WORK [workers]     (needs WORK/sensor/*.json from sensor_trends.py)
       python sensor_spectra.py score WORK
"""
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from high_frequency_loads import EPOCH, MIN_YEARS, grabs  # noqa: E402
from sensor_trends import REPS, daily_series, designs  # noqa: E402

BETAS = np.round(np.arange(-0.2, 3.0001, 0.05), 3)
B_LO = np.arange(0.0, 2.0001, 0.25)
B_HI = np.arange(0.5, 3.0001, 0.5)
BREAKS = (3, 7, 14, 30, 60, 120, 365)


def profile(t, y, X0, x1, shapes):
    """Max REML log-likelihood (over the nugget grid) and plug-in SE of x1's coefficient for each noise shape."""
    from fgta_wq.covariance import M_DEFAULT, acf_row, acf_row_spectrum, lag_matrix
    from fgta_wq.engine import ETA_GRID_DEFAULT, contrast_basis, projected_cov
    U0 = contrast_basis(X0)
    z, a = U0.T @ y, U0.T @ x1
    m0 = z.size
    df = m0 - 1
    lags = lag_matrix(t)
    etas = ETA_GRID_DEFAULT
    out = []
    for kind, par in shapes:
        acf = acf_row(par, M_DEFAULT) if kind == "pl" else acf_row_spectrum("bpl", par, M_DEFAULT)
        C = projected_cov(X0, acf[lags])
        C = 0.5 * (C + C.T)
        lam, V = np.linalg.eigh(C / (np.trace(C) / m0))
        lam = np.maximum(lam, 1e-12)
        zt, at = V.T @ z, V.T @ a
        W = 1.0 / (lam[:, None] + etas[None, :])
        G = (W * at[:, None] ** 2).sum(0)
        h = (W * (at * zt)[:, None]).sum(0)
        rss = np.maximum((W * zt[:, None] ** 2).sum(0) - h * h / G, 1e-300)
        ll = 0.5 * np.log(W).sum(0) - 0.5 * np.log(G) - 0.5 * df * np.log(rss / df)
        j = int(np.argmax(ll))
        out.append((float(ll[j]), float(np.sqrt(rss[j] / df / G[j])), float(etas[j])))
    return out, m0


def run_one(args):
    work, name = args
    f = work / "spectra" / f"{name}.json"
    if f.exists():
        return name
    import fgta_wq as fw
    d = pd.read_csv(work / f"{name}.csv.gz", parse_dates=["time"])
    D, S, full, qd = daily_series(d)
    t = np.asarray(S.index, float)
    y = np.log10(S.c.to_numpy())
    X0 = designs(t, full, qd)["flow"]
    tr = fw.trend_column(t)
    pl = [("pl", float(b)) for b in BETAS]
    bp = [("bpl", (float(lo), float(hi), float(p))) for lo in B_LO for hi in B_HI for p in BREAKS]
    R, m0 = profile(t, y, X0, tr, pl + bp)
    res = dict(record=name, n=int(t.size), m0=int(m0),
               pl=[dict(beta=s[1], ll=r[0], se=r[1], eta=r[2]) for s, r in zip(pl, R[:len(pl)])],
               bpl=[dict(b_lo=s[1][0], b_hi=s[1][1], per=s[1][2], ll=r[0], se=r[1], eta=r[2])
                    for s, r in zip(bp, R[len(pl):])])
    res["monthly"] = []
    for k in REPS:
        g = grabs(d, "monthly", k)
        tm = ((g.time.dt.normalize() - EPOCH).dt.days).to_numpy().astype(int)
        keep = g.c.to_numpy() > 0
        tm, ym = tm[keep], np.log10(g.c.to_numpy()[keep])
        tm, first = np.unique(tm, return_index=True)
        ym = ym[first]
        tmf = tm.astype(float)
        Rm, _ = profile(tmf, ym, designs(tmf, full, qd)["flow"], fw.trend_column(tmf), pl)
        j = int(np.argmax([r[0] for r in Rm]))
        res["monthly"].append(dict(rep=k, n=int(tm.size), beta=float(BETAS[j]), se=Rm[j][1]))
    (work / "spectra").mkdir(exist_ok=True)
    f.write_text(json.dumps(res))
    return name


def run(work, workers):
    (work / "spectra").mkdir(exist_ok=True)
    S = pd.read_csv(work / "records.csv")
    S = S[S.years >= MIN_YEARS].sort_values("years", ascending=False)
    with ProcessPoolExecutor(workers) as ex:
        for nm in ex.map(run_one, [(work, r) for r in S.record]):
            print("done", nm, flush=True)


def score(work):
    from scipy import stats
    print(__doc__.split("Usage:")[0].rstrip())
    rows = []
    for p in sorted((work / "spectra").glob("*.json")):
        r = json.loads(p.read_text())
        st = json.loads((work / "sensor" / p.name).read_text())
        pl = max(r["pl"], key=lambda x: x["ll"])
        bp = max(r["bpl"], key=lambda x: x["ll"])
        gain = 2 * (bp["ll"] - pl["ll"])
        se_m = np.median([m["se"] for m in r["monthly"]])
        rows.append(dict(record=r["record"], n=r["n"], gain=gain, bic=2 * np.log(r["m0"]),
                         better=gain > 2 * np.log(r["m0"]), beta_single=pl["beta"], b_long=bp["b_lo"],
                         b_short=bp["b_hi"], break_d=int(bp["per"]),
                         beta_monthly_pkg=float(np.median([m["beta"] for m in st["monthly"]])),
                         beta_monthly_ext=float(np.median([m["beta"] for m in r["monthly"]])),
                         se_ratio_single=pl["se"] / se_m, se_ratio_two=bp["se"] / se_m,
                         white_ratio=float(np.sqrt(np.median([m["n"] for m in r["monthly"]]) / r["n"]))))
    T = pd.DataFrame(rows)
    print("\nPer record (gain: 2 x log-likelihood gain of the best two-slope shape; bic: 2 ln m; exponents: long- and "
          "short-period;\nbeta_monthly_pkg: posterior median on the package grid (sensor_trends.py), _ext: REML optimum "
          "on the extended grid;\nse ratios: plug-in trend SE, daily / monthly median; white: sqrt(n monthly / n daily))")
    print(T.round(2).to_string(index=False))
    print(f"\nA. two slopes better by BIC in {int(T.better.sum())} of {len(T)} records; median gain {T.gain.median():.0f}; "
          f"short-period exponent above long-period in {int((T.b_short > T.b_long).sum())}; median break "
          f"{T.break_d.median():.0f} d (range {T.break_d.min()}-{T.break_d.max()})")
    for c in ("beta_monthly_pkg", "beta_monthly_ext"):
        rho = stats.spearmanr(T.b_long, T[c]).statistic
        print(f"B. long-period exponent - monthly beta ({c}): median {(T.b_long - T[c]).median():+.2f}; "
              f"Spearman {rho:.2f}; single daily beta - monthly: median {(T.beta_single - T[c]).median():+.2f}")
    print(f"C. trend SE, daily / monthly: single power law {T.se_ratio_single.median():.2f}, two slopes "
          f"{T.se_ratio_two.median():.2f}; independent errors {T.white_ratio.median():.2f}")


if __name__ == "__main__":
    cmd, work = sys.argv[1], Path(sys.argv[2])
    if cmd == "run":
        run(work, int(sys.argv[3]) if len(sys.argv) > 3 else 4)
    elif cmd == "score":
        score(work)
