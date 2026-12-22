"""D1 of validation/simulation/GLS_CALIBRATION_PROTOCOL.md: the level of signal_test over beta and record length.

Records: sen_slope.make (family G, measured): simulate_daily(beta) at SD 0.15 + Gaussian nugget (20% of the noise
variance) + annual season, monthly grabs on day 15 +- 0-5; no trend. Design: intercept, 2 harmonics, trend.
Cells beta {0.5, 1.0, 1.25, 1.5, 1.75} x {10, 15, 20, 25, 30} years, 400 records each, seeds "gls-d1 " + label.
Per record (B = 199): default (signal_test as shipped), h1post (null="h1post") and fdb (fast double bootstrap,
Davidson and MacKinnon 2007, on the default's replicates).

Usage: python gls_calibration.py run OUT_DIR [workers]
       python gls_calibration.py score OUT_DIR > gls_calibration_output.txt
"""
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import json
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
BETAS = (0.5, 1.0, 1.25, 1.5, 1.75)
YEARS = (10, 15, 20, 25, 30)
NREC, B = 400, 199


def label(beta, L, i):
    return f"b{beta:.2f}_L{L}_{i:03d}"


def fdb_p(eng, f1, Z0, tb, t_obs, rng):
    """Fast double bootstrap p-value: one second-level replicate per first-level one, at its own REML refit."""
    ne = eng.etas.size
    bi, ei, s2 = np.empty(Z0.shape[1], int), np.empty(Z0.shape[1], int), np.empty(Z0.shape[1])
    for c in range(0, Z0.shape[1], 100):
        ll, _, _, s = eng.loglik_grid(eng._rotate(Z0[:, c:c + 100]), True)
        nb = ll.shape[0]
        k = np.argmax(ll.reshape(nb * ne, -1), axis=0)
        bi[c:c + 100], ei[c:c + 100] = np.divmod(k, ne)
        s2[c:c + 100] = s.reshape(nb * ne, -1)[k, np.arange(k.size)]
    Z2 = np.column_stack([eng.simulate_contrasts(bi[b], eng.etas[ei[b]], s2[b], None, 1, rng)[:, 0]
                          for b in range(Z0.shape[1])])
    t2 = eng.refit_tstats(Z2)[:, 2]
    nB = tb.size
    p1 = np.mean(np.abs(tb) >= abs(t_obs))
    q = np.quantile(np.abs(t2), 1.0 - p1)
    return float((1 + np.sum(np.abs(tb) >= q)) / (nB + 1)), float(np.mean(bi == f1.bi))


def one(args):
    out, beta, L, i = args
    lab = label(beta, L, i)
    f = out / f"{lab}.json"
    if f.exists():
        return lab
    import fgta_wq as fw
    from sen_slope import make
    rng = np.random.default_rng(zlib.crc32(("gls-d1 " + lab).encode()))
    t, y, _, _ = make("G", beta, L, "measured", 0.0, rng)
    tr = fw.trend_column(t)
    X0 = np.column_stack([np.ones(t.size), fw.harmonics(t, 2)])
    eng = fw.FractalEngine(t, y, X0, tr[:, None])
    seed = zlib.crc32(("gls-d1 boot " + lab).encode())
    d = fw.signal_test(t, y, X0, tr, B=B, rng=seed, engine=eng)
    # the default's own first-level replicates, rebuilt with the same stream (checked against its p-value)
    r = np.random.default_rng(seed)
    f1 = eng.fit(True)
    _, _, t_obs, _ = eng.refit_tstats(eng.z[:, None])[0]
    Z0 = eng.simulate_contrasts(f1.bi, f1.eta, f1.sigma2, None, B, r)
    tb = eng.refit_tstats(Z0)[:, 2]
    p_check = (1 + np.sum(np.abs(tb) >= abs(t_obs))) / (B + 1)
    assert abs(p_check - d.p_boot) < 1e-12, (p_check, d.p_boot)
    p_fdb, _ = fdb_p(eng, f1, Z0, tb, t_obs, np.random.default_rng(zlib.crc32(("gls-d1 fdb " + lab).encode())))
    h = fw.signal_test(t, y, X0, tr, B=B, rng=zlib.crc32(("gls-d1 post " + lab).encode()), engine=eng, null="h1post")
    res = dict(beta=beta, L=L, rec=i, n=int(t.size), beta_hat=float(f1.beta), eta_hat=float(f1.eta),
               nugget_frac=float(f1.nugget_fraction), t=float(t_obs),
               t_null_q95=float(np.quantile(np.abs(tb), 0.95)),
               p_default=float(d.p_boot), p_h1post=float(h.p_boot), p_fdb=p_fdb)
    f.write_text(json.dumps(res))
    return lab


def run(out, workers):
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(out, b, L, i) for i in range(NREC) for b in BETAS for L in YEARS]      # interleaved: early maps are usable
    with ProcessPoolExecutor(workers) as ex:
        for k, lab in enumerate(ex.map(one, jobs, chunksize=2)):
            if k % 250 == 0:
                print(k, lab, flush=True)


def score(out):
    import pandas as pd
    from scipy.stats import binom
    print(__doc__.split("Usage:")[0].rstrip())
    D = pd.DataFrame([json.loads(p.read_text()) for p in sorted(out.glob("*.json"))])
    D.to_csv(HERE / "gls_calibration_records.csv", index=False)
    ncell = len(BETAS) * len(YEARS)
    alpha_cell = 0.05 / ncell
    print(f"\nRecords: {len(D)} of {ncell * NREC}. Cell rule: exact two-sided binomial test of a 5% rate at "
          f"0.05/{ncell} = {alpha_cell:.4f}; * marks a miscalibrated cell.")
    verdict = {}
    for m in ("default", "h1post", "fdb"):
        rej = D[f"p_{m}"] <= 0.05
        rows, bad = [], 0
        for b in BETAS:
            cells = []
            for L in YEARS:
                x = rej[(D.beta == b) & (D.L == L)]
                k, n = int(x.sum()), int(x.size)
                p = min(1.0, 2 * min(binom.cdf(k, n, 0.05), binom.sf(k - 1, n, 0.05))) if n else np.nan
                star = "*" if n and p < alpha_cell else " "
                bad += star == "*"
                cells.append(f"{100 * k / max(n, 1):5.1f}{star}")
            rows.append(f"  beta {b:4.2f}  " + "  ".join(cells))
        verdict[m] = bad
        print(f"\n{m}: false positives at alpha = 0.05 (%), columns {', '.join(f'{L} yr' for L in YEARS)}")
        print("\n".join(rows))
        print(f"  miscalibrated cells: {bad}")
    print("\nMechanism: default's rejection rate by tercile of beta_hat - beta (low / middle / high), all lengths")
    for b in BETAS:
        x = D[D.beta == b].copy()
        x["e"] = pd.qcut(x.beta_hat - b, 3, labels=["low", "mid", "high"], duplicates="drop")
        r = x.groupby("e", observed=True).apply(lambda g: 100 * (g.p_default <= 0.05).mean(), include_groups=False)
        print(f"  beta {b:4.2f}: " + ", ".join(f"{k} {v:.1f}%" for k, v in r.items())
              + f"   (median beta_hat {x.beta_hat.median():.2f})")
    print("\nMechanism: 95% quantile of |t| over the cell's records (true) vs the median of the records' own null "
          "replicate quantiles")
    for b in BETAS:
        cells = []
        for L in YEARS:
            x = D[(D.beta == b) & (D.L == L)]
            cells.append(f"{np.quantile(np.abs(x.t), 0.95):.2f}/{x.t_null_q95.median():.2f}" if len(x) else "  -  ")
        print(f"  beta {b:4.2f}  " + "  ".join(cells))
    print(f"\nDecision inputs: default miscalibrated cells {verdict['default']}; h1post {verdict['h1post']}; "
          f"fdb {verdict['fdb']}")


if __name__ == "__main__":
    cmd, out = sys.argv[1], Path(sys.argv[2])
    if cmd == "run":
        run(out, int(sys.argv[3]) if len(sys.argv) > 3 else 4)
    else:
        score(out)
