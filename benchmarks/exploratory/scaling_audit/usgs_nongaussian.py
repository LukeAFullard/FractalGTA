"""Non-Gaussian diagnostics on the 12 USGS nitrate records (docs/fgta_trend_inference.md, study 12).

Residuals of the REML fit (beta and nugget over a fine grid, slope free), precision-weighted and
mapped back to time, standardised. Statistics: skewness, excess kurtosis, mean autocorrelation of
squared residuals at lags 1-3 (volatility clustering), time-reversal asymmetry of the
differences, share beyond 3 SD. Each is compared with 400 series simulated from the fitted
Gaussian model through the same pipeline (two-sided p), so artefacts of the whitening cancel.

Usage:
  python -I usgs_nongaussian.py DATA_DIR OUT.csv
"""
import os, sys, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy import special, stats
import usgs_controls as UC  # also puts the package source on sys.path
from fgta_scaling import uniform_trend as U
from fgta_scaling.reml_bochner_gp import _build_workspace
from fgta_scaling.beta_inference import F_MIN, F_MAX

def fit(ws, x, z):
    fn = special.expit(np.linspace(special.logit(F_MIN), special.logit(F_MAX), 121))
    best = None
    for b in np.round(np.arange(0, 2.01, 0.1), 2):
        e = U._eig(ws, x, b); st = U._NodeStats(e, fn)
        W = e["E"].T @ z
        q1, b1 = st.quad(W[:, None]); q1, b1 = q1[:, 0], b1[:, 0]
        bh = b1 / st.a; rss = np.maximum(q1 - b1 * bh, 1e-300); dof = ws.m - 1
        ll = -0.5 * (st.sumlog + np.log(st.a) + dof * np.log(rss / dof)); j = int(np.argmax(ll))
        if best is None or ll[j] > best[0]:
            best = (ll[j], b, fn[j], bh[j], e)
    return best

def stats_of(r):
    s = (r - r.mean()) / r.std()
    sq = s ** 2 - 1
    ac = [np.corrcoef(sq[:-k], sq[k:])[0, 1] for k in (1, 2, 3)]
    d = np.diff(s)
    return dict(skew=stats.skew(s), kurt=stats.kurtosis(s), sqac=float(np.mean(ac)),
                tra=float(np.mean(d ** 3) / np.mean(d ** 2) ** 1.5), out3=float(np.mean(np.abs(s) > 3)))

def resid(ws, e, f, c, z):
    lam = (1 - f) * e["mu"] + f
    # precision-weighted contrast residual mapped back to time (time-local for Markov-like noise)
    V = (e["E"] * lam) @ e["E"].T + c * np.outer(e["ux"] @ e["E"].T, e["ux"] @ e["E"].T)
    w = np.linalg.solve(V, z)
    R = ws.Q @ w
    Pd = np.sqrt(np.einsum("ij,ij->i", ws.Q @ np.linalg.inv(V), ws.Q))
    return R / Pd, V

def main(ddir, outp):
    rows = []
    for i, p in enumerate(sorted(p for p in glob.glob(os.path.join(ddir, "USGS-*.csv")) if not p.endswith(".si_q.csv"))):
        site, w = UC.load_site(p, 20)
        if w is None: continue
        t, y = w.t.values, np.log10(w["no3"].values.astype(float))
        ws = _build_workspace(t, y, harmonics=2, period=365.25, include_trend=False, covariates=None, f_cut_day=0.5,
                              max_resolved_modes=int(np.clip(2.6 * t.size + 150, 520, 1400)))
        x = ws.Q.T @ (t - t.mean()); z = ws.Q.T @ y
        _, b, f, bh, e = fit(ws, x, z)
        z0 = z - bh * x
        c = (1 - f) * e["tail"]
        r, V = resid(ws, e, f, c, z0)
        obs = stats_of(r)
        L = np.linalg.cholesky(V); g = np.random.default_rng(i); sims = []
        for _ in range(400):
            zs = L @ g.standard_normal(ws.m)
            # same pipeline: refit slope at the same (beta, f)
            Vi_x = np.linalg.solve(V, x); bs = (Vi_x @ zs) / (Vi_x @ x)
            rs, _ = resid(ws, e, f, c, zs - bs * x); sims.append(stats_of(rs))
        S = pd.DataFrame(sims)
        row = dict(site=site, n=t.size, beta=b, f=round(f, 3))
        for k, v in obs.items():
            row[k] = round(v, 3)
            row[f"p_{k}"] = round(float(np.mean(np.abs(S[k] - S[k].mean()) >= abs(v - S[k].mean()))), 3)
        rows.append(row); print(row, flush=True)
    pd.DataFrame(rows).to_csv(outp, index=False)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
