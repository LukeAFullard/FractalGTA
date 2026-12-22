"""Diagnosis of the stage-1 Sen test after S3 failed (SEN_SLOPE_REVISION_PROTOCOL.md, "Why"): spread of the seasonal
Sen slope over 120 Gaussian 10-year null records (stage-1 records and seeds) against the spread of its replicates,
drawn as stage 1 does (posterior) and at the REML estimate (fixed); and the false-positive rates of the two."""
import os, sys
os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import zlib, warnings, numpy as np
warnings.simplefilter("ignore")
import sen_slope as m, fgta_wq as fw
from fgta_wq.sen import _sen, _pairs, months
from sen_stage1 import sen_draws          # the stage-1 replicates (frozen copy)
from fgta_wq.covariance import acf_row, lag_matrix
for cell in [("G", 0.5, 10, "measured"), ("G", 1.0, 10, "measured"), ("G", 1.5, 10, "measured")]:
    est, sd_post, sd_fix, q_post, q_fix = [], [], [], [], []
    for i in range(120):
        lab = m.label(*cell, 0.0, i)
        rng = np.random.default_rng(zlib.crc32(("sen " + lab).encode()))
        t, y, qd, q = m.make(*cell, 0.0, rng)
        tr = fw.trend_column(t); X0 = np.column_stack([np.ones(t.size), fw.harmonics(t, 2)])
        pairs = _pairs(tr, months(t))
        dr = sen_draws(t, y, X0, tr, None, 499, 1)
        s = float(_sen(y, pairs)); est.append(s)
        Sp = _sen(dr.mean0[:, None] + dr.E, pairs); sd_post.append(Sp.std())
        q_post.append(np.mean(np.abs(Sp) >= abs(s)))
        # fixed at the REML estimate (beta, eta, s2 at fit.bi, fit.ei)
        f = dr.fit
        eng = fw.FractalEngine(t, y, np.column_stack([X0, tr]), None)
        ll, _, _, s2 = eng.loglik_grid(eng._rotate(eng.z[:, None]), False)
        K = acf_row(eng.betas[f.bi], eng.M)[lag_matrix(t)] / eng.sc[f.bi]
        L = np.linalg.cholesky(K + 1e-10 * np.eye(t.size))
        r2 = np.random.default_rng(2)
        E = np.sqrt(s2[f.bi, f.ei, 0]) * (L @ r2.standard_normal((t.size, 499)) + np.sqrt(eng.etas[f.ei]) * r2.standard_normal((t.size, 499)))
        Sf = _sen(dr.mean0[:, None] + E, pairs); sd_fix.append(Sf.std()); q_fix.append(np.mean(np.abs(Sf) >= abs(s)))
    est = np.array(est)
    print(cell, f"true sd of seasonal Sen {est.std():.4f}; median replicate sd: posterior draws {np.median(sd_post):.4f}, "
          f"fixed REML {np.median(sd_fix):.4f}; rejections at 5%: posterior {np.mean(np.array(q_post) <= .05):.3f}, fixed {np.mean(np.array(q_fix) <= .05):.3f}", flush=True)
