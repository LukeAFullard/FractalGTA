import os as _os, sys as _sys
_REPO = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..", ".."))
_sys.path.insert(0, _os.environ.get("FGTA_SCALING_SRC", _os.path.join(_REPO, "src")))
_sys.path.insert(0, _REPO); _sys.path.insert(0, _os.path.join(_REPO, "src"))
_sys.path.insert(0, _os.path.dirname(__file__))
import sys, numpy as np
from audit_sim import *
from fgta_scaling.reml_bochner_gp import _build_workspace, _eval_reml_loglik_and_grad
for seed, b in ((900001, 0.3), (900241+0, 0.5), (900481, 0.8)):
    rng = np.random.default_rng(seed); t = mask("m12", rng)
    x = generate("spectral", t, b, rng=rng, dt=1/24)
    y = x + 0.3*rng.normal(size=t.size) + 0.8*np.cos(2*np.pi*t/365.25 + rng.uniform(0, 6.28))
    r = estimate_reml_bochner_gp(t, y)
    ws = _build_workspace(t, y, 2, 365.25, True, None, 0.5, 520)
    ll_map = _eval_reml_loglik_and_grad(ws, "single", r.beta_single, None, None, r.nugget_fraction, compute_grad=False)[0]
    # 2D grid of loglik and log posterior (prior density on beta, f scale = Beta(s) / width)
    bg = np.linspace(0.05, 2.9, 58); fg = np.linspace(0.001, 0.97, 60)
    LL = np.array([[_eval_reml_loglik_and_grad(ws, "single", bb, None, None, ff, compute_grad=False)[0] for ff in fg] for bb in bg])
    from scipy import stats
    lp = stats.beta(1.1, 1.1).logpdf((bg-0.05)/2.85)[:, None] + stats.beta(1.2, 3.0).logpdf((fg-1e-4)/0.9799)[None, :]
    LP = LL + lp
    pb = np.exp(LP - LP.max()).sum(1); pb /= pb.sum()
    mean = (pb*bg).sum(); sd = np.sqrt((pb*(bg-mean)**2).sum())
    i, j = np.unravel_index(LL.argmax(), LL.shape)
    prof = LL.max(1)
    inside = bg[prof >= LL.max() - 1.92]
    print(f"true {b}: MAP beta={r.beta_single:.2f} nug={r.nugget_fraction:.2f} ll={ll_map:.2f} | grid MLE beta={bg[i]:.2f} nug={fg[j]:.2f} ll={LL.max():.2f} "
          f"| profile CI [{inside.min():.2f},{inside.max():.2f}] | posterior (beta-scale) mean={mean:.2f} sd={sd:.2f}")
    print("   profile(beta) - max at beta=0.05,0.5,1,1.5,2,2.9:", np.round(np.interp([0.05,0.5,1,1.5,2,2.9], bg, prof) - LL.max(), 2))
