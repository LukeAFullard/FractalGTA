import os as _os, sys as _sys
_REPO = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..", ".."))
_sys.path.insert(0, _os.environ.get("FGTA_SCALING_SRC", _os.path.join(_REPO, "src")))
_sys.path.insert(0, _REPO); _sys.path.insert(0, _os.path.join(_REPO, "src"))
_sys.path.insert(0, _os.path.dirname(__file__))
import sys, numpy as np
from audit_sim import *
import fgta_scaling.reml_bochner_gp as R
def fit(t, y, pb, pn):
    R.PRIOR_BETA_A, R.PRIOR_BETA_B = pb; R.PRIOR_NUG_A, R.PRIOR_NUG_B = pn
    r = estimate_reml_bochner_gp(t, y); return r.beta_single, r.nugget_fraction
res = {}
for b in (0.3, 0.5, 0.8, 1.0, 1.6, 2.0):
    rng = np.random.default_rng(int(b*1000)+5)
    rows = []
    for rep in range(30):
        t = mask("m12", rng); x = generate("spectral", t, b, rng=rng)
        y = x + 0.3*rng.normal(size=t.size) + 0.8*np.cos(2*np.pi*t/365.25 + rng.uniform(0, 6.28))
        d = fit(t, y, (1.1, 1.1), (1.2, 3.0)); f = fit(t, y, (1e-3, 1e-3), (1e-3, 1e-3)); s = fit(t, y, (3.0, 3.0), (1.2, 3.0))
        rows.append((*d, *f, *s))
    a = np.array(rows)
    print(f"beta={b}: default mean beta={a[:,0].mean():.2f} (nug {np.median(a[:,1]):.2f}) | near-MLE (Beta(1e-3) priors) mean={a[:,2].mean():.2f} (nug {np.median(a[:,3]):.2f}) | Beta(3,3) beta prior mean={a[:,4].mean():.2f}; mean |default-flat|={np.abs(a[:,0]-a[:,2]).mean():.2f}", flush=True)
