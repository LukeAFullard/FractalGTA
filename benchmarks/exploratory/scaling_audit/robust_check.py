import os as _os, sys as _sys
_REPO = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..", ".."))
_sys.path.insert(0, _os.environ.get("FGTA_SCALING_SRC", _os.path.join(_REPO, "src")))
_sys.path.insert(0, _REPO); _sys.path.insert(0, _os.path.join(_REPO, "src"))
_sys.path.insert(0, _os.path.dirname(__file__))
import sys, numpy as np
from audit_sim import *
from fgta_scaling import estimate_scaling
rng = np.random.default_rng(77); wmin = []; note = 0; db = []
for rep in range(24):
    t = mask("m30", rng); x = generate("spectral", t, 1.0, rng=rng)
    y = x + 0.3*rng.normal(size=t.size) + 0.8*np.cos(2*np.pi*t/365.25)
    a = estimate_scaling(t, y, robust=True, cross_check=False)
    g = estimate_reml_bochner_gp(t, y)
    w = a.primary.diagnostics["obs_weights_min"]; wmin.append(w); db.append(a.beta_single - g.beta_single)
    note += any("down-weighted" in n for n in a.notes)
print("clean Gaussian m30: min weight <1 in", np.mean(np.array(wmin) < 0.999), "; IRLS note fired in", note, "/24; median |dbeta| robust-gauss", np.median(np.abs(db)), "max", np.max(np.abs(db)))
