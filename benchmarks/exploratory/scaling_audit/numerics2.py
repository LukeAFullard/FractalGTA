import os as _os, sys as _sys
_REPO = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..", ".."))
_sys.path.insert(0, _os.environ.get("FGTA_SCALING_SRC", _os.path.join(_REPO, "src")))
_sys.path.insert(0, _REPO); _sys.path.insert(0, _os.path.join(_REPO, "src"))
_sys.path.insert(0, _os.path.dirname(__file__))
import sys, numpy as np
from numerics import *  # noqa: F401,F403 (numerics.py runs its checks only under __main__)
rng = np.random.default_rng(5)
t = make_irregular_mask("long_30yr_jitter", rng)
X = build_design_matrix(t); Q, _ = build_contrast_basis(X); g = build_bochner_grid(t)
for beta in (0.5, 1.0, 1.8):
    Vm = contrast_cov(t, Q, g, beta); Vr = ref_cov(t, Q, beta, g.f_low, 0.5, 0)
    print(f"long_30yr beta={beta}: KL(exact||model)={kl(Vm, Vr):.3f} nats", flush=True)
