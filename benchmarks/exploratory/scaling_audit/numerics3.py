import os as _os, sys as _sys
_REPO = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..", ".."))
_sys.path.insert(0, _os.environ.get("FGTA_SCALING_SRC", _os.path.join(_REPO, "src")))
_sys.path.insert(0, _REPO); _sys.path.insert(0, _os.path.join(_REPO, "src"))
_sys.path.insert(0, _os.path.dirname(__file__))
import sys, numpy as np, time
from scipy import optimize
import fgta_scaling.reml_bochner_gp as R
from fgta_scaling import estimate_reml_bochner_gp, make_irregular_mask
from benchmarks.generators import generate, spectral_synthesis, broken_power_law_psd, mask_jittered_monthly_gaps

# instrument L-BFGS-B iteration counts
orig = optimize.minimize; NIT = []
def wrapped(*a, **k):
    r = orig(*a, **k)
    if k.get("method") == "L-BFGS-B" and k.get("options", {}).get("maxiter") == 25:
        NIT.append((r.nit, r.status, float(np.max(np.abs(r.jac)))))
    return r
R.optimize.minimize = wrapped

rng = np.random.default_rng(11)
rows = []
for rep in range(12):
    for kind, b in (("m30", 1.0), ("m30", 1.8), ("m30brk", None), ("m12", 1.0)):
        t = make_irregular_mask("long_30yr_jitter", rng) if kind.startswith("m30") else mask_jittered_monthly_gaps(rng=rng)
        if b is None:
            x = spectral_synthesis(t, broken_power_law_psd(1.8, 0.4, 1/1.5/365.25), rng=rng)
        else:
            x = generate("spectral", t, b, rng=rng)
        y = x + 0.3*rng.normal(size=t.size) + 0.8*np.cos(2*np.pi*t/365.25)
        NIT.clear()
        r7 = estimate_reml_bochner_gp(t, y)
        nits = list(NIT)
        r7b = estimate_reml_bochner_gp(t, y, max_resolved_modes=1400) if kind.startswith("m30") else None
        r25 = estimate_reml_bochner_gp(t, y, n_fb_grid=25)
        rows.append((kind, b, r7.beta_single, None if r7b is None else r7b.beta_single,
                     r7.delta_evidence, None if r7b is None else r7b.delta_evidence, r25.delta_evidence,
                     r7.selected_model, r25.selected_model,
                     sum(n[0] >= 25 for n in nits), len(nits), max(n[2] for n in nits)))
        print(rows[-1], flush=True)
import collections
print("hit maxiter:", sum(r[9] for r in rows), "of", sum(r[10] for r in rows))
