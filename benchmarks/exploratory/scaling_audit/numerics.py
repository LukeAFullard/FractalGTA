import os as _os, sys as _sys
_REPO = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..", ".."))
_sys.path.insert(0, _os.environ.get("FGTA_SCALING_SRC", _os.path.join(_REPO, "src")))
_sys.path.insert(0, _REPO); _sys.path.insert(0, _os.path.join(_REPO, "src"))
_sys.path.insert(0, _os.path.dirname(__file__))
import sys, numpy as np
from scipy import linalg
from fgta_scaling import build_bochner_grid, build_cancellation_free_fourier_basis, eval_psd, build_design_matrix, build_contrast_basis, make_irregular_mask
from fgta_scaling.psd_models import _gl_panel
from benchmarks.generators import mask_jittered_monthly_gaps

def contrast_cov(t, Q, grid, beta, tail_white=True):
    F = build_cancellation_free_fourier_basis(t, grid.freqs); U = Q.T @ F
    s = eval_psd(grid.freqs, "single", beta); d = np.concatenate([grid.weights*s]*2)
    V = (U*d) @ U.T
    if tail_white and grid.tail_freqs.size:
        V += np.eye(Q.shape[1]) * np.sum(grid.tail_weights*eval_psd(grid.tail_freqs, "single", beta))
    return V

def ref_cov(t, Q, beta, f_lo, f_hi, n_per_unit):
    # dense composite GL from f_lo to f_hi with panels of width 0.5/T (log panel below 1/T)
    T = t[-1]-t[0]
    fs, ws = [], []
    u, w = _gl_panel(np.log(f_lo), np.log(1/T), 40); fs.append(np.exp(u)); ws.append(w*np.exp(u))
    edges = np.arange(1/T, f_hi, 0.5/T); edges = np.append(edges, f_hi)
    for a, b in zip(edges[:-1], edges[1:]):
        x, ww = _gl_panel(a, b, 8); fs.append(x); ws.append(ww)
    f = np.concatenate(fs); wq = np.concatenate(ws)
    V = np.zeros((Q.shape[1],)*2)
    for i in range(0, f.size, 2000):
        F = build_cancellation_free_fourier_basis(t, f[i:i+2000]); U = Q.T @ F
        s = eval_psd(f[i:i+2000], "single", beta); d = np.concatenate([wq[i:i+2000]*s]*2)
        V += (U*d) @ U.T
    return V

def kl(V1, V0):
    # KL(N(0,V0) || N(0,V1)) after scaling each to unit mean trace (sigma2 profiled)
    V0 = V0/np.trace(V0)*V0.shape[0]; V1 = V1/np.trace(V1)*V1.shape[0]
    L = linalg.cho_factor(V1); m = V0.shape[0]
    tr = np.trace(linalg.cho_solve(L, V0))
    ld1 = 2*np.sum(np.log(np.diag(L[0]))); ld0 = np.linalg.slogdet(V0)[1]
    return 0.5*(tr - m + ld1 - ld0)

if __name__ == "__main__":
  rng = np.random.default_rng(3)
  masks = {"m12_jit7": mask_jittered_monthly_gaps(rng=rng), "reg_monthly": np.arange(150)*365.25/12,
           "short_4yr": make_irregular_mask("short_4yr", rng), "long_30yr": make_irregular_mask("long_30yr_jitter", rng)}
  for name, t in masks.items():
      X = build_design_matrix(t); Q, _ = build_contrast_basis(X)
      g = build_bochner_grid(t)
      fny = 0.5/np.median(np.diff(t))
      print(f"{name}: N={t.size} nodes={g.freqs.size} f_split={g.f_split:.4f} (= {g.f_split/fny:.2f} f_nyq) tail nodes={g.tail_freqs.size}")
      for beta in (0.5, 1.0, 1.8):
          V_mod = contrast_cov(t, Q, g, beta)
          V_res_only = contrast_cov(t, Q, g, beta, tail_white=False)
          # (a) resolved-part quadrature accuracy vs dense reference over same band
          V_ref_res = ref_cov(t, Q, beta, g.f_low, g.f_split, 0)
          e_q = np.linalg.norm(V_res_only - V_ref_res)/np.linalg.norm(V_ref_res)
          # (b) full model vs exact Bochner integral up to 0.5 d^-1 (tail resolved, not white)
          V_ref_full = ref_cov(t, Q, beta, g.f_low, 0.5, 0) if t.size <= 160 else None
          msg = f"   beta={beta}: resolved-quad rel err={e_q:.1e}"
          if V_ref_full is not None:
              msg += f" | KL(exact||white-tail model)={kl(V_mod, V_ref_full):.3f} nats; KL(exact||tail dropped)={kl(V_res_only, V_ref_full):.3f}"
          print(msg, flush=True)
