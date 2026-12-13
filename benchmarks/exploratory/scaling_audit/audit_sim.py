"""Independent check of fgta_scaling.estimate_reml_bochner_gp with FractalGTA's neutral generators."""
import os as _os, sys as _sys
_REPO = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..", ".."))
_sys.path.insert(0, _os.environ.get("FGTA_SCALING_SRC", _os.path.join(_REPO, "src")))
_sys.path.insert(0, _REPO); _sys.path.insert(0, _os.path.join(_REPO, "src"))
_sys.path.insert(0, _os.path.dirname(__file__))
import sys, os, csv, time, numpy as np
from multiprocessing import Pool
from scipy import optimize, special
from fgta_scaling import estimate_reml_bochner_gp, estimate_regularized_sf
from fgta_scaling.reml_bochner_gp import _build_workspace, _eval_reml_loglik_and_grad
from benchmarks.generators import mask_jittered_monthly_gaps, generate, spectral_synthesis, broken_power_law_psd, ou_superposition

def mask(kind, rng):
    if kind == "m12":   # 150 jittered months with gaps (~12.4 yr)
        return mask_jittered_monthly_gaps(rng=rng)
    if kind == "m4":
        return mask_jittered_monthly_gaps(n_months=50, n_gaps=1, rng=rng)
    if kind == "m30":
        return mask_jittered_monthly_gaps(n_months=360, n_gaps=4, rng=rng)
    if kind == "reg12":
        return np.arange(150) * 365.25 / 12.0
    raise ValueError(kind)

def profile_ci(t, y):
    ws = _build_workspace(t, y, 2, 365.25, True, None, 0.5, 520)
    grid = np.linspace(0.05, 2.9, 40)
    prof = []
    for b in grid:
        f = lambda u: -_eval_reml_loglik_and_grad(ws, "single", b, None, None, 1e-4 + 0.9799 * special.expit(u), compute_grad=False)[0]
        r = optimize.minimize_scalar(f, bounds=(-9, 4), method="bounded", options={"xatol": 1e-3})
        prof.append(-r.fun)
    prof = np.array(prof); i = int(np.argmax(prof))
    inside = grid[prof >= prof[i] - 1.92]
    return float(grid[i]), float(inside.min()), float(inside.max())

def one(task):
    cell, kind, dgp, b, blo, fc_yr, nug_sd, dt, seed = task
    rng = np.random.default_rng(seed)
    t = mask(kind, rng)
    if blo is None:
        if dgp == "spectral":
            x = generate("spectral", t, b, rng=rng, dt=dt)
        else:
            x = generate(dgp, t, b, rng=rng, dt=dt)
    else:
        tau_c = 365.25 / fc_yr
        if dgp == "spectral":
            x = spectral_synthesis(t, broken_power_law_psd(b, blo, fc_yr / 365.25), dt=dt, rng=rng)
        else:
            x = ou_superposition(t, b, beta_lo=blo, tau_c=tau_c, lam_max=np.pi / dt, rng=rng)
    y = x + nug_sd * rng.normal(size=t.size) + 0.8 * np.cos(2 * np.pi * t / 365.25 + rng.uniform(0, 6.28))
    r = estimate_reml_bochner_gp(t, y)
    try:
        sf = estimate_regularized_sf(t, y); sf_sel, sf_b = sf.selected_model, sf.beta_single
    except ValueError:
        sf_sel, sf_b = "na", np.nan
    pb, lo, hi = profile_ci(t, y) if blo is None else (np.nan, np.nan, np.nan)
    d = r.diagnostics
    return dict(cell=cell, kind=kind, dgp=dgp, beta=b, beta_lo=blo, fc_yr=fc_yr, nug_sd=nug_sd, dt=dt, seed=seed,
                n=t.size, sel=r.selected_model, b_single=r.beta_single, b_low=r.beta_low, b_high=r.beta_high,
                fb_yr=r.f_break_yr, nug=r.nugget_fraction, lbf_conv=d["log_bf_conv"], lbf_conc=d["log_bf_conc"],
                resolvable=int(r.break_resolvable), jit=d["jitter_count"], cond=d["max_cond_pocon"],
                prof_b=pb, ci_lo=lo, ci_hi=hi, sf_sel=sf_sel, sf_b=sf_b)

def tasks(nrep):
    out = []; s = 900000
    cells = []
    for b in (0.3, 0.5, 0.8, 1.0, 1.3, 1.6, 2.0):
        cells.append((f"sp_m12_b{b}", "m12", "spectral", b, None, None, 0.3, 1/24))
        alt = "ou" if b < 1.8 else "fgn_fbm"
        cells.append((f"{alt}_m12_b{b}", "m12", alt, b, None, None, 0.3, 1/24))
    for k in ("m4", "m30", "reg12"):
        cells.append((f"sp_{k}_b1.0", k, "spectral", 1.0, None, None, 0.3, 1/24))
        cells.append((f"sp_{k}_b1.6", k, "spectral", 1.6, None, None, 0.3, 1/24))
    cells.append(("sp_m12_b0.5_dt1", "m12", "spectral", 0.5, None, None, 0.3, 1.0))
    cells.append(("sp_m12_b1.0_nug0", "m12", "spectral", 1.0, None, None, 0.0, 1/24))
    cells.append(("sp_m12_b1.0_nug1", "m12", "spectral", 1.0, None, None, 1.0, 1/24))
    # hard (non-softplus) broken spectra; beta=high-frequency slope, beta_lo=low-frequency slope
    for k in ("m12", "m30"):
        cells.append((f"brk_sp_{k}_04_18", k, "spectral", 1.8, 0.4, 1/1.5, 0.3, 1/24))
        cells.append((f"brk_ou_{k}_04_18", k, "ou", 1.8, 0.4, 1/1.5, 0.3, 1/24))
        cells.append((f"brk_sp_{k}_16_06", k, "spectral", 0.6, 1.6, 1.0, 0.3, 1/24))
    for c in cells:
        for r in range(nrep):
            s += 1; out.append((*c, s))
    return out

if __name__ == "__main__":
    nrep = int(sys.argv[1]); outp = sys.argv[2]; workers = int(sys.argv[3])
    done = set()
    if os.path.exists(outp):
        with open(outp) as f:
            done = {int(r["seed"]) for r in csv.DictReader(f)}
    todo = [t for t in tasks(nrep) if t[-1] not in done]
    print(f"{len(todo)} tasks", flush=True)
    t0 = time.time(); header = not os.path.exists(outp)
    with Pool(workers) as p, open(outp, "a", newline="") as f:
        w = None
        for i, row in enumerate(p.imap_unordered(one, todo, chunksize=2)):
            if w is None:
                w = csv.DictWriter(f, fieldnames=list(row)); 
                if header: w.writeheader()
            w.writerow(row); f.flush()
            if (i + 1) % 100 == 0:
                print(f"{i+1}/{len(todo)} {time.time()-t0:.0f}s", flush=True)
    print("audit sim finished", flush=True)
