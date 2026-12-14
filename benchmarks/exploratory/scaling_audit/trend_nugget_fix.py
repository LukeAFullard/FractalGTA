"""Validation of the nugget-integrated trend p-values (trend_test after the nugget fix).

Before the fix every p-value at fixed beta plugged in the profiled nugget fraction f. When the
persistent wandering is weak relative to the white noise, f is poorly determined and that test
is anti-conservative. Now f is integrated out (flat prior) at each beta; the Monte Carlo
calibration (p_boot) uses the same statistic.

Groups (12-yr jittered monthly mask, 200 replicates per cell, n_boot = 199):
  model   data drawn from trend_test's own model (contrast space, beta 1.6, tail included)
          with nugget fraction f in {0.08, 0.3, 0.65, 0.9}
  synth   spectral synthesis as in the other studies: sqrt(w) x(t) + 0.3 e + annual cycle,
          wandering variance w in {1, 0.2, 0.05}, beta 1.6 and 1.0; DELTA = total trend in
          units of the wandering SD (sqrt(w))
Recorded: old (profiled-f) and new (f-integrated) p at the estimated beta and at the true beta,
the Monte Carlo p with null series drawn from the slope-free fit (p_boot) and from the
null-restricted fit (p_boot_null), p_decision (p_boot_null when the fitted nugget fraction is
>= 0.2), p_robust (Berger-Boos) and p_marginal (beta- and f-integrated), the beta confidence
set, the fitted nugget fraction at beta-hat and the null-restricted beta.
Usage: python trend_nugget_fix.py NREP OUT.csv WORKERS   (env CELLS=name,name to run a subset;
       env BMAX sets the top of the beta grid; trend_test now caps it at 2 by default, so BMAX=2.9
       reproduces the uncapped runs in trend_nugget_fix_200rep.txt)
"""
import os as _os, sys as _sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_v, "1")

_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..", ".."))
_sys.path[:0] = [_os.path.join(_ROOT, "src"), _ROOT, _os.path.dirname(__file__)]

import csv, os, sys, time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from benchmarks.generators import generate
from fgta_scaling.reml_bochner_gp import _build_workspace
from fgta_scaling.trend_inference import _A_unnormalised, trend_test
from validate_estimate_beta import make_mask, YR

NB = 199


def cells():
    C = [dict(name=f"model_b1.6_f{f}", group="model", beta=1.6, f=f, w=None, delta=0.0) for f in (0.08, 0.3, 0.65, 0.9)]
    for b in (1.6, 1.0):
        for w in (1.0, 0.2, 0.05):
            C.append(dict(name=f"synth_b{b}_w{w}_d0.0", group="synth", beta=b, f=None, w=w, delta=0.0))
    for b in (0.6, 2.2):
        C.append(dict(name=f"synth_b{b}_w1.0_d0.0", group="synth", beta=b, f=None, w=1.0, delta=0.0))
    for b in (1.0, 1.6):
        C.append(dict(name=f"synth_b{b}_w1.0_d2.0", group="synth", beta=b, f=None, w=1.0, delta=2.0))
    C.append(dict(name="synth_b1.6_w0.2_d2.0", group="synth", beta=1.6, f=None, w=0.2, delta=2.0))
    return C


def draw(spec, rng):
    t = make_mask("m12", rng)
    if spec["group"] == "model":
        mrm = int(np.clip(2.6 * t.size + 150, 520, 1400))
        ws = _build_workspace(t, np.zeros(t.size), harmonics=2, period=YR, include_trend=False, covariates=None,
                              f_cut_day=0.5, max_resolved_modes=mrm)
        A, tau = _A_unnormalised(ws, spec["beta"])
        s = np.trace(A) / ws.m
        x = ws.Q.T @ (t - t.mean())
        f = spec["f"]
        V = (1 - f) * (A / s + tau / s * np.outer(x, x)) + f * np.eye(ws.m)
        return t, ws.Q @ (np.linalg.cholesky(V) @ rng.standard_normal(ws.m))
    x = generate("spectral", t, spec["beta"], rng=rng)
    sw = np.sqrt(spec["w"])
    return t, (sw * x + spec["delta"] * sw * (t - t.mean()) / (t.max() - t.min()) + 0.3 * rng.normal(size=t.size)
               + 0.8 * np.cos(2 * np.pi * t / YR + rng.uniform(0, 2 * np.pi)))


def one(task):
    spec, seed = task
    rng = np.random.default_rng(seed)
    t, y = draw(spec, rng)
    bmax = os.environ.get("BMAX")  # optional cap on the beta grid (prior knowledge)
    grid = None if bmax is None else np.round(np.arange(0.0, float(bmax) + 1e-4, 0.05), 4)
    r = trend_test(t, y, n_boot=NB, random_state=rng, beta_grid=grid)
    k = int(np.argmin(np.abs(r.beta_grid - spec["beta"])))
    i = int(np.argmin(np.abs(r.beta_grid - r.beta_mle)))
    pp = r.diagnostics["p_profile_by_beta"]
    return dict(cell=spec["name"], seed=seed, p_old_plugin=float(pp[i]), p_new_plugin=r.p_plugin, p_boot=r.p_boot,
                p_boot_null=r.p_boot_null, p_decision=r.p_decision, noise_dominated=r.diagnostics["noise_dominated"],
                beta_null=r.diagnostics["beta_null"],
                p_old_true=float(pp[k]), p_new_true=float(r.p_by_beta[k]), p_robust=r.p_robust,
                p_marginal=r.p_marginal, beta_hat=r.beta_mle, beta_lo=r.beta_set[0], beta_hi=r.beta_set[1],
                f_hat=float(r.diagnostics["nugget_fraction_by_beta"][i]))


def summarise(d, alpha=0.05):
    rows = []
    for c, g in d.groupby("cell", sort=False):
        r = dict(cell=c, n=len(g))
        for k in ("p_old_plugin", "p_new_plugin", "p_boot", "p_boot_null", "p_decision", "p_boot_lr", "p_old_true",
                  "p_new_true", "p_robust", "p_marginal"):
            if k in g:
                r[k.replace("p_", "")] = float((g[k] < alpha).mean())
        r["beta_hat"] = g.beta_hat.median()
        r["beta_null"] = g.beta_null.median()
        r["f_hat"] = g.f_hat.median()
        r["noise_dom"] = g.noise_dominated.mean()
        rows.append(r)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    nrep, outp, workers = int(sys.argv[1]), sys.argv[2], int(sys.argv[3])
    only = [c for c in os.environ.get("CELLS", "").split(",") if c]  # optional subset of cell names
    todo = [(c, 41_000_000 + 1000 * i + k) for i, c in enumerate(cells()) for k in range(nrep)
            if not only or c["name"] in only]
    done = set()
    if os.path.exists(outp) and os.path.getsize(outp) > 0:
        with open(outp) as f:
            done = {int(r["seed"]) for r in csv.DictReader(f)}
    todo = [x for x in todo if x[1] not in done]
    print(f"{len(todo)} tasks", flush=True)
    t0, header = time.time(), not (os.path.exists(outp) and os.path.getsize(outp) > 0)
    with Pool(workers) as p, open(outp, "a", newline="") as f:
        w = None
        for i, row in enumerate(p.imap_unordered(one, todo, chunksize=2)):
            if w is None:
                w = csv.DictWriter(f, fieldnames=list(row))
                if header:
                    w.writeheader()
            w.writerow(row); f.flush()
            if (i + 1) % 200 == 0:
                print(f"{i + 1}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
    pd.set_option("display.width", 250)
    print(summarise(pd.read_csv(outp)).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("nugget fix validation finished", flush=True)
