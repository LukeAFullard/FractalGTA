"""Group persistence test on a common design (stage 2): level and power in simulation, and level on the real
Chesapeake designs. Protocol: GROUP_PERSISTENCE_TEST_PROTOCOL.md (written before this code).

Usage:  python group_persistence_test.py sim  [workers]          simulation -> group_persistence_test_rows.csv
        python group_persistence_test.py real CACHE [workers]    real       -> group_persistence_test_real_rows.csv
        python group_persistence_test.py report                  scores both -> stdout
Set CACHE_DIR=DIR to make a run resumable. SMOKE=1 runs 4 datasets per cell and 4 real null datasets; its outputs
carry the suffix _smoke.
"""
from __future__ import annotations

import json
import os
import sys
import warnings
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from scipy.special import logsumexp

from fgta_wq import compare as cm
from fgta_wq.engine import FractalEngine
from fgta_wq.regional import _AnnualMeans, _beta_pool, _exchangeable, _nearest_corr, _rho_from_resid, simulate_joint_noise

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import group_persistence as gp                                # noqa: E402  (stage 1: generator parts, real records)
import site_comparison as sc                                  # noqa: E402  (sampler, noise variance, scoring helpers)

ALPHA, ALPHA2 = 0.05, 0.10                                    # scored level; reported level (protocol)
R1_BAND = (0.025, 0.075)                                      # R1 pass band for the false-positive rate (protocol)
SMOKE = os.environ.get("SMOKE") == "1"
CACHE_DIR = Path(os.environ["CACHE_DIR"]) if os.environ.get("CACHE_DIR") else None
SFX = "_smoke" if SMOKE else ""
N_REAL = 4 if SMOKE else 400
EPOCH_YEAR = 1970                                             # t_days of the USGS records count from 1970-01-01
POWER_TARGET = 0.8                                            # the power read off for each group size (protocol)

# ----------------------------------------------------------------------------- cells (protocol, "Simulation")
SPEC = dict(gp.SPEC, nug1=gp.F_NUG, nug2=gp.F_NUG)


def cell(label, n, role, **kw):
    return label, dict(spec=dict(SPEC, **kw), n=n, role=role)


CELLS = dict([
    cell("n5v5", 400, "model", k1=5, k2=5),
    cell("n10v10", 400, "model"),
    cell("n15v15", 400, "model", k1=15, k2=15),
    cell("n5v15", 400, "model", k1=5, k2=15),
    cell("mu0.5", 400, "model", mu1=0.5, mu2=0.5),
    cell("tau0", 400, "model", tau1=0.0, tau2=0.0),
    cell("spread", 400, "model", tau1=0.1, tau2=0.3),
    cell("mixed", 400, "model", design="mixed"),
    cell("design", 400, "model", design="confounded"),
    cell("nugget", 400, "model", nug1=0.1, nug2=0.5),
    cell("coh0.5", 400, "correlated", coh="all0.5"),
    cell("cluster", 400, "robustness", coh="cluster"),
    cell("t3", 400, "robustness", nugget="t3"),
    *[cell(f"pow-n{k}-d{d}", 200, "power", k1=k, k2=k, mu1=0.8 + d, mu2=0.8)
      for k in (5, 10, 15) for d in (0.2, 0.4, 0.6)],
    *[cell(f"pow-mixed-n{k}-d0.4", 200, "power", k1=k, k2=k, mu1=1.2, mu2=0.8, design="mixed") for k in (10, 15)],
])


def _seed(*parts):
    return zlib.crc32(("group-persistence-test " + " ".join(str(p) for p in parts)).encode())


def dataset(s, rng):
    """Stage 1 generator with a nugget share per group; then every record on the common design, then fitted."""
    K = s["k1"] + s["k2"]
    true = np.r_[s["mu1"] + s["tau1"] * rng.standard_normal(s["k1"]),
                 s["mu2"] + s["tau2"] * rng.standard_normal(s["k2"])]
    true = np.clip(true, *gp.BETA_CLIP)
    ts = [sc.sample_days(yrs, int(round((20 - yrs) * 365.25)), per, rng) for yrs, per in gp.site_designs(s)]
    E = simulate_joint_noise(ts, list(true), [1.0] * K, [0.0] * K, gp.coherence(s), 1, rng)
    ys = []
    for i, (t, e) in enumerate(zip(ts, E)):
        fr = e[:, 0]
        f = s["nug1"] if i < s["k1"] else s["nug2"]
        nug = rng.standard_t(3, t.size) / np.sqrt(3.0) if s["nugget"] == "t3" else rng.standard_normal(t.size)
        ys.append(0.4 * np.sin(2 * np.pi * t / 365.25) + np.sqrt(sc.VAR) * (np.sqrt(1 - f) * fr / fr.std()
                                                                              + np.sqrt(f) * nug))
    names = [f"s{i}" for i in range(K)]
    cd = cm._common_design({n: t for n, t in zip(names, ts)})
    vals, groups, kept = {}, {}, []
    for i, n in enumerate(names):
        k = cd.keep[n]
        vals[n] = gp.measured_beta(ts[i][k].astype(float), ys[i][k])
        groups[n] = "G1" if i < s["k1"] else "G2"
        kept.append(k.size / ts[i].size)
    return vals, groups, true, cd, float(np.mean(kept))


def trial(args):
    label, i = args
    fc = CACHE_DIR / "sim" / label / f"{i}.json" if CACHE_DIR else None
    if fc and fc.exists():
        return json.loads(fc.read_text())
    s = CELLS[label]["spec"]
    rng = np.random.default_rng(_seed(label, i))
    try:
        vals, groups, true, cd, kept = dataset(s, rng)
    except ValueError as err:                  # too few shared years: the method refuses (amendment 2)
        row = dict(cell=label, i=i, p=np.nan, refused=str(err))
    else:
        r = cm._group_difference(vals, groups, ALPHA, rng=rng, interval=False)
        row = dict(cell=label, i=i, p=r.p_value, t=r.t, d=r.delta, truth=s["mu1"] - s["mu2"], m1=r.mean_beta[0],
                   m2=r.mean_beta[1], true_m1=float(true[:s["k1"]].mean()), true_m2=float(true[s["k1"]:].mean()),
                   exact=r.exact, per_year=cd.per_year, n_years=len(cd.years), kept=kept, refused="")
    row = {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in row.items()}
    if fc:
        fc.parent.mkdir(parents=True, exist_ok=True)
        fc.write_text(json.dumps(row))
    return row


def run_sim(workers):
    jobs = [(lab, i) for lab, c in CELLS.items() for i in range(4 if SMOKE else c["n"])]
    with ProcessPoolExecutor(workers) as ex:
        rows = list(ex.map(trial, jobs, chunksize=1))
    pd.DataFrame(rows).to_csv(HERE / f"group_persistence_test_rows{SFX}.csv", index=False)


# ----------------------------------------------------------------------------- real designs (R1, R2)
def variable_job(args):
    """All null datasets of one variable (one variable at a time keeps memory low): the stage 1 generator on the full
    record, then the common design, then the refit. Light copies of the full-record fits only."""
    cache, sp = args
    fc = CACHE_DIR / "real" / f"{sp}.json" if CACHE_DIR else None
    if fc and fc.exists():
        return json.loads(fc.read_text())
    recs = gp.load_records(Path(cache))[sp]
    sites = sorted(recs)
    light, logL, ts, res = {}, [], [], []
    for s in sites:                                             # as stage 1's _prepare, one engine at a time
        t, X0, xc = cm._design(recs[s], True)
        e = FractalEngine(t, recs[s]["y"], X0, xc[:, None])
        ll, _, _, s2 = e.loglik_grid(e._rotate(e.z[:, None]), True)
        X = np.column_stack([X0, xc])
        coef, *_ = np.linalg.lstsq(X, recs[s]["y"], rcond=None)
        logL.append(logsumexp(ll[..., 0] + e.log_w_eta[None, :], axis=1))
        light[s] = dict(ll=ll[..., 0], s2=s2[..., 0], betas=e.betas.copy(), n_pl=e.n_pl, sc=np.asarray(e.sc, float),
                        etas=e.etas.copy(), t=np.rint(e.t).astype(np.int64), mean=X @ coef)
        Q, _ = np.linalg.qr(X)
        ts.append(t)
        res.append((recs[s]["y"] - Q @ (Q.T @ recs[s]["y"]))[:, None])
        grid_betas = e.betas.copy()
        del e
    mu, _, tau, *_ = _beta_pool(np.array(logL), grid_betas)
    r, nn = _rho_from_resid([_AnnualMeans(t, 4) for t in ts], res, 8)
    r = r[..., 0]
    rho_ex = float(_exchangeable(r[..., None], nn)[0])
    R = _nearest_corr(np.clip(np.where(np.isfinite(r), r, rho_ex), 0.0, 0.9))
    cd = cm._common_design({s: recs[s]["t_days"] for s in sites})
    engs, obs = {}, {}
    for s in sites:
        k = cd.keep[s]
        sub = dict(recs[s], t_days=np.asarray(recs[s]["t_days"], float)[k], y=np.asarray(recs[s]["y"], float)[k])
        t, X0, xc = cm._design(sub, True)
        engs[s] = FractalEngine(t, sub["y"], X0, xc[:, None])
        obs[s] = float(engs[s].fit(True).beta)
    null = []
    for rep in range(N_REAL):
        rng = np.random.default_rng(_seed("null", rep, sp))
        bdraw = mu + tau * rng.standard_normal(len(sites))
        bis, scale, sdn = [], [], []
        for s, b in zip(sites, bdraw):
            L = light[s]
            bi = int(np.argmin(np.abs(L["betas"][:L["n_pl"]] - b)))
            ei = int(np.argmax(L["ll"][bi]))
            bis.append(float(L["betas"][bi]))
            scale.append(np.sqrt(L["s2"][bi, ei] / L["sc"][bi]))
            sdn.append(np.sqrt(L["s2"][bi, ei] * L["etas"][ei]))
        E = simulate_joint_noise([light[s]["t"] for s in sites], bis, scale, sdn, R, 1, rng)
        null.append({s: float(sc._with_y(engs[s], (light[s]["mean"] + E[k][:, 0])[cd.keep[s]]).fit(True).beta)
                     for k, s in enumerate(sites)})
    out = dict(sp=sp, sites=sites, obs=obs, null=null, mu=float(mu), tau=float(tau),
               years=f"{cd.years[0] + EPOCH_YEAR}-{cd.years[-1] + EPOCH_YEAR} ({len(cd.years)})", per_year=cd.per_year,
               kept=float(np.mean([cd.keep[s].size / np.size(recs[s]["t_days"]) for s in sites])))
    if fc:
        fc.parent.mkdir(parents=True, exist_ok=True)
        fc.write_text(json.dumps(out))
    return out


def _tests(values, sites_all):
    out = {}
    for gname in gp.GROUPINGS:
        grp = gp.groups_for(gname, sites_all)
        r = cm._group_difference(values, grp, ALPHA, interval=False)
        out[f"{gname}_strat_p"], out[f"{gname}_strat_d"] = r.p_value, r.delta
        for sp, v in values.items():
            try:
                rr = cm._group_difference(v, {s: grp[s] for s in v}, ALPHA, interval=False)
                out[f"{gname}_{sp}_p"], out[f"{gname}_{sp}_d"] = rr.p_value, rr.delta
            except ValueError:
                pass
    return out


def run_real(cache, workers):
    sys.path.insert(0, str(HERE.parent / "usgs"))
    import usgs_data as ud
    with ProcessPoolExecutor(workers) as ex:
        V = {v["sp"]: v for v in ex.map(variable_job, [(str(cache), sp) for sp in ud.SPECIES], chunksize=1)}
    sites_all = sorted({s for v in V.values() for s in v["sites"]})
    row = dict(kind="observed", rep=0, **_tests({sp: v["obs"] for sp, v in V.items()}, sites_all))
    row.update({f"beta_{sp}_{s}": b for sp, v in V.items() for s, b in v["obs"].items()})
    row.update({f"design_{sp}_years": v["years"] for sp, v in V.items()})
    row.update({f"design_{sp}_per_year": v["per_year"] for sp, v in V.items()})
    row.update({f"design_{sp}_kept": v["kept"] for sp, v in V.items()})
    rows = [row] + [dict(kind="null", rep=r, **_tests({sp: v["null"][r] for sp, v in V.items()}, sites_all))
                    for r in range(N_REAL)]
    pd.DataFrame(rows).to_csv(HERE / f"group_persistence_test_real_rows{SFX}.csv", index=False)


# ----------------------------------------------------------------------------- scoring
def report_sim(df):
    L_ = []
    P = L_.append
    K = sum(c["role"] in ("model", "correlated") for c in CELLS.values())
    P("## Simulation: rejection rate (null cells) or power, on the common design")
    P(f"Level rule at alpha = {ALPHA}: exact binomial at {ALPHA}/{K} (model two-sided; correlated too-high only); "
      f"robustness reported, not deciding. Rates at alpha = {ALPHA2} reported with the same rule (not deciding).")
    P(f"{'cell':18s} {'role':11s} {'n':>4s} {'rej5':>6s} {'95% CI':>13s} {'verdict':>9s} {'rej10':>6s} {'v10':>5s} "
      f"{'grid/yr':>7s} {'years':>5s} {'kept':>5s} {'mean d':>7s} {'true d':>7s} {'refused':>7s}")
    fails = []
    for lab, c in CELLS.items():
        d = df[(df.cell == lab) & df.p.notna()]                 # refused datasets are not computable
        n, role = len(d), c["role"]
        n_ref = int(((df.cell == lab) & df.p.isna()).sum())
        k, k10 = int((d.p <= ALPHA).sum()), int((d.p <= ALPHA2).sum())
        lo, hi = sc.wilson(k, n)
        v = v10 = ""
        if role != "power":
            side = "two" if role == "model" else "high"
            bad = sc.binom_bad(k, n, ALPHA, ALPHA / K, side)
            v = ("FAIL" if bad else "ok") + ("(rob)" if role == "robustness" and bad else "")
            v10 = "FAIL" if sc.binom_bad(k10, n, ALPHA2, ALPHA / K, side) else "ok"
            if bad and role != "robustness":
                fails.append(f"{lab} level")
        P(f"{lab:18s} {role:11s} {n:4d} {k / max(n, 1):6.3f} {f'{lo:.3f}-{hi:.3f}':>13s} {v:>9s} "
          f"{k10 / max(n, 1):6.3f} {v10:>5s} {d.per_year.median():7.0f} {d.n_years.median():5.0f} "
          f"{d.kept.mean():5.2f} {d.d.mean():+7.3f} {(d.true_m1 - d.true_m2).mean():+7.3f} {n_ref:7d}")
    P("Rates are over computable datasets; 'refused' counts datasets whose sites shared too few sampled years.")
    P(f"Decision inputs: failed = {fails if fails else 'none'}")
    for k in (5, 10, 15):
        ds = [0.0, 0.2, 0.4, 0.6]
        base = {5: "n5v5", 10: "n10v10", 15: "n15v15"}[k]
        ok = df[df.p.notna()]
        pw = [np.mean(ok[ok.cell == base].p <= ALPHA)] + [np.mean(ok[ok.cell == f"pow-n{k}-d{d}"].p <= ALPHA)
                                                         for d in ds[1:]]
        hit = next((f"{np.interp(POWER_TARGET, [pw[i - 1], pw[i]], [ds[i - 1], ds[i]]):.2f} (interp.)"
                    for i in range(1, len(ds)) if pw[i - 1] < POWER_TARGET <= pw[i]), f"not reached by {ds[-1]}")
        P(f"  power {k}+{k} sites: " + ", ".join(f"d={d:g}: {q:.2f}" for d, q in zip(ds, pw))
          + f"  -> {POWER_TARGET:.0%} at d = {hit}")
    ok = df[df.p.notna()]
    for k in (10, 15):
        P(f"  cost of the common design, {k}+{k} sites, d=0.4: 20-yr monthly "
          f"{np.mean(ok[ok.cell == f'pow-n{k}-d0.4'].p <= ALPHA):.2f}, mixed designs "
          f"{np.mean(ok[ok.cell == f'pow-mixed-n{k}-d0.4'].p <= ALPHA):.2f}")
    return L_


def report_real(df):
    L_ = []
    P = L_.append
    a, b = R1_BAND
    nl = df[df.kind == "null"]
    P(f"\n## R1: level on the real Chesapeake designs, common design ({len(nl)} null datasets; pass band "
      f"{a:.1%}-{b:.1%})")
    per, ok_all = [], True
    for g in gp.GROUPINGS:
        p = nl[f"{g}_strat_p"].astype(float)
        k, n = int((p <= ALPHA).sum()), int(p.notna().sum())
        lo, hi = sc.wilson(k, n)
        ok = a <= k / max(n, 1) <= b
        ok_all &= ok
        P(f"stratified, {g:5s}: {k}/{n} = {k / max(n, 1):.3f} (95% CI {lo:.3f}-{hi:.3f}): {'PASS' if ok else 'FAIL'}; "
          f"alpha {ALPHA2}: {np.mean(p <= ALPHA2):.3f}")
        cols = [c for c in nl if c.startswith(f"{g}_") and c.endswith("_p") and "strat" not in c]
        vals = nl[cols].to_numpy(float).ravel()
        per.append(vals[np.isfinite(vals)])
        P(f"  per variable, {g}: " + ", ".join(f"{c.split('_')[1]} {np.nanmean(nl[c].astype(float) <= ALPHA):.3f}"
                                               for c in cols))
    allv = np.concatenate(per)
    k, n = int((allv <= ALPHA).sum()), allv.size
    lo, hi = sc.wilson(k, n)
    ok = n > 0 and a <= k / n <= b
    ok_all &= ok
    P(f"per-variable tests pooled: {k}/{n} = {k / max(n, 1):.3f} (95% CI {lo:.3f}-{hi:.3f}): "
      f"{'PASS' if ok else 'FAIL'}")
    P(f"R1 overall: {'PASS' if ok_all else 'FAIL'}")
    ob = df[df.kind == "observed"]
    if len(ob):
        o = ob.iloc[0]
        P("\n## Common designs used (observed records)")
        P(", ".join(f"{c.split('_')[1]} {o[c]} at {int(float(o[c.replace('_years', '_per_year')]))}/yr, "
                    f"{float(o[c.replace('_years', '_kept')]):.0%} of samples kept"
                    for c in ob if c.startswith("design_") and c.endswith("_years")))
        P("\n## R2: observed comparisons (exploratory; size of a difference not estimated)")
        for g in gp.GROUPINGS:
            cols = [c for c in ob if c.startswith(f"{g}_") and c.endswith("_p") and "strat" not in c]
            P(f"{g}: stratified p = {float(o[f'{g}_strat_p']):.3f} (higher: "
              f"{'first' if float(o[f'{g}_strat_d']) > 0 else 'second'} group); per variable: "
              + ", ".join(f"{c.split('_')[1]} p {float(o[c]):.2f}" for c in cols))
    return L_


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "sim":
        run_sim(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
    elif cmd == "real":
        run_real(Path(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 4)
    elif cmd == "report":
        out = ["Group persistence test on a common design (GROUP_PERSISTENCE_TEST_PROTOCOL.md)",
               f"Studentised permutation test (Welch t); all relabellings up to {cm.PERM_EXACT_MAX}, else "
               f"{cm.PERM_RANDOM} random. Grids per year: {cm.GRID_PER_YEAR}; at least {cm.MIN_OVERLAP_YEARS} "
               "shared calendar years."]
        f = HERE / f"group_persistence_test_rows{SFX}.csv"
        if f.exists():
            out += report_sim(pd.read_csv(f))
        f = HERE / f"group_persistence_test_real_rows{SFX}.csv"
        if f.exists():
            out += report_real(pd.read_csv(f, keep_default_na=False, na_values=["", "nan", "NaN"]))
        print("\n".join(out))
