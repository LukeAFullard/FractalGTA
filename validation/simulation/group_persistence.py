"""Group persistence comparison (fgta_wq.compare._group_difference): level, power and interval coverage in simulation,
and level on the real Chesapeake designs. Protocol: GROUP_PERSISTENCE_PROTOCOL.md (written before this code).

Usage:  python group_persistence.py sim  [workers]          simulation cells -> group_persistence_rows.csv
        python group_persistence.py real CACHE [workers]    real designs     -> group_persistence_real_rows.csv
        python group_persistence.py report                  scores both      -> stdout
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
from fgta_wq.design import harmonics, trend_column
from fgta_wq.engine import FractalEngine
from fgta_wq.regional import _AnnualMeans, _beta_pool, _exchangeable, _nearest_corr, _rho_from_resid, simulate_joint_noise

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import site_comparison as sc                                  # noqa: E402  (sampler, noise variance, scoring helpers)

ALPHA, ALPHA2 = 0.05, 0.10                                    # scored level; reported level (protocol)
SMOKE = os.environ.get("SMOKE") == "1"
CACHE_DIR = Path(os.environ["CACHE_DIR"]) if os.environ.get("CACHE_DIR") else None
SFX = "_smoke" if SMOKE else ""
N_REAL = 4 if SMOKE else 400
BETA_CLIP = (0.0, 1.8)                                        # true site betas (protocol, generator)
F_NUG = 0.25

# ----------------------------------------------------------------------------- cells (protocol, "Simulation")
SPEC = dict(k1=10, k2=10, mu1=1.0, mu2=1.0, tau1=0.2, tau2=0.2, design="same", coh="none", nugget="gauss")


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
    cell("coh0.5", 400, "correlated", coh="all0.5"),
    cell("cluster", 400, "robustness", coh="cluster"),
    cell("design", 400, "robustness", design="confounded"),
    cell("t3", 400, "robustness", nugget="t3"),
    *[cell(f"pow-n{k}-d{d}", 200, "power", k1=k, k2=k, mu1=0.8 + d, mu2=0.8)
      for k in (5, 10, 15) for d in (0.2, 0.4, 0.6)],
])


def _seed(*parts):
    return zlib.crc32(("group-persistence " + " ".join(str(p) for p in parts)).encode())


def site_designs(s):
    """(years, per_year) of each site, group 1 first."""
    out = []
    for g, k in ((1, s["k1"]), (2, s["k2"])):
        for i in range(k):
            if s["design"] == "mixed":
                out.append((10 if i < k / 2 else 20, 4 if i % 4 == 0 else 12))
            elif s["design"] == "confounded":
                out.append((10, 4) if g == 1 else (20, 12))
            else:
                out.append((20, 12))
    return out


def coherence(s):
    K = s["k1"] + s["k2"]
    if s["coh"] == "none":
        return np.eye(K)
    if s["coh"] == "all0.5":
        R = np.full((K, K), 0.5)
    else:
        g = np.r_[np.zeros(s["k1"]), np.ones(s["k2"])]
        R = np.where(g[:, None] == g[None, :], 0.7, 0.3)
    np.fill_diagonal(R, 1.0)
    return R


def measured_beta(t, y):
    X0 = np.column_stack([np.ones(t.size), harmonics(t, 2), trend_column(t)])
    return float(FractalEngine(t, y, X0).fit(False).beta)


def dataset(s, rng):
    K = s["k1"] + s["k2"]
    true = np.r_[s["mu1"] + s["tau1"] * rng.standard_normal(s["k1"]),
                 s["mu2"] + s["tau2"] * rng.standard_normal(s["k2"])]
    true = np.clip(true, *BETA_CLIP)
    ts = []
    for yrs, per in site_designs(s):
        ts.append(sc.sample_days(yrs, int(round((20 - yrs) * 365.25)), per, rng))
    E = simulate_joint_noise(ts, list(true), [1.0] * K, [0.0] * K, coherence(s), 1, rng)
    vals, groups = {}, {}
    for i, (t, e) in enumerate(zip(ts, E)):
        fr = e[:, 0]
        nug = rng.standard_t(3, t.size) / np.sqrt(3.0) if s["nugget"] == "t3" else rng.standard_normal(t.size)
        y = 0.4 * np.sin(2 * np.pi * t / 365.25) + np.sqrt(sc.VAR) * (np.sqrt(1 - F_NUG) * fr / fr.std()
                                                                      + np.sqrt(F_NUG) * nug)
        vals[f"s{i}"] = measured_beta(t.astype(float), y)
        groups[f"s{i}"] = "G1" if i < s["k1"] else "G2"
    return vals, groups, true


def trial(args):
    label, i = args
    fc = CACHE_DIR / "sim" / label / f"{i}.json" if CACHE_DIR else None
    if fc and fc.exists():
        return json.loads(fc.read_text())
    s = CELLS[label]["spec"]
    rng = np.random.default_rng(_seed(label, i))
    vals, groups, true = dataset(s, rng)
    r = cm._group_difference(vals, groups, ALPHA, rng=rng)
    row = dict(cell=label, i=i, p=r.p_value, t=r.t, d=r.delta, lo=r.delta_ci[0], hi=r.delta_ci[1],
               truth=s["mu1"] - s["mu2"], m1=r.mean_beta[0], m2=r.mean_beta[1], sd1=r.sd_beta[0], sd2=r.sd_beta[1],
               true_m1=float(true[:s["k1"]].mean()), true_m2=float(true[s["k1"]:].mean()), exact=r.exact)
    row = {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in row.items()}
    if fc:
        fc.parent.mkdir(parents=True, exist_ok=True)
        fc.write_text(json.dumps(row))
    return row


def run_sim(workers):
    jobs = [(lab, i) for lab, c in CELLS.items() for i in range(4 if SMOKE else c["n"])]
    with ProcessPoolExecutor(workers) as ex:
        rows = list(ex.map(trial, jobs, chunksize=1))
    pd.DataFrame(rows).to_csv(HERE / f"group_persistence_rows{SFX}.csv", index=False)


# ----------------------------------------------------------------------------- real designs (R1, R2)
GROUPINGS = {   # fixed in the protocol from the NWIS site file
    "size": {"large": ["Rappahannock", "James", "Potomac", "Susquehanna"]},
    "state": {"MD-DC-PA": ["Choptank", "Patuxent", "Potomac", "Susquehanna"]},
}
_REC = {}


def load_records(cache):
    sys.path.insert(0, str(HERE.parent / "usgs"))
    import usgs_data as ud
    recs = {}
    for sp in ud.SPECIES:
        for w, q, lab in [s for s in ud.SITES if s[2] != "Kansas"]:
            d = ud.load_series(w, q, sp, cache)
            if d is None:
                continue
            g, t, y, feats, _, _ = d
            qd = ud.fetch_daily_q(q, ud.Q0, ud.WQ1, cache)
            qd["date"] = pd.to_datetime(qd["date"])
            qday = ((qd["date"] - ud.EPOCH).dt.days).to_numpy()
            recs.setdefault(sp, {})[lab] = dict(t_days=np.asarray(t, float), y=np.asarray(y, float), q_day=qday,
                                                q=qd["q"].to_numpy(float))
    return recs


def groups_for(name, sites):
    big = GROUPINGS[name]
    lab1 = next(iter(big))
    other = {"size": "small", "state": "VA"}[name]
    return {s: (lab1 if s in big[lab1] else other) for s in sites}


def _prepare(cache):
    """Per record: engine (flow design of §22), observed grid, OLS mean; per variable: beta pool and coherence."""
    if _REC:
        return _REC
    recs = load_records(Path(cache))
    for sp, d in recs.items():
        sites = sorted(d)
        engs, grids, means, logL, ts, Qs = {}, {}, {}, [], [], []
        for s in sites:
            t, X0, xc = cm._design(d[s], True)
            e = FractalEngine(t, d[s]["y"], X0, xc[:, None])
            ll, _, _, s2 = e.loglik_grid(e._rotate(e.z[:, None]), True)
            engs[s], grids[s] = e, (ll[..., 0], s2[..., 0])
            X = np.column_stack([X0, xc])
            coef, *_ = np.linalg.lstsq(X, d[s]["y"], rcond=None)
            means[s] = X @ coef
            logL.append(logsumexp(ll[..., 0] + e.log_w_eta[None, :], axis=1))
            ts.append(t)
            Q, _ = np.linalg.qr(X)
            Qs.append((Q, d[s]["y"] - Q @ (Q.T @ d[s]["y"])))
        mu, _, tau, *_ = _beta_pool(np.array(logL), engs[sites[0]].betas)
        ams = [_AnnualMeans(t, 4) for t in ts]
        r, nn = _rho_from_resid(ams, [q[1][:, None] for q in Qs], 8)
        r = r[..., 0]
        rho_ex = float(_exchangeable(r[..., None], nn)[0])
        R = _nearest_corr(np.clip(np.where(np.isfinite(r), r, rho_ex), 0.0, 0.9))
        _REC[sp] = dict(sites=sites, engs=engs, grids=grids, means=means, mu=float(mu), tau=float(tau), R=R,
                        beta_obs={s: float(engs[s].fit(True).beta) for s in sites})
    return _REC


def _tests(values, sites_all):
    out = {}
    for gname in GROUPINGS:
        grp = groups_for(gname, sites_all)
        r = cm._group_difference(values, grp, ALPHA)
        out[f"{gname}_strat_p"], out[f"{gname}_strat_d"] = r.p_value, r.delta
        for sp, v in values.items():
            g = {s: grp[s] for s in v}
            try:
                rr = cm._group_difference(v, g, ALPHA)
                out[f"{gname}_{sp}_p"], out[f"{gname}_{sp}_d"] = rr.p_value, rr.delta
            except ValueError:
                pass
    return out


def real_job(args):
    cache, r = args
    fc = CACHE_DIR / "real" / f"{r}.json" if CACHE_DIR else None
    if fc and fc.exists():
        return json.loads(fc.read_text())
    P = _prepare(cache)
    sites_all = sorted({s for v in P.values() for s in v["sites"]})
    if r < 0:                                                   # observed
        values = {sp: v["beta_obs"] for sp, v in P.items()}
        row = dict(kind="observed", rep=0, **_tests(values, sites_all))
        row.update({f"beta_{sp}_{s}": b for sp, v in values.items() for s, b in v.items()})
        row.update({f"pool_{sp}_{k}": P[sp][k] for sp in P for k in ("mu", "tau")})
    else:
        rng = np.random.default_rng(_seed("null", r))
        values = {}
        for sp, v in P.items():
            sites = v["sites"]
            e0 = v["engs"][sites[0]]
            bdraw = v["mu"] + v["tau"] * rng.standard_normal(len(sites))
            bis, scale, sdn, tl = [], [], [], []
            for s, b in zip(sites, bdraw):
                e = v["engs"][s]
                bi = int(np.argmin(np.abs(e.betas[:e.n_pl] - b)))
                ll, s2 = v["grids"][s]
                ei = int(np.argmax(ll[bi]))
                bis.append(float(e.betas[bi]))
                scale.append(np.sqrt(s2[bi, ei] / e.sc[bi]))
                sdn.append(np.sqrt(s2[bi, ei] * e.etas[ei]))
                tl.append(np.rint(e.t).astype(np.int64))
            E = simulate_joint_noise(tl, bis, scale, sdn, v["R"], 1, rng)
            values[sp] = {s: float(sc._with_y(v["engs"][s], v["means"][s] + E[k][:, 0]).fit(True).beta)
                          for k, s in enumerate(sites)}
        row = dict(kind="null", rep=r, **_tests(values, sites_all))
    row = {k: (float(x) if isinstance(x, (np.floating, float)) else x) for k, x in row.items()}
    if fc:
        fc.parent.mkdir(parents=True, exist_ok=True)
        fc.write_text(json.dumps(row))
    return row


def run_real(cache, workers):
    jobs = [(str(cache), -1)] + [(str(cache), r) for r in range(N_REAL)]
    with ProcessPoolExecutor(workers) as ex:
        rows = list(ex.map(real_job, jobs, chunksize=max(1, N_REAL // (4 * workers))))
    pd.DataFrame(rows).to_csv(HERE / f"group_persistence_real_rows{SFX}.csv", index=False)


# ----------------------------------------------------------------------------- scoring
def report_sim(df):
    L_ = []
    P = L_.append
    K = sum(c["role"] in ("model", "correlated") for c in CELLS.values())
    Kint = sum(c["role"] != "robustness" for c in CELLS.values())
    P("## Simulation: rejection rate (null cells) or power, and interval coverage of mu1 - mu2")
    P(f"Level rule at alpha = {ALPHA}: exact binomial at {ALPHA}/{K} (model two-sided; correlated too-high only); "
      f"robustness reported, not deciding. Coverage rule: too low by the exact binomial test of 95% at 0.05/{Kint}, "
      f"one-sided. Rates at alpha = {ALPHA2} reported with the same rule (not deciding).")
    P(f"{'cell':14s} {'role':11s} {'n':>4s} {'rej5':>6s} {'95% CI':>13s} {'verdict':>9s} {'rej10':>6s} {'v10':>5s} "
      f"{'cover':>6s} {'verdict':>7s} {'mean d':>7s}")
    fails = []
    for lab, c in CELLS.items():
        d = df[df.cell == lab]
        n, role = len(d), c["role"]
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
        okc = (d.lo <= d.truth + 1e-9) & (d.hi >= d.truth - 1e-9)
        badc = sc.binom_bad(int(okc.sum()), n, 0.95, 0.05 / Kint, "low")
        cv = "FAIL" if badc else "ok"
        if badc and role != "robustness":
            fails.append(f"{lab} interval")
        P(f"{lab:14s} {role:11s} {n:4d} {k / max(n, 1):6.3f} {f'{lo:.3f}-{hi:.3f}':>13s} {v:>9s} {k10 / max(n, 1):6.3f} "
          f"{v10:>5s} {okc.mean():6.3f} {cv:>7s} {d.d.mean():+7.3f}")
    P(f"Decision inputs: failed = {fails if fails else 'none'}")
    for k in (5, 10, 15):
        ds = [0.0, 0.2, 0.4, 0.6]
        base = {5: "n5v5", 10: "n10v10", 15: "n15v15"}[k]
        pw = [np.mean(df[df.cell == base].p <= ALPHA)] + [np.mean(df[df.cell == f"pow-n{k}-d{d}"].p <= ALPHA)
                                                         for d in ds[1:]]
        hit = next((f"{np.interp(0.8, [pw[i - 1], pw[i]], [ds[i - 1], ds[i]]):.2f} (interp.)"
                    for i in range(1, len(ds)) if pw[i - 1] < 0.8 <= pw[i]), "not reached by 0.6")
        P(f"  power {k}+{k} sites: " + ", ".join(f"d={d:g}: {q:.2f}" for d, q in zip(ds, pw)) + f"  -> 80% at d = {hit}")
    return L_


def report_real(df):
    L_ = []
    P = L_.append
    nl = df[df.kind == "null"]
    P(f"\n## R1: level on the real Chesapeake designs ({len(nl)} null datasets; pass band 2.5-7.5%)")
    per = []
    for g in GROUPINGS:
        p = nl[f"{g}_strat_p"]
        k, n = int((p <= ALPHA).sum()), int(p.notna().sum())
        lo, hi = sc.wilson(k, n)
        ok = 0.025 <= k / max(n, 1) <= 0.075
        P(f"stratified, {g:5s}: {k}/{n} = {k / max(n, 1):.3f} (95% CI {lo:.3f}-{hi:.3f}): {'PASS' if ok else 'FAIL'}; "
          f"alpha {ALPHA2}: {np.mean(p <= ALPHA2):.3f}")
        cols = [c for c in nl if c.startswith(f"{g}_") and c.endswith("_p") and "strat" not in c]
        vals = nl[cols].to_numpy().ravel()
        vals = vals[np.isfinite(vals)]
        per.append(vals)
        P(f"  per variable, {g}: " + ", ".join(f"{c.split('_')[1]} {np.nanmean(nl[c] <= ALPHA):.3f}" for c in cols))
    allv = np.concatenate(per)
    k, n = int((allv <= ALPHA).sum()), allv.size
    lo, hi = sc.wilson(k, n)
    P(f"per-variable tests pooled: {k}/{n} = {k / n:.3f} (95% CI {lo:.3f}-{hi:.3f}): "
      f"{'PASS' if 0.025 <= k / n <= 0.075 else 'FAIL'}")
    ob = df[df.kind == "observed"]
    if len(ob):
        o = ob.iloc[0]
        P("\n## R2: observed comparisons (exploratory)")
        for g in GROUPINGS:
            cols = [c for c in ob if c.startswith(f"{g}_") and c.endswith("_p") and "strat" not in c]
            P(f"{g}: stratified p = {o[f'{g}_strat_p']:.3f}, mean difference {o[f'{g}_strat_d']:+.2f}; per variable: "
              + ", ".join(f"{c.split('_')[1]} {o[c.replace('_p', '_d')]:+.2f} (p {o[c]:.2f})" for c in cols))
    return L_


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "sim":
        run_sim(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
    elif cmd == "real":
        run_real(Path(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 4)
    elif cmd == "report":
        out = ["Group persistence comparison: simulation and real designs (GROUP_PERSISTENCE_PROTOCOL.md)",
               f"Studentised permutation test (Welch t); all relabellings up to {cm.PERM_EXACT_MAX}, else "
               f"{cm.PERM_RANDOM} random."]
        f = HERE / f"group_persistence_rows{SFX}.csv"
        if f.exists():
            out += report_sim(pd.read_csv(f))
        f = HERE / f"group_persistence_real_rows{SFX}.csv"
        if f.exists():
            out += report_real(pd.read_csv(f, keep_default_na=False, na_values=["", "nan", "NaN"]))
        print("\n".join(out))
