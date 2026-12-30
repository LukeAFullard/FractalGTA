"""Trend comparison of two sites (fgta_wq.compare._trend_difference): level, power and interval coverage in simulation,
and level on the real Chesapeake designs, for the three trend models. Protocol: TREND_COMPARISON_PROTOCOL.md (written
before this code).

Usage:  python trend_comparison.py sim  [workers]         simulation cells -> trend_comparison_rows.csv
        python trend_comparison.py real CACHE [workers]   real designs     -> trend_comparison_real_rows.csv
        python trend_comparison.py report                 scores both      -> stdout
Set CACHE_DIR=DIR to make a run resumable (one small JSON per pair). --smoke (or SMOKE=1) runs 4 pairs per cell and
3 real pairs; its outputs carry the suffix _smoke.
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
from scipy import stats

from fgta_wq import compare as cm
from fgta_wq.design import ewma
from fgta_wq.regional import simulate_joint_noise

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import site_comparison as sc                                  # noqa: E402  (generator pieces and real pairs of §22)

B = 199
ALPHA, ALPHA2 = 0.05, 0.10                                    # scored level; reported level (protocol)
MODELS = cm.TREND_MODELS
LN10 = np.log(10.0)
H_REAL = 0.0997                                               # median 2-yr Haar SD of the log10 records (amendment 2)
H_GEN = {10: 0.290, 20: 0.278}                                # generator's 2-yr Haar SD at beta 1.0 (amendment 2)
SMOKE = os.environ.get("SMOKE") == "1" or "--smoke" in sys.argv
if "--smoke" in sys.argv:
    sys.argv.remove("--smoke")
CACHE_DIR = Path(os.environ["CACHE_DIR"]) if os.environ.get("CACHE_DIR") else None
SFX = "_smoke" if SMOKE else ""


def theta(pct_per_decade):
    return float(np.log10(1.0 + pct_per_decade / 100.0) / 10.0)


# ----------------------------------------------------------------------------- cells (protocol, "Simulation")
SPEC = dict(sc.BASE, thA=0.0, thB=0.0, flowtrendA=False)
ROLE_ALL = dict(measured="model", flow="model", storage="model")


def cell(label, n, role, **kw):
    return label, dict(spec=dict(SPEC, **kw), n=n, role=role)


CELLS = dict([
    *[cell(f"base-b{b}-y{y}", 400, ROLE_ALL, betaA=b, betaB=b, years=y) for b in (0.5, 1.0, 1.5) for y in (10, 20)],
    *[cell(f"dbeta-y{y}", 400, ROLE_ALL, betaA=0.5, betaB=1.5, years=y) for y in (10, 20)],
    cell("bothtrend", 400, ROLE_ALL, thA=30.0, thB=30.0),
    cell("nugget", 400, ROLE_ALL, fA=0.10, fB=0.50),
    cell("quarterly", 400, ROLE_ALL, quarterlyB=True),
    cell("shorter", 400, ROLE_ALL, yearsB=10),
    cell("scale", 400, ROLE_ALL, sdB=2.0, flowB=0.5),
    cell("flowtrendA", 400, dict(measured="power", flow="model", storage="model"), flowtrendA=True),
    cell("coh0.5", 400, dict.fromkeys(MODELS, "correlated"), rho=0.5, shared=True),
    cell("coh0.9", 400, dict.fromkeys(MODELS, "correlated"), rho=0.9, shared=True),
    cell("t3", 400, dict.fromkeys(MODELS, "robustness"), nugget="t3"),
    cell("bpl", 400, dict.fromkeys(MODELS, "robustness"), noise="bpl"),
    cell("storeA", 400, dict.fromkeys(MODELS, "robustness"), gA=0.3, tauA=60),
    *[cell(f"pow-p{p}-y{y}", 200, dict.fromkeys(MODELS, "power"), thA=float(p), years=y)
      for p in (25, 50, 100, 200) for y in (10, 20)],
])


# ----------------------------------------------------------------------------- generator (§22 plus trends)
def simulate_pair(s, rng):
    nd = int((s["years"] + sc.BURN) * 365.25) + 30
    off = int(sc.BURN * 365.25)
    lqA = sc.flow_series(nd, off, rng)
    lqB = lqA.copy() if s["shared"] else sc.flow_series(nd, off, rng)
    lqB = s["flowB"] * lqB
    if s["flowtrendA"]:                                        # A's log flow falls by 1 SD over the sampled record
        day = np.arange(nd)
        lqA = lqA - np.clip((day - off) / (s["years"] * 365.25), 0.0, None)
    tA = sc.sample_days(s["years"], off, 12, rng)
    yb = s["yearsB"] or s["years"]
    startB = off + int(round((s["years"] - yb) * 365.25))
    tB = sc.sample_days(yb, startB, 4 if s["quarterlyB"] else 12, rng)
    if s["noise"] == "bpl":
        fb = 1.0 / (4 * 365.25)
        spec = lambda f: np.where(f >= fb, f ** -0.5, fb ** -0.5 * (f / fb) ** -1.5)
        frA, frB = sc.noise_on_grid(nd, rng, spec)[tA], sc.noise_on_grid(nd, rng, spec)[tB]
    else:
        R = np.array([[1.0, s["rho"]], [s["rho"], 1.0]])
        e = simulate_joint_noise([tA, tB], [s["betaA"], s["betaB"]], [1.0, 1.0], [0.0, 0.0], R, 1, rng)
        frA, frB = e[0][:, 0], e[1][:, 0]
    mid = off + s["years"] * 365.25 / 2
    out = []
    for t, lq, fr, f, sd, b, g, tau, th in ((tA, lqA, frA, s["fA"], 1.0, s["bA"], s["gA"], s["tauA"], s["thA"]),
                                            (tB, lqB, frB, s["fB"], s["sdB"], s["bB"], s["gB"], s["tauB"], s["thB"])):
        nug = rng.standard_t(3, t.size) / np.sqrt(3.0) if s["nugget"] == "t3" else rng.standard_normal(t.size)
        noise = sd * np.sqrt(sc.VAR) * (np.sqrt(1 - f) * fr / fr.std() + np.sqrt(f) * nug)
        y = 0.4 * np.sin(2 * np.pi * t / 365.25) + b * lq[t] / LN10 + noise + theta(th) * (t - mid) / 365.25
        if g:
            st = ewma(lq, tau)[t]
            y = y + g * (st - st.mean()) / st.std()
        out.append(dict(t_days=t.astype(float), y=y, q_day=np.arange(nd), q=np.exp(lq)))
    return out


def true_delta(s, model):
    d = theta(s["thA"]) - theta(s["thB"])
    if s["flowtrendA"] and model == "measured":
        d += -s["bA"] / LN10 / s["years"]                     # A's flow trend passed through its elasticity
    return d


def _seed(*parts):
    return zlib.crc32(("trend-compare " + " ".join(str(p) for p in parts)).encode())


def run_models(sites, rng, engs=None):
    a, b = cm._common_period(*sites)
    period = (max(a["t_days"].min(), b["t_days"].min()), min(a["t_days"].max(), b["t_days"].max()))
    row = dict(nA=int(a["t_days"].size), nB=int(b["t_days"].size), years=(period[1] - period[0]) / 365.25)
    for m in MODELS:
        ea, eb = engs[m] if engs else (cm._trend_engine(a, m), cm._trend_engine(b, m))
        r = cm._trend_difference(ea, eb, B, rng, ALPHA, m, period)
        lo2, hi2 = r.interval(1 - ALPHA2)
        row.update({f"{m}_p": r.p_value, f"{m}_t": r.t, f"{m}_d": r.delta, f"{m}_lo": r.delta_ci[0],
                    f"{m}_hi": r.delta_ci[1], f"{m}_lo90": lo2, f"{m}_hi90": hi2,
                    f"{m}_thA": r.trend[0], f"{m}_thB": r.trend[1], f"{m}_sA": r.trend_sd[0], f"{m}_sB": r.trend_sd[1]})
    return row


def _clean(row):
    return {k: (float(v) if isinstance(v, (np.floating, float)) else (bool(v) if isinstance(v, (bool, np.bool_)) else v))
            for k, v in row.items()}


def trial(args):
    label, i = args
    fc = CACHE_DIR / "sim" / label / f"{i}.json" if CACHE_DIR else None
    if fc and fc.exists():
        return json.loads(fc.read_text())
    c = CELLS[label]
    rng = np.random.default_rng(_seed(label, i))
    row = dict(cell=label, i=i, **{f"{m}_true": true_delta(c["spec"], m) for m in MODELS})
    row.update(run_models(simulate_pair(c["spec"], rng), rng))
    row = _clean(row)
    if fc:
        fc.parent.mkdir(parents=True, exist_ok=True)
        fc.write_text(json.dumps(row))
    return row


def run_sim(workers):
    jobs = [(lab, i) for lab, c in CELLS.items() for i in range(4 if SMOKE else c["n"])]
    with ProcessPoolExecutor(workers) as ex:
        rows = list(ex.map(trial, jobs, chunksize=2))
    pd.DataFrame(rows).to_csv(HERE / f"trend_comparison_rows{SFX}.csv", index=False)


# ----------------------------------------------------------------------------- real designs (R1, R2)
def _coherence(sites):
    """Annual-mean residual coherence of §22 amendment 1 (flow design of §22), clipped to 0-0.9."""
    from fgta_wq.regional import _AnnualMeans, _rho_from_resid
    res = []
    for s in sites:
        t, X0, xc = cm._design(s, True)
        X = np.column_stack([X0, xc])
        Q, _ = np.linalg.qr(X)
        y = np.asarray(s["y"], float)
        res.append((y - Q @ (Q.T @ y))[:, None])
    r, _ = _rho_from_resid([_AnnualMeans(s["t_days"], 4) for s in sites], res, 8)
    return float(np.clip(np.nan_to_num(r[0, 1, 0]), 0.0, 0.9))


def real_job(args):
    sp, la, lb, a, b = args
    fc = CACHE_DIR / "real" / f"{sp}_{la}_{lb}.json" if CACHE_DIR else None
    if fc and fc.exists():
        return json.loads(fc.read_text())
    try:
        a, b = cm._common_period(a, b)
    except ValueError:
        rows = [dict(kind="dropped", species=sp, A=la, B=lb)]
        if fc:
            fc.parent.mkdir(parents=True, exist_ok=True)
            fc.write_text(json.dumps(rows))
        return rows
    rho = _coherence([a, b])
    engs = {m: (cm._trend_engine(a, m), cm._trend_engine(b, m)) for m in MODELS}
    tl = [np.rint(s["t_days"]).astype(np.int64) for s in (a, b)]
    rows = []
    rng = np.random.default_rng(_seed("observed", sp, la, lb))
    row = dict(kind="observed", species=sp, A=la, B=lb, rep=0, rho=rho, log10=bool(a["log10"]))
    row.update(run_models([a, b], rng, engs))
    rows.append(_clean(row))
    obs = row
    for m in MODELS:
        pars, means = [], []
        w = np.array([1.0 / obs[f"{m}_sA"] ** 2, 1.0 / obs[f"{m}_sB"] ** 2])
        th_common = float(np.sum(w * np.array([obs[f"{m}_thA"], obs[f"{m}_thB"]])) / w.sum())
        for e, s in zip(engs[m], (a, b)):
            f = e.fit(True)
            X = np.column_stack([e.X0, e.X1])
            coef, *_ = np.linalg.lstsq(X, e.y, rcond=None)
            coef[-1] = th_common
            means.append(X @ coef)
            pars.append((float(e.betas[f.bi]), np.sqrt(f.sigma2 / e.sc[f.bi]), np.sqrt(f.sigma2 * f.eta)))
        R = np.array([[1.0, rho], [rho, 1.0]])
        for r in range(10):
            rng = np.random.default_rng(_seed("null", m, sp, la, lb, r))
            E = simulate_joint_noise(tl, [p[0] for p in pars], [p[1] for p in pars], [p[2] for p in pars], R, 1, rng)
            e2 = [sc._with_y(e, mu + E[k][:, 0]) for k, (e, mu) in enumerate(zip(engs[m], means))]
            res = cm._trend_difference(e2[0], e2[1], B, rng, ALPHA, m)
            rows.append(_clean(dict(kind="null", model=m, species=sp, A=la, B=lb, rep=r, rho=rho, p=res.p_value,
                                    d=res.delta, th_common=th_common)))
    if fc:
        fc.parent.mkdir(parents=True, exist_ok=True)
        fc.write_text(json.dumps(rows))
    return rows


def run_real(cache, workers):
    pairs = sc.real_pairs(Path(cache))
    if SMOKE:
        pairs = pairs[:3]
    with ProcessPoolExecutor(workers) as ex:
        rows = [r for rs in ex.map(real_job, pairs, chunksize=1) for r in rs]
    pd.DataFrame(rows).to_csv(HERE / f"trend_comparison_real_rows{SFX}.csv", index=False)


# ----------------------------------------------------------------------------- scoring
def report_sim(df):
    L_ = []
    P = L_.append
    combos = [(lab, m) for lab, c in CELLS.items() for m in MODELS]
    K = sum(CELLS[lab]["role"][m] in ("model", "correlated") for lab, m in combos)
    Kint = sum(CELLS[lab]["role"][m] != "robustness" for lab, m in combos)
    P("## Simulation: rejection rate (null cells) or power, and interval coverage of the trend difference")
    P(f"Level rule at alpha = {ALPHA}: exact binomial at {ALPHA}/{K} (model two-sided; correlated too-high only); "
      f"robustness reported, not deciding. Coverage rule: too low by the exact binomial test of 95% at 0.05/{Kint}, "
      f"one-sided. Rates at alpha = {ALPHA2} reported with the same rule (not deciding).")
    fails = {m: [] for m in MODELS}
    for m in MODELS:
        P(f"\n### model: {m}")
        P(f"{'cell':16s} {'role':11s} {'n':>4s} {'rej5':>6s} {'95% CI':>13s} {'verdict':>9s} {'rej10':>6s} {'v10':>5s} "
          f"{'cover':>6s} {'verdict':>7s}")
        for lab, c in CELLS.items():
            d = df[df.cell == lab]
            n, role = len(d), c["role"][m]
            p = d[f"{m}_p"]
            k, k10 = int((p <= ALPHA).sum()), int((p <= ALPHA2).sum())
            lo, hi = sc.wilson(k, n)
            v = v10 = ""
            if role != "power":
                side = "two" if role == "model" else "high"
                bad = sc.binom_bad(k, n, ALPHA, ALPHA / K, side)
                v = ("FAIL" if bad else "ok") + ("(rob)" if role == "robustness" and bad else "")
                v10 = "FAIL" if sc.binom_bad(k10, n, ALPHA2, ALPHA / K, side) else "ok"
                if bad and role != "robustness":
                    fails[m].append(f"{lab} level")
            tr = d[f"{m}_true"]
            okc = (d[f"{m}_lo"] <= tr + 1e-12) & (d[f"{m}_hi"] >= tr - 1e-12)
            badc = sc.binom_bad(int(okc.sum()), n, 0.95, 0.05 / Kint, "low")
            cv = "FAIL" if badc else "ok"
            if badc and role != "robustness":
                fails[m].append(f"{lab} interval")
            P(f"{lab:16s} {role:11s} {n:4d} {k / max(n, 1):6.3f} {f'{lo:.3f}-{hi:.3f}':>13s} {v:>9s} "
              f"{k10 / max(n, 1):6.3f} {v10:>5s} {okc.mean():6.3f} {cv:>7s}")
        P(f"Decision inputs ({m}): failed = {fails[m] if fails[m] else 'none'}")
        for y in (10, 20):
            ps = [0, 25, 50, 100, 200]
            pw = [np.mean(df[df.cell == f"base-b1.0-y{y}"][f"{m}_p"] <= ALPHA)] + \
                 [np.mean(df[df.cell == f"pow-p{p}-y{y}"][f"{m}_p"] <= ALPHA) for p in ps[1:]]
            hit = next((f"{np.interp(0.8, [pw[i - 1], pw[i]], [ps[i - 1], ps[i]]):.0f}% per decade (interp.)"
                        for i in range(1, len(ps)) if pw[i - 1] < 0.8 <= pw[i]), "not reached by +200% per decade")
            P(f"  power {y} yr: " + ", ".join(f"+{p}%: {q:.2f}" for p, q in zip(ps, pw)) + f"  -> 80% at {hit}")
            tr = lambda p: 100 * (10 ** (10 * theta(p) * H_REAL / H_GEN[y]) - 1)
            hit2 = next((f"{tr(np.interp(0.8, [pw[i - 1], pw[i]], [ps[i - 1], ps[i]])):.0f}% per decade (interp.)"
                         for i in range(1, len(ps)) if pw[i - 1] < 0.8 <= pw[i]), "not reached")
            P(f"    at real median wander (x {H_REAL / H_GEN[y]:.3f}): " +
              ", ".join(f"+{tr(p):.0f}%: {q:.2f}" for p, q in zip(ps[1:], pw[1:])) + f"  -> 80% at {hit2}")
    return L_


def report_real(df):
    L_ = []
    P = L_.append
    nd = int((df.kind == "dropped").sum())
    ob = df[df.kind == "observed"]
    P(f"\n## R1: level on the real Chesapeake designs ({len(ob)} pairs on their common period; {nd} dropped for "
      f"less than 10 years of overlap; pass band 2.5-7.5%)")
    for m in MODELS:
        nl = df[(df.kind == "null") & (df.model == m)]
        k, n = int((nl.p <= ALPHA).sum()), len(nl)
        lo, hi = sc.wilson(k, n)
        ok = 0.025 <= k / max(n, 1) <= 0.075
        P(f"{m:9s} alpha {ALPHA}: {k}/{n} = {k / max(n, 1):.3f} (95% CI {lo:.3f}-{hi:.3f}): "
          f"{'PASS' if ok else 'FAIL'};  alpha {ALPHA2} (reported): {np.mean(nl.p <= ALPHA2):.3f}")
        P("          by species: " + ", ".join(f"{sp} {np.mean(d.p <= ALPHA):.3f}" for sp, d in nl.groupby("species")))
    P(f"\n## R2: observed comparisons ({len(ob)} pairs; exploratory)")
    lg = ob[ob.log10.astype(str).isin(["True", "1", "1.0"])]
    for m in MODELS:
        dd = 100 * (10 ** (10 * lg[f"{m}_d"].abs()) - 1)
        P(f"{m:9s} p <= {ALPHA} in {np.mean(ob[f'{m}_p'] <= ALPHA):.2f} of pairs; |difference| in log10 pairs: median "
          f"{np.median(dd):.0f}% per decade (quartiles {np.percentile(dd, 25):.0f}-{np.percentile(dd, 75):.0f})")
    return L_


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "sim":
        run_sim(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
    elif cmd == "real":
        run_real(Path(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 4)
    elif cmd == "report":
        out = ["Trend comparison of two sites: simulation and real designs (TREND_COMPARISON_PROTOCOL.md)",
               f"B = {B}; models {', '.join(MODELS)}; common period, at least {cm.MIN_OVERLAP_YEARS:g} years."]
        f = HERE / f"trend_comparison_rows{SFX}.csv"
        if f.exists():
            out += report_sim(pd.read_csv(f))
        f = HERE / f"trend_comparison_real_rows{SFX}.csv"
        if f.exists():
            out += report_real(pd.read_csv(f, keep_default_na=False, na_values=["", "nan", "NaN"]))
        print("\n".join(out))
