"""Two-site comparison tests (fgta_wq.compare): level, power and interval coverage in simulation, and level on the
real Chesapeake designs. Protocol: SITE_COMPARISON_PROTOCOL.md (written before this code).

Usage:  python site_comparison.py sim  [workers]      simulation cells -> site_comparison_rows.csv
        python site_comparison.py real CACHE [workers] real designs  -> site_comparison_real_rows.csv
        python site_comparison.py report              scores both    -> site_comparison_output.txt (stdout)
Set CACHE=DIR (or CACHE_DIR=DIR) to make a run resumable (one small JSON per pair). --smoke (or SMOKE=1) runs 4 pairs
per cell and 3 real pairs; its outputs carry the suffix _smoke.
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

import fgta_wq as fw
from fgta_wq import compare as cm
from fgta_wq.covariance import M_DEFAULT
from fgta_wq.design import ewma
from fgta_wq.engine import FractalEngine
from fgta_wq.memory import TAUS_DEFAULT
from fgta_wq.regional import simulate_joint_noise

HERE = Path(__file__).resolve().parent
B = 199
B_DETECT = 99
BURN = 10
VAR = 0.34
SMOKE = os.environ.get("SMOKE") == "1" or "--smoke" in sys.argv
if "--smoke" in sys.argv:
    sys.argv.remove("--smoke")
_c = os.environ.get("CACHE_DIR") or os.environ.get("CACHE")
CACHE_DIR = Path(_c) / "site_comparison" if os.environ.get("CACHE") and not os.environ.get("CACHE_DIR") else (Path(_c) if _c else None)
LN10 = np.log(10.0)

# ----------------------------------------------------------------------------- cells (protocol, "Simulation")
BASE = dict(betaA=1.0, betaB=1.0, years=20, yearsB=None, quarterlyB=False, fA=0.25, fB=0.25, sdB=1.0, flowB=1.0,
            rho=0.0, shared=False, nugget="gauss", noise="pl", bA=0.3, bB=0.3, gA=0.0, gB=0.0, tauA=7, tauB=7)


def cell(label, kind, n, role, **kw):
    s = dict(BASE, **kw)
    return label, dict(spec=s, kind=kind, n=n, role=role)


CELLS = dict([
    *[cell(f"base-b{b}-y{y}", "t12", 400, dict(T1="model", T2="model"), betaA=b, betaB=b, years=y)
      for b in (0.5, 1.0, 1.5) for y in (10, 20)],
    cell("nugget", "t12", 400, dict(T1="model", T2="model"), fA=0.10, fB=0.50),
    cell("quarterly", "t12", 400, dict(T1="model", T2="model"), quarterlyB=True),
    cell("shorter", "t12", 400, dict(T1="model", T2="model"), yearsB=10),
    cell("scale", "t12", 400, dict(T1="model", T2="model"), sdB=2.0, flowB=0.5),
    cell("coh0.5", "t12", 400, dict(T1="correlated", T2="correlated"), rho=0.5, shared=True),
    cell("coh0.9", "t12", 400, dict(T1="correlated", T2="correlated"), rho=0.9, shared=True),
    cell("t3", "t12", 400, dict(T1="robustness", T2="robustness"), nugget="t3"),
    cell("bpl", "t12", 400, dict(T1="robustness", T2="robustness"), noise="bpl"),
    *[cell(f"t1pow-bA{b}-y{y}", "t12", 200, dict(T1="power", T2="model"), betaA=b, years=y)
      for b in (0.25, 0.5, 0.75, 1.5) for y in (10, 20)],
    *[cell(f"t2pow-bB{b}-y{y}", "t12", 200, dict(T1="model", T2="power"), bB=b, years=y)
      for b in (0.35, 0.4, 0.5) for y in (10, 20)],
    *[cell(f"t3null-tau{tau}-y{y}", "t3", 400, dict(T3="model"), tauA=tau, tauB=tau, gA=0.3, gB=0.3, years=y)
      for tau in (7, 60) for y in (15, 25)],
    cell("t3null-tau60-g0.15", "t3", 400, dict(T3="model"), tauA=60, tauB=60, gA=0.3, gB=0.15, years=25),
    *[cell(f"t3pow-{a}v{b}", "t3", 200, dict(T3="power"), tauA=a, tauB=b, gA=0.3, gB=0.3, years=25)
      for a, b in ((7, 60), (15, 135), (60, 365))],
])


# ----------------------------------------------------------------------------- generator
def noise_on_grid(nd, rng, spec):
    """Gaussian daily series with spectrum spec(f) on the outer grid (as catchment_memory.py)."""
    f = np.fft.rfftfreq(M_DEFAULT, d=1.0)
    S = np.zeros_like(f)
    S[1:] = spec(f[1:])
    z = (rng.standard_normal(f.size) + 1j * rng.standard_normal(f.size)) * np.sqrt(S / 2.0)
    z[0] = 0.0
    full = np.fft.irfft(z, n=M_DEFAULT)
    s0 = int(rng.integers(0, M_DEFAULT - nd))
    return full[s0:s0 + nd]


def flow_series(nd, off, rng):
    lq = fw.simulate_daily(0.9, nd, rng)
    day = np.arange(nd)
    return (lq - lq[off:].mean()) / lq[off:].std() + 0.5 * np.cos(2 * np.pi * day / 365.25)


def sample_days(years, start, per_year, rng):
    n = int(round(years * per_year))
    step = 365.25 / per_year
    t = np.rint(step / 2 + np.arange(n) * step + rng.uniform(-10, 10, n)).astype(int)
    return np.unique(t[rng.random(n) > 0.15]) + start


def simulate_pair(s, rng):
    years_total = s["years"]
    nd = int((years_total + BURN) * 365.25) + 30
    off = int(BURN * 365.25)
    lqA = flow_series(nd, off, rng)
    lqB = lqA.copy() if s["shared"] else flow_series(nd, off, rng)
    lqB = s["flowB"] * lqB
    tA = sample_days(s["years"], off, 12, rng)
    yb = s["yearsB"] or s["years"]
    startB = off + int(round((s["years"] - yb) * 365.25))
    tB = sample_days(yb, startB, 4 if s["quarterlyB"] else 12, rng)
    if s["noise"] == "bpl":
        fb = 1.0 / (4 * 365.25)
        spec = lambda f: np.where(f >= fb, f ** -0.5, fb ** -0.5 * (f / fb) ** -1.5)
        frA, frB = noise_on_grid(nd, rng, spec)[tA], noise_on_grid(nd, rng, spec)[tB]
    else:
        R = np.array([[1.0, s["rho"]], [s["rho"], 1.0]])
        e = simulate_joint_noise([tA, tB], [s["betaA"], s["betaB"]], [1.0, 1.0], [0.0, 0.0], R, 1, rng)
        frA, frB = e[0][:, 0], e[1][:, 0]
    out = []
    for t, lq, fr, f, sd, b, g, tau in ((tA, lqA, frA, s["fA"], 1.0, s["bA"], s["gA"], s["tauA"]),
                                        (tB, lqB, frB, s["fB"], s["sdB"], s["bB"], s["gB"], s["tauB"])):
        nug = rng.standard_t(3, t.size) / np.sqrt(3.0) if s["nugget"] == "t3" else rng.standard_normal(t.size)
        noise = sd * np.sqrt(VAR) * (np.sqrt(1 - f) * fr / fr.std() + np.sqrt(f) * nug)
        y = 0.4 * np.sin(2 * np.pi * t / 365.25) + b * lq[t] / LN10 + noise
        if g:
            st = ewma(lq, tau)[t]
            y = y + g * (st - st.mean()) / st.std()
        out.append(dict(t_days=t.astype(float), y=y, q_day=np.arange(nd), q=np.exp(lq)))
    return out


# ----------------------------------------------------------------------------- one pair
def _seed(*parts):
    return zlib.crc32(("site-compare " + " ".join(str(p) for p in parts)).encode())


def _with_y(e, y):
    """The same engine for a new response on the same sample days and design (its eigendecompositions do not
    depend on y), i.e. exactly what building a new engine on (t, y, X0, X1) would give."""
    import copy
    e2 = copy.copy(e)
    e2.y = np.asarray(y, float)
    e2.z = e.U0.T @ e2.y
    return e2


def run_t12(a, b, rng, engs=None):
    if engs is None:
        engs = []
        for s in (a, b):
            t, X0, xc = cm._design(s, True)
            engs.append(FractalEngine(t, s["y"], X0, xc[:, None]))
    p1 = cm._persistence_difference(engs[0], engs[1], B, rng)
    p2 = cm.flow_difference(engs[0], engs[1], B, rng)
    return dict(t1_p=p1.p_value, t1_lr=p1.lr, t1_delta=p1.delta, t1_lo=p1.delta_ci[0], t1_hi=p1.delta_ci[1],
                t1_open_lo=p1.ci_open[0], t1_open_hi=p1.ci_open[1], betaA_hat=p1.beta[0], betaB_hat=p1.beta[1],
                t2_p=p2.p_value, t2_t=p2.t, t2_delta=p2.delta, t2_lo=p2.delta_ci[0], t2_hi=p2.delta_ci[1],
                bA_hat=p2.elasticity[0], bB_hat=p2.elasticity[1], nA=int(a["t_days"].size), nB=int(b["t_days"].size))


def run_t3(a, b, rng):
    m = cm.memory_difference(cm._memory_parts(a, TAUS_DEFAULT), cm._memory_parts(b, TAUS_DEFAULT), TAUS_DEFAULT, B,
                             B_DETECT, rng)
    ma, mb = m.memory
    return dict(t3_tested=m.tested, t3_p=m.p_value, t3_lr=m.lr, detA_p=ma.p_value, detB_p=mb.p_value,
                tauA_hat=ma.tau, tauB_hat=mb.tau, nA=int(a["t_days"].size), nB=int(b["t_days"].size))


def trial(args):
    label, i = args
    fc = CACHE_DIR / "sim" / label / f"{i}.json" if CACHE_DIR else None
    if fc and fc.exists():
        return json.loads(fc.read_text())
    c = CELLS[label]
    rng = np.random.default_rng(_seed(label, i))
    a, b = simulate_pair(c["spec"], rng)
    row = dict(cell=label, i=i)
    row.update(run_t12(a, b, rng) if c["kind"] == "t12" else run_t3(a, b, rng))
    row = {k: (float(v) if isinstance(v, (np.floating, float)) else (bool(v) if isinstance(v, (bool, np.bool_)) else v))
           for k, v in row.items()}
    if fc:
        fc.parent.mkdir(parents=True, exist_ok=True)
        fc.write_text(json.dumps(row))
    return row


def run_sim(workers):
    jobs = [(lab, i) for lab, c in CELLS.items() for i in range(4 if SMOKE else c["n"])]
    with ProcessPoolExecutor(workers) as ex:
        rows = list(ex.map(trial, jobs, chunksize=2))
    pd.DataFrame(rows).to_csv(HERE / ("site_comparison_rows_smoke.csv" if SMOKE else "site_comparison_rows.csv"),
                              index=False)


# ----------------------------------------------------------------------------- scoring
def binom_bad(k, n, p0, alpha, side):
    """True if the exact binomial test rejects rate p0 at level alpha ('two', 'high' = too many, 'low')."""
    if n == 0:
        return False
    hi = stats.binom.sf(k - 1, n, p0)          # P(X >= k)
    lo = stats.binom.cdf(k, n, p0)             # P(X <= k)
    if side == "two":
        return min(1.0, 2 * min(hi, lo)) < alpha
    return (hi if side == "high" else lo) < alpha


def wilson(k, n):
    if n == 0:
        return (np.nan, np.nan)
    z = 1.959964
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def truth(spec, test):
    if test == "T1":
        return spec["betaA"] - spec["betaB"]
    if test == "T2":
        return spec["bA"] - spec["bB"]
    return 0.0


def report_sim(df):
    lines = []
    P = lines.append
    for test, pcol in (("T1", "t1_p"), ("T2", "t2_p"), ("T3", "t3_p")):
        cells = [(lab, c) for lab, c in CELLS.items() if test in c["role"]]
        scored_level = [lab for lab, c in cells if c["role"][test] in ("model", "correlated")]
        K = len(scored_level)
        Kint = len(cells) if test != "T3" else 0
        P(f"\n## {test}: rejection rate at 5% (null cells) or power, and interval coverage")
        P(f"Level rule: exact binomial at 0.05/{K} (model cells two-sided; correlated cells too-high only); "
          f"robustness cells reported with the same rule, not deciding.")
        if Kint:
            P(f"Interval rule: coverage too low by the exact binomial test of 95% at 0.05/{Kint}, one-sided.")
        P(f"{'cell':24s} {'role':11s} {'n':>4s} {'reject':>7s} {'95% CI':>15s} {'verdict':>8s} {'cover':>6s} {'verdict':>8s}")
        fails = []
        for lab, c in cells:
            d = df[df.cell == lab]
            role = c["role"][test]
            if test == "T3":
                d = d[d.t3_tested.astype(bool)]
                both = len(d) / max(1, (df.cell == lab).sum())
            n = len(d)
            k = int((d[pcol] <= 0.05).sum())
            lo, hi = wilson(k, n)
            verdict = ""
            if role in ("model", "correlated", "robustness"):
                side = "two" if role == "model" else "high"
                bad = binom_bad(k, n, 0.05, 0.05 / K, side)
                if test == "T3" and n < 100:
                    verdict = "n<100"
                else:
                    verdict = "FAIL" if bad else "ok"
                    if bad and role != "robustness":
                        fails.append(f"{lab} level")
                    if bad and role == "robustness":
                        verdict = "FAIL(rob)"
            cov_s, cv = "", ""
            if test != "T3":
                tr = truth(c["spec"], test)
                lo_c, hi_c = (d.t1_lo, d.t1_hi) if test == "T1" else (d.t2_lo, d.t2_hi)
                okc = (lo_c <= tr + 1e-9) & (hi_c >= tr - 1e-9)
                if test == "T1":
                    okc = okc | ((d.t1_open_lo.astype(bool)) & (hi_c >= tr - 1e-9)) | ((d.t1_open_hi.astype(bool)) & (lo_c <= tr + 1e-9))
                kc = int(okc.sum())
                cov_s = f"{kc / max(n, 1):6.3f}"
                badc = binom_bad(kc, n, 0.95, 0.05 / Kint, "low")
                cv = "FAIL" if badc else "ok"
                if badc:
                    fails.append(f"{lab} interval")
            extra = f"   (both detect {both:.2f})" if test == "T3" else ""
            P(f"{lab:24s} {role:11s} {n:4d} {k / max(n, 1):7.3f} {f'{lo:.3f}-{hi:.3f}':>15s} {verdict:>8s} "
              f"{cov_s:>6s} {cv:>8s}{extra}")
        P(f"{test} decision inputs: failed cells = {fails if fails else 'none'}")
    return lines


# ----------------------------------------------------------------------------- real designs (R1, R2)
def real_pairs(cache):
    sys.path.insert(0, str(HERE.parent / "usgs"))
    import usgs_data as ud
    region = [s for s in ud.SITES if s[2] != "Kansas"]
    pairs = []
    for sp in ud.SPECIES:
        recs = {}
        for w, q, lab in region:
            d = ud.load_series(w, q, sp, cache)
            if d is None:
                continue
            g, t, y, feats, _, _ = d
            qd = ud.fetch_daily_q(q, ud.Q0, ud.WQ1, cache)
            qd["date"] = pd.to_datetime(qd["date"])
            qday = ((qd["date"] - ud.EPOCH).dt.days).to_numpy()
            recs[lab] = dict(t_days=t, y=y, q_day=qday, q=qd["q"].to_numpy(float), log10=ud.SPECIES[sp][1])
        labs = sorted(recs)
        for i in range(len(labs)):
            for j in range(i + 1, len(labs)):
                ya = set(np.floor(recs[labs[i]]["t_days"] / 365.25).astype(int))
                yb = set(np.floor(recs[labs[j]]["t_days"] / 365.25).astype(int))
                if len(ya & yb) >= 10:
                    pairs.append((sp, labs[i], labs[j], recs[labs[i]], recs[labs[j]]))
    return pairs


def _null_dataset(sites, fits, rng):
    """One null dataset on the real designs: common beta (T1 null) and common elasticity (T2 null), noise drawn
    jointly with the pair's annual-mean residual coherence (clipped to 0-0.9), each site's fitted mean kept."""
    from fgta_wq.regional import _AnnualMeans, _rho_from_resid
    engs, X0s, xcs, ys = fits["engs"], fits["X0s"], fits["xcs"], fits["ys"]
    pa, pb = fits["prof"]
    b0 = int(np.argmax(pa + pb))
    beta0 = float(engs[0].betas[b0])
    scale, sdn, theta = [], [], []
    for e, (ll, s2) in zip(engs, fits["grids"]):
        ei = int(np.argmax(ll[b0]))
        s2v = float(s2[b0, ei])
        scale.append(np.sqrt(s2v / e.sc[b0]))
        sdn.append(np.sqrt(s2v * e.etas[ei]))
    est = fits["est"]
    w = 1.0 / est[:, 1] ** 2
    b_common = float(np.sum(w * est[:, 0]) / w.sum())
    R = np.array([[1.0, fits["rho"]], [fits["rho"], 1.0]])
    tl = [np.rint(s["t_days"]).astype(np.int64) for s in sites]
    E = simulate_joint_noise(tl, [beta0, beta0], scale, sdn, R, 1, rng)
    out = []
    for k, s in enumerate(sites):
        X = np.column_stack([X0s[k], xcs[k]])
        coef, *_ = np.linalg.lstsq(X, ys[k], rcond=None)
        coef[-1] = b_common
        out.append(dict(s, y=X @ coef + E[k][:, 0]))
    return out


def _pair_fits(sites):
    from fgta_wq.regional import _AnnualMeans, _rho_from_resid
    engs, X0s, xcs, ys, grids, est = [], [], [], [], [], []
    for s in sites:
        t, X0, xc = cm._design(s, True)
        e = FractalEngine(t, s["y"], X0, xc[:, None])
        ll, _, _, s2 = e.loglik_grid(e._rotate(e.z[:, None]), True)
        engs.append(e); X0s.append(X0); xcs.append(xc); ys.append(np.asarray(s["y"], float))
        grids.append((ll[..., 0], s2[..., 0]))
        est.append(e.refit_tstats(e.z[:, None])[0][:2])
    res = []
    for X0, xc, y in zip(X0s, xcs, ys):
        X = np.column_stack([X0, xc])
        Q, _ = np.linalg.qr(X)
        res.append((y - Q @ (Q.T @ y))[:, None])
    ams = [_AnnualMeans(s["t_days"], 4) for s in sites]
    r, nn = _rho_from_resid(ams, res, 8)
    rho = float(np.clip(np.nan_to_num(r[0, 1, 0]), 0.0, 0.9))
    return dict(engs=engs, X0s=X0s, xcs=xcs, ys=ys, grids=grids, prof=[g[0].max(axis=1) for g in grids],
                est=np.array(est), rho=rho)


def _clean(row):
    return {k: (float(v) if isinstance(v, (np.floating, float)) else (bool(v) if isinstance(v, (bool, np.bool_)) else v))
            for k, v in row.items()}


def real_job(args):
    kind, sp, la, lb, a, b = args
    fc = CACHE_DIR / "real" / f"{kind}_{sp}_{la}_{lb}.json" if CACHE_DIR else None
    if fc and fc.exists():
        return json.loads(fc.read_text())
    rows = []
    if kind == "pair":
        fits = _pair_fits([a, b])
        for r in range(10):
            rng = np.random.default_rng(_seed("null", sp, la, lb, r))
            a2, b2 = _null_dataset([a, b], fits, rng)
            engs = [_with_y(e, s2["y"]) for e, s2 in zip(fits["engs"], (a2, b2))]
            row = dict(kind="null", species=sp, A=la, B=lb, rep=r, rho=fits["rho"])
            row.update(run_t12(a2, b2, rng, engs))
            rows.append(_clean(row))
        rng = np.random.default_rng(_seed("observed", sp, la, lb))
        row = dict(kind="observed", species=sp, A=la, B=lb, rep=0, rho=fits["rho"])
        row.update(run_t12(a, b, rng, fits["engs"]))
        try:
            row.update(run_t3(a, b, rng))
        except Exception as ex:                                     # noqa: BLE001
            row["t3_error"] = repr(ex)
        rows.append(_clean(row))
    else:                                                           # halves of one record
        rng = np.random.default_rng(_seed("halves", sp, la))
        t = a["t_days"]
        mid = np.median(t)
        h1 = dict(a, t_days=t[t < mid], y=a["y"][t < mid])
        h2 = dict(a, t_days=t[t >= mid], y=a["y"][t >= mid])
        row = dict(kind="halves", species=sp, A=la, B=la, rep=0)
        row.update(run_t12(h1, h2, rng))
        rows.append(_clean(row))
    if fc:
        fc.parent.mkdir(parents=True, exist_ok=True)
        fc.write_text(json.dumps(rows))
    return rows


def run_real(cache, workers):
    pairs = real_pairs(Path(cache))
    if SMOKE:
        pairs = pairs[:3]
    jobs = [("pair", sp, la, lb, a, b) for sp, la, lb, a, b in pairs]
    seen = set()
    for sp, la, lb, a, b in pairs:
        for lab, s in ((la, a), (lb, b)):
            if (sp, lab) not in seen:
                seen.add((sp, lab))
                jobs.append(("halves", sp, lab, lab, s, s))
    with ProcessPoolExecutor(workers) as ex:
        rows = [r for rs in ex.map(real_job, jobs, chunksize=1) for r in rs]
    pd.DataFrame(rows).to_csv(HERE / ("site_comparison_real_rows_smoke.csv" if SMOKE else "site_comparison_real_rows.csv"),
                              index=False)


def report_real(df):
    lines = []
    P = lines.append
    nl = df[df.kind == "null"]
    P(f"\n## R1: level on the real Chesapeake designs ({nl[['species', 'A', 'B']].drop_duplicates().shape[0]} pairs, "
      f"{len(nl)} null datasets; pass band 2.5-7.5%)")
    for test, col in (("T1", "t1_p"), ("T2", "t2_p")):
        k, n = int((nl[col] <= 0.05).sum()), len(nl)
        lo, hi = wilson(k, n)
        ok = 0.025 <= k / max(n, 1) <= 0.075
        P(f"{test}: {k}/{n} = {k / max(n, 1):.3f} (95% CI {lo:.3f}-{hi:.3f}): {'PASS' if ok else 'FAIL'}")
    P("By species (T1 / T2 rejection):")
    for sp, d in nl.groupby("species"):
        P(f"  {sp:5s} n={len(d):4d}  T1 {np.mean(d.t1_p <= 0.05):.3f}  T2 {np.mean(d.t2_p <= 0.05):.3f}  "
          f"median coherence {d.rho.median():.2f}")
    ob = df[df.kind == "observed"]
    P(f"\n## R2: observed comparisons ({len(ob)} pairs; exploratory)")
    P(f"T1 p <= 0.05 in {np.mean(ob.t1_p <= 0.05):.2f} of pairs; T2 p <= 0.05 in {np.mean(ob.t2_p <= 0.05):.2f}; "
      f"T3 tested (both stores detected) in {np.mean(ob.get('t3_tested', pd.Series(dtype=float)).fillna(0).astype(bool)):.2f}, "
      f"of which p <= 0.05 in {np.mean(ob.loc[ob.get('t3_tested', False).fillna(0).astype(bool), 't3_p'] <= 0.05) if 't3_tested' in ob else float('nan'):.2f}")
    hv = df[df.kind == "halves"]
    P(f"Half-split diagnostic (first vs second half of each record, {len(hv)} records): T1 p <= 0.05 in "
      f"{np.mean(hv.t1_p <= 0.05):.3f} (not a false-positive rate: beta can change over a record).")
    return lines


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "sim":
        run_sim(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
    elif cmd == "real":
        run_real(Path(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 4)
    elif cmd == "report":
        sfx = "_smoke" if SMOKE else ""
        out = ["Two-site comparison tests: simulation and real designs (SITE_COMPARISON_PROTOCOL.md)",
               f"B = {B}; flow-memory detection B = {B_DETECT}."]
        f = HERE / f"site_comparison_rows{sfx}.csv"
        if f.exists():
            out += report_sim(pd.read_csv(f))
        f = HERE / f"site_comparison_real_rows{sfx}.csv"
        if f.exists():
            # "null" is a value of `kind` here, not a missing value (pandas would read it as NaN)
            out += report_real(pd.read_csv(f, keep_default_na=False, na_values=["", "nan", "NaN"]))
        print("\n".join(out))
