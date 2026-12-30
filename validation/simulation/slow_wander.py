"""Slow-wander comparison of two sites (fgta_wq.compare._wander_difference): level, power and interval coverage in
simulation, and level on the real Chesapeake designs. Protocol: SLOW_WANDER_PROTOCOL.md (written before this code).

Usage:  python slow_wander.py base CACHE             h0 and n0 from the development records -> slow_wander_base.json
        python slow_wander.py sim  [workers]         simulation cells -> slow_wander_rows.csv
        python slow_wander.py real CACHE [workers]   real designs     -> slow_wander_real_rows.csv
        python slow_wander.py report                 scores both      -> stdout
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
from fgta_wq.covariance import M_DEFAULT, acf_row
from fgta_wq.design import ewma
from fgta_wq.engine import FractalEngine

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import site_comparison as sc                                  # noqa: E402  (generator pieces and real pairs of §22)

B = 199
L = cm.HAAR_SCALE_DAYS // 2
SCALE4 = 2 * cm.HAAR_SCALE_DAYS                               # 4-year scale, reported only
ALPHA, ALPHA2 = 0.05, 0.10                                    # scored level; reported level (protocol)
BURN = sc.BURN
LN10 = np.log(10.0)
SMOKE = os.environ.get("SMOKE") == "1" or "--smoke" in sys.argv
if "--smoke" in sys.argv:
    sys.argv.remove("--smoke")
CACHE_DIR = Path(os.environ["CACHE_DIR"]) if os.environ.get("CACHE_DIR") else None
SFX = "_smoke" if SMOKE else ""
BASEFILE = HERE / "slow_wander_base.json"


def _base():
    d = json.loads(BASEFILE.read_text())
    return d["h0"], d["n0"]


# ----------------------------------------------------------------------------- cells (protocol, "Simulation")
SPEC = dict(betaA=1.0, betaB=1.0, years=20, yearsB=None, quarterlyB=False, hA=1.0, hB=1.0, nA=1.0, nB=1.0,
            flowB=1.0, rho=0.0, shared=False, nugget="gauss", noise="pl", gA=0.0, tauA=60)
# h and n are multiples of h0 and n0


def cell(label, n, role, **kw):
    return label, dict(spec=dict(SPEC, **kw), n=n, role=role)


CELLS = dict([
    *[cell(f"base-b{b}-y{y}", 400, "model", betaA=b, betaB=b, years=y) for b in (0.5, 1.0, 1.5) for y in (10, 20)],
    *[cell(f"dbeta-{a}v{b}-y{y}", 400, "model", betaA=a, betaB=b, years=y)
      for a, b in ((0.5, 1.5), (0.25, 1.0)) for y in (10, 20)],
    cell("nugget", 400, "model", nA=0.5, nB=2.0),
    cell("quarterly", 400, "model", quarterlyB=True),
    cell("shorter", 400, "model", yearsB=10),
    cell("flowvar", 400, "model", flowB=0.5),
    cell("coh0.5", 400, "correlated", rho=0.5, shared=True),
    cell("coh0.9", 400, "correlated", rho=0.9, shared=True),
    cell("t3", 400, "robustness", nugget="t3"),
    cell("bpl", 400, "robustness", noise="bpl"),
    cell("storeA", 400, "robustness", gA=0.3, tauA=60),
    *[cell(f"pow-r{r}-y{y}", 200, "power", hA=r, years=y) for r in (1.25, 1.5, 2.0) for y in (10, 20)],
    *[cell(f"powdb-r{r}", 200, "power", betaA=0.5, hA=r) for r in (1.5, 2.0)],
])


# ----------------------------------------------------------------------------- generator
def spectrum(kind, beta):
    f = np.fft.rfftfreq(M_DEFAULT, d=1.0)
    S = np.zeros_like(f)
    if kind == "bpl":
        fb = 1.0 / (4 * 365.25)
        S[1:] = np.where(f[1:] >= fb, f[1:] ** -0.5, fb ** -0.5 * (f[1:] / fb) ** -1.5)
    else:
        S[1:] = f[1:] ** (-beta)
    return S


def joint_fractal(nd, specs, rho, rng):
    """Two daily series with spectra S_i (covariance irfft(S_i), as simulate_daily) and coherence rho."""
    f = np.fft.rfftfreq(M_DEFAULT, d=1.0)
    g = (rng.standard_normal((2, f.size)) + 1j * rng.standard_normal((2, f.size))) / np.sqrt(2.0)
    g[1] = rho * g[0] + np.sqrt(1.0 - rho ** 2) * g[1]
    s0 = int(rng.integers(0, M_DEFAULT - nd))
    out = []
    for i, S in enumerate(specs):
        z = g[i] * np.sqrt(S)
        z[0] = 0.0
        out.append(np.fft.irfft(z, n=M_DEFAULT)[s0:s0 + nd] * np.sqrt(M_DEFAULT))
    return out


def haar_sd(S):
    return float(np.sqrt(cm._haar_var(np.fft.irfft(S, n=M_DEFAULT), L)))


def simulate_pair(s, rng, h0, n0):
    nd = int((s["years"] + BURN) * 365.25) + 30
    off = int(BURN * 365.25)
    lqA = sc.flow_series(nd, off, rng)
    lqB = (lqA.copy() if s["shared"] else sc.flow_series(nd, off, rng)) * s["flowB"]
    tA = sc.sample_days(s["years"], off, 12, rng)
    yb = s["yearsB"] or s["years"]
    tB = sc.sample_days(yb, off + int(round((s["years"] - yb) * 365.25)), 4 if s["quarterlyB"] else 12, rng)
    specs = [spectrum(s["noise"], s["betaA"]), spectrum(s["noise"], s["betaB"])]
    xs = joint_fractal(nd, specs, s["rho"], rng)
    out, true_h = [], []
    for k, (t, lq, x, S) in enumerate(((tA, lqA, xs[0], specs[0]), (tB, lqB, xs[1], specs[1]))):
        h = (s["hA"] if k == 0 else s["hB"]) * h0
        n = (s["nA"] if k == 0 else s["nB"]) * n0
        nug = rng.standard_t(3, t.size) / np.sqrt(3.0) if s["nugget"] == "t3" else rng.standard_normal(t.size)
        y = 0.4 * np.sin(2 * np.pi * t / 365.25) + 0.3 * lq[t] / LN10 + x[t] * (h / haar_sd(S)) + n * nug
        if k == 0 and s["gA"]:
            st = ewma(lq, s["tauA"])[t]
            y = y + s["gA"] * (st - st.mean()) / st.std()
        out.append(dict(t_days=t.astype(float), y=y, q_day=np.arange(nd), q=np.exp(lq)))
        true_h.append(h)
    return out, true_h


def _seed(*parts):
    return zlib.crc32(("slow-wander " + " ".join(str(p) for p in parts)).encode())


def engines(sites):
    out = []
    for s in sites:
        t, X0, xc = cm._design(s, True)
        out.append(FractalEngine(t, np.asarray(s["y"], float), X0, xc[:, None]))
    return out


def run_test(engs, rng, alpha=ALPHA):
    w = cm._wander_difference(engs[0], engs[1], B, rng, alpha=alpha)
    lo2, hi2 = w.interval(1 - ALPHA2)
    return dict(p=w.p_value, t=w.t, ratio=w.ratio, r_lo=w.ratio_ci[0], r_hi=w.ratio_ci[1], r_lo90=lo2, r_hi90=hi2,
                hA=w.wander[0], hB=w.wander[1], hA_lo=w.wander_ci[0][0], hA_hi=w.wander_ci[0][1],
                hB_lo=w.wander_ci[1][0], hB_hi=w.wander_ci[1][1],
                nA=int(engs[0].n), nB=int(engs[1].n))


def _clean(row):
    return {k: (float(v) if isinstance(v, (np.floating, float)) else (bool(v) if isinstance(v, (bool, np.bool_)) else v))
            for k, v in row.items()}


def trial(args):
    label, i = args
    fc = CACHE_DIR / "sim" / label / f"{i}.json" if CACHE_DIR else None
    if fc and fc.exists():
        return json.loads(fc.read_text())
    h0, n0 = _base()
    c = CELLS[label]
    rng = np.random.default_rng(_seed(label, i))
    sites, th = simulate_pair(c["spec"], rng, h0, n0)
    row = dict(cell=label, i=i, true_hA=th[0], true_hB=th[1])
    engs = engines(sites)
    row.update(run_test(engs, rng))
    if c["spec"]["years"] == 20 and not c["spec"]["yearsB"]:          # h at 4 years, for information (protocol)
        for k, e in enumerate(engs):
            g4 = cm._log_wander_unit(e, SCALE4)
            row["h4" + "AB"[k]] = float(np.exp(cm._wander_stats(e, e.z[:, None], True, g4, 0.95)[0][0]))
    row = _clean(row)
    if fc:
        fc.parent.mkdir(parents=True, exist_ok=True)
        fc.write_text(json.dumps(row))
    return row


def run_sim(workers):
    jobs = [(lab, i) for lab, c in CELLS.items() for i in range(4 if SMOKE else c["n"])]
    with ProcessPoolExecutor(workers) as ex:
        rows = list(ex.map(trial, jobs, chunksize=2))
    pd.DataFrame(rows).to_csv(HERE / f"slow_wander_rows{SFX}.csv", index=False)


# ----------------------------------------------------------------------------- base values (amendment)
def run_base(cache):
    """h0, n0: medians of h-hat and of the nugget SD over the log10 development records, flow design."""
    pairs = sc.real_pairs(Path(cache))
    recs = {}
    for sp, la, lb, a, b in pairs:
        recs[(sp, la)], recs[(sp, lb)] = a, b
    hs, ns, rows = [], [], []
    for (sp, lab), s in sorted(recs.items()):
        if not s["log10"]:
            continue
        e = engines([s])[0]
        g = cm._log_wander_unit(e)
        med = cm._wander_stats(e, e.z[:, None], True, g, 0.95)[0][0]
        f = e.fit(True)
        hs.append(float(np.exp(med)))
        ns.append(float(np.sqrt(f.nugget_var)))
        rows.append(dict(species=sp, site=lab, h=hs[-1], nugget_sd=ns[-1], beta=f.beta))
    out = dict(h0=float(np.median(hs)), n0=float(np.median(ns)), n_records=len(hs), records=rows)
    BASEFILE.write_text(json.dumps(out, indent=1))
    print(f"h0 = {out['h0']:.4f} log10, n0 = {out['n0']:.4f} log10 over {len(hs)} log10 records")


# ----------------------------------------------------------------------------- real designs (R1, R2)
def _water_year_haar(s, resid, nug_var):
    """Model-light check: SD of differences of consecutive water-year means of residuals, nugget share removed."""
    d = pd.Timestamp("1970-01-01") + pd.to_timedelta(np.asarray(s["t_days"], float), unit="D")
    wy = d.year + (d.month >= 10)
    df = pd.DataFrame(dict(wy=wy, r=resid)).groupby("wy").r.agg(["mean", "size"])
    df = df[df["size"] >= 4]
    v = []
    for y in df.index:
        if y + 1 in df.index:
            diff = df.loc[y + 1, "mean"] - df.loc[y, "mean"]
            v.append(diff ** 2 - nug_var * (1 / df.loc[y, "size"] + 1 / df.loc[y + 1, "size"]))
    return float(np.sqrt(max(np.mean(v), 0.0))) if v else float("nan")


def real_job(args):
    sp, la, lb, a, b = args
    fc = CACHE_DIR / "real" / f"{sp}_{la}_{lb}.json" if CACHE_DIR else None
    if fc and fc.exists():
        return json.loads(fc.read_text())
    fits = sc._pair_fits([a, b])                        # engines, OLS pieces and coherence, as in §22
    engs = fits["engs"]
    hhat, pars = [], []
    for e in engs:
        g = cm._log_wander_unit(e)
        hhat.append(float(np.exp(cm._wander_stats(e, e.z[:, None], True, g, 0.95)[0][0])))
        f = e.fit(True)
        pars.append((f.bi, f.sigma2, f.eta))
    gm = float(np.exp(np.mean(np.log(hhat))))
    rows = []
    tl = [np.rint(s["t_days"]).astype(np.int64) for s in (a, b)]
    d0 = min(int(t.min()) for t in tl)
    nd = max(int(t.max()) for t in tl) - d0 + 1
    for r in range(10):
        rng = np.random.default_rng(_seed("null", sp, la, lb, r))
        specs = [spectrum("pl", float(e.betas[p[0]])) for e, p in zip(engs, pars)]
        xs = joint_fractal(nd, specs, fits["rho"], rng)
        ys = []
        for k, (s, e, (bi, s2, eta), S) in enumerate(zip((a, b), engs, pars, specs)):
            X = np.column_stack([fits["X0s"][k], fits["xcs"][k]])
            coef, *_ = np.linalg.lstsq(X, fits["ys"][k], rcond=None)
            noise = xs[k][tl[k] - d0] * (gm / haar_sd(S)) + np.sqrt(s2 * eta) * rng.standard_normal(tl[k].size)
            ys.append(X @ coef + noise)
        e2 = [sc._with_y(e, y) for e, y in zip(engs, ys)]
        row = dict(kind="null", species=sp, A=la, B=lb, rep=r, rho=fits["rho"], h_null=gm)
        row.update(run_test(e2, rng))
        rows.append(_clean(row))
    rng = np.random.default_rng(_seed("observed", sp, la, lb))
    row = dict(kind="observed", species=sp, A=la, B=lb, rep=0, rho=fits["rho"], log10=bool(a["log10"]))
    row.update(run_test(engs, rng))
    for k, (s, X0, xc, y, (bi, s2, eta)) in enumerate(zip((a, b), fits["X0s"], fits["xcs"], fits["ys"], pars)):
        X = np.column_stack([X0, xc])
        res = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
        row["hemp" + "AB"[k]] = _water_year_haar(s, res, s2 * eta)
    rows.append(_clean(row))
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
    pd.DataFrame(rows).to_csv(HERE / f"slow_wander_real_rows{SFX}.csv", index=False)


# ----------------------------------------------------------------------------- scoring
def report_sim(df):
    L_ = []
    P = L_.append
    scored = [lab for lab, c in CELLS.items() if c["role"] in ("model", "correlated")]
    K = len(scored)
    Kint = 3 * len(CELLS)                      # ratio interval and both sites' intervals, in every cell
    P("## Simulation: rejection rate (null cells) or power, and interval coverage")
    P(f"Level rule at alpha = {ALPHA}: exact binomial at {ALPHA}/{K} (model two-sided; correlated too-high only); "
      f"robustness cells reported, not deciding. Coverage rule: too low by the exact binomial test of 95% at "
      f"0.05/{Kint}, one-sided. Rates at alpha = {ALPHA2} reported with the same rule (not deciding).")
    P(f"{'cell':20s} {'role':11s} {'n':>4s} {'rej5':>6s} {'95% CI':>13s} {'verdict':>9s} {'rej10':>6s} {'v10':>5s} "
      f"{'cov_r':>6s} {'cov_A':>6s} {'cov_B':>6s} {'cover':>7s}")
    fails = []
    for lab, c in CELLS.items():
        d = df[df.cell == lab]
        n, role = len(d), c["role"]
        k = int((d.p <= ALPHA).sum())
        k10 = int((d.p <= ALPHA2).sum())
        lo, hi = sc.wilson(k, n)
        v = v10 = ""
        if role != "power":
            side = "two" if role == "model" else "high"
            bad = sc.binom_bad(k, n, ALPHA, ALPHA / K, side)
            bad10 = sc.binom_bad(k10, n, ALPHA2, ALPHA / K, side)
            v = ("FAIL" if bad else "ok") + ("(rob)" if role == "robustness" and bad else "")
            v10 = "FAIL" if bad10 else "ok"
            if bad and role != "robustness":
                fails.append(f"{lab} level")
        tr = d.true_hA / d.true_hB
        cr = (d.r_lo <= tr * (1 + 1e-9)) & (d.r_hi >= tr * (1 - 1e-9))
        ca = (d.hA_lo <= d.true_hA) & (d.hA_hi >= d.true_hA)
        cb = (d.hB_lo <= d.true_hB) & (d.hB_hi >= d.true_hB)
        cv = []
        for nm, cc in (("ratio", cr), ("A", ca), ("B", cb)):
            badc = sc.binom_bad(int(cc.sum()), n, 0.95, 0.05 / Kint, "low")
            cv.append("FAIL" if badc else "ok")
            if badc and role != "robustness":
                fails.append(f"{lab} interval {nm}")
        P(f"{lab:20s} {role:11s} {n:4d} {k / max(n, 1):6.3f} {f'{lo:.3f}-{hi:.3f}':>13s} {v:>9s} "
          f"{k10 / max(n, 1):6.3f} {v10:>5s} {cr.mean():6.3f} {ca.mean():6.3f} {cb.mean():6.3f} "
          f"{'/'.join(cv):>7s}")
    P(f"Decision inputs: failed cells = {fails if fails else 'none'}")
    P("\nPower: ratio h_A/h_B detected with 80% power (linear interpolation between cells, marked 'interp.')")
    for y in (10, 20):
        rs = [1.0] + [r for r in (1.25, 1.5, 2.0)]
        pw = [np.mean(df[df.cell == f"base-b1.0-y{y}"].p <= ALPHA)] + \
             [np.mean(df[df.cell == f"pow-r{r}-y{y}"].p <= ALPHA) for r in rs[1:]]
        P(f"  {y} yr: " + ", ".join(f"r={r:g}: {p:.2f}" for r, p in zip(rs, pw)) + "  -> " +
          next((f"{np.interp(0.8, [pw[i - 1], pw[i]], [rs[i - 1], rs[i]]):.2f} (interp.)"
                for i in range(1, len(rs)) if pw[i - 1] < 0.8 <= pw[i]), "not reached by r = 2"))
    h4 = df.dropna(subset=["h4A"]) if "h4A" in df else df.iloc[:0]
    if len(h4):
        P(f"\nh at 4 years (information): median ratio h4/h2 = {np.median(h4.h4A / h4.hA):.2f} over {len(h4)} records")
    return L_


def report_real(df):
    L_ = []
    P = L_.append
    nl = df[df.kind == "null"]
    k, n = int((nl.p <= ALPHA).sum()), len(nl)
    lo, hi = sc.wilson(k, n)
    ok = 0.025 <= k / max(n, 1) <= 0.075
    P(f"\n## R1: level on the real Chesapeake designs ({nl[['species', 'A', 'B']].drop_duplicates().shape[0]} pairs, "
      f"{n} null datasets; pass band 2.5-7.5%)")
    P(f"alpha {ALPHA}: {k}/{n} = {k / max(n, 1):.3f} (95% CI {lo:.3f}-{hi:.3f}): {'PASS' if ok else 'FAIL'}")
    P(f"alpha {ALPHA2} (reported): {(nl.p <= ALPHA2).mean():.3f}")
    for sp, d in nl.groupby("species"):
        P(f"  {sp:5s} n={len(d):4d}  {np.mean(d.p <= ALPHA):.3f}")
    ob = df[df.kind == "observed"]
    P(f"\n## R2: observed comparisons ({len(ob)} pairs; exploratory)")
    P(f"p <= {ALPHA} in {np.mean(ob.p <= ALPHA):.2f} of pairs; median ratio max/min "
      f"{np.median(np.maximum(ob.ratio, 1 / ob.ratio)):.2f}")
    lg = ob[ob.log10.astype(str).isin(["True", "1", "1.0"])]
    h = pd.concat([lg[["species", "A", "hA", "hempA"]].set_axis(["species", "site", "h", "hemp"], axis=1),
                   lg[["species", "B", "hB", "hempB"]].set_axis(["species", "site", "h", "hemp"], axis=1)])
    h = h.drop_duplicates(["species", "site"])
    for sp, d in h.groupby("species"):
        P(f"  {sp:5s} records {len(d):2d}  median h {np.median(d.h):.3f} log10 "
          f"(typical swing {100 * (10 ** np.median(d.h) - 1):.0f}%)")
    ok2 = h.dropna()
    rho = stats.spearmanr(ok2.h, ok2.hemp).correlation if len(ok2) > 2 else float("nan")
    P(f"Model-light check: Spearman correlation of h with the water-year Haar SD of residuals = {rho:.2f} "
      f"over {len(ok2)} log10 records")
    return L_


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "base":
        run_base(sys.argv[2])
    elif cmd == "sim":
        run_sim(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
    elif cmd == "real":
        run_real(Path(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 4)
    elif cmd == "report":
        out = ["Slow-wander comparison: simulation and real designs (SLOW_WANDER_PROTOCOL.md)", f"B = {B}; scale "
               f"{2 * L} days (two {L}-day windows)."]
        f = HERE / f"slow_wander_rows{SFX}.csv"
        if f.exists():
            out += report_sim(pd.read_csv(f))
        f = HERE / f"slow_wander_real_rows{SFX}.csv"
        if f.exists():
            out += report_real(pd.read_csv(f, keep_default_na=False, na_values=["", "nan", "NaN"]))
        print("\n".join(out))
