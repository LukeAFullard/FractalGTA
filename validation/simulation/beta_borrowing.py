"""Borrowing persistence from other sites in the trend test: simulation. Protocol: BETA_BORROWING_PROTOCOL.md
(written before this code). The real-data checks are in validation/usgs/beta_borrowing_real.py.

Site 0 of a simulated group is tested by the package's test (C) and by the same test with a prior on beta borrowed,
leave-one-out, from the other sites (BR, borrowing.py). Power cells and their null cells also run C
with beta known (O2). Diagnostic, not scored: BR0, the BR procedure with a flat prior (separates the prior from the
null read at the posterior median), in the cells listed in DIAG.

Usage:  python beta_borrowing.py run [workers]    -> beta_borrowing_rows.csv
        python beta_borrowing.py report           -> stdout
Set CACHE_DIR=DIR to make a run resumable. SMOKE=1 runs 4 datasets per cell (suffix _smoke).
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
from scipy import optimize, stats

from fgta_wq.design import harmonics, trend_column
from fgta_wq.engine import FractalEngine
from fgta_wq.regional import simulate_joint_noise
from fgta_wq.trend import signal_test

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import site_comparison as sc                                  # noqa: E402  (the §22 sampler, _with_y)
from borrowing import beta_profile, borrowed_beta_prior, borrowed_signal_test  # noqa: E402

ALPHA = 0.05                  # test level scored (protocol)
FAMILY_ALPHA = 0.05           # family level of the binomial level checks, split over the scored cells (protocol)
POWER = 0.8                   # oracle-GLS power that sets the trend size theta80 (protocol)
MARGIN = 0.05                 # size-adjusted power gain BR - C needed to pass (protocol)
CI_LEVEL = 0.95               # interval for the power gain
B_TEST = 199                  # bootstrap replicates of every test (protocol)
NUGGET = 0.25                 # contrast-space nugget share unless a cell says otherwise (protocol)
BETA_CLIP = (0.0, 1.8)        # range of the drawn true betas (protocol)
YEARS = 20
N_NULL, N_ALT, N_PILOT, N_BOOT = 400, 300, 50, 2000
SMOKE = os.environ.get("SMOKE") == "1"
if SMOKE:
    N_NULL = N_ALT = 4
CACHE_DIR = Path(os.environ["CACHE_DIR"]) if os.environ.get("CACHE_DIR") else None
SFX = "_smoke" if SMOKE else ""


def _cell(score, K=10, mu=1.0, tau=0.1, y0=YEARS, yo=YEARS, off0=None, nug0=NUGGET, nugo=NUGGET, coh=0.0,
          nugget="normal", ref=None):
    return dict(score=score, K=K, mu=mu, tau=tau, y0=y0, yo=yo, off0=off0, nug0=nug0, nugo=nugo, coh=coh,
                nugget=nugget, ref=ref)


NULL_CELLS = {
    "typical": _cell("model"), "k5": _cell("model", K=5), "k20": _cell("model", K=20),
    "mu0.5": _cell("model", mu=0.5), "mu1.5": _cell("model", mu=1.5),
    "tau0": _cell("model", tau=0.0), "tau0.3": _cell("model", tau=0.3),
    "short": _cell("model", y0=10), "long": _cell("model", yo=10),
    "above": _cell("departure", off0=+0.2), "below": _cell("departure", off0=-0.2),
    "nug-high": _cell("departure", nug0=0.5, nugo=0.1), "nug-low": _cell("departure", nug0=0.1, nugo=0.5),
    "coh0.5": _cell("correlated", coh=0.5),
    "far-above": _cell("robustness", off0=+0.4), "t3": _cell("robustness", nugget="t3"),
}
POWER_CELLS = {
    "pow-mu1.0": _cell("power", ref="typical"), "pow-mu0.5": _cell("power", mu=0.5, ref="mu0.5"),
    "pow-mu1.5": _cell("power", mu=1.5, ref="mu1.5"), "pow-k5": _cell("power", K=5, ref="k5"),
}
CELLS = {**NULL_CELLS, **POWER_CELLS}
DECIDING_POWER = "pow-mu1.0"
O2_CELLS = {c["ref"] for c in POWER_CELLS.values()} | set(POWER_CELLS)
DIAG = {"typical", "pow-mu1.0"}


def _seed(*parts):
    return zlib.crc32(("beta-borrowing " + " ".join(str(p) for p in parts)).encode())


def _design(years, start, rng):
    t = sc.sample_days(years, start, 12, rng).astype(float)
    return t, np.column_stack([np.ones(t.size), harmonics(t, 2)]), trend_column(t)


def _grid(eng, b):
    return int(np.argmin(np.abs(eng.betas - b)))


def theta80(label):
    """Trend at which GLS with the true covariance (beta = mu, nugget NUGGET) has POWER at ALPHA, over pilot designs."""
    c = CELLS[label]
    eta = NUGGET / (1 - NUGGET)
    se = []
    for i in range(N_PILOT):
        t, X0, x1 = _design(c["y0"], 0, np.random.default_rng(_seed("pilot", label, i)))
        e = FractalEngine(t, np.zeros(t.size), X0, x1[:, None])
        bi = _grid(e, c["mu"])
        a = e.At[bi][:, 0]
        se.append(1.0 / np.sqrt(np.sum(a * a / (e.lam[bi] + eta))))
    se = np.array(se)
    zc = stats.norm.ppf(1 - ALPHA / 2)
    power = lambda th: float(np.mean(stats.norm.sf(zc - th / se) + stats.norm.cdf(-zc - th / se)))
    return float(optimize.brentq(lambda th: power(th) - POWER, 1e-9, 100 * se.max()))


_TH = {}


def dataset(label, i):
    """One group: site 0 (tested) and K - 1 others. Returns site 0's (t, y, X0, x1, engine, true-beta index) and the
    others' beta profiles."""
    c = CELLS[label]
    rng = np.random.default_rng(_seed(label, i))
    K = c["K"]
    true = c["mu"] + c["tau"] * rng.standard_normal(K)
    if c["off0"] is not None:
        true[0] = c["mu"] + c["off0"]
    true = np.clip(true, *BETA_CLIP)
    span = max(c["y0"], c["yo"])
    des = []
    for j in range(K):
        yrs = c["y0"] if j == 0 else c["yo"]
        des.append(_design(yrs, int(round((span - yrs) * 365.25)), rng))
    engs = [FractalEngine(t, np.zeros(t.size), X0, x1[:, None]) for t, X0, x1 in des]
    bis = [_grid(e, b) for e, b in zip(engs, true)]
    nug = [c["nug0"] if j == 0 else c["nugo"] for j in range(K)]
    eta = [f / (1 - f) for f in nug]
    R = np.full((K, K), c["coh"]) + (1 - c["coh"]) * np.eye(K)
    E = simulate_joint_noise([d[0] for d in des], [e.betas[b] for e, b in zip(engs, bis)],
                             [np.sqrt(1.0 / e.sc[b]) for e, b in zip(engs, bis)], [0.0] * K, R, 1, rng)
    ys = []
    for j, ((t, X0, x1), e) in enumerate(zip(des, E)):
        w = rng.standard_t(3, t.size) / np.sqrt(3.0) if c["nugget"] == "t3" else rng.standard_normal(t.size)
        ys.append(e[:, 0] + np.sqrt(eta[j]) * w)
    if c["score"] == "power":
        if label not in _TH:
            _TH[label] = theta80(label)
        ys[0] = ys[0] + _TH[label] * des[0][2]
    prof = [beta_profile(sc._with_y(engs[j], ys[j])) for j in range(1, K)]
    t, X0, x1 = des[0]
    return (t, ys[0], X0, x1, sc._with_y(engs[0], ys[0]), bis[0]), prof, true, rng


def trial(args):
    label, i = args
    fc = CACHE_DIR / label / f"{i}.json" if CACHE_DIR else None
    if fc and fc.exists():
        return json.loads(fc.read_text())
    (t, y, X0, x1, eng, bi), prof, true, rng = dataset(label, i)
    prior = borrowed_beta_prior(prof, eng.betas)
    rc = signal_test(t, y, X0, x1, B=B_TEST, rng=rng, engine=eng)
    rb, b_br = borrowed_signal_test(t, y, X0, x1, prior, B=B_TEST, rng=rng, engine=eng)
    w = np.exp(prior)
    row = dict(cell=label, i=i, theta=_TH.get(label, 0.0), true_beta0=float(true[0]),
               true_mean_others=float(true[1:].mean()), p_C=rc.p_boot, p_BR=rb.p_boot, beta_C=rc.fit_h1.beta,
               beta_BR=b_br, prior_mean=float(np.sum(w * eng.betas)),
               prior_sd=float(np.sqrt(np.sum(w * (eng.betas - np.sum(w * eng.betas)) ** 2))), n=int(t.size))
    if label in O2_CELLS:
        e2 = FractalEngine(t, y, X0, x1[:, None], betas=np.array([eng.betas[bi]]))
        row["p_O2"] = signal_test(t, y, X0, x1, B=B_TEST, rng=rng, engine=e2).p_boot
    if label in DIAG:
        flat = np.zeros(eng.n_pl)
        row["p_BR0"] = borrowed_signal_test(t, y, X0, x1, flat, B=B_TEST, rng=rng, engine=eng)[0].p_boot
    row = {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in row.items()}
    if fc:
        fc.parent.mkdir(parents=True, exist_ok=True)
        fc.write_text(json.dumps(row))
    return row


def run(workers):
    jobs = [(lab, i) for lab, c in CELLS.items() for i in range(N_ALT if c["score"] == "power" else N_NULL)]
    with ProcessPoolExecutor(workers) as ex:
        rows = list(ex.map(trial, jobs, chunksize=1))
    pd.DataFrame(rows).to_csv(HERE / f"beta_borrowing_rows{SFX}.csv", index=False)


# ----------------------------------------------------------------------------- scoring
def _alpha_star(p0):
    """Largest threshold at which the test rejects at most ALPHA of the trend-free records."""
    p0 = np.sort(np.asarray(p0))
    ok = [c for c in np.unique(p0) if np.mean(p0 <= c) <= ALPHA]
    return max(ok) if ok else 0.0


def _adj(p0, p1):
    return float(np.mean(np.asarray(p1) <= _alpha_star(p0)))


def level_check(p, score, k_scored):
    """Exact binomial test of a rate ALPHA at FAMILY_ALPHA / k_scored; departure, correlated and robustness cells fail
    only if too high (robustness is reported only)."""
    n, x = int(np.sum(np.isfinite(p))), int(np.sum(np.asarray(p) <= ALPHA))
    alt = "two-sided" if score == "model" else "greater"
    pv = stats.binomtest(x, n, ALPHA, alternative=alt).pvalue
    return x / n, pv, pv >= FAMILY_ALPHA / k_scored


def report(df):
    L_ = []
    P = L_.append
    scored = [k for k, c in NULL_CELLS.items() if c["score"] in ("model", "departure", "correlated")]
    k_s = len(scored)
    P("Borrowing beta (BETA_BORROWING_PROTOCOL.md): site 0 of each simulated group tested by C (package test) and BR "
      "(beta prior borrowed leave-one-out from the other sites)")
    P(f"B = {B_TEST}; level alpha = {ALPHA}; level rule: exact binomial at {FAMILY_ALPHA} / {k_s} = "
      f"{FAMILY_ALPHA / k_s:.4f} ({k_s} scored cells); model cells two-sided, the others too high only")
    P(f"\n{'cell':10s} {'score':11s} {'n':>4s} {'C':>6s} {'BR':>6s} {'p(BR)':>8s} {'BR ok':>6s} {'BR0':>6s} "
      f"{'O2':>6s} {'beta0':>6s} {'bC':>6s} {'bBR':>6s} {'pr.sd':>6s}")
    fails = []
    for lab, c in NULL_CELLS.items():
        d = df[df.cell == lab]
        rc = np.mean(d.p_C <= ALPHA)
        rb, pv, ok = level_check(d.p_BR.to_numpy(), c["score"], k_s)
        if c["score"] != "robustness" and not ok:
            fails.append(lab)
        extra = lambda col: f"{np.mean(d[col] <= ALPHA):6.3f}" if col in d and d[col].notna().any() else f"{'':6s}"
        P(f"{lab:10s} {c['score']:11s} {len(d):4d} {rc:6.3f} {rb:6.3f} {pv:8.4f} {'yes' if ok else 'NO':>6s} "
          f"{extra('p_BR0')} {extra('p_O2')} {d.true_beta0.mean():6.2f} {d.beta_C.mean():6.2f} "
          f"{d.beta_BR.mean():6.2f} {d.prior_sd.median():6.3f}")
    P("\n(columns: false-positive rates at alpha; beta0 = mean true beta of site 0; bC, bBR = mean beta read by C and "
      "under the prior; pr.sd = median prior SD)")
    P(f"\nPower at theta80 (oracle GLS power {POWER:.0%}); size-adjusted at the alpha* giving {ALPHA:.0%} false "
      f"positives in the matching null cell; {CI_LEVEL:.0%} interval for BR - C from {N_BOOT} paired resamples")
    rng = np.random.default_rng(_seed("report"))
    q = [(1 - CI_LEVEL) / 2, 1 - (1 - CI_LEVEL) / 2]
    gain_ok = False
    for lab, c in POWER_CELLS.items():
        d1, d0 = df[df.cell == lab], df[df.cell == c["ref"]]
        tests = [k for k in ("C", "BR", "O2", "BR0") if f"p_{k}" in d1 and d1[f"p_{k}"].notna().all()
                 and f"p_{k}" in d0 and d0[f"p_{k}"].notna().all()]
        p0 = {k: d0[f"p_{k}"].to_numpy() for k in tests}
        p1 = {k: d1[f"p_{k}"].to_numpy() for k in tests}
        adj = {k: _adj(p0[k], p1[k]) for k in tests}
        g = adj["BR"] - adj["C"]
        bs = []
        for _ in range(N_BOOT):
            i0, i1 = rng.integers(0, len(d0), len(d0)), rng.integers(0, len(d1), len(d1))
            bs.append(_adj(p0["BR"][i0], p1["BR"][i1]) - _adj(p0["C"][i0], p1["C"][i1]))
        lo, hi = np.quantile(bs, q)
        P(f"{lab:10s} theta {d1.theta.iloc[0]:.4f}: " + ", ".join(f"{k} {adj[k]:.3f}" for k in tests)
          + f"; raw C {np.mean(d1.p_C <= ALPHA):.3f}, BR {np.mean(d1.p_BR <= ALPHA):.3f}; "
          f"BR - C = {g * 100:+.1f} points ({lo * 100:+.1f} to {hi * 100:+.1f})")
        if lab == DECIDING_POWER:
            gain_ok = g > MARGIN and lo > 0
    P(f"\nSimulation verdict: level {'passes' if not fails else 'FAILS in ' + ', '.join(fails)}; power gain in "
      f"{DECIDING_POWER} {'passes' if gain_ok else 'FAILS'} (needs > {MARGIN * 100:.0f} points with the interval "
      "above 0)")
    return L_


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "run":
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
    elif cmd == "report":
        print("\n".join(report(pd.read_csv(HERE / f"beta_borrowing_rows{SFX}.csv", keep_default_na=False,
                                           na_values=["", "nan", "NaN"]))))
