"""The full double bootstrap for the trend test's level. Protocol: DOUBLE_BOOTSTRAP_PROTOCOL.md (written before this
code). The calibration map's generator (sen_slope.make, family G) with fresh seeds; on each record the default
signal_test p-value and the double bootstrap p-value, which reuses the default's first-level replicates.

Usage:  python double_bootstrap.py run [workers]    -> double_bootstrap_rows.csv
        python double_bootstrap.py timing           -> seconds per test (stdout)
        python double_bootstrap.py report           -> stdout
Set CACHE_DIR=DIR to make a run resumable. SMOKE=1 runs 2 records per cell (suffix _smoke).
"""
from __future__ import annotations

import json
import os
import sys
import time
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

import fgta_wq as fw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from sen_slope import SD_E, SD_F, make  # noqa: E402  (the calibration map's generator)
from load_bands_sim import window_var  # noqa: E402

ALPHA = 0.05                  # test level scored (protocol)
FAMILY_ALPHA = 0.05           # family level of the binomial checks, split over the null cells (protocol)
POWER = 0.8                   # oracle-GLS power that sets theta80 (protocol)
CI_LEVEL = 0.95
B1, B2 = 199, 99              # outer and inner bootstrap sizes (protocol)
N_NULL, N_ALT, N_PILOT, N_BOOT = 400, 300, 50, 2000
SMOKE = os.environ.get("SMOKE") == "1"
if SMOKE:
    N_NULL = N_ALT = 2
CACHE_DIR = Path(os.environ["CACHE_DIR"]) if os.environ.get("CACHE_DIR") else None
SFX = "_smoke" if SMOKE else ""

NULL_CELLS = {f"b{b}-L{L}": (b, L) for b in (0.5, 1.0, 1.5, 1.75) for L in (10, 20)}
POWER_CELL, POWER_REF = "pow-b1.0-L20", "b1.0-L20"
CELLS = {**NULL_CELLS, POWER_CELL: (1.0, 20)}


def _seed(*parts):
    return zlib.crc32(("double-bootstrap " + " ".join(str(p) for p in parts)).encode())


def _design(t):
    return np.column_stack([np.ones(t.size), fw.harmonics(t, 2)]), fw.trend_column(t)


def theta80():
    """Trend (per year) at which GLS with the generator's true covariance has POWER at ALPHA."""
    beta, L = CELLS[POWER_CELL]
    nd = int(round(L * 365.25))
    a = SD_F ** 2 / window_var(beta, nd)                       # scale of the unit-model 1/f covariance (acf_row)
    se = []
    for i in range(N_PILOT):
        t, _, _, _ = make("G", beta, L, "measured", 0.0, np.random.default_rng(_seed("pilot", i)))
        X0, tr = _design(t)
        e = fw.FractalEngine(t, np.zeros(t.size), X0, tr[:, None])
        bi = int(np.argmin(np.abs(e.betas - beta)))
        A = e.At[bi][:, 0]
        se.append(1.0 / np.sqrt(np.sum(A * A / (a * e.sc[bi] * e.lam[bi] + SD_E ** 2))))
    se = np.array(se)
    zc = stats.norm.ppf(1 - ALPHA / 2)
    power = lambda th: float(np.mean(stats.norm.sf(zc - th / se) + stats.norm.cdf(-zc - th / se)))
    return float(optimize.brentq(lambda th: power(th) - POWER, 1e-9, 100 * se.max()))


def double_bootstrap_p(eng, Z0, tb, p_hat, B_inner, rng):
    """Full double bootstrap p-value: each first-level replicate refitted (grid optimum of beta, nugget and scale, as
    FractalEngine.fit reads it), B_inner replicates simulated there, that replicate's own bootstrap p-value; then the
    share of first-level p-values at or below the observed one."""
    ne = eng.etas.size
    n1 = Z0.shape[1]
    bi, ei, s2 = np.empty(n1, int), np.empty(n1, int), np.empty(n1)
    for c in range(0, n1, 100):
        ll, _, _, s = eng.loglik_grid(eng._rotate(Z0[:, c:c + 100]), True)
        nb = ll.shape[0]
        k = np.argmax(ll.reshape(nb * ne, -1), axis=0)
        bi[c:c + 100], ei[c:c + 100] = np.divmod(k, ne)
        s2[c:c + 100] = s.reshape(nb * ne, -1)[k, np.arange(k.size)]
    p_star = np.empty(n1)
    for b in range(n1):
        Z2 = eng.simulate_contrasts(bi[b], float(eng.etas[ei[b]]), float(s2[b]), None, B_inner, rng)
        t2 = eng.refit_tstats(Z2)[:, 2]
        p_star[b] = (1 + np.sum(np.abs(t2) >= abs(tb[b]))) / (B_inner + 1)
    return float((1 + np.sum(p_star <= p_hat + 1e-12)) / (n1 + 1)), p_star


_TH = {}


def trial(args):
    label, i = args
    fc = CACHE_DIR / label / f"{i}.json" if CACHE_DIR else None
    if fc and fc.exists():
        return json.loads(fc.read_text())
    beta, L = CELLS[label]
    th = 0.0
    if label == POWER_CELL:
        if "th" not in _TH:
            _TH["th"] = theta80()
        th = _TH["th"]
    rng = np.random.default_rng(_seed(label, i))
    t, y, _, _ = make("G", beta, L, "measured", th, rng)
    X0, tr = _design(t)
    eng = fw.FractalEngine(t, y, X0, tr[:, None])
    seed = _seed("boot", label, i)
    t0 = time.process_time()
    d = fw.signal_test(t, y, X0, tr, B=B1, rng=seed, engine=eng)
    sec_default = time.process_time() - t0
    # the default's own first-level replicates, rebuilt from the same stream (checked against its p-value)
    r = np.random.default_rng(seed)
    f1 = eng.fit(True)
    _, _, t_obs, _ = eng.refit_tstats(eng.z[:, None])[0]
    Z0 = eng.simulate_contrasts(f1.bi, f1.eta, f1.sigma2, None, B1, r)
    tb = eng.refit_tstats(Z0)[:, 2]
    p_hat = (1 + np.sum(np.abs(tb) >= abs(t_obs))) / (B1 + 1)
    assert abs(p_hat - d.p_boot) < 1e-12, (p_hat, d.p_boot)
    t0 = time.process_time()
    p_db, p_star = double_bootstrap_p(eng, Z0, tb, p_hat, B2, np.random.default_rng(_seed("inner", label, i)))
    sec_db = time.process_time() - t0 + sec_default
    row = dict(cell=label, i=i, beta=beta, L=L, theta=th, n=int(t.size), beta_hat=float(f1.beta),
               p_default=float(d.p_boot), p_db=p_db, est=float(d.estimate), se=float(d.se),
               share_pstar_le_05=float(np.mean(p_star <= ALPHA)), sec_default=sec_default, sec_db=sec_db)
    if fc:
        fc.parent.mkdir(parents=True, exist_ok=True)
        fc.write_text(json.dumps(row))
    return row


def run(workers):
    jobs = [(lab, i) for i in range(max(N_NULL, N_ALT)) for lab in CELLS
            if i < (N_ALT if lab == POWER_CELL else N_NULL)]               # interleaved: early rows cover every cell
    with ProcessPoolExecutor(workers) as ex:
        rows = list(ex.map(trial, jobs, chunksize=1))
    pd.DataFrame(rows).to_csv(HERE / f"double_bootstrap_rows{SFX}.csv", index=False)


def timing():
    """Seconds per test (CPU, one thread): monthly records of 10, 20 and 30 years, and a weekly 20-year record."""
    out = []
    for lab, (beta, L, per_year) in {"monthly 10 yr": (1.0, 10, 12), "monthly 20 yr": (1.0, 20, 12),
                                     "monthly 30 yr": (1.0, 30, 12), "weekly 20 yr": (1.0, 20, 52)}.items():
        rng = np.random.default_rng(_seed("timing", lab))
        nd = int(round(L * 365.25))
        t = np.unique(np.rint(np.arange(int(L * per_year)) * 365.25 / per_year + rng.integers(-2, 3, int(L * per_year)))
                      .clip(0, nd - 1)).astype(float)
        y = fw.simulate_daily(beta, nd, rng)[t.astype(int)] + 0.5 * rng.standard_normal(t.size)
        X0, tr = _design(t)
        eng = fw.FractalEngine(t, y, X0, tr[:, None])
        t0 = time.process_time()
        d = fw.signal_test(t, y, X0, tr, B=B1, rng=1, engine=eng)
        s1 = time.process_time() - t0
        f1 = eng.fit(True)
        Z0 = eng.simulate_contrasts(f1.bi, f1.eta, f1.sigma2, None, B1, np.random.default_rng(1))
        tb = eng.refit_tstats(Z0)[:, 2]
        t0 = time.process_time()
        double_bootstrap_p(eng, Z0, tb, d.p_boot, B2, np.random.default_rng(2))
        s2 = time.process_time() - t0 + s1
        out.append(f"{lab:14s} n = {t.size:5d}: default {s1:6.2f} s, double bootstrap {s2:7.1f} s ({s2 / s1:.0f}x)")
    return "\n".join(out)


# ----------------------------------------------------------------------------- scoring
def _alpha_star(p0):
    p0 = np.sort(np.asarray(p0))
    ok = [c for c in np.unique(p0) if np.mean(p0 <= c) <= ALPHA]
    return max(ok) if ok else 0.0


def _adj(p0, p1):
    return float(np.mean(np.asarray(p1) <= _alpha_star(p0)))


def report(df):
    L_ = []
    P = L_.append
    k = len(NULL_CELLS)
    a_cell = FAMILY_ALPHA / k
    P("Full double bootstrap (DOUBLE_BOOTSTRAP_PROTOCOL.md): the calibration map's generator, fresh seeds")
    P(f"B1 = {B1}, B2 = {B2}; alpha = {ALPHA}; level rule: exact binomial, two-sided, at {FAMILY_ALPHA} / {k} = "
      f"{a_cell:.4f}")
    P(f"\n{'cell':10s} {'n':>4s} {'default':>8s} {'p':>8s} {'ok':>4s} {'double':>8s} {'p':>8s} {'ok':>4s} "
      f"{'beta_hat':>9s}  default / double by tercile of beta_hat (low, mid, high)")
    fails = {"default": [], "db": []}
    for lab in NULL_CELLS:
        d = df[df.cell == lab].copy()
        cols = []
        for m in ("default", "db"):
            x, n = int((d[f"p_{m}"] <= ALPHA).sum()), len(d)
            pv = stats.binomtest(x, n, ALPHA).pvalue
            ok = pv >= a_cell
            if not ok:
                fails[m].append(lab)
            cols.append(f"{x / n:8.3f} {pv:8.4f} {'yes' if ok else 'NO':>4s}")
        d["e"] = pd.qcut(d.beta_hat, 3, labels=["low", "mid", "high"], duplicates="drop")
        terc = d.groupby("e", observed=True).apply(
            lambda g: f"{100 * (g.p_default <= ALPHA).mean():.1f}/{100 * (g.p_db <= ALPHA).mean():.1f}",
            include_groups=False)
        P(f"{lab:10s} {len(d):4d} {cols[0]} {cols[1]} {d.beta_hat.median():9.2f}  " + ", ".join(terc.values))
    nul = df[df.cell.isin(list(NULL_CELLS))]
    P(f"\nPooled over the {len(nul)} trend-free records: default {100 * (nul.p_default <= ALPHA).mean():.1f}%, double "
      f"bootstrap {100 * (nul.p_db <= ALPHA).mean():.1f}%")
    d1, d0 = df[df.cell == POWER_CELL], df[df.cell == POWER_REF]
    if len(d1):
        aD, aB = _adj(d0.p_default, d1.p_default), _adj(d0.p_db, d1.p_db)
        rng = np.random.default_rng(_seed("report"))
        bs = []
        for _ in range(N_BOOT):
            i0, i1 = rng.integers(0, len(d0), len(d0)), rng.integers(0, len(d1), len(d1))
            bs.append(_adj(d0.p_db.to_numpy()[i0], d1.p_db.to_numpy()[i1])
                      - _adj(d0.p_default.to_numpy()[i0], d1.p_default.to_numpy()[i1]))
        q = [(1 - CI_LEVEL) / 2, 1 - (1 - CI_LEVEL) / 2]
        lo, hi = np.quantile(bs, q)
        P(f"\nPower at theta80 = {d1.theta.iloc[0]:.4f}/yr (oracle GLS {POWER:.0%}), {len(d1)} records: raw default "
          f"{np.mean(d1.p_default <= ALPHA):.3f}, double {np.mean(d1.p_db <= ALPHA):.3f}; size-adjusted default "
          f"{aD:.3f}, double {aB:.3f}; double - default {100 * (aB - aD):+.1f} points ({100 * lo:+.1f} to "
          f"{100 * hi:+.1f})")
    P(f"\nCPU seconds per test in these cells: default median {df.sec_default.median():.2f}, double bootstrap median "
      f"{df.sec_db.median():.1f}")
    P(f"\nDefault: {'no cell fails' if not fails['default'] else 'fails in ' + ', '.join(fails['default'])}")
    P(f"Double bootstrap: {'no cell fails: simulation passes' if not fails['db'] else 'fails in ' + ', '.join(fails['db']) + ': simulation FAILS'}")
    return L_


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "run":
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
    elif cmd == "timing":
        print(timing())
    elif cmd == "report":
        print("\n".join(report(pd.read_csv(HERE / f"double_bootstrap_rows{SFX}.csv", keep_default_na=False,
                                           na_values=["", "nan", "NaN"]))))
