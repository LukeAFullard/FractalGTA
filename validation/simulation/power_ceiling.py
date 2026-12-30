"""How much trend-detection power is left to gain: the package's test (C) against the same test with beta known (O2)
and GLS with the whole covariance known (O1), on the same records. Protocol: POWER_CEILING_PROTOCOL.md (written
before this code).

Usage:  python power_ceiling.py run [workers]    -> power_ceiling_rows.csv
        python power_ceiling.py report           -> stdout
Set CACHE_DIR=DIR to make a run resumable. SMOKE=1 runs 4 records per cell and effect (suffix _smoke).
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
from fgta_wq.trend import signal_test

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import site_comparison as sc                                  # noqa: E402  (the §22 sampler, _with_y, wilson)

ALPHA, ALPHA2 = 0.05, 0.10                                    # scored and reported levels (protocol)
POWERS = {"theta50": 0.5, "theta80": 0.8}                     # O1 power that sets each trend size (protocol)
MARGIN = 0.05                                                 # size-adjusted power gap that would justify a protocol
CI_LEVEL = 0.95                                               # interval for the gaps
B_TEST = 199                                                  # replicates of C and O2 (protocol)
N_NULL, N_ALT, N_PILOT, N_BOOT = 400, 300, 50, 2000
SMOKE = os.environ.get("SMOKE") == "1"
if SMOKE:
    N_NULL = N_ALT = 4
CACHE_DIR = Path(os.environ["CACHE_DIR"]) if os.environ.get("CACHE_DIR") else None
SFX = "_smoke" if SMOKE else ""

CELLS = {f"b{b}-y{y}-f0.25": (b, y, 0.25) for b in (0.5, 1.0, 1.5) for y in (10, 20)}
CELLS["b1.0-y20-f0.5"] = (1.0, 20, 0.5)


def _seed(*parts):
    return zlib.crc32(("power-ceiling " + " ".join(str(p) for p in parts)).encode())


def _engine(years, rng, betas=None):
    t = sc.sample_days(years, 0, 12, rng).astype(float)
    X0 = np.column_stack([np.ones(t.size), harmonics(t, 2)])
    x1 = trend_column(t)
    kw = {} if betas is None else dict(betas=np.asarray(betas, float))
    return t, X0, x1, FractalEngine(t, np.zeros(t.size), X0, x1[:, None], **kw)


def _bi(eng, beta):
    return int(np.flatnonzero(np.isclose(eng.betas, beta))[0])


def _oracle(eng, bi, eta, z):
    """GLS with the true contrast covariance V diag(lam + eta) V' (sigma2 = 1): estimate, SE."""
    a = eng.At[bi][:, 0]
    w = 1.0 / (eng.lam[bi] + eta)
    info = float(np.sum(a * a * w))
    est = float(np.sum(a * (eng.V[bi].T @ z) * w)) / info
    return est, 1.0 / np.sqrt(info)


def thetas(label):
    """Trend sizes giving O1 50% and 80% power at ALPHA, averaged over pilot designs (a property of the design)."""
    beta, years, f = CELLS[label]
    eta = f / (1 - f)
    se = []
    for i in range(N_PILOT):
        _, _, _, e = _engine(years, np.random.default_rng(_seed("pilot", label, i)))
        a = e.At[_bi(e, beta)][:, 0]
        se.append(1.0 / np.sqrt(np.sum(a * a / (e.lam[_bi(e, beta)] + eta))))
    se = np.array(se)
    zc = stats.norm.ppf(1 - ALPHA / 2)

    def power(th):
        r = th / se
        return float(np.mean(stats.norm.sf(zc - r) + stats.norm.cdf(-zc - r)))

    return {k: float(optimize.brentq(lambda th: power(th) - p, 1e-9, 100 * se.max())) for k, p in POWERS.items()}


_TH = {}


def record(args):
    label, effect, i = args
    fc = CACHE_DIR / label / effect / f"{i}.json" if CACHE_DIR else None
    if fc and fc.exists():
        return json.loads(fc.read_text())
    beta, years, f = CELLS[label]
    eta = f / (1 - f)
    if label not in _TH:
        _TH[label] = thetas(label)
    th = 0.0 if effect == "null" else _TH[label][effect]
    rng = np.random.default_rng(_seed(label, effect, i))
    t, X0, x1, eng = _engine(years, rng)
    bi = _bi(eng, beta)
    z = eng.simulate_contrasts(bi, eta, 1.0, [th], 1, rng)[:, 0]
    y = eng.U0 @ z                                             # a response whose contrasts are exactly z
    rc = signal_test(t, y, X0, x1, B=B_TEST, rng=rng, engine=sc._with_y(eng, y))
    e2 = FractalEngine(t, y, X0, x1[:, None], betas=np.array([eng.betas[bi]]))
    r2 = signal_test(t, y, X0, x1, B=B_TEST, rng=rng, engine=e2)
    est, se = _oracle(eng, bi, eta, z)
    row = dict(cell=label, effect=effect, i=i, theta=th, p_C=rc.p_boot, p_O2=r2.p_boot,
               p_O1=float(2 * stats.norm.sf(abs(est / se))), beta_hat=float(rc.fit_h1.beta), n=int(t.size))
    row = {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in row.items()}
    if fc:
        fc.parent.mkdir(parents=True, exist_ok=True)
        fc.write_text(json.dumps(row))
    return row


def run(workers):
    jobs = [(lab, "null", i) for lab in CELLS for i in range(N_NULL)]
    jobs += [(lab, eff, i) for lab in CELLS for eff in POWERS for i in range(N_ALT)]
    with ProcessPoolExecutor(workers) as ex:
        rows = list(ex.map(record, jobs, chunksize=1))
    pd.DataFrame(rows).to_csv(HERE / f"power_ceiling_rows{SFX}.csv", index=False)


# ----------------------------------------------------------------------------- scoring
def _alpha_star(p0):
    """Largest threshold at which the test rejects at most ALPHA of the trend-free records."""
    p0 = np.sort(np.asarray(p0))
    ok = [c for c in np.unique(p0) if np.mean(p0 <= c) <= ALPHA]
    return max(ok) if ok else 0.0


def _adj_power(p0, p1, test):
    a = ALPHA if test == "O1" else _alpha_star(p0)
    return float(np.mean(np.asarray(p1) <= a))


def report(df):
    L_ = []
    P = L_.append
    P("Power ceiling (POWER_CEILING_PROTOCOL.md): C = package test, O2 = beta known, O1 = whole covariance known")
    P(f"B = {B_TEST} replicates for C and O2; size-adjusted power at the alpha* giving {ALPHA:.0%} false positives "
      f"on the cell's trend-free records (O1 at alpha = {ALPHA}). Gaps: {CI_LEVEL:.0%} intervals from {N_BOOT} "
      f"paired resamples. Reading: borrowing beta is worth a protocol if G2 at theta80 > {MARGIN * 100:.0f} points "
      "with its interval above 0 in at least one cell.")
    P(f"\n{'cell':15s} {'test':4s} {'FP5':>6s} {'FP10':>6s} {'raw50':>6s} {'adj50':>6s} {'raw80':>6s} {'adj80':>6s}")
    gaps, worth = [], []
    rng = np.random.default_rng(_seed("report"))
    q = [(1 - CI_LEVEL) / 2, 1 - (1 - CI_LEVEL) / 2]
    for lab in CELLS:
        d = df[df.cell == lab]
        d0 = d[d.effect == "null"]
        for test in ("C", "O2", "O1"):
            c = f"p_{test}"
            out = [np.mean(d0[c] <= ALPHA), np.mean(d0[c] <= ALPHA2)]
            for eff in POWERS:
                d1 = d[d.effect == eff]
                out += [np.mean(d1[c] <= ALPHA), _adj_power(d0[c], d1[c], test)]
            P(f"{lab:15s} {test:4s} " + " ".join(f"{v:6.3f}" for v in out))
        for eff in POWERS:
            d1 = d[d.effect == eff]
            p0 = {k: d0[f"p_{k}"].to_numpy() for k in ("C", "O2", "O1")}
            p1 = {k: d1[f"p_{k}"].to_numpy() for k in ("C", "O2", "O1")}
            g2 = _adj_power(p0["O2"], p1["O2"], "O2") - _adj_power(p0["C"], p1["C"], "C")
            g1 = _adj_power(p0["O1"], p1["O1"], "O1") - _adj_power(p0["C"], p1["C"], "C")
            bs2, bs1 = [], []
            for _ in range(N_BOOT):
                i0 = rng.integers(0, len(d0), len(d0))
                i1 = rng.integers(0, len(d1), len(d1))
                pc = _adj_power(p0["C"][i0], p1["C"][i1], "C")
                bs2.append(_adj_power(p0["O2"][i0], p1["O2"][i1], "O2") - pc)
                bs1.append(_adj_power(p0["O1"][i0], p1["O1"][i1], "O1") - pc)
            l2, h2 = np.quantile(bs2, q)
            l1, h1 = np.quantile(bs1, q)
            gaps.append(f"{lab:15s} {eff:8s} G2 = {g2 * 100:+5.1f} ({l2 * 100:+.1f} to {h2 * 100:+.1f})   "
                        f"G1 = {g1 * 100:+5.1f} ({l1 * 100:+.1f} to {h1 * 100:+.1f}) points")
            if eff == "theta80" and g2 > MARGIN and l2 > 0:
                worth.append(lab)
        P(f"{'':15s} median beta-hat of C (trend-free): {d0.beta_hat.median():.2f}; theta50 "
          f"{d[d.effect == 'theta50'].theta.iloc[0] if (d.effect == 'theta50').any() else np.nan:.4f}, theta80 "
          f"{d[d.effect == 'theta80'].theta.iloc[0] if (d.effect == 'theta80').any() else np.nan:.4f} per year "
          "(units of the noise SD)")
    P("\nGaps in size-adjusted power (G2 = O2 - C, what knowing beta adds; G1 = O1 - C, the ceiling):")
    L_ += gaps
    P(f"\nReading: borrowing beta worth a protocol in: {worth if worth else 'no cell'}")
    return L_


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "run":
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
    elif cmd == "report":
        print("\n".join(report(pd.read_csv(HERE / f"power_ceiling_rows{SFX}.csv", keep_default_na=False,
                                                  na_values=["", "nan", "NaN"]))))
