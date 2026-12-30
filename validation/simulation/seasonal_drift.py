"""Seasonality that changes over time: does it bias the trend test, and do harmonics x time terms fix it?
Protocol: SEASONAL_DRIFT_PROTOCOL.md (written before this code). Real-data checks: validation/usgs/seasonal_drift_real.py.

S = the package's trend test with the current seasonal terms (two fixed annual harmonics); M = the same with the drift
terms (each harmonic times centred time) added. Both on the same record.

Usage:  python seasonal_drift.py run [workers]    -> seasonal_drift_rows.csv
        python seasonal_drift.py report           -> stdout
Set CACHE_DIR=DIR to make a run resumable. SMOKE=1 runs 4 records per cell (suffix _smoke).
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

from fgta_wq.design import DAYS_PER_YEAR, harmonics, trend_column
from fgta_wq.engine import FractalEngine
from fgta_wq.regional import simulate_joint_noise
from fgta_wq.trend import signal_test

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import site_comparison as sc                                  # noqa: E402  (the §22 sampler)

ALPHA = 0.05                  # test level scored (protocol)
FAMILY_ALPHA = 0.05           # family level of the binomial level checks, split over the scored cells (protocol)
POWER = 0.8                   # oracle-GLS power that sets theta80 (protocol)
CI_LEVEL = 0.95               # interval coverage and the power-difference interval
B_TEST = 199
NUGGET = 0.25                 # contrast-space nugget share (protocol)
N_HARM = 2                    # seasonal harmonics, as in every trend model of the package
AMP1, AMP2 = 1.0, 0.3         # annual and semi-annual amplitude, in SD of the record's simulated noise (protocol)
PEAK_DAY = 15.0               # day of the year of the annual harmonic's peak (mid-January)
AMP_RANGE = (0.5, 1.5)        # amplitude multiplier at the start and end (amp) or in the two halves (step)
PHASE_SHIFT = 30.0            # days the timing moves over the record (phase)
GAP_MONTHS = 3                # calendar months around the peak left unsampled in the second half (late-gap)
MARGIN = 0.05                 # largest power cost of M that still allows it as the default (protocol)
BIAS_LIMIT = 0.5              # mean bias of S, in SE, that counts as a failure of S (protocol)
N_NULL, N_ALT, N_PILOT, N_BOOT = 400, 300, 50, 2000
SMOKE = os.environ.get("SMOKE") == "1"
if SMOKE:
    N_NULL = N_ALT = 4
CACHE_DIR = Path(os.environ["CACHE_DIR"]) if os.environ.get("CACHE_DIR") else None
SFX = "_smoke" if SMOKE else ""


def _c(score, season="const", sampling="even", beta=1.0, years=20, ref=None):
    return dict(score=score, season=season, sampling=sampling, beta=beta, years=years, ref=ref)


CELLS = {
    "const-even": _c("model"), "const-even-b0.5": _c("model", beta=0.5), "const-even-b1.5": _c("model", beta=1.5),
    "const-even-y10": _c("model", years=10), "const-gap": _c("model", sampling="late-gap"),
    "amp-even": _c("model", "amp"), "phase-even": _c("model", "phase"),
    "amp-gap": _c("model", "amp", "late-gap"), "phase-gap": _c("model", "phase", "late-gap"),
    "step-even": _c("robustness", "step"), "step-gap": _c("robustness", "step", "late-gap"),
    "pow-const-even": _c("power", ref="const-even"), "pow-amp-gap": _c("power", "amp", "late-gap", ref="amp-gap"),
}
DECIDING_COST = "pow-const-even"


def drift_columns(t, n=N_HARM):
    """The candidate terms: each seasonal harmonic times centred time (years)."""
    return trend_column(t)[:, None] * harmonics(t, n)


def designs(t):
    S = np.column_stack([np.ones(t.size), harmonics(t, N_HARM)])
    return S, np.column_stack([S, drift_columns(t)])


def _seed(*parts):
    return zlib.crc32(("seasonal-drift " + " ".join(str(p) for p in parts)).encode())


def sample(c, rng):
    t = sc.sample_days(c["years"], 0, 12, rng).astype(float)
    if c["sampling"] == "late-gap":
        month = np.floor((t % DAYS_PER_YEAR) / (DAYS_PER_YEAR / 12)).astype(int)
        peak = int(np.floor(PEAK_DAY / (DAYS_PER_YEAR / 12)))
        gap = {(peak + k) % 12 for k in range(-(GAP_MONTHS // 2), GAP_MONTHS - GAP_MONTHS // 2)}
        late = t > t.min() + (t.max() - t.min()) / 2
        t = t[~(late & np.isin(month, list(gap)))]
    return t


def seasonal(t, season, sd):
    u = (t - t.min()) / max(t.max() - t.min(), 1.0)              # 0 to 1 over the record
    m = np.ones(t.size)
    shift = np.zeros(t.size)
    if season == "amp":
        m = AMP_RANGE[0] + (AMP_RANGE[1] - AMP_RANGE[0]) * u
    elif season == "step":
        m = np.where(u < 0.5, AMP_RANGE[0], AMP_RANGE[1])
    elif season == "phase":
        shift = PHASE_SHIFT * u
    w = 2 * np.pi * (t - PEAK_DAY - shift) / DAYS_PER_YEAR
    return sd * m * (AMP1 * np.cos(w) + AMP2 * np.cos(2 * w))


def theta80():
    """Trend at which GLS with the true covariance and the S design has POWER at ALPHA (even sampling, 20 years)."""
    c = CELLS["const-even"]
    eta = NUGGET / (1 - NUGGET)
    se = []
    for i in range(N_PILOT):
        t = sample(c, np.random.default_rng(_seed("pilot", i)))
        e = FractalEngine(t, np.zeros(t.size), designs(t)[0], trend_column(t)[:, None])
        bi = int(np.argmin(np.abs(e.betas - c["beta"])))
        a = e.At[bi][:, 0]
        se.append(1.0 / np.sqrt(np.sum(a * a / (e.lam[bi] + eta))))
    se = np.array(se)
    zc = stats.norm.ppf(1 - ALPHA / 2)
    power = lambda th: float(np.mean(stats.norm.sf(zc - th / se) + stats.norm.cdf(-zc - th / se)))
    return float(optimize.brentq(lambda th: power(th) - POWER, 1e-9, 100 * se.max()))


_TH = {}


def trial(args):
    label, i = args
    fc = CACHE_DIR / label / f"{i}.json" if CACHE_DIR else None
    if fc and fc.exists():
        return json.loads(fc.read_text())
    c = CELLS[label]
    rng = np.random.default_rng(_seed(label, i))
    t = sample(c, rng)
    XS, XM = designs(t)
    x1 = trend_column(t)
    eS = FractalEngine(t, np.zeros(t.size), XS, x1[:, None])
    bi = int(np.argmin(np.abs(eS.betas - c["beta"])))
    eta = NUGGET / (1 - NUGGET)
    noise = simulate_joint_noise([t], [eS.betas[bi]], [np.sqrt(1.0 / eS.sc[bi])], [0.0], np.eye(1), 1, rng)[0][:, 0]
    noise = noise + np.sqrt(eta) * rng.standard_normal(t.size)
    th = 0.0
    if c["score"] == "power":
        if "th" not in _TH:
            _TH["th"] = theta80()
        th = _TH["th"]
    y = noise + seasonal(t, c["season"], noise.std()) + th * x1
    row = dict(cell=label, i=i, theta=th, n=int(t.size))
    for nm, X0 in (("S", XS), ("M", XM)):
        r = signal_test(t, y, X0, x1, B=B_TEST, rng=rng)
        lo, hi = r.ci(CI_LEVEL)
        row.update({f"p_{nm}": r.p_boot, f"est_{nm}": r.estimate, f"se_{nm}": r.se, f"cover_{nm}": lo <= th <= hi,
                    f"beta_{nm}": r.fit_h1.beta, f"nug_{nm}": r.fit_h1.nugget_fraction})
    row = {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in row.items()}
    if fc:
        fc.parent.mkdir(parents=True, exist_ok=True)
        fc.write_text(json.dumps(row))
    return row


def run(workers):
    jobs = [(lab, i) for lab, c in CELLS.items() for i in range(N_ALT if c["score"] == "power" else N_NULL)]
    with ProcessPoolExecutor(workers) as ex:
        rows = list(ex.map(trial, jobs, chunksize=1))
    pd.DataFrame(rows).to_csv(HERE / f"seasonal_drift_rows{SFX}.csv", index=False)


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
    scored = [k for k, c in CELLS.items() if c["score"] == "model"]
    k_s = len(scored)
    a_cell = FAMILY_ALPHA / k_s
    P("Seasonality that changes over time (SEASONAL_DRIFT_PROTOCOL.md): S = current seasonal terms, M = with "
      "harmonics x centred time")
    P(f"B = {B_TEST}; alpha = {ALPHA}; level rule: exact binomial, two-sided, at {FAMILY_ALPHA} / {k_s} = "
      f"{a_cell:.4f}; bias = mean (estimate - truth) / SE; coverage of the {CI_LEVEL:.0%} interval")
    P(f"\n{'cell':16s} {'score':10s} {'n':>4s} {'FP S':>6s} {'ok':>4s} {'FP M':>6s} {'ok':>4s} {'bias S':>7s} "
      f"{'bias M':>7s} {'cov S':>6s} {'cov M':>6s} {'SE M/S':>7s} {'beta S':>7s} {'beta M':>7s} {'nug S':>6s} "
      f"{'nug M':>6s}")
    fails = {"S": [], "M": []}
    big_bias = []
    for lab, c in CELLS.items():
        if c["score"] == "power":
            continue
        d = df[df.cell == lab]
        out = []
        for nm in ("S", "M"):
            x, n = int((d[f"p_{nm}"] <= ALPHA).sum()), len(d)
            pv = stats.binomtest(x, n, ALPHA).pvalue
            ok = pv >= a_cell
            if c["score"] == "model" and not ok:
                fails[nm].append(lab)
            out += [x / n, ok]
        bS, bM = (d.est_S / d.se_S).mean(), (d.est_M / d.se_M).mean()
        if c["score"] == "model" and abs(bS) > BIAS_LIMIT:
            big_bias.append(lab)
        P(f"{lab:16s} {c['score']:10s} {len(d):4d} {out[0]:6.3f} {'yes' if out[1] else 'NO':>4s} {out[2]:6.3f} "
          f"{'yes' if out[3] else 'NO':>4s} {bS:+7.2f} {bM:+7.2f} {d.cover_S.mean():6.3f} {d.cover_M.mean():6.3f} "
          f"{(d.se_M / d.se_S).median():7.2f} {d.beta_S.mean():7.2f} {d.beta_M.mean():7.2f} {d.nug_S.mean():6.2f} "
          f"{d.nug_M.mean():6.2f}")
    P(f"\nPower at theta80 (oracle GLS power {POWER:.0%}, S design, even sampling); size-adjusted at the alpha* giving "
      f"{ALPHA:.0%} false positives in the matching null cell; {CI_LEVEL:.0%} interval for M - S from {N_BOOT} "
      "paired resamples")
    rng = np.random.default_rng(_seed("report"))
    q = [(1 - CI_LEVEL) / 2, 1 - (1 - CI_LEVEL) / 2]
    cost = None
    for lab, c in CELLS.items():
        if c["score"] != "power":
            continue
        d1, d0 = df[df.cell == lab], df[df.cell == c["ref"]]
        p0 = {k: d0[f"p_{k}"].to_numpy() for k in "SM"}
        p1 = {k: d1[f"p_{k}"].to_numpy() for k in "SM"}
        aS, aM = _adj(p0["S"], p1["S"]), _adj(p0["M"], p1["M"])
        bs = []
        for _ in range(N_BOOT):
            i0, i1 = rng.integers(0, len(d0), len(d0)), rng.integers(0, len(d1), len(d1))
            bs.append(_adj(p0["M"][i0], p1["M"][i1]) - _adj(p0["S"][i0], p1["S"][i1]))
        lo, hi = np.quantile(bs, q)
        P(f"{lab:16s} theta {d1.theta.iloc[0]:.4f}/yr: S {aS:.3f}, M {aM:.3f} (raw S {np.mean(d1.p_S <= ALPHA):.3f}, "
          f"M {np.mean(d1.p_M <= ALPHA):.3f}); M - S = {100 * (aM - aS):+.1f} points ({100 * lo:+.1f} to "
          f"{100 * hi:+.1f}); bias S {((d1.est_S - d1.theta) / d1.se_S).mean():+.2f}, M "
          f"{((d1.est_M - d1.theta) / d1.se_M).mean():+.2f} SE; coverage S {d1.cover_S.mean():.3f}, M "
          f"{d1.cover_M.mean():.3f}")
        if lab == DECIDING_COST:
            cost = aM - aS
    P(f"\nM level: {'passes in all scored cells' if not fails['M'] else 'FAILS in ' + ', '.join(fails['M'])}")
    P(f"S level: {'within the rule in all scored cells' if not fails['S'] else 'outside the rule in ' + ', '.join(fails['S'])}")
    P(f"S mean bias above {BIAS_LIMIT} SE in scored cells: {', '.join(big_bias) if big_bias else 'none'}")
    if cost is not None:
        P(f"Cost of M in {DECIDING_COST}: {100 * cost:+.1f} points (the default needs at least {-100 * MARGIN:+.0f})")
    return L_


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "run":
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
    elif cmd == "report":
        print("\n".join(report(pd.read_csv(HERE / f"seasonal_drift_rows{SFX}.csv", keep_default_na=False,
                                           na_values=["", "nan", "NaN"]))))
