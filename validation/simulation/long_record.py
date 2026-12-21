"""Long dense records: trend at monthly resolution, short-term slope from blocks. Stage 1 of LONG_RECORD_PROTOCOL.md.

Implements the protocol as written. Choices it leaves open, fixed here before any run:
  - Day 0 of every record is 1 October 2000, so calendar months and water years are those of real dates.
  - L1 random-day check: in each calendar month one of the days with data, uniformly, drawn with
    numpy.random.default_rng([record seed, 1]).
  - Single-slope controls of the accuracy grid are seeded with b_hi and break written as "None".
  - Block-fit sensitivity checks: the fit runs to periods of min(60, L/3) days (90-day blocks: 2-30 days).
  - A spurious break: |b_hi - b_beyond| > 0.5 and the fitted break more than 2% (in log period) inside both
    ends of [3, 60] days.
Modes:
  null   OUT.csv  null and power rows: L1, L1 random day, L2, with their oracles
  grid   OUT.csv  accuracy grid: L1, L2, block fits at 180 (main), 90 and 360 days
  report RECORDS.csv GRID.csv
Runs resume: records already in OUT.csv are skipped.
"""
import os
import sys
import zlib

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.optimize import minimize

import fgta_wq as fw
from fgta_wq.covariance import M_DEFAULT, BlockSums
from fgta_wq.design import harmonics, trend_column

B = 199
ORIGIN = pd.Timestamp("2000-10-01")
LENGTHS = (5, 8, 10, 15, 25)
NULL_N, POWER_N, GRID_N = 600, 200, 50
# kind, params, white share
NOISES = {
    "pl10": ("pl", (1.0,), 0.25),
    "pl15": ("pl", (1.5,), 0.10),
    "ts_typical": ("bpl", (1.0, 2.5, 14.0), 0.10),
    "ts_flat": ("bpl", (0.5, 2.0, 30.0), 0.10),
    "ts_offgrid": ("bpl", (1.2, 2.2, 20.0), 0.10),
    "ts_steep": ("bpl", (1.5, 2.5, 7.0), 0.10),
    "steep0": ("bpl", (1.5, 2.5, 7.0), 0.01),
    "smooth": ("smooth", (1.0, 2.5, 14.0), 0.10),
    "ts_long": ("bpl", (1.0, 2.5, 120.0), 0.10),
}
CRITERION_NOISES = [n for n in NOISES if n != "ts_long"]
POWER_NOISES = ("pl10", "ts_typical", "ts_flat", "ts_steep")
GRID_BLO, GRID_BHI, GRID_BRK, GRID_WHITE = (0.5, 1.0, 1.5), (2.0, 2.5, 3.0), (3, 7, 14, 30, 60), (0.01, 0.1, 0.25)
GRID_SINGLE = (0.5, 1.0, 1.5, 2.0)


def b_lo_of(kind, par):
    return par[0]


def spectrum(kind, par):
    f = np.fft.rfftfreq(M_DEFAULT, d=1.0)
    g = f[1:]
    S = np.zeros_like(f)
    if kind == "pl":
        S[1:] = g ** -par[0]
    elif kind == "bpl":
        b_lo, b_hi, per = par
        S[1:] = np.where(g >= 1.0 / per, g ** -b_hi, (1.0 / per) ** -b_hi * (g * per) ** -b_lo)
    else:
        b_lo, b_hi, per = par
        S[1:] = g ** -b_lo * (1.0 + (per * g) ** 2) ** (-(b_hi - b_lo) / 2.0)
    return S


_ACF = {}


def true_acf(kind, par):
    """Autocovariance of the generator's x (before normalisation), lags 0..M-1."""
    key = (kind, par)
    if key not in _ACF:
        S = spectrum(kind, par).copy()
        S[-1] *= 0.5                     # numpy's irfft keeps only the real part of the Nyquist term
        _ACF[key] = np.fft.irfft(S, n=M_DEFAULT) / M_DEFAULT
    return _ACF[key]


def gen(kind, par, white, seed, years, trend_sd):
    """As twoslope_diagnose.gen, with 2 outages per year and an optional trend as in twoslope_calibration.gen."""
    rng = np.random.default_rng(seed)
    nd = int(years * 365.25)
    S = spectrum(kind, par)
    z = (rng.standard_normal(S.size) + 1j * rng.standard_normal(S.size)) * np.sqrt(S / 2.0)
    z[0] = 0.0
    x = np.fft.irfft(z, n=M_DEFAULT)
    s0 = int(rng.integers(0, M_DEFAULT - nd))
    x = x[s0:s0 + nd]
    keep = np.ones(nd, bool)
    for _ in range(int(round(2 * years))):                         # outages: about 10% of days
        a = int(rng.integers(0, nd - 30))
        keep[a:a + int(rng.integers(5, 32))] = False
    t = np.flatnonzero(keep)
    x = x[keep]
    sx = float(x.std())
    x = x / sx
    e = np.sqrt(1 - white) * x + np.sqrt(white) * rng.standard_normal(t.size)
    y = e + 0.6 * np.sin(2 * np.pi * t / 365.25) + trend_sd * (t - t.mean()) / (t.max() - t.min())
    return t, y, sx


# ---------------------------------------------------------------- monthly versions
def months_of(t):
    d = ORIGIN + pd.to_timedelta(t, unit="D")
    return (d.year * 12 + d.month - 1).to_numpy(), d.day.to_numpy()


def l1_days(t, rand_seed=None):
    """L1: per calendar month the 15th, else the nearest day with data within 7 days (earlier on a tie);
    with rand_seed, a uniformly drawn day with data in each month instead."""
    mon, dom = months_of(t)
    rng = None if rand_seed is None else np.random.default_rng(rand_seed)
    out = []
    for m in np.unique(mon):
        idx = np.flatnonzero(mon == m)
        if rng is not None:
            out.append(int(t[idx[rng.integers(idx.size)]]))
            continue
        dist = np.abs(dom[idx] - 15)
        ok = dist <= 7
        if not ok.any():
            continue
        cand = idx[ok]
        dd = dist[ok]
        best = cand[dd == dd.min()]
        out.append(int(t[best.min()]))                             # the earlier day on a tie
    return np.array(out, dtype=np.int64)


def l2_support(t):
    """L2: calendar months with data on at least 15 days; the days of each."""
    mon, _ = months_of(t)
    return [t[mon == m].astype(np.int64) for m in np.unique(mon) if np.sum(mon == m) >= 15]


def design(days):
    days = np.asarray(days, float)
    return np.column_stack([np.ones(days.size), harmonics(days, 2)])


# ---------------------------------------------------------------- oracle
def oracle_sd(cov, X):
    """True SD of the GLS trend estimate (last column of X) under covariance cov."""
    Ci = np.linalg.solve(cov, X)
    return float(np.sqrt(np.linalg.inv(X.T @ Ci)[-1, -1]))


def point_cov(acf, sx, white, days):
    lags = np.abs(days[:, None] - days[None, :])
    return (1 - white) * acf[lags] / sx ** 2 + white * np.eye(days.size)


def mean_cov(acf, sx, white, sup):
    n = np.array([d.size for d in sup], float)
    S = BlockSums(sup).sums(acf)
    return (1 - white) * S / np.outer(n, n) / sx ** 2 + np.diag(white / n)


# ---------------------------------------------------------------- tests
def test_point(t, y, days, seed):
    pos = np.searchsorted(t, days)
    tt = days.astype(float)
    X0 = design(tt)
    x1 = trend_column(tt)
    r = fw.signal_test(tt, y[pos], X0, x1, B=B, rng=seed)
    return r, np.column_stack([X0, x1])


def test_means(t, y, sup, seed):
    pos = [np.searchsorted(t, d) for d in sup]
    ym = np.array([y[p].mean() for p in pos])
    allday = np.unique(np.concatenate(sup)).astype(float)
    c = allday.mean()
    X0 = np.array([design(d).mean(axis=0) for d in sup])
    x1 = np.array([((d - c) / 365.25).mean() for d in sup])
    tm = np.array([d.mean() for d in sup])
    eng = fw.FractalEngine(tm, ym, X0, x1[:, None], support=sup, support_X0=design(allday))
    r = fw.signal_test(tm, ym, X0, x1, B=B, rng=seed, engine=eng)
    return r, np.column_stack([X0, x1])


def summary(prefix, r, osd, n):
    lo, hi = r.ci95
    return {f"{prefix}_p": r.p_boot, f"{prefix}_est": r.estimate, f"{prefix}_beta": r.fit_h1.beta,
            f"{prefix}_width": hi - lo, f"{prefix}_owidth": 2 * 1.96 * osd, f"{prefix}_n": n}


def versions(kind, par, white, seed, years, trend_sd, random_day=True):
    t, y, sx = gen(kind, par, white, seed, years, trend_sd)
    acf = true_acf(kind, par)
    out = {}
    d1 = l1_days(t)
    r, X = test_point(t, y, d1, seed)
    out.update(summary("L1", r, oracle_sd(point_cov(acf, sx, white, d1), X), d1.size))
    if random_day:
        dr = l1_days(t, [seed, 1])
        r, X = test_point(t, y, dr, seed)
        out.update(summary("L1r", r, oracle_sd(point_cov(acf, sx, white, dr), X), dr.size))
    sup = l2_support(t)
    r, X = test_means(t, y, sup, seed)
    out.update(summary("L2", r, oracle_sd(mean_cov(acf, sx, white, sup), X), len(sup)))
    return t, y, out


# ---------------------------------------------------------------- block fit
def stretches(t, max_gap=3):
    br = np.flatnonzero(np.diff(t) > max_gap + 1)
    lo = np.concatenate([[0], br + 1])
    hi = np.concatenate([br, [t.size - 1]])
    return [(a, b) for a, b in zip(lo, hi)]


def block_periodogram(t, y, L):
    """Average over 50%-overlapping L-day blocks (gap-free stretches, gaps <= 3 d interpolated) of the periodogram of
    the differenced, detrended, Hann-tapered block, divided by 4 sin^2(pi f). Returns f, P, number of blocks."""
    acc, nblk = None, 0
    n = L - 1
    h = np.hanning(n)
    f = np.fft.rfftfreq(n, d=1.0)
    for a, b in stretches(t):
        tt = np.arange(t[a], t[b] + 1)
        yy = np.interp(tt, t[a:b + 1], y[a:b + 1])
        for s in range(0, tt.size - L + 1, L // 2):
            d = np.diff(yy[s:s + L])
            k = np.arange(n)
            d = d - np.polyval(np.polyfit(k, d, 1), k)
            P = np.abs(np.fft.rfft(d * h)) ** 2 / np.sum(h ** 2)
            acc = P if acc is None else acc + P
            nblk += 1
    if nblk == 0:
        return f, None, 0
    P = acc / nblk
    with np.errstate(divide="ignore"):
        P = P / (4 * np.sin(np.pi * f) ** 2)
    return f, P, nblk


def bpl_shape(f, b_be, b_hi, brk):
    return np.where(f >= 1.0 / brk, f ** -b_hi, (1.0 / brk) ** -b_hi * (f * brk) ** -b_be)


def whittle_fit(f, P, pmax):
    sel = (f >= 1.0 / pmax - 1e-12) & (f <= 0.5)
    f, P = f[sel], P[sel]
    fmax = f.max()

    def nll(p):
        b_be, b_hi, lbrk, u = p
        g = bpl_shape(f, b_be, b_hi, np.exp(lbrk))
        h = g + np.exp(u) * fmax ** -b_hi                          # white level relative to the shape at fmax
        a = np.mean(P / h)                                          # a profiled out
        return float(np.sum(np.log(a * h)) + f.size)

    lb, ub = np.log(3.0), np.log(60.0)
    bounds = [(0.0, 3.0), (0.5, 4.0), (lb, ub), (-12.0, 5.0)]
    best = None
    for b_be in (0.0, 0.75, 1.5, 2.25, 3.0):
        for b_hi in (0.5, 1.25, 2.0, 2.75, 3.5):
            for lbrk in np.linspace(lb, ub, 5):
                for u in (-12.0, -4.0, -2.0, 0.0, 2.0):
                    v = nll((b_be, b_hi, lbrk, u))
                    if best is None or v < best[0]:
                        best = (v, (b_be, b_hi, lbrk, u))
    res = minimize(nll, best[1], method="L-BFGS-B", bounds=bounds)
    b_be, b_hi, lbrk, u = res.x
    return float(b_be), float(b_hi), float(np.exp(lbrk))


def block_fit(t, y, L):
    f, P, nblk = block_periodogram(t, y, L)
    if nblk == 0:
        return dict(b_be=np.nan, b_hi=np.nan, brk=np.nan, nblk=0)
    b_be, b_hi, brk = whittle_fit(f, P, min(60.0, L / 3.0))
    return dict(b_be=b_be, b_hi=b_hi, brk=brk, nblk=nblk)


# ---------------------------------------------------------------- tasks
def null_task(args):
    noise, years, i, T = args
    kind, par, white = NOISES[noise]
    seed = zlib.crc32(f"longrec|{noise}|{years}|{i}|{T}".encode())
    _, _, out = versions(kind, par, white, seed, years, float(T))
    return dict(key="|".join(map(str, args)), noise=noise, years=years, i=i, trend=T, seed=seed, b_lo=b_lo_of(kind, par), **out)


def grid_task(args):
    b_lo, b_hi, brk, white, i = args
    seed = zlib.crc32(f"longgrid|{b_lo}|{b_hi}|{brk}|{white}|{i}".encode())
    if b_hi is None:
        kind, par = "pl", (b_lo,)
    else:
        kind, par = "bpl", (b_lo, b_hi, float(brk))
    t, y, out = versions(kind, par, white, seed, 10, 0.0, random_day=False)
    row = dict(key="|".join(map(str, args)), b_lo=b_lo, b_hi=b_hi, brk=brk, white=white, i=i, seed=seed, **out)
    for L in (180, 90, 360):
        for k, v in block_fit(t, y, L).items():
            row[f"blk{L}_{k}"] = v
    return row


def null_jobs():
    jobs = [(n, y, i, "0.0") for y in LENGTHS for n in NOISES for i in range(NULL_N)]
    jobs += [(n, 15, i, "1.0") for n in POWER_NOISES for i in range(POWER_N)]
    return jobs


def grid_jobs():
    jobs = [(bl, bh, br, w, i) for bl in GRID_BLO for bh in GRID_BHI for br in GRID_BRK for w in GRID_WHITE
            for i in range(GRID_N)]
    jobs += [(s, None, None, w, i) for s in GRID_SINGLE for w in GRID_WHITE for i in range(GRID_N)]
    return jobs


def run(mode, out_csv, nwork=4, limit=None):
    task, jobs = (null_task, null_jobs()) if mode == "null" else (grid_task, grid_jobs())
    rows = pd.read_csv(out_csv).to_dict("records") if os.path.exists(out_csv) else []
    done = {r["key"] for r in rows}
    todo = [j for j in jobs if "|".join(map(str, j)) not in done]
    if limit:
        todo = todo[:limit]
    print(f"{len(todo)} of {len(jobs)} records to run", flush=True)
    with ProcessPoolExecutor(nwork) as ex:
        for k, r in enumerate(ex.map(task, todo, chunksize=4)):
            rows.append(r)
            if (k + 1) % 200 == 0 or k + 1 == len(todo):
                pd.DataFrame(rows).to_csv(out_csv + ".tmp", index=False)
                os.replace(out_csv + ".tmp", out_csv)
                print(f"{k + 1} done", flush=True)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode in ("null", "grid"):
        run(mode, sys.argv[2], int(os.environ.get("NWORK", "4")),
            int(sys.argv[3]) if len(sys.argv) > 3 else None)
    else:
        raise SystemExit("report mode: see long_record_report.py")
