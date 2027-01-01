"""Did this river change more at a known date than comparison rivers? Protocol: COMPARISON_RIVERS_PROTOCOL.md (written
before this code). Part A (simulation), and the functions shared with part B (../usgs/comparison_rivers_real.py).

Usage:  python comparison_rivers.py run [workers]   -> comparison_rivers_rows.csv.gz (one row per river)
        python comparison_rivers.py report          -> stdout
Set CACHE_DIR=DIR to make a run resumable. SMOKE=1 runs 2 datasets per cell on other seeds (suffix _smoke).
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
from fgta_wq.design import harmonics, trend_column

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from flow_timescales import NOISES, YEARS, noise  # noqa: E402  (noise shapes and sizes, record length)
from sen_slope import SD_E  # noqa: E402

ALPHA = 0.05                  # level of every test (protocol)
FAMILY_ALPHA = 0.05           # split over the N cells, and over the strata of part B (protocol)
B = 199
K_MAIN, K_SMALL = 19, 9       # comparison rivers (protocol)
DATE_RANGE = (0.35, 0.65)     # t0, as a share of the record (protocol)
FALLS = (0.10, 0.20, 0.30, 0.50)
FALL_SCORED = 0.30
LOOK_BACK_YEARS = 3           # X3: river 0 is the one that looked worst over these years before t0
N_ALSO_IMPROVED = 3           # X4: comparison rivers that also fell by FALL_SCORED
START = 11 * 365
N_DATA = 400
SMOKE = os.environ.get("SMOKE") == "1"
CACHE_DIR = Path(os.environ["CACHE_DIR"]) if os.environ.get("CACHE_DIR") else None
SFX = "_smoke" if SMOKE else ""
MIXED = (0.4, 1.6)            # range of the comparison rivers' beta in N7 and N8

# cell -> (comparison noise, coherence, river 0 noise, river 0 sampling step in months, river 0 noise scale, river 0
# shares the common series)
CELLS = {"N1": ("b1.0", 0.0, "b1.0", 1, 1.0, True), "N2": ("b1.0", 0.4, "b1.0", 1, 1.0, True),
         "N3": ("b0.5", 0.4, "b0.5", 1, 1.0, True), "N4": ("b1.5", 0.4, "b1.5", 1, 1.0, True),
         "N5": ("steep", 0.0, "steep", 1, 1.0, True), "N6": ("steep", 0.4, "steep", 1, 1.0, True),
         "N7": ("mixed", 0.0, "b1.5", 1, 1.0, True), "N8": ("mixed", 0.0, "b0.5", 1, 1.0, True),
         "N9": ("b1.0", 0.4, "b1.0", 3, 1.0, True), "N10": ("b1.0", 0.4, "b1.0", 1, 2.0, True),
         "X1": ("b1.0", 0.0, "steep", 1, 1.0, True), "X2": ("b1.0", 0.6, "b1.0", 1, 1.0, False)}
N_CELLS = [c for c in CELLS if c.startswith("N")]


def _seed(*parts):
    return zlib.crc32((("smoke " if SMOKE else "") + "comparison rivers " + " ".join(str(p) for p in parts)).encode())


# ------------------------------------------------------------------ the method
def compare(b, s):
    """(T, b_0 - c, its SE, phi) for river 0 (first entry) against the others. Works on stacked rows (..., K + 1)."""
    b, s = np.asarray(b, float), np.asarray(s, float)
    w = 1.0 / s[..., 1:] ** 2
    W = w.sum(-1)
    c = (w * b[..., 1:]).sum(-1) / W
    phi = (w * (b[..., 1:] - c[..., None]) ** 2).sum(-1) / (w.shape[-1] - 1)
    d, se = b[..., 0] - c, np.sqrt(phi * (s[..., 0] ** 2 + 1.0 / W))
    return d / se, d, se, phi


def p_t(b, s):
    """T-t: two-sided p-value of T on Student's t with K - 1 df."""
    return 2.0 * stats.t.sf(np.abs(compare(b, s)[0]), np.shape(b)[-1] - 2)


def p_perm(b, s):
    """T-perm: share of the K + 1 rivers, each in the role of river 0 in turn, whose |T| is at least river 0's."""
    b, s = np.asarray(b, float), np.asarray(s, float)
    n = b.shape[-1]
    T = np.stack([np.abs(compare(b[..., o], s[..., o])[0]) for o in
                  ([j] + [k for k in range(n) if k != j] for j in range(n))], -1)
    return (T >= T[..., :1] * (1 - 1e-12)).mean(-1)


def step_change(t, y, X0, t0, rng, B_test=B):
    """One river's row: b and its bootstrap SD, the stated SE, beta, and the package's own p-value with each fall added
    (adding a step moves b by exactly that step and changes nothing else)."""
    r = fw.signal_test(t, y, X0, fw.step_column(t, t0), B=B_test, rng=rng)
    out = dict(n=int(t.size), b=r.estimate, s=float(np.std(r.t_null * r.se_null, ddof=1)), se=r.se,
               beta=float(r.fit_h1.beta))
    for f in (0.0,) + FALLS:
        tt = abs((r.estimate + np.log10(1 - f)) / r.se)
        out[f"p{round(100 * f)}"] = float((1 + np.sum(np.abs(r.t_null) >= tt)) / (r.B + 1))
    return out


# ------------------------------------------------------------------ simulation
def dataset(cell, i):
    """[(t, y)] of river 0 and its K_MAIN comparisons, and t0."""
    comp, rho, own, step, scale, shares = CELLS[cell]
    rng = np.random.default_rng(_seed(cell, i))
    nd = int(round(YEARS * 365.25))
    common = noise(*NOISES[comp], nd, rng) if rho else 0.0
    out = []
    for j in range(K_MAIN + 1):
        shape = own if j == 0 else comp
        kind, par = ("pl", rng.uniform(*MIXED)) if shape == "mixed" else NOISES[shape]
        r = rho if (j > 0 or shares) else 0.0
        e = np.sqrt(r) * common + np.sqrt(1 - r) * noise(kind, par, nd, rng)
        mid = np.arange(YEARS * 12) * 30.4375 + 14
        pos = np.unique(np.clip(np.rint(mid + rng.integers(-5, 6, mid.size)).astype(int), 0, nd - 1))
        if j == 0:
            pos = pos[::step]
        t = (pos + START).astype(float)
        ang = 2 * np.pi * t / 365.25
        y = e[pos] + SD_E * rng.standard_normal(t.size)
        y = 0.10 * np.cos(ang) + 0.08 * np.sin(ang) + (scale if j == 0 else 1.0) * y
        out.append((t, y))
    return out, START + nd * rng.uniform(*DATE_RANGE)


def design(t):
    return np.column_stack([np.ones(t.size), trend_column(t), harmonics(t, 2)])


def trial(job):
    cell, i = job
    f = CACHE_DIR / cell / f"{i}.json" if CACHE_DIR else None
    if f and f.exists():
        return json.loads(f.read_text())
    rivers, t0 = dataset(cell, i)
    rows = []
    for j, (t, y) in enumerate(rivers):
        before = (t < t0) & (t >= t0 - LOOK_BACK_YEARS * 365.25)
        r = step_change(t, y, design(t), t0, _seed("test", cell, i, j))
        r["excess"] = float(y[before].mean() - y[t < t0 - LOOK_BACK_YEARS * 365.25].mean())
        rows.append(dict(cell=cell, i=i, river=j, **r))
    if f:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(rows))
    return rows


def run(workers):
    jobs = [(c, i) for i in range(2 if SMOKE else N_DATA) for c in CELLS]
    with ProcessPoolExecutor(workers) as ex:
        rows = [r for x in ex.map(trial, jobs, chunksize=1) for r in x]
    save(pd.DataFrame(rows), HERE / f"comparison_rivers_rows{SFX}.csv.gz")


def save(df, path):
    df.to_csv(path, index=False, float_format="%.7g", compression=dict(method="gzip", mtime=0))


def read(path):
    return pd.read_csv(path, keep_default_na=False, na_values=["", "nan", "NaN"])


# ------------------------------------------------------------------ scoring
def too_high(x, n, k):
    """One-sided exact binomial test: is the rate above ALPHA, at FAMILY_ALPHA / k?"""
    return stats.binomtest(int(x), int(n), ALPHA, alternative="greater").pvalue < FAMILY_ALPHA / k


def wide(d, col, index="i"):
    return d.pivot(index=index, columns="river", values=col).to_numpy(float)


def fall(b, f):
    """River 0's change with a fall of share f added."""
    b = b.copy()
    b[..., 0] += np.log10(1 - f)
    return b


def report(df):
    nN = len(N_CELLS)
    L = ["A dated change against comparison rivers (COMPARISON_RIVERS_PROTOCOL.md), part A: simulation",
         f"B = {B}; share of datasets with p <= {ALPHA} and no change at t0. An N cell fails if above {ALPHA:.0%} by a "
         f"one-sided exact binomial at {FAMILY_ALPHA}/{nN}", "",
         f"{'cell':5s}{'n':>5s}{f'T-t K={K_MAIN}':>14s}{f'T-t K={K_SMALL}':>14s}{f'T-perm K={K_MAIN}':>15s}"
         f"{'package':>14s}   median phi"]
    D = {c: {k: wide(df[df.cell == c], k) for k in ("b", "s", "p0", "excess")} for c in CELLS}

    def cellrow(name, b, s, pk, scored):
        ps = [p_t(b, s), p_t(b[:, :K_SMALL + 1], s[:, :K_SMALL + 1]), p_perm(b, s), pk]
        txt = []
        for p, w in zip(ps, (14, 14, 15, 14)):
            x = int(np.sum(p <= ALPHA))
            txt.append(f"{f'{100 * x / p.size:.1f}%' + (' FAIL' if scored and too_high(x, p.size, nN) else ''):>{w}s}")
        return f"{name:5s}{len(b):5d}" + "".join(txt) + f"   {np.median(compare(b, s)[3]):.2f}"
    for c in CELLS:
        L.append(cellrow(c, D[c]["b"], D[c]["s"], D[c]["p0"][:, 0], c in N_CELLS))
    d = D["N2"]
    o = np.array([[j] + [k for k in range(K_MAIN + 1) if k != j] for j in d["excess"].argmax(1)])
    b3, s3, p3 = (np.take_along_axis(d[k], o, 1) for k in ("b", "s", "p0"))
    L.append(cellrow("X3", b3, s3, p3[:, 0], False) + f"   (river 0 chosen as worst before t0; mean change "
             f"{100 * (10 ** b3[:, 0].mean() - 1):+.0f}%)")
    L += ["", "Found, with a fall added at river 0 (share of datasets with p <= " + f"{ALPHA}; raw):",
          f"{'cell':5s}" + "".join(f"{f'{f:.0%}: T-t':>12s}{'T-perm':>8s}{'package':>9s}" for f in FALLS)]
    for c in N_CELLS:
        b, s = D[c]["b"], D[c]["s"]
        row = f"{c:5s}"
        for f in FALLS:
            pk = wide(df[df.cell == c], f"p{round(100 * f)}")[:, 0]
            row += f"{100 * np.mean(p_t(fall(b, f), s) <= ALPHA):11.1f}%{100 * np.mean(p_perm(fall(b, f), s) <= ALPHA):7.1f}%" \
                   f"{100 * np.mean(pk <= ALPHA):8.1f}%"
        L.append(row)
    b, s = D["N2"]["b"].copy(), D["N2"]["s"]
    b[:, 1:1 + N_ALSO_IMPROVED] += np.log10(1 - FALL_SCORED)
    L.append("X4   " + "".join(f"{100 * np.mean(p_t(fall(b, f), s) <= ALPHA):11.1f}%"
                               f"{100 * np.mean(p_perm(fall(b, f), s) <= ALPHA):7.1f}%{'':9s}" for f in FALLS)
             + f"  ({N_ALSO_IMPROVED} comparison rivers also fell by {FALL_SCORED:.0%}; N2 datasets)")
    return "\n".join(L)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
    else:
        print(report(read(HERE / f"comparison_rivers_rows{SFX}.csv.gz")))
