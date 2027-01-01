"""Does the Southern Oscillation Index belong in the trend model? (validation/nz/CLIMATE_INDEX_PROTOCOL.md)

Usage (INDEX: a folder with soi_3dp.dat of the Climatic Research Unit and tpi.timeseries.ersstv5.data of NOAA PSL)
    python climate_index.py sim     CACHE INDEX OUT [workers]     part 1, simulation (FGTA_SITES=lawa)
    python climate_index.py placebo CACHE INDEX OUT [workers]     part 2 (FGTA_SITES=lawa: set A; nz: set B)
    python climate_index.py link    CACHE INDEX OUT [workers]     part 3 (FGTA_SITES=lawa: set A; nz: set B)
    python climate_index.py precise CACHE INDEX OUT [workers]     part 4, U1 (FGTA_SITES=lawa: set A; nz: set B)
    python climate_index.py decades CSVDIR INDEX OUT [workers]    part 4, U2 (set C)
    python climate_index.py recent  CSVDIR INDEX OUT [workers]    set C, July 2015 on: confidence with and without the SOI
Each writes one row table to OUT; climate_index_score.py scores them.
"""
from __future__ import annotations

import hashlib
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

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "usgs")]
import fgta_wq as fw  # noqa: E402
from fgta_wq.covariance import cov_matrix, lag_matrix  # noqa: E402
from fgta_wq.design import harmonics, trend_column  # noqa: E402

SOI_SHA = "0a452042abc6e3ab9e380c3ca021eedfd2b0337f1cf28ea029c564b4f2143897"
YEAR = 365.25
SMOOTH_DAYS = 90.0                                   # the package's short storage memory
SHIFTS = tuple(range(3, 136))                        # whole years back
DESIGNS = {"raw": "raw", "flow": "flow_drift", "sponge": "sponge_drift"}      # here -> trend_designs.py
START = float(np.datetime64("2004-01-01").astype(int))
MIN_N = 100                                          # sample days a record must keep (the package rule)
B_LEVEL, B_MDT, N_SIM, MIN_SIM = 199, 499, 1000, 60
ALPHA, POWER = 0.05, 0.80
LATE_DAYS = 182.0                                    # cell C8
SEASON = (6, 11)                                     # cell C9, months
LATE_WINDOW = ("2015-07-01", "2025-07-01")
# cell: (window, beta, R2, how the SOI acts)
CELLS = {"C1": ("long", 0.5, 0.0, "same"), "C2": ("long", 0.8, 0.0, "same"), "C3": ("long", 1.2, 0.0, "same"),
         "C4": ("late", 0.8, 0.0, "same"), "C5": ("long", 0.8, 0.10, "same"), "C6": ("late", 0.8, 0.10, "same"),
         "C7": ("late", 0.8, 0.20, "same"), "C8": ("late", 0.8, 0.20, "late"), "C9": ("late", 0.8, 0.20, "season")}


def day(s):
    return float(np.datetime64(s).astype(int))


def seed(*a):
    return zlib.crc32(("climate index " + " ".join(map(str, a))).encode())


# ---------------------------------------------------------------- indices
def read_monthly(path: Path, skip_header=False):
    d, v = [], []
    for ln in path.read_text().splitlines():
        p = ln.split()
        if len(p) >= 13 and p[0].isdigit():
            for m, x in enumerate(p[1:13]):
                if float(x) > -90:
                    d.append(day(f"{p[0]}-{m + 1:02d}-15"))
                    v.append(float(x))
    return np.array(d), np.array(v)


def indices(folder: Path):
    f = folder / "soi_3dp.dat"
    if hashlib.sha256(f.read_bytes()).hexdigest() != SOI_SHA:
        raise SystemExit("soi_3dp.dat is not the file frozen for the study")
    return read_monthly(f), read_monthly(folder / "tpi.timeseries.ersstv5.data")


def column(ix, t, shift=0, smooth=SMOOTH_DAYS, lag=0.0):
    """The index at the sample dates, moved back by `shift` whole years: what the record would have met then."""
    return fw.driver_column(ix[0] + round(shift * YEAR), ix[1], t, lag_days=lag, smooth_days=smooth)


# ---------------------------------------------------------------- GLS with the noise model of a fit without any index
class Whitened:
    """REML noise model of y on X (which holds no index); GLS for extra columns under that fixed noise model."""

    def __init__(self, t, y, X):
        eng = fw.FractalEngine(t, y, X, None)
        f = eng.fit(False)
        b, sc = eng.betas[f.bi], eng.sc[f.bi]
        V = cov_matrix(b, lag_matrix(t), eng.M) / sc + (f.eta + 1e-9) * np.eye(t.size)
        self.L = np.linalg.cholesky(V)
        self.s2, self.beta, self.nug = f.sigma2, f.beta, f.nugget_fraction
        self.y, self.X = self._w(y), self._w(X)
        self.Q, _ = np.linalg.qr(self.X)

    def _w(self, a):
        return np.linalg.solve(self.L, a)

    def tstats(self, Z):
        """GLS t of each column of Z, each added alone."""
        z = self._w(Z)
        z = z - self.Q @ (self.Q.T @ z)
        return (z.T @ self.y) / np.sqrt((z ** 2).sum(axis=0) * self.s2)

    def coef(self, j, Z=None):
        """GLS coefficient of column j of X, without an index (Z None) or with each column of Z added alone."""
        if Z is None:
            return float(np.linalg.lstsq(self.X, self.y, rcond=None)[0][j])
        z = self._w(Z)
        return np.array([np.linalg.lstsq(np.column_stack([self.X, z[:, [k]]]), self.y, rcond=None)[0][j]
                         for k in range(z.shape[1])])


# ---------------------------------------------------------------- sets A and B
def jobs():
    import trend_designs as td
    import usgs_data as ud
    return [(w, q, lab, sp) for w, q, lab in ud.SITES for sp in ud.SPECIES if not ud.left_out(lab, sp, "placebo")], td


def record(w, q, lab, sp, cache):
    import trend_designs as td
    d = td.load(w, q, sp, cache)
    if d is None:
        return None
    t, y, X, _ = d
    k = t >= START
    if k.sum() < MIN_N:
        return None
    return t[k], y[k], {nm: X[c][k] for nm, c in DESIGNS.items()}


def with_trend(X, t):
    return np.column_stack([X, trend_column(t)])


def link_one(a):
    (w, q, lab, sp), cache, folder = a
    r = record(w, q, lab, sp, cache)
    if r is None:
        return []
    t, y, X = r
    soi, tpi = indices(folder)
    Z = np.column_stack([column(soi, t)] + [column(soi, t, s) for s in SHIFTS])
    alt = np.column_stack([column(soi, t, smooth=None), column(tpi, t)])
    out = []
    for nm in DESIGNS:
        m = Whitened(t, y, with_trend(X[nm], t))
        tt, ta = m.tstats(Z), m.tstats(alt)
        out.append(dict(site=lab, species=sp, design=nm, n=t.size, beta=m.beta, nugget=m.nug, t_soi=tt[0],
                        t_unsmoothed=ta[0], t_tpi=ta[1], **{f"s{s}": v for s, v in zip(SHIFTS, tt[1:])}))
    return out


def placebo_one(a):
    import placebo_calibration as pc
    (w, q, lab, sp), cache, folder = a
    r = record(w, q, lab, sp, cache)
    if r is None:
        return []
    t, y, X = r
    s = column(indices(folder)[0], t)
    rng = np.random.default_rng(zlib.crc32(f"placebo{lab}{sp}".encode()))      # the placebos of trend_designs.py
    pls = [(b, k, pc.placebo(b, t, rng)) for b in pc.PLACEBO_BETAS for k in range(4)]
    out = []
    for nm in DESIGNS:
        X0 = np.column_stack([with_trend(X[nm], t), s])
        base = fw.FractalEngine(t, y, X0, pls[0][2][:, None])
        rng = np.random.default_rng(seed("placebo", lab, sp, nm))
        for b, k, x1 in pls:
            p = fw.signal_test(t, y, X0, x1, B=B_LEVEL, rng=rng, engine=base.with_signal(x1[:, None])).p_boot
            out.append(dict(site=lab, species=sp, design=nm, placebo_beta=b, draw=k, p_boot=p))
    return out


def precise_one(a):
    (w, q, lab, sp), cache, folder = a
    r = record(w, q, lab, sp, cache)
    if r is None:
        return []
    t, y, X = r
    soi, tpi = indices(folder)
    col = {"none": None, "soi": column(soi, t), "unsmoothed": column(soi, t, smooth=None), "tpi": column(tpi, t)}
    out = []
    for nm in DESIGNS:
        row = dict(site=lab, species=sp, design=nm, n=t.size)
        for c, z in col.items():
            X0 = X[nm] if z is None else np.column_stack([X[nm], z])
            r = fw.signal_test(t, y, X0, trend_column(t), B=B_MDT, rng=seed("precise", lab, sp, nm))
            row.update({f"est_{c}": r.estimate, f"se_{c}": r.se, f"p_{c}": r.p_boot, f"C_{c}": r.p_direction,
                        f"mdt_{c}": r.mdt(POWER, ALPHA), f"beta_{c}": r.fit_h1.beta,
                        f"nugget_{c}": r.fit_h1.nugget_fraction})
        X1 = np.column_stack([X[nm], trend_column(t), col["soi"]])
        f = fw.FractalEngine(t, y, X1[:, :-1], X1[:, -1:]).fit(True)
        row.update(gamma=float(f.theta[0]), gamma_se=float(np.sqrt(f.cov_theta[0, 0])))
        out.append(row)
    return out


# ---------------------------------------------------------------- part 1
def in_window(C, H):
    """Mean variance, over the sample dates, that a covariance C keeps once the columns of H are removed."""
    Q, _ = np.linalg.qr(H)
    R = np.eye(len(C)) - Q @ Q.T
    return float(np.trace(R @ C @ R) / (len(C) - H.shape[1]))


def templates(cache):
    """(dates, nugget fraction) of every set A record."""
    js, _ = jobs()
    return [(j, cache) for j in js]


def template_one(a):
    j, cache = a
    r = record(*j, cache)
    if r is None:
        return None
    t, y, X = r
    return j[2], j[3], t, Whitened(t, y, with_trend(X["raw"], t)).nug


def sim_one(a):
    cell, i, T, folder = a
    window, beta, r2, how = CELLS[cell]
    rng = np.random.default_rng(seed("sim", cell, i))
    soi, _ = indices(folder)
    for _ in range(1000):
        lab, sp, t, nug = T[rng.integers(len(T))]
        if window == "long":
            break
        a0, b0 = day(LATE_WINDOW[0]), day(LATE_WINDOW[1])
        back = int(np.ceil((b0 - t.max()) / YEAR))            # whole years until the record's own dates fill the window
        u = t + round(back * YEAR)
        t = u[(u >= a0) & (u < b0)]
        if t.size >= MIN_SIM:
            break
    H = np.column_stack([np.ones(t.size), harmonics(t, 2)])
    K = cov_matrix(beta, lag_matrix(t), fw.FractalEngine(t, np.zeros(t.size) + rng.standard_normal(t.size), H, None).M)
    vf = in_window(K, H)
    nug = min(max(nug, 0.0), 0.95)
    y = np.linalg.cholesky(K / vf + 1e-9 * np.eye(t.size)) @ rng.standard_normal(t.size)
    y = y + np.sqrt(nug / (1 - nug)) * rng.standard_normal(t.size)
    s = column(soi, t)
    if r2:
        act = column(soi, t, lag=LATE_DAYS) if how == "late" else s.copy()
        if how == "season":
            mon = t.astype("datetime64[D]").astype("datetime64[M]").astype(int) % 12 + 1
            act = act * ((mon >= SEASON[0]) & (mon <= SEASON[1]))
        vs = in_window(np.outer(act, act), H)
        y = y + rng.choice([-1.0, 1.0]) * np.sqrt(r2 / (1 - r2) / vs) * act
    tr = trend_column(t)
    p = {}
    for nm, X0 in (("with", np.column_stack([H, s])), ("without", H)):
        p[nm] = fw.signal_test(t, y, X0, tr, B=B_LEVEL, rng=seed("sim boot", cell, i)).p_boot
    return dict(cell=cell, i=i, record=f"{lab}_{sp}", n=t.size, p_with=p["with"], p_without=p["without"])


# ---------------------------------------------------------------- set C
def decades_one(a):
    import trend_continuation as tc
    import trend_continuation_stage2 as s2
    f, folder = a
    f = Path(f)
    d = tc.nz_raw(f)
    ms = [None if d is None else tc.monthly(d, *tc.NZ_WINDOWS[w]) for w in (1, 2)]
    if any(m is None or len(m) < s2.MIN_FRESH for m in ms):
        return []
    site, suffix = f.stem.split("__")
    row = dict(record=f.stem, site=site, indicator=tc.INDICATORS[suffix],
               set="C1" if min(len(m) for m in ms) >= tc.MIN_MONTHS else "C2")
    soi, _ = indices(folder)
    for w, m in zip((1, 2), ms):
        t, y, _ = s2.arrays(m, True)
        X = np.column_stack([np.ones(t.size), harmonics(t, 2), trend_column(t)])
        Z = np.column_stack([column(soi, t)] + [column(soi, t, s) for s in SHIFTS])
        g = Whitened(t, y, X)
        b = g.coef(X.shape[1] - 1, Z)
        f1 = fw.FractalEngine(t, y, np.column_stack([X[:, :-1], Z[:, 0]]), X[:, -1:]).fit(True)
        row.update({f"n{w}": t.size, f"none{w}": g.coef(X.shape[1] - 1), f"soi{w}": b[0], f"t_soi{w}": g.tstats(Z[:, :1])[0],
                    f"refit{w}": float(f1.theta[0]), **{f"s{s}_{w}": v for s, v in zip(SHIFTS, b[1:])}})
    return [row]


def recent_one(a):
    """Window 2 of set C: the package's trend test as measured, with and without the SOI (reported only)."""
    import trend_continuation as tc
    import trend_continuation_stage2 as s2
    f, folder = a
    f = Path(f)
    d = tc.nz_raw(f)
    ms = [None if d is None else tc.monthly(d, *tc.NZ_WINDOWS[w]) for w in (1, 2)]
    if any(m is None or len(m) < s2.MIN_FRESH for m in ms):
        return []
    t, y, _ = s2.arrays(ms[1], True)
    X = np.column_stack([np.ones(t.size), harmonics(t, 2)])
    row = dict(record=f.stem, n=t.size)
    for c, X0 in (("none", X), ("soi", np.column_stack([X, column(indices(folder)[0], t)]))):
        r = fw.signal_test(t, y, X0, trend_column(t), B=B_MDT, rng=seed("recent", f.stem))
        row.update({f"est_{c}": r.estimate, f"se_{c}": r.se, f"p_{c}": r.p_boot, f"C_{c}": r.p_direction})
    return [row]


# ---------------------------------------------------------------- main
def run(fn, work, workers, chunk=2):
    rows = []
    with ProcessPoolExecutor(workers) as ex:
        for n, r in enumerate(ex.map(fn, work, chunksize=chunk), 1):
            rows += r if isinstance(r, list) else [r]
            if n % 100 == 0:
                print(n, "of", len(work), flush=True)
    return rows


def main():
    stage, src, folder, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
    workers = int(sys.argv[5]) if len(sys.argv) > 5 else 4
    out.mkdir(parents=True, exist_ok=True)
    limit = int(os.environ.get("CLIMATE_LIMIT", "0")) or None           # a few records, for a trial run of the code
    which = {"lawa": "A", "nz": "B"}.get(os.environ.get("FGTA_SITES", ""), "")
    if stage == "sim":
        with ProcessPoolExecutor(workers) as ex:
            T = [x for x in ex.map(template_one, templates(src), chunksize=4) if x is not None]
        print(len(T), "templates", flush=True)
        rows = run(sim_one, [(c, i, T, folder) for c in CELLS for i in range(limit or N_SIM)], workers, 10)
        name = "sim"
    elif stage in ("decades", "recent"):
        import trend_continuation_stage2 as s2
        rows = run({"decades": decades_one, "recent": recent_one}[stage], [(str(f), folder) for f in s2.nz_pairs(src)][:limit], workers, 8)
        name = stage
    else:
        fn = {"link": link_one, "placebo": placebo_one, "precise": precise_one}[stage]
        rows = run(fn, [(j, src, folder) for j in jobs()[0]][:limit], workers)
        name = f"{stage}_{which}"
    pd.DataFrame(rows).to_csv(out / f"climate_index_{name}_rows.csv.gz", index=False, float_format="%.6g")
    print("done", len(rows), flush=True)


if __name__ == "__main__":
    main()
