"""Real-data check of same-bottle controls: how much nitrate wandering do chloride, conductance and
silica (measured in the same sample) remove, and do those controls carry trends of their own?

Usage:
  python -I usgs_controls.py OUT.csv DATA_DIR [YEARS]

DATA_DIR holds Water Quality Portal Result downloads (NWIS, csv) per site: USGS-<site>.csv with
parameter codes 00631/00618 (nitrate, filtered, as N), 00940 (chloride, filtered), 00095/90095
(specific conductance, field/lab); and USGS-<site>.si_q.csv with 00955 (silica, filtered) and
00061 (instantaneous discharge). Quality-control samples are dropped. Downloaded (December 2026) as
  https://www.waterqualitydata.us/data/Result/search?siteid=USGS-<site>&pCode=00631;00618;00940;00095;90095
      &mimeType=csv&zip=no&providers=NWIS&sorted=yes        (and pCode=00955;00061 for .si_q.csv)
for sites 07373420 01646580 05586100 05465500 06934500 03612600 01578310 11447650 01491000 05420500
03303280 01434025 01357500 07022000 06805500 04193500 01463500 14211720 08313000 01638500; 12 have
enough same-day months.

Per site: same-day values of nitrate, chloride and conductance (log10); at most one sample per
calendar month (the one nearest the 15th); the YEARS-yr window (default 20) with the most such
months; at least 0.75 x 12 x YEARS months. Silica and discharge are used where they were measured
on the same day (a sub-sample, against which "alone" is refitted for a like-for-like comparison).

For each control set trend_test(log10 NO3, covariates=controls, n_boot=NB) gives the slope, the
Monte Carlo p-value and the slope SE at each beta. The fraction of trend-masking variance left by
the controls is (SE_with / SE_alone)^2 at the beta estimated without controls ("var_left_b0") and
at each fit's own beta estimate ("var_left_own"). Each control's own trend is tested the same way.
r_ann: correlation of de-seasonalised, linearly detrended calendar-year means of NO3 and control.
Sets ending in _2band enter each control twice: as measured and as its slow part (de-seasonalised
12-month running mean), so the fit can give the slow part its own gain.
"""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "src")]

import glob
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from fgta_scaling.trend_inference import trend_test

NB = 499
YR = 365.25
PREF = {"no3": (631, 618), "cl": (940,), "sc": (95, 90095), "si": (955,), "q": (61,)}


def read_wqp(path):
    d = pd.read_csv(path, low_memory=False, dtype=str)
    d = d[~d.ActivityTypeCode.fillna("").str.startswith("Quality Control")]
    d = d[d.ActivityMediaName.fillna("Water") == "Water"]
    d["pc"] = pd.to_numeric(d.USGSPCode, errors="coerce")
    d["v"] = pd.to_numeric(d.ResultMeasureValue, errors="coerce")
    d["nd"] = d.ResultDetectionConditionText.fillna("").str.contains("Not Detected|Below", regex=True)
    d["date"] = pd.to_datetime(d.ActivityStartDate, errors="coerce")
    return d[d.date.notna() & d.pc.notna()]


def daily(d, codes):
    """Daily median of the preferred parameter code; non-detects at half the smallest detect."""
    d = d[d.pc.isin(codes)].copy()
    pos = d.v[(d.v > 0) & ~d.nd]
    if pos.empty:
        return pd.Series(dtype=float)
    d["v"] = np.where(d.nd, 0.5 * pos.min(), d.v)
    d = d[d.v > 0]
    d["rank"] = d.pc.map({c: i for i, c in enumerate(codes)})
    d = d[d["rank"] == d.groupby("date")["rank"].transform("min")]
    return d.groupby("date").v.median()


def load_site(main_path, years):
    site = os.path.basename(main_path).replace(".csv", "")
    m = read_wqp(main_path)
    sq_path = main_path.replace(".csv", ".si_q.csv")
    sq = read_wqp(sq_path) if os.path.exists(sq_path) else m.iloc[:0]
    cols = {k: daily(m if k in ("no3", "cl", "sc") else sq, c) for k, c in PREF.items()}
    df = pd.DataFrame(cols)
    df = df[df[["no3", "cl", "sc"]].notna().all(axis=1)].copy()
    if df.empty:
        return site, None
    df["date"] = df.index
    df["ym"] = df.date.dt.year * 12 + df.date.dt.month
    df["off"] = (df.date.dt.day - 15).abs()
    df = df.sort_values("off").groupby("ym").first().sort_values("date")
    y0s = range(int(df.date.dt.year.min()), int(df.date.dt.year.max()) - years + 2)
    best = max(y0s, key=lambda y: ((df.date.dt.year >= y) & (df.date.dt.year < y + years)).sum(), default=None)
    if best is None:
        return site, None
    w = df[(df.date.dt.year >= best) & (df.date.dt.year < best + years)].copy()
    if len(w) < 0.75 * 12 * years:
        return site, None
    w["t"] = (w.date - w.date.iloc[0]).dt.days.astype(float)
    return site, w


def annual_r(t, y, c):
    """Correlation of de-seasonalised, linearly detrended calendar-year means."""
    w = 2 * np.pi * t / YR
    X = np.column_stack([np.ones_like(t), np.cos(w), np.sin(w), np.cos(2 * w), np.sin(2 * w)])
    ry = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    rc = c - X @ np.linalg.lstsq(X, c, rcond=None)[0]
    yr = np.floor(t / YR)
    ks = [k for k in np.unique(yr) if (yr == k).sum() >= 6]
    if len(ks) < 6:
        return np.nan
    a = np.array([[ry[yr == k].mean(), rc[yr == k].mean()] for k in ks])
    x = np.arange(len(ks), dtype=float)
    a = a - np.column_stack([np.polyval(np.polyfit(x, a[:, j], 1), x) for j in range(2)])
    return float(np.corrcoef(a.T)[0, 1])


def slow(t, c, half=YR / 2):
    """Slow part of a control: de-seasonalised 12-month running mean at each sample time."""
    w = 2 * np.pi * t / YR
    X = np.column_stack([np.ones_like(t), np.cos(w), np.sin(w), np.cos(2 * w), np.sin(2 * w)])
    r = c - X @ np.linalg.lstsq(X, c, rcond=None)[0]
    K = (np.abs(t[:, None] - t[None, :]) <= half).astype(float)
    return K @ r / K.sum(axis=1)


def fit(t, y, cov, seed):
    return trend_test(t, y, covariates=cov, n_boot=NB, random_state=np.random.default_rng(seed))


def analyse(args):
    site, w = args
    t = w.t.values
    L = {k: np.log10(w[k].values.astype(float)) for k in PREF}
    rows = []

    def block(label, mask, sets):
        tt, yy = t[mask], L["no3"][mask]
        r0 = fit(tt, yy, None, 1)
        k0 = int(np.argmin(np.abs(r0.beta_grid - r0.beta_mle)))
        base = dict(site=site, subset=label, n=int(mask.sum()), years=float((tt.max() - tt.min()) / YR),
                    start=str(w.date.values[mask][0])[:10])
        rows.append(dict(base, controls="none", beta=r0.beta_mle, beta_lo=r0.beta_set[0], beta_hi=r0.beta_set[1],
                         slope=r0.slope_per_yr, p_boot=r0.p_boot, p_boot_null=r0.p_boot_null,
                         p_decision=r0.p_decision, noise_dom=r0.diagnostics["noise_dominated"], p_plugin=r0.p_plugin,
                         se_b0=float(r0.se_by_beta[k0]), var_left_b0=1.0, var_left_own=1.0, r_ann=np.nan))
        for name, keys in sets:
            C = np.column_stack([L[k][mask] for k in keys])
            if name.endswith("_2band"):  # each control plus its slow part: separate long-timescale gain
                C = np.column_stack([C] + [slow(tt, C[:, j]) for j in range(C.shape[1])])
            r = fit(tt, yy, C, 2)
            k1 = int(np.argmin(np.abs(r.beta_grid - r.beta_mle)))
            rows.append(dict(base, controls=name, beta=r.beta_mle, beta_lo=r.beta_set[0], beta_hi=r.beta_set[1],
                             slope=r.slope_per_yr, p_boot=r.p_boot, p_boot_null=r.p_boot_null,
                             p_decision=r.p_decision, noise_dom=r.diagnostics["noise_dominated"], p_plugin=r.p_plugin,
                             se_b0=float(r.se_by_beta[k0]),
                             var_left_b0=float((r.se_by_beta[k0] / r0.se_by_beta[k0]) ** 2),
                             var_left_own=float((r.se_by_beta[k1] / r0.se_by_beta[k0]) ** 2),
                             r_ann=annual_r(tt, yy, C[:, 0]) if len(keys) == 1 else np.nan))
        for k in sorted({k for _, ks in sets for k in ks}):
            rc = fit(tt, L[k][mask], None, 3)
            rows.append(dict(base, controls=f"trend_of_{k}", beta=rc.beta_mle, beta_lo=rc.beta_set[0],
                             beta_hi=rc.beta_set[1], slope=rc.slope_per_yr, p_boot=rc.p_boot,
                             p_boot_null=rc.p_boot_null, p_decision=rc.p_decision,
                             noise_dom=rc.diagnostics["noise_dominated"], p_plugin=rc.p_plugin,
                             se_b0=np.nan, var_left_b0=np.nan, var_left_own=np.nan, r_ann=np.nan))

    allm = np.ones(t.size, dtype=bool)
    block("main", allm, [("cl", ["cl"]), ("sc", ["sc"]), ("cl+sc", ["cl", "sc"]),
                         ("cl_2band", ["cl"]), ("sc_2band", ["sc"]), ("cl+sc_2band", ["cl", "sc"])])
    for extra in ("si", "q"):
        m = np.isfinite(L[extra])
        if m.sum() >= 0.6 * t.size and m.sum() >= 120:
            block(f"with_{extra}", m, [(extra, [extra]), (f"cl+sc+{extra}", ["cl", "sc", extra]),
                                       (f"{extra}_2band", [extra]), (f"cl+sc+{extra}_2band", ["cl", "sc", extra])])
    print(f"{site}: n={t.size} done", flush=True)
    return rows


if __name__ == "__main__":
    outp, ddir = sys.argv[1], sys.argv[2]
    years = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    paths = sorted(p for p in glob.glob(os.path.join(ddir, "USGS-*.csv")) if not p.endswith(".si_q.csv"))
    sites = []
    for p in paths:
        s, w = load_site(p, years)
        print(f"{s}: {'skipped (too few same-day NO3/Cl/SC months)' if w is None else f'{len(w)} months from {str(w.date.iloc[0])[:10]}'}",
              flush=True)
        if w is not None:
            sites.append((s, w))
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "1"))) as ex:
        rows = [r for rs in ex.map(analyse, sites) for r in rs]
    d = pd.DataFrame(rows)
    d.to_csv(outp, index=False)
    pd.set_option("display.width", 250)
    print(d.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
