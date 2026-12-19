"""Known changes injected into the real USGS records: does site_report find what is really there?

Placebo tests (placebo_calibration.py) show that the tests do not find changes that are not there. This study adds a
known change to each real record (its real noise, sampling dates, flows, censoring and reporting limits) and asks
what each output of site_report says about it.

The log-scale records (68 in the development set; dissolved oxygen, on a linear scale, is left out). The change
multiplies the measured concentration before censoring:
  none     no change (the baseline; in the development set it reproduces results_rows.csv)
  down     gradual decline of 30% per decade over the whole record
  up       gradual rise of 43% per decade (the same size as `down` on the log scale, opposite sign)
  step     abrupt drop of 40% at 60% of the record (the date is not given to the method)
  lowflow  an effluent-like cut ramped in from 2005 to 2010: concentration falls by 50% x Qm / (Q + Qm), with Q the
           flow on the sample day and Qm the median flow (25% at median flow, up to 50% at low flow, little at high
           flow): what a wastewater upgrade looks like
A value pushed below the record's reporting limit becomes "< limit". A value already reported "< limit" stays so
(for `up` this hides part of the rise in censored records).

Truths:
  - trends (down, up): the injected slope; the comparison is paired (injected run minus baseline run, same random
    numbers), so the river's own trend cancels.
  - flow-normalised concentration and flux change: the change of the injected factor between the first and last
    water year, averaged over the flow distribution (for lowflow with C ~ Q^b, b the record's log C - log Q slope).
  - step: the date and size of the drop.

The equivariance check: for an uncensored record with the gradual changes, the trend models' estimate must move by
exactly the injected slope and the posterior for beta must not change (the trend column is in the model), so any
departure in uncensored records would be a bug. Censored records, steps and flow-dependent changes test the method.

Usage: python injected_trends.py run OUTDIR CACHE [workers] [B]    (resumable; about 1 min per report per core)
       python injected_trends.py score OUTDIR    (prints the summary: save as injected_trends_output.txt;
                                                  writes injected_trends_rows.csv)
"""
import json
import os
import sys
import time
import traceback
import warnings
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import usgs_data as ud  # noqa: E402
import fgta_wq as fw  # noqa: E402

SCENARIOS = ("none", "down", "up", "step", "lowflow")
THETA = np.log10(0.7) / 10.0            # log10 per year: -30% per decade
STEP = np.log10(0.6)                    # -40%
STEP_AT = 0.6                           # share of the record before the step
RAMP = ("2005-01-01", "2010-01-01")
CUT = 0.5
MODELS = ("raw", "flow", "sponge")
MAX_CENS = 0.6


def load(w, q, sp, cache):
    """Same records as site_reports.py: samples with censored values at their limit, and the daily flow record."""
    pcode, use_log = ud.SPECIES[sp]
    raw = ud.fetch_samples(w, pcode, ud.WQ0, ud.WQ1, cache)
    if len(raw) == 0 or not use_log:
        return None
    g, _, _ = ud.tidy_samples(raw)
    qd = ud.fetch_daily_q(q, ud.Q0, ud.WQ1, cache)
    qd["date"] = pd.to_datetime(qd["date"])
    g["date"] = pd.to_datetime(g["date"])
    g = g[(g.date >= qd.date.min()) & (g.date <= qd.date.max())].reset_index(drop=True)
    if len(g) < 100 or g.censored.mean() > MAX_CENS:
        return None
    t = ((g["date"] - ud.EPOCH).dt.days).to_numpy().astype(float)
    y = np.log10(g["value"].to_numpy().astype(float))
    qday = ((qd["date"] - ud.EPOCH).dt.days).to_numpy()
    return t, y, g["censored"].to_numpy(bool), g["storm"].to_numpy(bool), qday, qd["q"].to_numpy(float)


def _day(s):
    return float((pd.Timestamp(s) - ud.EPOCH).days)


def factor_log10(scen, t, qs, qm, span):
    """log10 of the injected multiplicative change at days t with flows qs; span = (first, last) sample day."""
    tc = 0.5 * (span[0] + span[1])
    if scen == "none":
        return np.zeros_like(t)
    if scen in ("down", "up"):
        return (1 if scen == "down" else -1) * THETA * (t - tc) / 365.25
    if scen == "step":
        ts = span[0] + STEP_AT * (span[1] - span[0])
        return np.where(t >= ts, STEP, 0.0)
    r = np.clip((t - _day(RAMP[0])) / (_day(RAMP[1]) - _day(RAMP[0])), 0, 1)
    return np.log10(1 - CUT * r * qm / (qs + qm))


def inject(scen, t, y, cens, qday, q):
    """Injected record, its censoring, and the reporting limits (of the original record) at every sample."""
    dl = fw.default_limits(t, y, cens)
    qs = np.interp(t, qday, q)
    qm = float(np.median(q[(qday >= t.min()) & (qday <= t.max())]))
    f = factor_log10(scen, t, qs, qm, (t.min(), t.max()))
    y2 = np.where(cens, y, y + f)                  # "< limit" stays "< limit" at the same limit
    c2 = cens | (y2 < dl)
    y2 = np.where(c2, np.maximum(dl, np.where(cens, y, -np.inf)), y2)
    return y2, c2, dl, qm


def fn_truth(scen, t, y, cens, qday, q, qm, years):
    """True flow-normalised change (log10) of concentration and flux, first to last water year in `years`."""
    if scen == "none":
        return 0.0, 0.0
    wy_mid = lambda yr: _day(f"{yr - 1}-10-01") + np.arange(365)
    d0, d1 = wy_mid(int(years[0])), wy_mid(int(years[-1]))
    if scen != "lowflow":
        f = lambda d: np.log10(np.mean(10 ** factor_log10(scen, d, None, None, (t.min(), t.max()))))
        v = f(d1) - f(d0)
        return v, v
    ok = ~cens
    lq = np.log10(np.interp(t[ok], qday, q))
    b = float(np.polyfit(lq, y[ok], 1)[0])
    span = q[(qday >= t.min()) & (qday <= t.max())]
    w = qm / (span + qm)
    r = lambda d: float(np.mean(np.clip((d - _day(RAMP[0])) / (_day(RAMP[1]) - _day(RAMP[0])), 0, 1)))
    out = []
    for e in (b, 1 + b):
        A, Bw = np.mean(span ** e), np.mean(span ** e * w)
        out.append(np.log10((A - CUT * r(d1) * Bw) / (A - CUT * r(d0) * Bw)))
    return out[0], out[1]


def run(args):
    w, q, lab, sp, scen, B, cache, outdir = args
    f = outdir / scen / f"{lab}_{sp}.json"
    if f.exists():
        return json.loads(f.read_text())
    d = load(w, q, sp, cache)
    if d is None:
        return None
    t, y, cens, storm, qday, qv = d
    y2, c2, dl, qm = inject(scen, t, y, cens, qday, qv)
    t0 = time.time()
    row = dict(scen=scen, site=lab, what=sp, n=int(t.size), cens0=float(cens.mean()), cens=float(c2.mean()))
    try:
        rep = fw.site_report(t, y2, qday, qv, censored=c2 if c2.any() else None, dl=dl if c2.any() else None,
                             storm=storm, name=lab, what=sp, log10=True, margin_pct_per_decade=25.0, B=B,
                             memory=False, washout=False, sources=False, rng=zlib.crc32(f"{lab}_{sp}".encode()))
    except Exception:                                    # noqa: BLE001
        row["errors"] = traceback.format_exc()[-300:]
        f.write_text(json.dumps(row))
        return row
    row["aware"] = rep.censoring_aware
    for k, s in rep.trends.items():
        row.update({f"{k}_est": s.estimate, f"{k}_se": s.se, f"{k}_p": s.p_boot, f"{k}_lo": s.ci95[0],
                    f"{k}_hi": s.ci95[1], f"{k}_cat": rep.category(k), f"{k}_beta": s.fit_h1.beta,
                    f"{k}_power_down": float(s.power(THETA))})
    if "step" in rep.steps:
        s = rep.steps["step"]
        row.update(step_p=s.p_boot, step_day=s.day, step_day_lo=s.day_ci[0], step_day_hi=s.day_ci[1],
                   step_size=s.size, step_size_lo=s.size_ci[0], step_size_hi=s.size_ci[1])
    row["step_true_day"] = float(t.min() + STEP_AT * (t.max() - t.min()))
    if rep.fn is not None:
        P = list(rep.fn_probs)
        i50 = P.index(0.5)
        yrs = rep.fn["year"]
        row.update(fn_year0=int(yrs[0]), fn_year1=int(yrs[-1]),
                   fn_conc=float(rep.fn["conc_change_pct"][i50]), fn_flux=float(rep.fn["flux_change_pct"][i50]))
        row["fn_conc_true"], row["fn_flux_true"] = fn_truth(scen, t, y, cens, qday, qv, qm, yrs)
    row["errors"] = "; ".join(f"{k}: {v}" for k, v in rep.errors.items())
    row["seconds"] = round(time.time() - t0)
    f.write_text(json.dumps(row, default=float))
    return row


# ------------------------------------------------------------------------------------------------ scoring
def pct(v):
    return 100 * (10 ** (10 * v) - 1)


def score(outdir):
    rows = [json.loads(p.read_text()) for s in SCENARIOS for p in sorted((outdir / s).glob("*.json"))]
    d = pd.DataFrame(rows)
    d.to_csv(ud.ROWS / "injected_trends_rows.csv", index=False)
    base = d[d.scen == "none"].set_index(["site", "what"])
    n_rec = len(base)
    print(__doc__.split("Truths:")[0].rstrip())
    print(f"\n{n_rec} records; {int((base.cens0 > 0).sum())} with values below a reporting limit. "
          f"Errors: {int(d.errors.fillna('').str.len().gt(0).sum())}.")
    if not ud.HOLDOUT:
        ref = pd.read_csv(HERE / "results_rows.csv").set_index(["site", "what"])
        j = base.join(ref[[f"{k}_p" for k in MODELS]], rsuffix="_ref")
        same = all(np.allclose(j[f"{k}_p"], j[f"{k}_p_ref"]) for k in MODELS)
        print(f"Baseline reproduces the p-values of results_rows.csv: {'yes' if same else 'NO'}")

    def paired(scen):
        x = d[d.scen == scen].set_index(["site", "what"])
        return x.join(base, rsuffix="_0")

    # ---- gradual changes
    print("\n## Gradual change, -30% / +43% per decade (equal size on the log scale)")
    print("Trend estimate moved by (injected run minus baseline), in % per decade of the injected direction;"
          " truth -30 (down) and +43 (up)")
    for scen, sgn in (("down", 1), ("up", -1)):
        x = paired(scen)
        for grp, m in (("uncensored", x.cens0 == 0), ("with non-detects", x.cens0 > 0)):
            if m.sum() == 0:
                continue
            s = " | ".join(f"{k}: median {pct(np.median(x[m][f'{k}_est'] - x[m][f'{k}_est_0'])):+.1f}, "
                           f"5-95% {pct(np.quantile(x[m][f'{k}_est'] - x[m][f'{k}_est_0'], 0.05)):+.1f} to "
                           f"{pct(np.quantile(x[m][f'{k}_est'] - x[m][f'{k}_est_0'], 0.95)):+.1f}" for k in MODELS)
            print(f"  {scen:4s} {grp:17s} ({int(m.sum()):2d}): {s}")
        if scen == "down" and (x.cens0 == 0).any():
            m = x.cens0 == 0
            dev = max(float(np.max(np.abs(x[m][f"{k}_est"] - x[m][f"{k}_est_0"] - THETA))) for k in MODELS)
            db = max(float(np.max(np.abs(x[m][f"{k}_beta"] - x[m][f"{k}_beta_0"]))) for k in MODELS)
            print(f"  equivariance, uncensored records: largest |estimate shift - truth| {dev:.1e} log10/yr, "
                  f"largest beta change {db:.1e}")
    print("\nDetection (category 'decrease' for down, 'increase' for up) against the power each baseline record"
          " predicted for itself at 30% per decade:")
    print(f"{'model':8s} {'predicted':>9s} {'down':>6s} {'up':>6s} {'mean':>6s}   uncens. pred / obs   non-det. pred / obs")
    xd, xu = paired("down"), paired("up")
    for k in MODELS:
        pr = base[f"{k}_power_down"]
        od = (xd[f"{k}_cat"] == "decrease").mean()
        ou = (xu[f"{k}_cat"] == "increase").mean()
        u, c = base.cens0 == 0, base.cens0 > 0
        ob = lambda m: 0.5 * ((xd[m][f"{k}_cat"] == "decrease").mean() + (xu[m][f"{k}_cat"] == "increase").mean())
        print(f"{k:8s} {pr.mean():9.0%} {od:6.0%} {ou:6.0%} {0.5 * (od + ou):6.0%}   "
              f"{pr[u].mean():8.0%} / {ob(u):4.0%}        {pr[c].mean():8.0%} / {ob(c):4.0%}")
    print("Detections opposite to the injected direction, and of those, the ones opposite to the record's net trend"
          " (baseline estimate + injected change), which would be wrong answers:")
    for k in MODELS:
        wd, wu = xd[f"{k}_cat"] == "increase", xu[f"{k}_cat"] == "decrease"
        net_d, net_u = xd[f"{k}_est_0"] + THETA, xu[f"{k}_est_0"] - THETA
        wrong = int((wd & (net_d < 0)).sum() + (wu & (net_u > 0)).sum())
        print(f"  {k:8s} {int(wd.sum() + wu.sum())} of {2 * n_rec}; against the net trend {wrong}")
    print("The records carry their own real trends (mostly declines), which add to the injected one: `down` is"
          " detected more often than `up`, and their mean is the fair comparison with the predicted power.")
    margin = np.log10(1.25) / 10
    print("'No change larger than +-25%' claimed although +-30% was injected, and of those, the claims where the"
          " record's net trend (baseline estimate + injected change) is itself outside +-25%:")
    for k in MODELS:
        net_d = xd[f"{k}_est_0"] + THETA
        net_u = xu[f"{k}_est_0"] - THETA
        cd, cu = xd[f"{k}_cat"] == "no change > margin", xu[f"{k}_cat"] == "no change > margin"
        out = int((cd & (net_d.abs() > margin)).sum() + (cu & (net_u.abs() > margin)).sum())
        print(f"  {k:8s} claimed {int(cd.sum() + cu.sum())} of {2 * n_rec}; net trend outside the margin in {out}")

    # ---- flow-normalised change
    print("\n## Flow-normalised change, first to last water year: estimate moved by (injected minus baseline) "
          "against the truth, log10 units x 100 (so -15.5 = -30%)")
    for scen in ("down", "up", "step", "lowflow"):
        x = paired(scen).dropna(subset=["fn_conc", "fn_conc_0"])
        for v in ("conc", "flux"):
            est = np.log10(1 + x[f"fn_{v}"] / 100) - np.log10(1 + x[f"fn_{v}_0"] / 100)
            err = est - x[f"fn_{v}_true"]
            tru = x[f"fn_{v}_true"]
            rc = ("truth the same in every record" if np.ptp(tru) < 1e-9 else "rank correlation with truth "
                  f"{pd.Series(est.values).corr(pd.Series(tru.values), method='spearman'):.2f}")
            print(f"  {scen:8s} {v:4s} ({len(x)}): truth median {100 * np.median(tru):+6.1f}; "
                  f"estimate median {100 * np.median(est):+6.1f}; error median {100 * np.median(err):+5.1f}, "
                  f"IQR {100 * np.quantile(err, 0.25):+5.1f} to {100 * np.quantile(err, 0.75):+5.1f}; {rc}")

    # ---- step
    print("\n## Abrupt -40% drop at 60% of the record (date not given)")
    xs = paired("step")
    det = xs.step_p < 0.05
    err_yr = (xs.step_day - xs.step_true_day).abs() / 365.25
    cov_d = ((xs.step_day_lo <= xs.step_true_day) & (xs.step_true_day <= xs.step_day_hi))
    cov_s = ((xs.step_size_lo <= STEP) & (STEP <= xs.step_size_hi))
    print(f"step scan p < 0.05: {det.mean():.0%} of records (baseline {(base.step_p < 0.05).mean():.0%}); "
          f"uncensored {det[xs.cens0 == 0].mean():.0%}, with non-detects {det[xs.cens0 > 0].mean():.0%}")
    print(f"  detected steps: |date error| median {err_yr[det].median():.2f} yr, within 1 yr in "
          f"{(err_yr[det] <= 1).mean():.0%}; 90% date interval covers the true date in {cov_d[det].mean():.0%}; "
          f"size median {pct(np.median(xs.step_size[det]) / 10):+.0f}% (truth -40%), 90% size interval covers it in "
          f"{cov_s[det].mean():.0%}")
    print(f"  all records: date within 1 yr in {(err_yr <= 1).mean():.0%}; date interval covers in {cov_d.mean():.0%}; "
          f"size interval covers in {cov_s.mean():.0%} (undetected {cov_s[~det].mean():.0%})")
    print("Trend tests on the same records (detected decrease; baseline in brackets) and beta (median change):")
    for k in MODELS:
        print(f"  {k:8s} {(xs[f'{k}_cat'] == 'decrease').mean():4.0%} ({(base[f'{k}_cat'] == 'decrease').mean():.0%}); "
              f"estimate moved median {pct(np.median(xs[f'{k}_est'] - xs[f'{k}_est_0'])):+.1f}% per decade; "
              f"beta {np.median(xs[f'{k}_beta'] - xs[f'{k}_beta_0']):+.2f}")

    # ---- effluent-like cut
    print("\n## Effluent-like cut at low flows, ramped in 2005-2010")
    xl = paired("lowflow")
    for k in MODELS:
        print(f"  {k:8s} detected decrease {(xl[f'{k}_cat'] == 'decrease').mean():4.0%} "
              f"(baseline {(base[f'{k}_cat'] == 'decrease').mean():.0%}), increase {(xl[f'{k}_cat'] == 'increase').mean():.0%}; "
              f"estimate moved median {pct(np.median(xl[f'{k}_est'] - xl[f'{k}_est_0'])):+.1f}% per decade")


if __name__ == "__main__":
    if sys.argv[1] == "score":
        score(Path(sys.argv[2]))
        sys.exit()
    outdir, cache = Path(sys.argv[2]), Path(sys.argv[3])
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    B = int(sys.argv[5]) if len(sys.argv) > 5 else 499
    for s in SCENARIOS:
        (outdir / s).mkdir(parents=True, exist_ok=True)
    jobs = [(w, q, lab, sp, s, B, cache, outdir) for s in SCENARIOS for w, q, lab in ud.SITES for sp in ud.SPECIES
            if not ud.left_out(lab, sp, "injected")]
    with ProcessPoolExecutor(workers) as ex:
        for r in ex.map(run, jobs, chunksize=1):
            if r is not None:
                print(r["scen"], r["site"], r["what"], r.get("seconds"), (r.get("errors") or "")[:80], flush=True)
