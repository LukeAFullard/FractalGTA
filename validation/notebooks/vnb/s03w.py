"""Weatherhead et al. (1998) beside studies S03 and S04 (NEW_METHODS_PROTOCOL.md): the trend that the published
formula says a record of each scenario can detect, next to the detectable trends of fgta_wq that S03 and S04 measure.
No test is run and no verdict is scored: it is a table.

Weatherhead et al. (1998, J. Geophys. Res. 103(D14), 17149-17161, eq. 3): with monthly noise of standard deviation
sigma_N and lag-one autocorrelation phi, the number of years needed to detect a linear trend omega_0 (per year) with
probability 0.90 is n* = [3.3 sigma_N / |omega_0| * sqrt((1 + phi) / (1 - phi))]^(2/3). Turned round, a record of n
years detects, with probability 0.90,
    omega_90 = 3.3 sigma_N sqrt((1 + phi) / (1 - phi)) / n^(3/2).
The table also gives omega_80 with 2.84 in place of 3.3 (the formula's own construction, 2 + z_0.90 = 3.3, with
z_0.80 = 0.84), because S03 and S04 report the trend detected with 80% power.

Inputs, per record (each scenario's records rebuilt with its script's own generator and seeds, without a trend):
the residuals of the scenario's mean model without the trend (ordinary least squares), on the monthly grid (the
sample nearest the 15th; S04's schedules put each monthly sample at the start of a month, so their grid is shifted
by half a month to centre the schedule's months, otherwise a 3-day jitter moves half the samples into the previous
month); sigma_N is their standard deviation, phi the correlation of residuals in consecutive
months (pairs with both months sampled), n the record's length in years. Gaps are ignored, as in the formula.
Units: S03's records, a trend in standard deviations of the record over its length (as S03); S04's designs, a decline
in % per decade on the log10 scale (as S04).
"""
import numpy as np
import pandas as pd

from . import core

STUDY = "S03W"
METHODS = ["weatherhead"]
N_RECORDS, N_SMOKE = 300, 3
Z90, Z80 = 3.3, 2.84


def _key(name):
    return "".join(ch if ch.isalnum() else "_" for ch in name)


def s03_record(name, seed):
    """One null record exactly as detectable_trend.trial builds it."""
    from detectable_trend import SCEN
    from trend_calibration import gen
    dgp, yrs = SCEN[name]
    t, y, X0, _ = gen(dgp, seed, 0.0)
    if yrs:
        m = t < t.min() + yrs * 365.25
        t, y, X0 = t[m], y[m], X0[m]
    return t, y, X0


def s04_record(i, seed):
    """One record of S04's design i exactly as monitoring_design.power_at builds it, with no trend."""
    from fgta_wq.covariance import cov_matrix, lag_matrix
    from fgta_wq.design import harmonics
    from fgta_wq.plan import NoiseModel, sampling_days
    from monitoring_design import DESIGNS
    label, years, per_year, beta = DESIGNS[i]
    rng = np.random.default_rng(seed)
    t = sampling_days(years, per_year, jitter_days=3, missing=0.1, rng=1)
    a, nug = NoiseModel(beta, 0.25, 0.15).scales()
    L = np.linalg.cholesky(a * cov_matrix(beta, lag_matrix(t)) + nug * np.eye(t.size))
    X0 = np.column_stack([np.ones(t.size), harmonics(t, 2)])
    return t, L @ rng.standard_normal(t.size), X0


def load_items(smoke=False):
    from detectable_trend import SCEN
    from monitoring_design import DESIGNS
    n = N_SMOKE if smoke else N_RECORDS
    items = []
    for name in SCEN:
        for j in range(n):
            items.append((f"S03_{_key(name)}_{j:03d}", dict(scenario=f"S03: {name}", trend_true=0.0),
                          dict(kind="S03", name=name, seed=10007 * j + 11)))
    for i, d in enumerate(DESIGNS):
        for j in range(n):
            items.append((f"S04_{i}_{j:03d}", dict(scenario=f"S04: {d[0]}", trend_true=0.0),
                          dict(kind="S04", i=i, seed=10_000 * i + j)))
    return items


def weatherhead(t, y, X0, shift=0.0):
    from . import newm
    r = y - X0 @ np.linalg.lstsq(X0, y, rcond=None)[0]
    _, (g,), _ = newm.monthly_grid(t + shift, r)
    ok = np.isfinite(g[1:]) & np.isfinite(g[:-1])
    phi = float(np.corrcoef(g[1:][ok], g[:-1][ok])[0, 1])
    sig = float(np.nanstd(g, ddof=1))
    n = (t.max() - t.min()) / 365.25
    f = sig * np.sqrt((1 + phi) / (1 - phi)) / n ** 1.5
    return dict(phi=phi, sigma_n=sig, years=n, months=int(np.isfinite(g).sum()), grid=int(g.size),
                omega90=Z90 * f, omega80=Z80 * f, sd=float(y.std()))


def m_weatherhead(p):
    from fgta_wq.trend import pct_per_decade
    if p["kind"] == "S03":
        t, y, X0 = s03_record(p["name"], p["seed"])
        w = weatherhead(t, y, X0)
        unit = w["sd"] / w["years"]                     # per-year slope of a 1-SD-over-record trend, as S03
        w.update(mdt90=w["omega90"] / unit, mdt80=w["omega80"] / unit, units="SD of the record over its length")
    else:
        from . import newm
        t, y, X0 = s04_record(p["i"], p["seed"])
        w = weatherhead(t, y, X0, shift=newm.MONTH / 2)  # S04's months start at its samples: centre them
        w.update(mdt90=pct_per_decade(-w["omega90"]), mdt80=pct_per_decade(-w["omega80"]),
                 units="% per decade (decline, log10 data)")
    return dict(p=np.nan, estimate=w["mdt80"], extra=w)


def run(method, smoke=False, workers=None, shard=0, nshard=1):
    assert method in METHODS, method
    return core.run_records(STUDY, method, load_items(smoke), m_weatherhead, chunk=50, workers=workers,
                            smoke=smoke, shard=shard, nshard=nshard)


def first_look(rows):
    ok = rows[rows.error.fillna("") == ""]
    ex = pd.DataFrame([core.as_dict(e) for e in ok.extra], index=ok.index)
    return pd.concat([ok[["scenario"]], ex[["phi", "sigma_n", "mdt80", "mdt90"]]], axis=1).groupby(
        "scenario", sort=False).median()


def documented():
    """The detectable trends S03 and S04 measured: S03's true MDT80 (detectable_trend_output.txt) and S04's
    noise-known and calibrated detectable declines (monitoring_design_output.txt)."""
    import re
    sim = core.REPO / "validation" / "simulation"
    rows = []
    for line in (sim / "detectable_trend_output.txt").read_text().splitlines():
        m = re.match(r"^(\S.*?)\s{2,}([\d.]+)\s+([\d.]+) \[", line)
        if m and not line.startswith("scenario"):
            rows.append(dict(scenario=f"S03: {m.group(1).strip()}", fgta_wq_true=float(m.group(2)),
                             fgta_wq_reported_median=float(m.group(3))))
    for line in (sim / "monitoring_design_output.txt").read_text().splitlines():
        m = re.match(r"^(\S.*?)\s{2,}(\d+)\s+(-?\d+)%\s+[\d.]+%\s+(-?\d+)%\s+([\d.]+)%", line)
        if m:
            rows.append(dict(scenario=f"S04: {m.group(1).strip()}", fgta_wq_noise_known=float(m.group(3)),
                             fgta_wq_true=float(m.group(4)), fgta_wq_true_power=float(m.group(5))))
    return pd.DataFrame(rows)


def compare(smoke=False):
    """Per scenario: the median phi and sigma_N of the monthly residuals, and the median (10%, 90%) over records of
    the trend Weatherhead's formula says the record detects with 80% and 90% probability, beside what S03 and S04
    measured for fgta_wq (S03: the trend its test detects with 80% power; S04: the calibrated plan's trend, with the
    power it reached)."""
    d = core.collect(STUDY, "weatherhead", smoke)
    if d.empty:
        return d
    ok = d[d.error.fillna("") == ""]
    ex = pd.DataFrame([core.as_dict(e) for e in ok.extra], index=ok.index)
    ex["scenario"] = ok.scenario
    g = ex.groupby("scenario", sort=False)
    tab = pd.DataFrame(dict(records=g.size(), phi=g.phi.median(), sigma_n=g.sigma_n.median(),
                            months_sampled=(g.months.median() / g.grid.median()), years=g.years.median(),
                            weatherhead_80=g.mdt80.median(), w80_p10=g.mdt80.quantile(0.1),
                            w80_p90=g.mdt80.quantile(0.9), weatherhead_90=g.mdt90.median())).reset_index()
    return tab.merge(documented(), on="scenario", how="left")
