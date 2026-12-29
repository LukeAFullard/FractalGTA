"""Before an upgrade: could a fix at this discharge be seen in the river, in which indicator, and how soon?

Compares the discharge's present effect (downstream / upstream, sampled the same day) with the smallest fall that a
planned number of years of samples would show after the fix. Run it before the change is made, to choose what to
measure and how long to wait. Experimental: checked for monthly sampling only (docs/validation.md, section 20).

    python -m fgta_wq.fixcheck samples.csv --years 4 --out result.csv

samples.csv: pair, indicator, date, upstream, downstream (one row per day; "<0.005" for values below a limit).
Needs pandas, which the rest of the package does not (docs/user_guide.md, section 5). Import it by name:
`from fgta_wq import fixcheck`.

How: one same-day pair a month, y = log10 downstream - log10 upstream. The noise of the existing record
(`NoiseModel.from_record`) is simulated on the existing and the planned days, and `smallest_fall` is the step that
`signal_test` finds with the given power. The named fall is that step times MARGIN on the log scale.
"""
from __future__ import annotations

import argparse
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import stats

try:
    import pandas as pd
except ImportError as e:                                     # pragma: no cover
    raise ImportError("fgta_wq.fixcheck needs pandas: pip install pandas") from e

from .covariance import cov_matrix, lag_matrix
from .design import harmonics
from .engine import FractalEngine
from .plan import NoiseModel, sampling_days
from .trend import _critical, signal_test

MAX_AT_LIMIT, MIN_MONTHS, HORIZONS = 0.30, 36, (2, 4, 6, 8, 10)     # defaults of check(); each is an argument there
LIMIT_QUANTILE = 0.95     # default "usual highest limit": this quantile of the below-limit values (an argument)
# Multiplies the fall on the log scale. Set on North Island records, then checked on South Island ones
# (docs/validation.md, section 20).
MARGIN = 1.26
HIGHER_IS_BETTER = ("clarity", "clar", "dissolved oxygen", "do", "mci")


# ------------------------------------------------------------------------------------------------ the samples
def _number(v):
    """Values and a below-limit flag from numbers or text such as "<0.005". ">" values are used as they stand."""
    s = pd.Series(v).astype(str).str.strip().str.replace(",", "")
    x = pd.to_numeric(s.str.lstrip("<>").str.strip(), errors="coerce")
    return x.to_numpy(float), s.str.startswith("<").to_numpy()


def _log10(v, limit_quantile=LIMIT_QUANTILE):
    """log10 values with everything at or below the usual highest limit (the limit_quantile quantile of the reported
    limits) set to half that limit, so that limits that improved over the years do not look like a change in the
    river."""
    x, lt = _number(v)
    x = np.where(x > 0, x, np.nan)
    if (lt & np.isfinite(x)).any():
        lim = np.nanquantile(x[lt], limit_quantile)
        lt = lt | (x <= lim)
        x = np.where(lt & np.isfinite(x), lim / 2, x)
    return np.log10(x), lt


def _dates(v):
    """Days. Text dates are read as year-month-day, or otherwise day first (5/02/2020 is 5 February)."""
    d = pd.Series(list(v))
    if not pd.api.types.is_datetime64_any_dtype(d):
        s = d.astype(str).str.strip()
        iso = s.str.match(r"\d{4}-")
        d = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
        d[iso] = pd.to_datetime(s[iso], format="ISO8601").to_numpy()
        d[~iso] = pd.to_datetime(s[~iso], format="mixed", dayfirst=True).to_numpy()
    return d.dt.normalize()


def monthly_pairs(date, upstream, downstream, limit_quantile=LIMIT_QUANTILE) -> pd.DataFrame:
    """Same-day pairs, one a month (the day nearest the 15th): day, t (day number), up, down (log10), at_limit.
    limit_quantile: which quantile of the reported limits counts as the usual highest limit."""
    d = pd.DataFrame({"day": _dates(date)})
    d["up"], _ = _log10(list(upstream), limit_quantile)
    d["down"], ld = _log10(list(downstream), limit_quantile)
    d["at_limit"] = ld
    d = d.dropna().assign(month=lambda q: q.day.dt.to_period("M"), off=lambda q: (q.day.dt.day - 15).abs())
    d = d.sort_values(["month", "off"]).drop_duplicates("month").sort_values("day").reset_index(drop=True)
    d["t"] = (d.day - pd.Timestamp("1970-01-01")).dt.days
    return d[["day", "t", "up", "down", "at_limit"]]


def from_lawa(df: pd.DataFrame, pairs: dict) -> pd.DataFrame:
    """LAWA river quality download rows -> the samples table (pH left out).
    pairs: {name: (upstream LAWASiteID, downstream LAWASiteID)}."""
    d = df[df.LAWASiteID.isin({s for p in pairs.values() for s in p}) & (df.Indicator != "pH")]    # already a log
    v = d.Censor_Symbol.fillna("").astype(str).str.strip() + d.Value.astype(str).str.strip()
    d = pd.DataFrame({"site": d.LAWASiteID, "indicator": d.Indicator, "date": _dates(d.SampleDateTime).to_numpy(),
                      "v": v})
    d = d.drop_duplicates(["site", "indicator", "date"])
    out = []
    for name, (u, w) in pairs.items():
        j = d[d.site == u].merge(d[d.site == w], on=["indicator", "date"], suffixes=("_u", "_d"))
        out.append(pd.DataFrame({"pair": name, "indicator": j.indicator, "date": j.date, "upstream": j.v_u,
                                 "downstream": j.v_d}))
    return pd.concat(out, ignore_index=True)


# ------------------------------------------------------------------------------------------------ the statistics
def _season(t):
    return np.column_stack([np.ones(len(t)), harmonics(np.asarray(t, float), 2)])


def smallest_fall(t_before, y_before, t_after, power=0.8, alpha=0.05, B=499, seed=1) -> float:
    """The smallest step (log10 units) at the first after-day that the step test finds with the given power, planned
    from the noise of the before-record alone. Same simulation as SignalTest.mdt, on the planned days."""
    noise = NoiseModel.from_record(t_before, y_before, _season(t_before))
    t = np.concatenate([np.asarray(t_before, float), np.asarray(t_after, float)])
    eng = FractalEngine(t, np.zeros(t.size), _season(t), (t >= t_after[0]).astype(float)[:, None])
    bi = int(np.argmin(np.abs(eng.betas - noise.beta)))
    C = eng.U0.T @ cov_matrix(float(eng.betas[bi]), lag_matrix(t)) @ eng.U0
    a, white = noise.scales()
    sigma2 = a * np.trace(C) / eng.m0
    Z = eng.simulate_contrasts(bi, white / sigma2, sigma2, None, B, np.random.default_rng(seed))
    r = eng.refit_tstats(Z, stat="bma")
    tb, se = r[:, 2], r[:, 1]
    # the critical value and the power rank of SignalTest.critical and SignalTest.mdt (one-sided, falling)
    crit = _critical(tb, alpha)
    # a fall of size f is found when (-f) / se + t < -crit, i.e. f > se * (crit + t)
    u = np.sort(se * (crit + tb))
    return float(max(u[int(np.ceil(power * u.size)) - 1], 0.0))


def step_test(t, y, start_day, B=499, seed=1):
    """The test to run after the fix, on y = log10(downstream) - log10(upstream) from monthly_pairs: a step at
    start_day, seasons removed, persistence allowed for."""
    t = np.asarray(t, float)
    return signal_test(t, np.asarray(y, float), _season(t), (t >= start_day).astype(float), B=B, rng=seed)


def _pct(log_fall):
    return 100 * (1 - 10 ** -log_fall)


def check(date, upstream, downstream, years=4, years_before=8, per_year=12, higher_is_better=False, power=0.8, B=499,
          find_years=True, alpha=0.05, level=0.95, margin=MARGIN, max_at_limit=MAX_AT_LIMIT, min_months=MIN_MONTHS,
          horizons=HORIZONS, limit_quantile=LIMIT_QUANTILE) -> dict:
    """One discharge, one indicator. Falls are % falls downstream (for clarity and the like: % falls in 1 / clarity).

    years: years of samples after the fix. years_before: how much of the existing record is used. find_years=False
    skips the search for the shortest wait that would show a complete fix (years_for_whole).
    alpha: level of the planned step test. level: level of the ratio interval (ratio_low, ratio_high). margin: the
    validated multiplier of the planned fall (section 20; changing it leaves the validated setting). max_at_limit,
    min_months: when to answer "can't tell". horizons: waits (years) searched. limit_quantile: see monthly_pairs.
    """
    x = monthly_pairs(date, upstream, downstream, limit_quantile)
    x = x[x.day > x.day.max() - pd.DateOffset(years=years_before)] if len(x) else x
    out = dict(months=len(x), last=str(x.day.max())[:7] if len(x) else "",
               at_limit=float(x.at_limit.mean()) if len(x) else np.nan)
    if len(x) < min_months:
        return out | dict(verdict="Can't tell: too few same-day samples")
    if x.at_limit.mean() >= max_at_limit:
        return out | dict(verdict="Can't tell: too many values below the limit")
    s = -1.0 if higher_is_better else 1.0
    diff = s * (x.down - x.up).to_numpy()
    if diff.std() < 1e-6:
        return out | dict(verdict="Can't tell: upstream and downstream are identical")
    yr = pd.Series(diff).groupby(x.day.dt.year.to_numpy()).mean()
    half = stats.t.ppf(0.5 + level / 2, len(yr) - 1) * yr.std() / np.sqrt(len(yr)) if len(yr) > 2 else np.nan
    effect = diff.mean()
    whole = max(_pct(effect), 0.0)

    def need_in(n):
        planned = sampling_days(n, per_year, start_day=int(x.t.max()) + 30)
        return _pct(margin * smallest_fall(x.t, diff, planned, power, alpha=alpha, B=B))

    need = need_in(years)
    share = need / whole if whole > 0 else np.inf
    wait = None
    if whole > 0 and find_years:
        n = next((n for n in horizons if (need if n == years else need_in(n)) <= whole), None)
        wait = n if n else f">{horizons[-1]}"
    if whole <= 0:
        verdict = "No: no effect on the river to remove"
    elif share <= 0.5:
        verdict = "Yes: removing half would show"
    elif share <= 1:
        verdict = "Only if most of the effect goes"
    else:
        verdict = "No: even a complete fix would not show"
    return out | dict(ratio=10 ** effect, ratio_low=10 ** (effect - half), ratio_high=10 ** (effect + half),
                      whole_effect=whole, need=need, share_needed=share, years_for_whole=wait, verdict=verdict)


def _row(job):
    p, i, g, kw = job
    up = str(i).lower().split("(")[0].strip() in HIGHER_IS_BETTER
    return dict(pair=p, indicator=i) | check(g.date, g.upstream, g.downstream, higher_is_better=up, **kw)


def check_table(samples: pd.DataFrame, workers: int = 1, **kw) -> pd.DataFrame:
    """check() for every pair and indicator of a samples table (columns pair, indicator, date, upstream, downstream).
    kw: the options of check()."""
    miss = {"pair", "indicator", "date", "upstream", "downstream"} - set(samples.columns)
    if miss:
        raise ValueError(f"missing columns: {', '.join(sorted(miss))}")
    jobs = [(p, i, g, kw) for (p, i), g in samples.groupby(["pair", "indicator"], sort=False)]
    if workers == 1:
        return pd.DataFrame([_row(j) for j in jobs])
    # New processes with one maths thread each: the matrices are small, and threads would only compete for the cores.
    # The setting must be in place before numpy loads, hence "spawn"; scripts need an `if __name__ == "__main__"` guard.
    names = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
    before = {k: os.environ.get(k) for k in names}
    os.environ.update({k: "1" for k in names})
    try:
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
            return pd.DataFrame(list(ex.map(_row, jobs)))
    finally:
        for k, v in before.items():
            os.environ.pop(k) if v is None else os.environ.__setitem__(k, v)


def main():
    a = argparse.ArgumentParser(prog="python -m fgta_wq.fixcheck", description=__doc__.split("\n")[0])
    a.add_argument("csv", help="pair, indicator, date, upstream, downstream")
    a.add_argument("--years", type=float, default=4, help="years of samples after the fix (default 4)")
    a.add_argument("--years-before", type=int, default=8, help="years of the existing record used (default 8)")
    a.add_argument("--per-year", type=float, default=12,
                   help="samples a year after the fix (default 12, the only rate that has been checked)")
    a.add_argument("--alpha", type=float, default=0.05, help="level of the planned step test (default 0.05)")
    a.add_argument("--power", type=float, default=0.8, help="power of the planned step test (default 0.8)")
    a.add_argument("--level", type=float, default=0.95, help="level of the ratio interval (default 0.95)")
    a.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    a.add_argument("--out", help="write the full table here")
    k = a.parse_args()
    R = check_table(pd.read_csv(k.csv, dtype={"upstream": str, "downstream": str}), workers=k.workers,
                    years=k.years, years_before=k.years_before, per_year=k.per_year, alpha=k.alpha, power=k.power,
                    level=k.level)
    if k.out:
        R.to_csv(k.out, index=False)
    show = pd.DataFrame({"pair": R.pair, "indicator": R.indicator})

    def col(c, form):
        return R[c].map(lambda v: "" if pd.isna(v) else form.format(v)) if c in R else ""

    show["down/up"], show["whole effect"] = col("ratio", "{:.2f}"), col("whole_effect", "{:.0f}%")
    show[f"fall needed ({k.years:g} y)"], show["years"] = col("need", "{:.0f}%"), col("years_for_whole", "{}")
    show["could a fix be seen?"] = R.verdict
    print(show.to_string(index=False))


if __name__ == "__main__":
    main()
