"""Quick start: a standard site report on a synthetic river, with no downloads.

The river has 30 years of daily flow and 25 years of monthly grab samples. Its concentration depends on the
season, on flow, on how wet the catchment has been, and on persistent 1/f noise; a true decline of 20% per decade
is built in, and values below a reporting limit are censored. The report should find the decline (or call it
inconclusive, which happens in a fair share of such records: that is what persistent noise does), with beta
near the true 1.0.

    python examples/quickstart.py            (about a minute; writes quickstart_report.png here)
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402

import fgta_wq as fw  # noqa: E402

rng = np.random.default_rng(42)

# ---- daily flow: 30 years, seasonal, with persistent wet and dry spells
n_days = int(30 * 365.25)
q_day = np.arange(n_days)                                   # integer days since 1970-01-01
season = np.cos(2 * np.pi * (q_day - 45) / 365.25)          # wet late winter
log_q = 1.0 + 0.35 * season + 0.25 * fw.simulate_daily(0.8, n_days, rng) / 1.0 + 0.2 * rng.standard_normal(n_days)
q = 10 ** log_q                                             # discharge, e.g. ft3/s

# ---- monthly grab samples over the last 25 years
start = n_days - int(25 * 365.25)
t = np.sort(rng.choice(np.arange(start, n_days), size=300, replace=False))
years = (t - t.mean()) / 365.25
wet = fw.ewma(log_q - log_q.mean(), 1095.0)                 # how wet the catchment has been over ~3 years
noise = fw.simulate_daily(1.0, n_days, rng)
noise = 0.08 * noise[t] / noise[t].std()                    # persistent 1/f noise at the sample days
y = (-1.5                                                   # log10 concentration, e.g. mg/L
     + 0.10 * season[t]                                     # seasonal cycle
     - 0.25 * (log_q[t] - log_q.mean())                     # dilution at high flow
     + 0.15 * wet[t]                                        # wash-out after wet years
     + np.log10(0.8) * years / 10                           # true trend: -20% per decade
     + noise + 0.05 * rng.standard_normal(t.size))          # 1/f noise + measurement noise

# ---- a reporting limit: values below it are reported as "< limit" (stored at the limit)
limit = np.quantile(y, 0.10)
censored = y < limit
y[censored] = limit

# ---- the standard report
rep = fw.site_report(
    t, y, q_day, q,
    censored=censored,
    name="Synthetic river", what="TP", units="mg/L",
    sources=True, load_factor=2.446576, flux_units="kg/day",
    B=199, rng=1,                                           # use B >= 499 for published p-values
)
print(rep.summary())
rep.figure("quickstart_report.png")
print("\nfigure: quickstart_report.png")
print(f"true trend -20% per decade; flow- and storage-adjusted estimate {rep.row()['sponge_trend']:+.0f}% per decade")
