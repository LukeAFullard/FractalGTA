"""Sampling frequency vs record length (plan Appendix C [P1]): size and minimum detectable trend rate.

Input: the CSV written by `regional_lf.py freq`. Rates are in 10-year SDs per decade; power at any
rate comes from the stored noise terms, t(rate) = (rate * u * T/10 + num) / den, with u the mean
10-year SD for that beta (as in regional_lf_lengths_summary.py). Calibration here is single-site
Bayes (no regional pooling), so the numbers isolate the effect of the sampling design.
"""
import sys
import numpy as np, pandas as pd

d = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "regional_lf_freq.csv")
RATES = np.round(np.arange(0.0, 6.001, 0.01), 2)
ORDER = ["quarterly", "monthly", "fortnightly", "weekly"]


def curve(g, method, u):
    T, num, den = g.T_yr.values, g.num.values, g.den.values
    if method == "known":
        sd0 = np.std(num)
        return np.array([np.mean(np.abs(r * u * T / 10 + num) > 1.96 * sd0) for r in RATES])
    c = np.quantile(np.abs(num / den), 0.95) if method == "lf_true" else g[method].values
    return np.array([np.mean(np.abs((r * u * T / 10 + num) / den) > c) for r in RATES])


def mdr(cur, target=0.8):
    k = np.argmax(cur >= target)
    return RATES[k] if cur[k] >= target else np.nan


rows = []
for (b, f, y), g in d.groupby(["beta", "freq", "years"]):
    u = d[d.beta == b].groupby("rep").sd10.first().mean()
    r = {"beta": b, "freq": f, "years": y, "n": int(g.n.median()), "reps": len(g)}
    for m in ("known", "lf_true", "c_single_bayes"):
        cur = curve(g, m, u)
        r[f"size_{m}"] = 100 * cur[0]; r[f"mdr_{m}"] = mdr(cur)
    rows.append(r)
res = pd.DataFrame(rows)
res["freq"] = pd.Categorical(res.freq, ORDER, ordered=True)
pd.set_option("display.width", 250)
print("Samples per record (median):")
print(res.pivot_table(index="freq", columns="years", values="n", observed=True).astype(int).to_string())
print("\nFalse-positive rate %, single-site Bayes calibration (target 5):")
print(res.pivot_table(index=["beta", "freq"], columns="years", values="size_c_single_bayes", observed=True).round(1).to_string())
for m, lab in (("known", "best possible: known noise level"), ("lf_true", "slow-pattern test, true null law"),
               ("c_single_bayes", "slow-pattern test, single-site Bayes calibration")):
    print(f"\nMinimum detectable trend at 80% power (10-year SDs per decade), {lab}:")
    print(res.pivot_table(index=["beta", "freq"], columns="years", values=f"mdr_{m}", observed=True).round(2).to_string())
