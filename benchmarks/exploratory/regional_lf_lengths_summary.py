"""Record-length study summary (plan Appendix C [P1]): size and minimum detectable trend rate.

Trend rates are in units of the series' standard deviation over a 10-year window, per decade.
The test statistic is linear in the trend, so power at any rate is computed from the stored noise
terms: t(rate) = (rate * u * T/10 + num) / den, with u the 10-year SD for that beta.
"""
import sys
import numpy as np, pandas as pd

d = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "regional_lf_lengths.csv")
RATES = np.round(np.arange(0.0, 4.001, 0.01), 2)
METHODS = [("known", "best possible: known noise level"), ("lf_true", "slow-pattern test, true null law"),
           ("c_single_bayes", "site alone (Bayes)"), ("c_eb_b", "regional EB + beta unc."),
           ("c_hier", "hierarchical"), ("c_rob", "robust prior"), ("c_max", "cautious max rule")]


def power_curve(g, method, u):
    T = g.T_yr.values; num = g.num.values; den = g.den.values
    if method == "known":
        sd0 = np.std(num)
        return np.array([np.mean(np.abs(r * u * T / 10 + num) > 1.96 * sd0) for r in RATES])
    if method == "lf_true":
        c = np.quantile(np.abs(num / den), 0.95)
    else:
        c = g[method].values
    return np.array([np.mean(np.abs((r * u * T / 10 + num) / den) > c) for r in RATES])


def mdr(curve, target=0.8):
    k = np.argmax(curve >= target)
    return RATES[k] if curve[k] >= target else np.nan


rows = []
for (b, n), g in d.groupby(["beta", "n"]):
    u = g.sd10.mean()
    yrs = n / 12
    r = {"beta": b, "years": yrs, "sites": len(g)}
    for m, lab in METHODS:
        cur = power_curve(g, m, u)
        r[f"size_{m}"] = 100 * cur[0]
        r[f"mdr_{m}"] = mdr(cur)
    r["size_mk"] = 100 * np.mean(g.mk_p_0 < 0.05)
    rows.append(r)
res = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print("False-positive rate % (target 5; MC SE ~0.6 pp):")
print(res.pivot(index="beta", columns="years", values=[f"size_{m}" for m in ("lf_true", "c_single_bayes", "c_eb_b", "c_hier", "c_rob", "c_max", "mk")]).round(1).to_string())
print("\nMinimum detectable trend at 80% power, in 10-year SDs per decade (NaN = not reached by 4.0):")
for m, lab in METHODS:
    print(f"\n  {lab}")
    print(res.pivot(index="beta", columns="years", values=f"mdr_{m}").round(2).to_string())
print("\nSame, as total change over the record (in 10-year SDs), for the regional EB + beta unc. method:")
res["total_eb"] = res.mdr_c_eb_b * res.years / 10
print(res.pivot(index="beta", columns="years", values="total_eb").round(2).to_string())
