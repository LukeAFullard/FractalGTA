"""Test 6: what power gain do the REAL-data SE reductions imply?
Calibrate the effect size to the document's synthetic baseline power, then shrink SE by the observed real-world median."""
import numpy as np
from scipy import stats
from scipy.optimize import brentq

def power(ncp, df, a=0.05):
    c = stats.t.ppf(1 - a / 2, df)
    return stats.nct.sf(c, df, ncp) + stats.nct.cdf(-c, df, ncp)

cases = [("Gauged storage (USGS)", 0.08, 13, -0.188, 11, 0.90, -0.79),
         ("Ungauged twins (LAWA)", 0.10, 13, -0.127, 13, 0.42, -0.549),
         ("NZ 7d storm rain",      0.10, 13, -0.106, 12, None, None)]
for name, p0, df0, dse, df1, p_syn, dse_syn in cases:
    ncp0 = brentq(lambda d: power(d, df0) - p0, 1e-6, 10)
    p1 = power(ncp0 / (1 + dse), df1)
    msg = f"{name:24s} baseline {p0*100:4.1f}% -> {p1*100:5.1f}% with real median SE change {dse*100:+.1f}%"
    if p_syn:
        msg += f"   (synthetic gate claimed {p_syn*100:.0f}% with SE {dse_syn*100:+.0f}%: implied {power(ncp0/(1+dse_syn), df1)*100:.0f}%)"
    print(msg)
# SE reduction needed to reach 80% power from 8% baseline
ncp0 = brentq(lambda d: power(d, 13) - 0.08, 1e-6, 10)
need = brentq(lambda d: power(d, 11) - 0.8, 0.1, 8)
print(f"\nTo go from 8% to 80% power needs SE reduced by {(1-ncp0/need)*100:.0f}%")
