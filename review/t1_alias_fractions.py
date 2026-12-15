"""Test 1: fraction of variance of a daily-bandlimited 1/f^beta process above monthly Nyquist (1/60 d^-1).
The claim in Sec.1 gives one number per beta; here we show it depends on the low-frequency cutoff (record length)."""
import numpy as np
from scipy.integrate import quad

def frac_above(beta, fmin, fN=1/60, fmax=0.5):
    S = lambda f: f**-beta
    tot = quad(S, fmin, fmax, limit=200)[0]
    hi = quad(S, fN, fmax, limit=200)[0]
    return hi / tot

claimed = {0.25: 92.4, 0.5: 83.0, 0.75: 65.2, 1.0: 40.4, 1.25: 18.6, 1.5: 6.7}
print("beta  claimed   T=10yr  T=20yr  T=25yr  T=30yr  M=65536d")
for b, c in claimed.items():
    row = [frac_above(b, 1/(yr*365.25))*100 for yr in (10, 20, 25, 30)] + [frac_above(b, 1/65536)*100]
    print(f"{b:4.2f}  {c:6.1f}  " + "  ".join(f"{v:6.1f}" for v in row))
