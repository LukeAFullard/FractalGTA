"""Run time and peak memory of one site_report on a synthetic 30-year record of N sample dates with daily flow
(docs/user_guide.md section 14).

Usage: python run_time.py N [B]        Set OMP_NUM_THREADS to choose the number of cores."""
import sys, time, resource
import numpy as np
import fgta_wq as fw
from fgta_wq import report as R

N = int(sys.argv[1]); B = int(sys.argv[2]) if len(sys.argv) > 2 else 499
rng = np.random.default_rng(1)
days = np.arange(30 * 365 + 6 * 365)
lq = np.convolve(rng.standard_normal(days.size), np.exp(-np.arange(60) / 10), "same")
q = np.exp(0.5 * lq / lq.std())
t = np.sort(rng.choice(np.arange(6 * 365, days.size), N, replace=False)).astype(float)
x = fw.simulate_daily(0.9, days.size, rng)
y = 0.3 * np.log10(q[t.astype(int)]) + 0.5 * x[t.astype(int)] / x.std() + 0.2 * rng.standard_normal(N)

timers = {}
def wrap(mod, name):
    f = getattr(mod, name)
    def g(*a, **k):
        t0 = time.time(); r = f(*a, **k)
        timers[name] = timers.get(name, 0) + time.time() - t0
        return r
    setattr(mod, name, g)
for nm in ("signal_test", "step_scan", "decompose_bands", "flow_memory", "ttd_profile", "load_apportionment",
           "censored_signal_test", "FractalEngine"):
    if hasattr(R, nm):
        wrap(R, nm)
t0 = time.time()
rep = fw.site_report(t, y, days.astype(float), q, B=B, name="bench", what="X", units="mg/L")
tot = time.time() - t0
print(f"N={N} B={B} total {tot:.1f}s peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6:.2f} GB")
print({k: round(v, 1) for k, v in timers.items()}, "errors:", rep.errors)
