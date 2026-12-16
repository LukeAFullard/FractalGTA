"""Roadmap B2, real data: regional (Chesapeake) pooled trends, C-Q drift and beta, per species.

Region: the 9 Chesapeake Bay tributary sites (Kansas excluded: different region, and its weather is not shared).
For each species, `fgta_wq.regional_test` pools across the sites:
  trend_flow    flow-adjusted trend (level, season, logQ, logQ^2)            x1 = time (log10 / yr)
  trend_sponge  sponge-normalised trend (+ S90, S1095)                        x1 = time
  cq_drift      gradual change of the C-Q slope (sponge model + trend in X0)  x1 = logQ x time (B1)
Reported for each: cross-site coherence of the fractal noise, the common (GLS) and random-effects pooled estimate
with bootstrap CI and p, the naive independent meta-analysis (for comparison), and the regional beta.
Slopes are converted to % per decade (log10 species). DO is in mg/L, so its trend is in mg/L per decade.

Usage: python regional_usgs.py CACHE [B] > regional_usgs_output.txt
"""
from __future__ import annotations

import os
import sys
import zlib
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_usgs_fgta_wq as ru  # noqa: E402
import fgta_wq as fw  # noqa: E402
from fgta_wq.design import harmonics, trend_column  # noqa: E402

REGION = [s for s in ru.SITES if s[2] != "Kansas"]


def per_decade(v, sp):
    return 10 * v if sp == "DO" else fw.pct_per_decade(v)


if __name__ == "__main__":
    cache = Path(sys.argv[1])
    B = int(sys.argv[2]) if len(sys.argv) > 2 else 499
    rows, site_rows = [], []
    unit = lambda sp: "mg/L/dec" if sp == "DO" else "%/dec"
    print(f"# Chesapeake regional pooling (fgta_wq.regional_test, B = {B}); {len(REGION)} candidate sites per species")
    for sp in ru.SPECIES:
        data = {}
        for w, q, lab in REGION:
            d = ru.load_series(w, q, sp, cache)
            if d is not None:
                data[lab] = d
        if len(data) < 3:
            continue
        for test in ("trend_flow", "trend_sponge", "cq_drift"):
            sites = {}
            for lab, (g, t, y, feats, _, _) in data.items():
                base = [np.ones(t.size), harmonics(t, 2), feats["flow"]]
                if test == "trend_flow":
                    sites[lab] = (t, y, np.column_stack(base), trend_column(t))
                elif test == "trend_sponge":
                    sites[lab] = (t, y, np.column_stack(base + [feats["sponge"]]), trend_column(t))
                else:
                    X0 = np.column_stack(base + [feats["sponge"], trend_column(t)])
                    sites[lab] = (t, y, X0, fw.cq_drift(t, feats["flow"][:, 0]))
            r = fw.regional_test(sites, B=B, rng=zlib.crc32(f"b2{sp}{test}".encode()))
            conv = (lambda v: 10 * v) if test == "cq_drift" else (lambda v, sp=sp: per_decade(v, sp))
            u = "per decade" if test == "cq_drift" else unit(sp)
            print(f"\n## {sp} {test}  ({len(sites)} sites; estimates in {u})")
            for s in r.sites:
                site_rows.append(dict(species=sp, test=test, site=s.name, n=s.n, estimate=s.estimate, se=s.se,
                                      p_boot=s.p_boot, shrunken=s.shrunken, shrunken_se=s.shrunken_se,
                                      beta=s.beta, beta_pooled=s.beta_pooled, nugget_fraction=s.nugget_fraction,
                                      weight_common=s.weight_common))
            n_sig = sum(s.p_boot < 0.05 for s in r.sites)
            print(f"sites with p_boot < 0.05: {n_sig}/{len(r.sites)}; site estimates: "
                  + ", ".join(f"{s.name} {conv(s.estimate):+.3g} (w {s.weight_common:+.2f})" for s in r.sites))
            print(f"coherence rho = {r.rho_exchangeable:.2f} (raw {r.rho_raw:.2f}); regional beta {r.beta_mu:.2f} "
                  f"({r.beta_mu_ci95[0]:.2f}-{r.beta_mu_ci95[1]:.2f}), tau_beta {r.beta_tau:.2f}")
            for e in (r.common, r.random, r.naive):
                print(f"  {e.name:7s} {conv(e.estimate):+8.3g} (95% CI {conv(e.ci95[0]):+.3g} to {conv(e.ci95[1]):+.3g})"
                      f"  p = {e.p:.4f}" + (f"  tau = {conv(e.tau):.3g}"
                                            if e.name == "random" else ""), flush=True)
            rows.append(dict(species=sp, test=test, K=len(sites), n_sig_sites=n_sig, rho=r.rho_exchangeable,
                             rho_raw=r.rho_raw, beta_mu=r.beta_mu, beta_mu_lo=r.beta_mu_ci95[0],
                             beta_mu_hi=r.beta_mu_ci95[1], beta_tau=r.beta_tau,
                             **{f"{e.name}_{k}": v for e in (r.common, r.random, r.naive)
                                for k, v in (("est", conv(e.estimate)), ("lo", conv(e.ci95[0])),
                                             ("hi", conv(e.ci95[1])), ("p", e.p))},
                             random_tau=r.random.tau))
    pd.DataFrame(rows).to_csv(HERE / "regional_usgs_rows.csv", index=False)
    pd.DataFrame(site_rows).to_csv(HERE / "regional_usgs_sites.csv", index=False)
