"""Real data: regional (Chesapeake) pooled trends, C-Q drift and beta, per species.

Region: the 9 Chesapeake Bay tributary sites (Kansas excluded: different region, and its weather is not shared).
For each species, `fgta_wq.regional_test` pools across the sites:
  trend_flow    flow-adjusted trend (level, season, logQ, logQ^2)            x1 = time (log10 / yr)
  trend_sponge  sponge-normalised trend (+ S90, S1095)                        x1 = time
  cq_drift      gradual change of the C-Q slope (sponge model + trend in X0)  x1 = logQ x time
Reported for each: cross-site coherence of the fractal noise, the common (GLS) and random-effects pooled estimate
with bootstrap CI and p, the naive independent meta-analysis (for comparison), and the regional beta.
Slopes are converted to % per decade (log10 species). DO is in mg/L, so its trend is in mg/L per decade.

The pooled estimates depend a little on the random draws. With SEED_ERROR, a test that needs more than B draws for a
seed error of SEED_ERROR standard errors (RegionalResult.draws_needed) is run again with that number. SEED_LABEL: another
set of seeds, written to regional_rows_<SEED_LABEL>.csv, as a check (simulation/POOLING_WEIGHTS_PROTOCOL.md, 15).

Usage: python regional.py CACHE [B] [SEED_ERROR] [SEED_LABEL] > regional_output.txt      documented run: 499 0.05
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
import usgs_data as ud  # noqa: E402
import fgta_wq as fw  # noqa: E402
from fgta_wq.design import harmonics, trend_column  # noqa: E402

REGION = [s for s in ud.SITES if s[2] != "Kansas"]


def pooled(sites, B, label, seed_error=None):
    """regional_test with B draws, or with the number that seed_error asks for if that is larger."""
    r = fw.regional_test(sites, B=B, rng=zlib.crc32(label.encode()))
    if seed_error and r.draws_needed(seed_error) > B:
        r = fw.regional_test(sites, B=r.draws_needed(seed_error), rng=zlib.crc32(label.encode()))
    return r


def draws_columns(r):
    """B, and the pooled estimates and SEs in the units of the fit, for comparing runs with different draws."""
    return dict(B=r.B, seed_sd_common=r.common.seed_sd / r.common.se,
                **{f"{e.name}_{k}_fit": v for e in (r.common, r.random) for k, v in (("est", e.estimate), ("se", e.se))})


def per_decade(v, sp):
    return 10 * v if sp == "DO" else fw.pct_per_decade(v)


if __name__ == "__main__":
    cache = Path(sys.argv[1])
    B = int(sys.argv[2]) if len(sys.argv) > 2 else 499
    seed_error = float(sys.argv[3]) if len(sys.argv) > 3 else None
    tag = sys.argv[4] if len(sys.argv) > 4 else ""
    rows, site_rows = [], []
    unit = lambda sp: "mg/L/dec" if sp == "DO" else "%/dec"
    print(f"# Chesapeake regional pooling (fgta_wq.regional_test, B = {B}"
          + (f" or more, for a seed error of {seed_error:g} standard errors" if seed_error else "")
          + f"); {len(REGION)} candidate sites per species")
    for sp in ud.SPECIES:
        data = {}
        for w, q, lab in REGION:
            d = ud.load_series(w, q, sp, cache)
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
            r = pooled(sites, B, f"b2{sp}{test}{tag}", seed_error)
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
                  f"({r.beta_mu_ci95[0]:.2f}-{r.beta_mu_ci95[1]:.2f}), tau_beta {r.beta_tau:.2f}"
                  + (f"; B = {r.B}" if seed_error else ""))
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
                             random_tau=r.random.tau, **draws_columns(r)))
    pd.DataFrame(rows).to_csv(HERE / f"regional_rows{'_' + tag if tag else ''}.csv", index=False)
    if not tag:
        pd.DataFrame(site_rows).to_csv(HERE / "regional_sites.csv", index=False)
