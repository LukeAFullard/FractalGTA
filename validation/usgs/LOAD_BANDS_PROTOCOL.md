# Load bands: variance that grows with flow — protocol

Written before any code for the change existed and before any of the records below were downloaded. Only the NWIS
site catalogue (metadata) was queried, to confirm that enough records exist.

## Why

Against loads measured by sensors in New Zealand rivers, the 90% band of the annual load from monthly grabs
covered the truth in 54–72% of water years, and the misses were mostly underestimates (docs/validation.md §19).

An exploratory diagnostic on those same records compared the true daily concentration with the model's daily band.
The model was fitted to one monthly grab replicate of each of the 18 records of at least 3 years. It was done after
the result above and is disclosed as such:

- On most records the daily band has about the right width away from grab days. The variance ratio of the true
  error to the model's variance was 0.4–1.8 on 16 of 18 records.
- **High-flow days are where it fails.** On the 10% of days with the highest flow, true concentration was about
  20% above the model (+0.075 log10 for nitrate, +0.087 for TP). For TP the variance ratio there was 2.45.
- A few records dominate the annual misses. Two of them are flashy streams where concentration peaks within the
  day, which no daily model can follow.

Those 18 records showed the problem, so they cannot test a fix. This protocol tests one on new records.

## The change

**Variance that grows with flow.** The noise of the default model, σ²(K_β + η I), becomes

```
Cov(e) = σ² S (K_β + η I) S,    S = diag(exp(γ x / 2))
```

- x is log discharge on the day, standardised over the sample days (mean 0, SD 1), as the `flow` column of
  `flow_features` is. So the average variance is unchanged and γ only redistributes it: at one SD above mean flow
  the noise variance is exp(γ) times that at mean flow.
- γ is estimated from the grab record, like β and η. It lies on a grid from −1.5 to 1.5 in steps of 0.25, with a
  uniform prior. It is integrated over in the bands as β and η are.
- On the daily grid, x is clamped to its range over the sample days. The variance function is not extrapolated
  beyond the flows the grabs saw.

**The variation enters the load.** In the default, the nugget counts as measurement error and is left out of the
daily load. Under this change it counts as real concentration variation (`nugget_in_load=True`), scaled by S on
each day like the rest of the noise.

**Reasons.**

- Concentration is more variable at high flow: flushing, dilution and hysteresis within storms. This is well
  documented for C–Q relations. A variance function of a covariate is the standard way to model it (Carroll and
  Ruppert 1988).
- Loads are back-transformed from logs. The mean of 10^c grows with the variance of c, so too little variance on
  the high-flow days that carry the load makes loads too low as well as bands too narrow (Ferguson 1986; Cohn et
  al. 1989). One mechanism thus addresses both failures seen.
- Grab-scale scatter in sensor-free records is mostly real concentration variation, not laboratory error, and real
  variation belongs in the load.

**Not addressed** (they stay documented limits): concentration peaks within the day; how long a storm's effect
lasts (monthly grabs cannot measure it); C–Q shapes the flow terms do not capture.

## Checks of the implementation (before any record is downloaded)

- **I1.** With γ fixed at 0 and the nugget left out of the load, the bands are those of the current
  `decompose_bands`, draw for draw with the same seed.
- **I2. Simulation, the model true.** Daily records of 4 and 10 years from the changed model with γ = 0, 0.5 and 1
  (β = 1, nugget fraction 0.2, an annual cycle, flow from a synthetic log-discharge series with storms), sampled
  by monthly grabs. 100 records per cell. Pass:
  - the 90% band of the water-year load covers the true load in 85–95% of water years in every cell;
  - the posterior median of γ is within 0.3 of the truth in the median record.

  I2 checks the code, not the claim about rivers. If it fails, the implementation is corrected and I2 rerun before
  the test below. Any such correction is disclosed.

## Records

USGS continuous nitrate sensors: 15-minute values (NWIS instantaneous values) of parameter 99133 with discharge
(00060) at the same site.

- **Window:** water years 2022–2025 (1 October 2021 to 30 September 2025).
- **Candidates:** from the NWIS site catalogue, queried for each of the 50 states, DC and Puerto Rico. Stream sites
  with instantaneous-value series of both parameters that begin on or before the window's start and end on or after
  its end: 79 sites in 18 states (catalogue count, no values looked at).
- **Order:** sorted by site number, then put in random order by `numpy.random.default_rng(20261223).permutation`.
- **Selection:** walk that order. Download each site's two series for the window. Keep a site if at least 3 of the 4
  water years each have at least 300 complete days. A complete day has at least 90% of its expected readings with
  approved ("A") values of both, above 0. Stop at 30 kept sites, at most 6 per state. Only the presence of values is
  looked at.
- Sites used earlier in this repository are candidates like any other. No load of any of them has been estimated
  or compared before; the nitrate of some was used in a trend placebo test (§19).

## Test

As `validation/nz/high_frequency_loads.py`, which produced the New Zealand result. Its design is kept so the two
results can be compared.

- **Truth:**
  - daily load = mean over the day of C × Q, on complete days;
  - water-year load = sum over the complete days of a water year (October–September) with at least 300 of them.
- **Grabs:**
  - monthly: day D of every month at 12:00 local time, the nearest reading with both values within 2 hours,
    D = 5, 12, 19, 26 (4 replicates);
  - weekly: Tuesday or Thursday of every week at 12:00 (2 replicates).
- **Estimate:** `decompose_bands` (B = 200, trend, 2 harmonics) on log10 concentration, with blocks flow (log Q,
  (log Q)²) and sponge (storage terms of 90 and 1095 days) from the record's own daily mean discharge. The estimated
  daily load is summed over the same complete days as the truth.
- **Two methods on the same grabs:**
  - the current default;
  - the changed model.

## Criteria (both grab schemes, water-year loads)

- **LB1, coverage.** For the changed model, the share of water-year loads inside their 90% band is between 80% and
  97%. Bands too wide to be useful fail as well as bands too narrow.
- **LB2, accuracy.** The median absolute error of the changed model's median water-year load, 100 × |estimate /
  truth − 1|, is at most 1.1 times that of the current default.

Water-year units share sites and replicates, so each rate is reported with a 95% interval from 2,000 resamples of
whole sites.

## What follows

- **LB1 and LB2 pass for both monthly and weekly grabs:** the change becomes the default for loads in
  `decompose_bands` and `site_report`, and docs/validation.md reports it.
- **Otherwise:** it is reported as failed and not adopted. The current bands stay, with their documented limit. The
  change is not altered and rerun on these records.
- Either way the current default's coverage on these records is reported. It is the first test of the bands on
  measured loads outside New Zealand.

## Reported without a criterion

- Coverage and error for each method, by grab scheme, by site and by flow class of the water year (wet, middle,
  dry thirds of annual mean flow).
- The changed model's γ for each record.
- Two partial variants, showing which part matters: variance with flow but the nugget left out of the load; the
  nugget in the load without variance with flow.

## References

- Carroll, R. J. & Ruppert, D. (1988). *Transformation and Weighting in Regression*. Chapman and Hall.
- Cohn, T. A., DeLong, L. L., Gilroy, E. J., Hirsch, R. M. & Wells, D. K. (1989). Estimating constituent loads.
  *Water Resources Research* 25, 937–942.
- Ferguson, R. I. (1986). River loads underestimated by rating curves. *Water Resources Research* 22, 74–76.
