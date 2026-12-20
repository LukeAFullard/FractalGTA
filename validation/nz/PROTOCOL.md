# New Zealand records: protocol

Written and committed **before any water-quality values from these sites were downloaded** (site lists and
coordinates had been listed; measurement names are listed before any value is fetched). The git history of this file is the record of that.
Results go in `RESULTS.md` next to this file, whatever they are.

## Why

All real-river evidence so far is from US rivers. New Zealand rivers are steeper, smaller and wetter, sampled
monthly by regional councils, and reported on the LAWA scale. Two questions:

1. **Do New Zealand records look different** in the properties the method depends on: sampling, censoring,
   persistence (β), the white-noise (nugget) share, how much flow explains, and the trend each record can detect?
2. **Do the p-values hold** on them (the placebo test of the out-of-sample protocol)?

## What is frozen

The package `fgta_wq` and its defaults as of the commit that adds this file. Nothing in the method is changed
because of these records; if a criterion fails, it is reported as failed.

## Data

- **Water quality**: regional council Hilltop servers, the sources LAWA draws on, for the six councils whose servers
  answered: Northland, Taranaki, Wellington, Tasman, Marlborough and Canterbury.
- **Discharge**: CAMELS-NZ daily streamflow (Bushra et al. 2025, CC BY 4.0).
- **Pairing**: a council site is paired with a CAMELS-NZ gauge when it lies within 1.5 km of the gauge and the first
  word of both names is the same (the river), after removing a leading two-letter station-type code (Tasman names
  start "HY", "WQ" and so on). Canterbury's server names sites by code only: there, surface-water sites (codes
  starting "SQ") within 0.25 km of a gauge are paired. Where several council sites pair with one gauge, the one with
  the most sample dates for that constituent is used (a count, not a value).
  (Amended before any value was fetched, after the first pairing pass showed the station-type codes.)
- **Constituents**, as close to the US set as the servers allow: nitrate-nitrite or nitrate nitrogen (NO3),
  ammoniacal nitrogen (NH4), total phosphorus (TP), dissolved reactive phosphorus (SRP), turbidity (TURB),
  dissolved oxygen concentration (DO). Each server's measurement name for each is chosen from the names alone and
  listed in the inventory output. Positive constituents on a log10 scale, DO linear, as for the US records.
- **Rules** (as for the US records): samples 1995-01-01 to 2024-12-31, one value per day (the median, as
  `usgs_data.tidy_samples` does), "<" values as non-detects at the reported limit, ">" values dropped; at least 100 sample dates over at least 10 years;
  discharge on at least 90% of days from 6 years before the first sample to the last; samples on days without
  discharge dropped. A record that fails a rule is listed as excluded with the reason.

## Analyses

**1. Description** (no criterion). For every record, `site_report` with its defaults, and the same summary columns
as `validation/usgs/results_rows.csv`. Compared with the 77 US development records: sample dates, years, samples per
year, censored share, β (flow- and storage-adjusted design), nugget share, detectable trend (as measured and
flow- and storage-adjusted) and its ratio between the two (how much flow helps), and the share of records with
C > 0.90 for each design.

**2. Placebo test** (`trend_designs.py placebo` with the 12 placebos per record, B = 199), records with at most 40%
non-detects. For each of the three `site_report` designs:

- P1. False-positive rate at α = 0.05 at most 7.5%, and its record-resampling 95% interval includes 5%.

## What follows from the result

As for the US out-of-sample test: a failed criterion is reported as failed, here and in `docs/validation.md`, and is
not fixed by changing the method and re-running on these records.
