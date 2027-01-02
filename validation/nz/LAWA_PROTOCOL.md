# LAWA North Island records by region: protocol

Written and committed **before any water-quality value from these files was read**. What had been looked at:
- the files' column names and dataset notes;
- the number of rows per region and indicator;
- site names and coordinates, used to count pairings with CAMELS-NZ gauges.

The git history of this file is the record of that. Results go in `LAWA_RESULTS.md` next to this file, whatever
they are.

## Why

The first New Zealand test (`PROTOCOL.md`, `RESULTS.md`) had records from two regions only, because most council
servers could not be read automatically. The LAWA download files hold the State of the Environment monitoring of
every North Island region, harmonised by LAWA. Three questions:

1. **Do regions differ** in the properties the method depends on: persistence (β), the white-noise (nugget)
   share and the trend a record can detect?
2. **Do the p-values hold** on records the method has not seen (the placebo test again)?
3. **What does each region's pooled trend look like** with `regional_test` (descriptive)?

## What is frozen

The package `fgta_wq` and its defaults as of the commit that adds this file. Nothing in the method is changed
because of these records. A failed criterion is reported as failed.

## Data

- **Water quality**: "LAWA River Water Quality Monitoring Data_North Island 1of3, 2of3, 3of3", published 28 October
  2026 (CC BY 4.0; data sourced from LAWA and LAWA partner agencies). Nine regions: Northland, Auckland, Waikato,
  Bay of Plenty, Gisborne, Hawke's Bay, Taranaki, Manawatū-Whanganui, Wellington. Samples 2004–2025. The `Value`,
  `Units` and `Censor_Symbol` columns are used. These are LAWA's harmonised values.
- **Discharge**: CAMELS-NZ daily streamflow (to 2024-03-31), as before.
- **Region**: the file's `Region` column (the regional council or unitary authority boundary).
- **Pairing**: a LAWA site is paired with a CAMELS-NZ gauge in either case:
  - it is within 0.25 km of the gauge;
  - it is within 1.5 km and the first word of its `SiteID` (the river) is the first word of the gauge name.

  Northland and Hawke's Bay sites are identified by number only, so they pair by the first case. Where several
  sites pair with one gauge, the one with the most sample dates for that constituent is used.
- **Constituents**:

  | Code | LAWA indicator | Scale |
  | :--- | :--- | :--- |
  | NO3 | Total oxidised nitrogen; Nitrate nitrogen for a site that has no TON | log10 |
  | NH4 | Ammoniacal nitrogen | log10 |
  | TN | Total nitrogen | log10 |
  | TP | Total phosphorus | log10 |
  | DRP | Dissolved reactive phosphorus | log10 |
  | TURB | Turbidity (NTU). FNU values are not mixed in. | log10 |
  | ECOLI | E. coli | log10 |
  | CLAR | Clarity (black disc) | log10 |

  Dissolved oxygen is not in the files.
- **Rules**, as before:
  - one value per day (the median);
  - "<" values are non-detects at the reported value; ">" values are dropped;
  - non-positive values are dropped from the log10 constituents;
  - at least 100 sample dates over at least 10 years, with discharge on the sample date;
  - discharge on at least 90% of days from 6 years before the first sample to the last;
  - samples after the end of the discharge record are dropped.

  A record that fails a rule is listed as excluded, with the reason.

## Analyses

**1. Description by region** (no criterion). Each record gets `site_report` with its defaults. Records with more
than 60% non-detects are skipped, as in the site-report script used for the earlier records. For each region:
- the medians of sample dates, years, samples per year and censored share;
- the medians of β, the nugget share and the detectable trend (as measured, and flow- and storage-adjusted);
- the share of records with C > 0.90.

**2. Do regions differ?** The test is fixed here.
- *Quantities:* β, the nugget share, and log10 of the flow- and storage-adjusted detectable trend.
- *Unit:* the gauge. Records at one gauge share its hydrology.
- *Score:* each record's value minus the median of its constituent over all records, so that the mix of
  constituents does not drive the result. A gauge's score is the mean over its records.
- *Statistic:* Kruskal–Wallis H across the regions with at least 3 gauges.
- *p-value:* from 9,999 permutations of the region labels across gauges.
- *Adjustment:* Holm, across the three quantities.
- Each region's median score is reported with a 90% interval from 2,000 bootstraps over its gauges.

*Interpretation:* a single record's β is uncertain by about ±0.2, so a difference smaller than that between
regional medians needs many gauges to show. Neighbouring regions share climate, so gauges are not fully
exchangeable. A significant H says regions differ, not why.
- **Context only, not tested:** each region's median record length, samples per year, catchment size and the
  share of pasture in the catchment (CAMELS-NZ attributes).

**3. Placebo test** (`trend_designs.py placebo`, 12 placebos per record, B = 199). It uses records at gauges not in
the first New Zealand set, with at most 40% non-detects.
- *P1, for each of the three `site_report` designs:* a false-positive rate at α = 0.05 of at most 7.5%, with a
  record-resampling 95% interval that includes 5%.
- The rate by region is reported, with no criterion.

**4. Regional pooled trends** (descriptive). `regional_test` (B = 199) is run for each region and constituent with
at least 4 records, on the flow- and storage-adjusted design. For each it reports:
- the random-effects pooled trend in % per decade, with its 95% interval and p;
- the cross-site coherence;
- the share of site estimates in the modal direction.

C_T is not reported (validation §8).

*Amended 2 January 2027, after the results.* A study of the pooling weights showed that 199 draws are too few for a stable pooled estimate.
Analysis 4 was run again with the number of draws that `RegionalResult.draws_needed(0.05)` asks for (at least 499), by a rule
fixed before any new value was seen ([POOLING_WEIGHTS_PROTOCOL.md](../simulation/POOLING_WEIGHTS_PROTOCOL.md), amendment 15). The first rows
are kept in `lawa/regional_rows_B199.csv`.

## What follows from the result

A failed criterion is reported as failed, here and in `docs/validation.md`. It is not fixed by changing the
method and re-running on these records.
