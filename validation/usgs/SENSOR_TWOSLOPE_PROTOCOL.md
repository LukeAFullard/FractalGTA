# Two-slope noise option on new sensor records: protocol

Written before any of these records was downloaded, and while the simulation check
(`validation/simulation/twoslope_calibration.py`) was running, before any of its results were seen.

## Why

`noise="twoslope"` lets the noise spectrum of a dense (daily) record have two slopes: a steep one at short periods
(storms and their recessions) and a flatter one at long periods, with the break between them estimated. Bilinear
log-log spectra of this kind are documented for stream chemistry (Kirchner and Neal 2013; Aubert et al. 2014). The
three numbers (long-period slope, short-period slope, break) are estimated from each record, as β is for the single
power law, and redrawn in every bootstrap replicate.

The idea was prompted by the New Zealand sensor records (validation/nz/SENSOR_RESULTS.md), so those records cannot
test it. This test uses sensor records that have not been used anywhere in this repository.

## Records

USGS continuous nitrate sensors: daily means (statistic 00003) of parameter 99133 (nitrate plus nitrite, in situ,
mg/L as N), with daily mean discharge (parameter 00060) at the same site, from NWIS daily values.

- **Window:** water years 2022–2024 (1 October 2021 to 30 September 2024, 1,096 days). Three years, as in the New
  Zealand sensor test and the simulation check.
- **Candidates:** from the NWIS site catalogue, queried for each of the 50 states, DC and Puerto Rico: stream sites
  (site type starting "ST") with daily-mean series of both 99133 and 00060 that begin on or before 1 October 2021
  and end on or after 30 September 2024.
- **Order:** candidates sorted by site number, then put in random order by
  `numpy.random.default_rng(20261220).permutation`.
- **Selection:** walk that order and download each site's two daily series for the window. Keep the site if at
  least 85% of the window's days have both an approved nitrate value above 0 and an approved discharge value above 0
  (approval code "A"). Stop at 30 kept sites, with at most 6 from one state (further sites from a state that already
  has 6 are skipped). If fewer than 30 pass, all that pass are used.
- Only the presence of values is looked at during selection.

**Daily series.** The complete days (both values present and above 0): log10 nitrate and the day's discharge.
Discharge on other days of the window is filled by linear interpolation for the flow terms, as in the New Zealand
sensor test.

## Test (scored)

**Placebo test**, as in validation/nz/SENSOR_PROTOCOL.md question 1:

- 12 placebos per record: independent synthetic daily 1/f^b series (b = 0.5, 1.0, 1.5; 4 draws each), taken on the
  record's complete days. Seeds from the site number.
- Two designs:
  - as measured: intercept and 2 harmonics;
  - flow-adjusted: as measured plus log Q, (log Q)² and log Q × time (the same flow terms as the New Zealand test).
- `signal_test`, B = 199, run two ways on every placebo:
  - **default** (single power law);
  - **two-slope**: `noise="twoslope"`, which builds its own engine for each placebo, as a user's call would.

**Criterion P1**, for each design and each test: the false-positive rate at α = 0.05 is at most 7.5%, and its 95%
interval (2,000 resamples of whole records) includes 5%.

## Reported without a criterion

For each record, flow-adjusted design, the record's own trend:

- the width of the trend's 95% interval, two-slope over default;
- the best-fitting two-slope shape;
- the share of the two-slope posterior weight held by the kept shapes.

## What follows from the result

- `noise="twoslope"` is documented as an option for dense (daily) records only if both of these pass:
  - the simulation criterion of `twoslope_calibration.py`, for every noise;
  - P1 here, for both designs.
- Otherwise it is reported as failed in docs/validation.md, and it is not offered. It is not changed and rerun on
  these records.
- The default test is unchanged either way. Its P1 result here is reported too, and a failure is reported as a
  failure of the default.

References: Kirchner, J. W. and Neal, C. (2013), PNAS 110, 12213–12218, doi:10.1073/pnas.1304328110. Aubert, A. H.
et al. (2014), Environmental Science & Technology 48, doi:10.1021/es403723r.
