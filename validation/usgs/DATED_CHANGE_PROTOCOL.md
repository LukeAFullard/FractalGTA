# Real dated changes: wastewater treatment upgrades — protocol

Written before any river concentration below was downloaded. Only these had been read when it was written: EPA
discharge monitoring reports (effluent loads), the NPDES outfall locations, and the USGS sample catalogue's counts
and date ranges (no values).

## Why

The trend and change tests are calibrated on trend-free records (placebo tests, docs/validation.md §13, §18, §20).
They find injected changes as predicted (§14). Neither shows that they find a **real** change of independently
known size, with its real complications: a change that is not a clean multiple of the record, sampling that was not
designed for it, and other things changing at the same time. This protocol tests that.

**Natural experiment.** Many municipal treatment plants cut their nitrogen or phosphorus discharge sharply after
2009, when new nutrient limits took effect (enhanced nutrient removal in the Chesapeake watershed, phosphorus limits
in the Midwest, and others). Each plant reports its effluent load every month (EPA discharge monitoring reports,
DMRs). The date and size of the cut are therefore known from records independent of the river samples. Where a USGS
gauge downstream has a long sample record, mass balance predicts how much the river's concentration should change,
and when.

## Data

- **Effluent:** EPA ECHO state DMR files, fiscal years 2009–2026 (October 2008 onward), all states. Monthly load of
  total nitrogen (parameter 00600) and total phosphorus (00665) per permit, from external outfalls at the effluent
  monitoring location: the reported monthly-average load (lb/d or kg/d) or monthly total (lb or kg per month), else
  monthly-average concentration × monthly-average flow. Outfalls are summed per permit.
  - Cleaning, fixed now: monthly loads ≤ 0, or above 10 times the permit's median monthly load for that parameter
    (unit errors, visible in the files), are removed.
- **Outfall locations:** EPA ECHO NPDES outfall layer (latitude and longitude of each outfall).
- **River:** USGS samples of total nitrogen (00600 or 62855; else 00625 + 00631 from the same sample) or total
  phosphorus (00665), unfiltered, and the gauge's daily mean discharge (00060), water years 2009–2025. Fetched with
  `validation/usgs/usgs_data.py`, as in §18.
- **Basins and river network:** the USGS Network-Linked Data Index (NLDI).

## Cases

A case is one gauge and one constituent (TN or TP). Selection uses effluent loads, discharge, sample counts and the
river samples **before** the change only. Nothing after the change is looked at until the test runs.

1. **Effluent events.** For each permit and constituent, on its monthly loads: for every month m with 24 months of
   record before and 30 after, pre = median of months m−24 … m−1, post = median of months m+6 … m+29 (the first 6
   months after m are a transition). The permit's event is the month m with the smallest post / pre. It counts if
   post / pre ≤ 0.6 and pre − post ≥ 25 kg/d (TN) or 2.5 kg/d (TP).
2. **Gauges downstream.** For each event, the outfall is placed on the NLDI network and navigated downstream on the
   main stem for up to 300 km. A USGS site found there is a candidate if:
   - it has daily discharge on at least 90% of the days of water years 2009–2025;
   - the sample catalogue shows at least 24 samples of the constituent, from at least 3 different years, both before
     the event month and after the transition (catalogue counts only).
3. **Total upstream load.** All outfalls inside the gauge's NLDI basin, from any state, are summed month by month
   into the total point-source load upstream, T(m). A permit whose record does not span the window is allowed only if
   it carries less than 10% of the pre-event total; otherwise the case is dropped (a gap would look like a cut). The
   gauge-level event is found on T(m) by the rule of step 1, and its month is the case's change date t0. ΔL =
   post − pre of T at t0 (kg/d, negative for a cut).
4. **Predicted change.** Under conservative mixing, the cut lowers the concentration of a sample with concentration C
   (mg/L) at discharge Q (m³/s) by the fraction r = ΔL / (86.4 Q C). The predicted change in log10 concentration is
   P = mean over the samples before t0 of log10(max(1 + r, 0.05)). P uses only samples before the change.
5. **Keep** a case if |P| ≥ 0.05 log10 (a predicted change of at least 11%).
6. **One case per event and constituent:** the nearest kept gauge downstream, which has the least in-stream loss.
   Farther gauges below the same event are reported but not scored.
7. **Controls.** For each case, the nearest gauge upstream of the event's outfalls on the same main stem (NLDI
   upstream navigation) whose basin contains none of the event's outfalls, and that meets the record requirements in
   step 2. Its step at the same t0 should be null.

Sites used earlier in this repository are candidates like any other. Their trends have been estimated before, but
no step at these dates has been tested.

## Test

For each case, on log10 concentration (samples in the 6-month transition after t0 left out, censored values handled
as in `site_report`):

- design X0: intercept, two annual harmonics, log Q and (log Q)² of the day's discharge (`flow_features`), and a
  linear trend (so slow non-point change is not credited to the plant);
- tested column: `step_column(t, t0)`;
- `signal_test` (`change_tests` with one signal), B = 999.

The step b̂ (log10) is the change at t0 beyond the trend, at fixed season and flow. It is compared with P. The
record's power to detect P, `power(P)`, comes from the same test.

## Criteria

Let N be the number of cases, TN and TP together.

- **K1, no false direction.** The number of cases with p < 0.05 and b̂ > 0 (a significant change opposite to the
  prediction) is at most the 95th percentile of Binomial(N, 0.025).
- **K2, size consistent with mass balance.** Delivery δ = b̂ / P is 1 for conservative mixing and below 1 where
  the river loses nutrient between outfall and gauge (in-stream uptake, denitrification, phosphorus retention). It
  cannot plausibly exceed 1. The pooled delivery δ̂ is the weighted least-squares slope of b̂ on P through the
  origin, weights 1/se². Its 95% interval comes from 2,000 resamples of cases. Pass if the interval excludes 0 and
  contains a value between 0.5 and 1.
  - The lower bound 0.5 allows half of the cut to be lost in the river before the gauge. Reported losses of
    nitrogen over the reach lengths here are mostly smaller (Alexander et al. 2000).

If N < 8, the result is reported without a verdict: too few cases to judge.

## Reported without a criterion

- Detection: the number of significant decreases against the number expected from each record's power(P) at δ = 1
  and at δ = 0.5.
- Each case: t0, ΔL, P, b̂ with its 95% interval, p, power(P) and the plant(s).
- Standardised residuals (b̂ − δ̂ P) / se: the share beyond ±1.96. A large share means the delivery differs between
  rivers, or the intervals are too narrow; the data cannot tell these apart.
- Controls: the share with p < 0.05 (expected about 5%).
- The same steps without the trend term, and the unknown-date step scan's date against t0 (the scan is
  experimental).
- TN and TP separately.

## What follows

No method is changed by this test, whatever its result. It is evidence:

- **K1 and K2 pass:** docs/validation.md reports that the known-date step test finds real dated cuts in nutrient
  discharge with sizes consistent with mass balance.
- **Either fails:** the failure is reported with the case table as a limit of the method on real changes, and
  investigated. Any further analysis is labelled as done after the result.
