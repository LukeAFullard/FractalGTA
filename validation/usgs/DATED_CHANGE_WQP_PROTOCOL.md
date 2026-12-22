# Real dated changes, second test: state and other agency records — protocol

Written on 22 December 2026, before any river concentration at a candidate station was downloaded. The first test
([DATED_CHANGE_PROTOCOL.md](DATED_CHANGE_PROTOCOL.md), [results](DATED_CHANGE_RESULTS.md)) used USGS records only.
It had 13 cases, and every expected change was smaller than two standard errors, so it could not show whether the
step test finds real changes. This test uses records of other agencies, held in the Water Quality Portal (WQP).

## What was looked at before writing this

Catalogue and network data only, no concentrations:
- NLDI downstream navigation (300 km) from the outfalls of the 953 effluent events of the first test found 40,319
  non-USGS WQP stations.
- The WQP period-of-record summaries (result counts by station, year and characteristic, stream sites) left 448
  stations, below 416 events (TN 92, TP 324), with at least 24 results in at least 3 years on each side of the
  event's water year (2006–2025).
- 365 of these have a USGS daily-discharge gauge within 50 km along the flow path, with a drainage-area ratio of
  0.67–1.5.
- The result-file format was read from one Wyoming station, a state with no events.

## Changes from the first test, and why

1. **USGS records are excluded** (station identifiers starting "USGS-"), so that every river record is new.
2. **The prediction is load-based:** P = log10(1 + ΔL / L̄), with L̄ the mean river load at the pre-change
   samples. The first test's per-sample rule averaged log mass balances, and low-flow samples dominated it, often
   where the river carried less than the load later removed. This rule was identified after the first test's
   result (its post-hoc analysis). It is fixed here before any data of this test are seen. The first test's rule
   is reported as a secondary result.
3. **A power gate (K0).** The first test ended without an answer. A verdict here needs enough cases and enough
   information in them.
4. **Discharge comes from a nearby gauge,** scaled by the drainage-area ratio. Agency stations are rarely at
   gauges. The ratio only rescales Q: it does not change the test (log Q terms absorb a constant), only L̄.
5. **The bootstrap of the pooled delivery resamples clusters:** cases that share an event plant form one cluster.
6. **No upstream controls.** The first test found 1 in 13 cases.

Everything else is as in the first test with amendment A1 (no ratio gate at the station level).

## Data

- **Effluent events:** the 953 events of the first test (EPA discharge monitoring reports, FY2009–2026; the same
  cleaning and rule), and the same outfall locations.
- **Stations:** WQP stations found by NLDI downstream (DM) navigation of 300 km from the event's outfalls. Kept only
  if:
  - the identifier does not start with "USGS-";
  - the WQP summary (stream sites) has at least 24 results in at least 3 water years on each side of the event's
    water year, in water years 2006–2025.

  Characteristics: TP is "Phosphorus"; TN is "Nitrogen" or "Total Nitrogen, mixed forms".
- **Discharge:**
  - The USGS gauge with daily discharge within 50 km upstream or downstream along the flow path (NLDI UM/DM
    navigation from the station's NHDPlus flowline) whose drainage-area ratio is closest to 1, within 0.67–1.5.
  - The ratio is the area of the station's NLDI basin polygon over the gauge's published drainage area.
  - Daily discharge on at least 90% of days in WY2009–2025, as before. Q at the station is gauge Q × ratio.
- **Station-level event:**
  - Total upstream load T(m) over outfalls inside the station's basin polygon, as in the first test.
  - The same window rule with pre − post ≥ 25 kg/d (TN) or 2.5 kg/d (TP), and no ratio gate.
  - A permit with a gap in the windows is allowed only if it carries < 10% of the load. t0 is the event month.
- **River records:** WQP results (profile resultPhysChem) for the station and characteristic, water years
  2009–2025. Kept:
  - media "Water", and activity type starting "Sample" without "Quality Control";
  - status not "Rejected";
  - sample fraction "Total" or "Unfiltered" (TN also blank). Dissolved and filtered results are dropped.
  - speciation blank, "as P" (TP) or "as N" (TN);
  - units mg/L, mg/l or ppm (×1), or ug/L, ug/l or ppb (÷1000); other units are dropped.
- **Censoring:**
  - A detection condition containing "Not Detected", "Below" or "Not Quantified" is censored at its detection or
    quantitation limit (converted the same way). Without a limit the result is dropped.
  - Other non-numeric values and values ≤ 0 are dropped.
- **One value per day:** the median of the day's uncensored values, or, if all are censored, censored at the
  smallest limit.
- **Record coverage:** as before. At least 24 sample days in at least 3 years spanning 3 years before t0, and the
  same after t0 + 6 months. Samples in the 6-month transition are dropped.
- **Prediction:**
  - ΔL = post − pre of T(m) at t0 (kg/d).
  - L̄ = mean over pre-t0 sample days of 86.4 × Q × C (Q in m³/s at the station, C in mg/L).
  - P = log10(1 + ΔL / L̄).
  - If 1 + ΔL / L̄ ≤ 0 (the removed load exceeds the mean river load), the case is excluded and counted: this
    points to a data error.
  - Kept if |P| ≥ 0.05.
- **One case per event:** the kept station with the smallest basin; then one case per station and constituent
  (the first by basin area), as before.

## Test

Exactly as in the first test:
- log10 concentration;
- X0 = intercept, 2 harmonics, log Q and (log Q)² (flow_features of the scaled discharge), and a linear trend;
- tested column: step_column at t0;
- signal_test with B = 999, or censored_signal_test if any value is censored.

## Criteria

- **K0 (power gate):** a verdict needs N ≥ 15 cases and a model-based standard error of the pooled delivery,
  1 / sqrt(Σ P² / se²), of at most 0.20. Otherwise the result is "no verdict: underpowered".
- **K1:** significant steps (p < 0.05) opposite to the prediction must number at most binom.ppf(0.95, N, 0.025).
- **K2:** the pooled delivery δ̂ = Σ(b P / se²) / Σ(P² / se²) needs a 95% interval (2,000 bootstrap resamples of
  clusters) that excludes 0 and overlaps [0.5, 1].

## Reported whatever the result

- Selection counts at each step, with exclusions by reason.
- Detections against those expected from each record's power at δ = 1 and δ = 0.5, and standardised residuals.
- TN and TP separately.
- The fit without the trend term.
- The first test's per-sample prediction.
- Cases whose event plant and paired gauge were also a case in the first test, and the result without them.
- The scan date of the unknown-date step scan (uncensored records).

No change to the method follows from this test, whatever the result.
