# Real dated changes: wastewater treatment upgrades — results

Protocol: [DATED_CHANGE_PROTOCOL.md](DATED_CHANGE_PROTOCOL.md), with amendment A1 (no gauge-level ratio gate), made
before any test was run. Script: [`dated_changes.py`](dated_changes.py). Outputs: `dated_changes/` (selections as
written and under A1, `score_output.txt`, `posthoc_output.txt`, the case rows and every test's JSON).

## Selection

- 953 effluent events in the EPA discharge monitoring reports, fiscal years 2009–2026: 263 TN and 690 TP cuts of at
  least 40% and 25 kg/d (TN) or 2.5 kg/d (TP).
- Most have no usable USGS gauge downstream. 1,948 gauges reached by the downstream navigation had no USGS record
  of the constituent spanning the change (catalogue screen). In several states the long nutrient records at gauges
  are collected by state agencies and are not in the USGS samples service.
- As written: 6 cases (TN 2, TP 4). Under A1: **13 cases (TN 5, TP 8)** in 9 states, and 1 control.

## Pre-specified criteria

| Criterion | Result | Verdict |
| :--- | :--- | :---: |
| K1: significant steps opposite to the prediction | 0 (limit 1) | pass |
| K2: pooled delivery δ̂ = b̂ / P, 95% interval must exclude 0 and reach 0.5–1 | 0.13 [0.06, 0.20] | **fail** |

- No case showed a significant decrease. About 7.0 were expected at δ = 1 and 3.9 at δ = 0.5, from each record's
  power to detect its predicted change P.
- No case was significant either way (smallest p = 0.19). The one control was not significant.
- Without the trend term the pooled delivery was 0.15, also with no detection.

## After the result (post hoc)

These checks were made after K2 failed and are labelled as such (`python -I dated_changes.py posthoc`).

- **The prediction P overstated the expected change.** P averages each pre-change sample's mass balance on the log
  scale. In 9 of 13 cases some samples had a river load smaller than the load the plant later removed (up to 55% of
  samples in one case). Conservative mixing cannot produce that: the river must already have lost much of the
  plant's nutrient before the gauge. These samples are mostly at low flow. The rule clipped them at a 95% drop, so
  they dominated the log average.
- **Most cuts were small against the river's load:** a median 8% of the mean river load at the sample times.
- **With a load-based prediction,** P_load = log10(1 + ΔL / mean river load), the pooled delivery is
  0.49 [0.16, 0.89]: consistent with mass balance and moderate loss in the river. The expected number of detections
  falls to 1.5 of 13, and no case's P_load exceeds 2 standard errors of its step.

## Conclusion

- K2 failed, and the failure stands.
- The post-hoc checks place the failure in the prediction rule, not in evidence against the step test. The estimated
  steps are consistent with a load-based prediction.
- But the test **could not show** that the method finds real changes either: in these 13 records the expected
  changes were all smaller than the uncertainty of a 15–17-year monthly record.
- A useful test needs larger cuts relative to river load, more cases, or longer records: for example, state-agency
  records from the Water Quality Portal, or upgrades before 2009 with older effluent data.
