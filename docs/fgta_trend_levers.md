# Getting more out of a record: signal shape and same-bottle controls

[`fgta_trend_inference.md`](fgta_trend_inference.md) established the baseline.
- `trend_test` keeps false trends near 5%.
- For beta about 1, a straight-line trend of 1 SD of natural variability per decade is detected
  58% of the time with 30 yr of monthly data and 85% with 40 yr.
- For beta about 1.6, even 40 yr gives about a third.

This document tests three ideas for getting more power from the same kind of data:

1. **Test the shape the change is expected to have**, not a straight line. (Scope: `fgta_scaling`
   is about gradual trends. Part 1 is kept because it shows why a straight line is the hardest
   change to separate from wandering; it is not a recommendation to test for steps.)
2. **Use constituents measured in the same bottle as controls.** If chloride, conductance or
   silica wander with nitrate because the same catchment state drives them, regressing nitrate on
   them should remove part of the wandering and leave the trend.
3. **Check idea 2 on real data:** 12 long-term USGS river sites.

The results are reported as they came out, including the parts that failed.

Scripts and raw outputs are in `benchmarks/exploratory/scaling_audit/`:
- `shape_detect.py` and `shape_detect.txt` (part 1);
- `common_mode.py`, `common_mode2.py`, `common_mode_summary.py` and `common_mode_200rep.*`
  (part 2);
- `usgs_controls.py`, `usgs_controls_summary.py` and `usgs_controls_20yr.*` (part 3).

## 1. Which changes are detectable? The shape of the signal

**Method.** For a signal of known shape s(t) and size A in Gaussian noise with covariance V, after
the intercept and seasonal terms are removed, the most powerful test has noncentrality

    d = A sqrt(s' P s),   P = V^-1 - V^-1 X (X' V^-1 X)^-1 X' V^-1,

with two-sided 5% power Phi(d − 1.96) + Phi(−d − 1.96).
- V is the covariance the simulation studies sample from: unit-SD f^-beta wandering plus white
  noise SD 0.3, on a 12-yr jittered monthly record with gaps, averaged over 20 masks.
- This is a ceiling: beta and the noise level are taken as known.

**Validation.** For a straight line the formula gives 17.5% power at beta 1.6 and 63.7% at
beta 1.0 for a total change of 2 SD. The GLS test at the true beta measured 16% and 64% in
simulation (study 2 of `fgta_trend_inference.md`).

**Shapes.** Each shape has a total size of 1 wandering SD:
- **linear:** the usual straight trend over the record;
- **step:** a sudden shift at mid-record;
- **ramp 4–8:** no change until year 4, a linear rise to full size by year 8, then flat;
- **pulse 3 yr:** a shift lasting 3 years in mid-record;
- **TTD step:** a management change at year 4 delivered through a gamma travel-time distribution
  (shape 0.5, mean 3 yr), i.e. the lagged catchment response typical of nitrate.

**Size needed for 80% power** (in wandering SDs), when the test uses the right shape:

| beta | linear | step | ramp 4–8 | pulse 3 yr | TTD step |
|---|---|---|---|---|---|
| 0.5 | 0.91 | 0.54 | 0.61 | 0.63 | 0.74 |
| 1.0 | 2.42 | 1.24 | 1.66 | 1.06 | 1.98 |
| 1.6 | 5.50 | 1.44 | 3.64 | 1.03 | 4.09 |
| 2.2 | 7.11 | 0.99 | 3.87 | 0.68 | 3.85 |

**Power for a change of 2 SD,** with the shape-matched test and with a straight-line test applied
to the same signal:

| beta | shape | matched test | straight-line test |
|---|---|---|---|
| 1.0 | linear | 64% | 64% |
| 1.0 | step | 99% | 85% |
| 1.0 | pulse 3 yr | 100% | 5% |
| 1.0 | TTD step | 81% | 72% |
| 1.6 | linear | 17% | 17% |
| 1.6 | step | 97% | 20% |
| 1.6 | ramp 4–8 | 34% | 21% |
| 1.6 | pulse 3 yr | 100% | 5% |
| 1.6 | TTD step | 28% | 17% |

**A step at an unknown date.**
- The scan statistic is the largest |z| over all candidate dates between 15% and 85% of the
  record. Its critical value comes from the exact null correlation of the z's (oracle
  covariance).
- At beta 1.6, a 2-SD step is found 65–76% of the time, depending on where it falls (mid-record,
  year 3.5 or year 9).
- A 2-SD straight line is found 17% of the time.
- At beta 1.0 the step is found 94%; at beta 2.2, 89–99%.

**Record length does not rescue the straight line in these units.**
- Wandering with 1 < beta < 3 grows with the window (its SD scales as T^((beta − 1)/2)). With the
  size measured in SDs of the record's own wandering, detectability depends on beta alone.
- At beta 1.6, d per unit size is 0.509 at both 12 and 24 yr.
- A longer record helps only because a trend of fixed *rate* grows as T while the wandering grows
  as T^0.3. That is the record-length result of `fgta_trend_inference.md`, seen from the other
  side.

**What this means.**
- **Wandering is a low-frequency process.** A straight line puts all its energy at the lowest
  frequencies, so among shapes of a given size it is the hardest to tell from wandering.
- **Abrupt changes are easy.** Changes that happen over months put energy where persistent
  wandering has little. A 1.4-SD step at a known date is detected as reliably at beta 1.6 as a
  5.5-SD straight line, and the stronger the persistence the larger the advantage.
- **This is a different question, not a free gain.** "Did the series shift when the treatment
  plant was upgraded, the ban came in, or the field practice changed?" can often be answered
  from a 12-yr record. "Is there a gradual trend?" usually cannot. Monitoring programmes that
  record intervention dates can ask the first question.
- **The straight-line test is a poor detector of anything but straight lines.** It is blind to
  a 3-yr pulse (5% = the false-positive rate) and finds a 2-SD step 20% of the time at beta 1.6.
- **Lagged responses lose most of the advantage.** A change delivered through a travel-time
  distribution with a 3-yr mean (typical of nitrate legacies) is only 1.35× more detectable than
  a straight line at beta 1.6. Slow delivery makes it look like a trend again.

**Caveats.**
- **Detection is not attribution.** A shift at the intervention date can also come from anything
  else that changed then, such as a laboratory method, a sampling location or the river gauge.
  A scan over unknown dates will find such artefacts as readily as real changes.
- **These are ceilings.** In practice beta and the noise level are estimated, which costs power
  as it does for `trend_test`: 29.5% (`p_decision`) vs 64% oracle at beta 1, 2 SD. A step test would
  need the same Monte Carlo calibration. This is not yet implemented in `fgta_scaling`.

## 2. Same-bottle controls: simulation

**Model.** 12-yr jittered monthly records; all wandering processes have unit SD and the same
beta; white noise SD 0.3.

    target   y   = sqrt(s_y) h + sqrt(1 - s_y) u + DELTA * ramp + noise + season
    control  c_k = sqrt(0.8) H + sqrt(0.2) v_k + noise + season,   k = 1..4

- h is the shared driver; u and the v_k are private wandering.
- H = h, or h passed through a 1-yr low-pass filter (a control that responds more slowly to the
  same driver).
- s_y is the share of the target's wandering that is shared.
- Methods, all `trend_test(..., covariates=..., n_boot=199)`:
  - alone;
  - with c_1;
  - with c_1..c_4;
  - with h itself (no control noise or private part; the ceiling for this approach).
- 200 replicates per cell. Decisions use `p_decision` (study 7 of `fgta_trend_inference.md`).

**False trends (DELTA = 0)** in the 7 cells without a control trend:
- alone 2.5–7%; one control 2–6.5%; four controls 4–8.5%; h itself 4.5–9%;
- with `p_boot_null` instead, 0–5.5% for every method.

**Power for a 2-SD trend** ("variance left" is the median (SE_with / SE_alone)^2 at the true beta;
theory is 1 − s_y × coherence):

| beta | shared s_y | alone | 1 control | 4 controls | h itself | 4 controls, beta known | variance left (1 / 4 / h) | theory |
|---|---|---|---|---|---|---|---|---|
| 1.6 | 0.5 | 9.5% | 13% | 13% | 15% | 25.5% | 0.67 / 0.54 / 0.54 | 0.60 / 0.53 / 0.50 |
| 1.6 | 0.8 | 10.5% | 18.5% | 20% | 21.5% | 38.5% | 0.42 / 0.26 / 0.20 | 0.36 / 0.25 / 0.20 |
| 1.6 | 0.95 | 9.5% | 17% | 26.5% | 30.5% | 68.5% | 0.31 / 0.12 / 0.05 | 0.24 / 0.11 / 0.05 |
| 1.0 | 0.8 | 29.5% | 47% | 49.5% | 45.5% | 100% | 0.38 / 0.28 / 0.23 | 0.36 / 0.25 / 0.20 |

At beta 1.6 with s_y 0.95, a 1-SD trend is found 7% alone, 16% with four controls and 17% with h.

**Cases that break the method.**

| case | alone | 1 control | 4 controls |
|---|---|---|---|
| controls have their own 2-SD trend, target none (false trends) | 6.5% | 10% | 13% (28% at the true beta) |
| both have 2-SD trends (power) | 10.5% | 9.5% | 6.5% |
| controls respond through a 1-yr low-pass filter (variance left) | 1 | 1.00 | 1.00 |
| the same, power for a 2-SD trend | 11% | 12.5% | 11% |

**What the simulation shows.**
1. **The variance removed is what theory predicts.** A control removes the shared part of the
   wandering in proportion to its coherence with the target. Four controls with independent
   private parts average those parts out.
2. **Power gains are far smaller than the variance removed suggests.** With most of the
   wandering removed, the residual is dominated by white noise. Its persistence can then no
   longer be determined, and a valid test has to allow for that (study 7 of
   `fgta_trend_inference.md`).
   - Four controls at s_y 0.95 would give 68.5% if beta were known, but give 26.5%.
   - At beta 1 they would give 100% with beta known, but give 49.5%.
   That loss is the price of not knowing beta, not of the controls.
3. **A control with a trend of its own creates false trends.** The test then asks whether the
   target changed *relative to* the controls. Four controls with a 2-SD trend produced 13%
   false trends in an untrending target, and a real trend shared by target and controls
   disappears.
4. **A control that responds on a different timescale is useless.** One that follows the same
   driver through a 1-yr low-pass filter shares 80% of the long-term wandering, yet removed
   none of the trend-masking variance. The fit uses one coefficient per control. GLS under
   persistent residuals sets it from short-timescale co-variation, where the filtered control
   no longer matches the target.

**Two-band controls in simulation** (each control plus its 12-month running mean; `common_mode2.py`):
Here the slow part of each control gets its own coefficient. The aim was to rescue controls
that respond on a different timescale (beta 1.6, s_y 0.8, 200 replicates):

| controls | variance left | power, 2-SD trend | false trends |
|---|---|---|---|
| 1 control | 0.42 | 18.5% | 5.5% |
| 1 control + its slow part | 0.41 | 21% | 4.5% |
| 4 controls | 0.26 | 20% | 6.0% |
| 4 controls + their slow parts | 0.33 | 18% | 5.0% |
| 1 low-pass-filtered control | 1.00 | 12.5% | 2.0% |
| the same + its slow part | 1.04 | 12% | 3.5% |
| 4 low-pass-filtered controls + their slow parts | 1.26 | 7.5% | 0.5% |

- **The slow part rescues nothing.** With directly responding controls it adds nothing or makes
  things worse. With filtered controls it does not recover the 80% shared long-term wandering.
- **A likely reason** (not tested separately): a 12-month running mean is smooth, so it is partly
  collinear with the trend column. Whatever residual variance it removes is paid back as a larger
  slope SE.
- **The real data agree** (part 3, finding 4).

## 3. Same-bottle controls on real USGS records

**Data.**
- Water Quality Portal (NWIS) grab samples at 20 long-term river sites, downloaded December 2026;
  12 had enough months with nitrate, chloride and specific conductance measured on the same day.
- log10 values, at most one sample per month (nearest the 15th), the 20-yr window with the most
  such months: 184–240 months per site.
- Silica and instantaneous discharge were used where they were measured on the same day. "Alone"
  is refitted on that sub-sample for a like-for-like comparison.

**Measure.** The fraction of trend-masking variance the controls leave is
(SE_with / SE_alone)^2 for the nitrate slope, both at the beta estimated without controls, from
`trend_test(..., covariates=...)`. A value of 0.5 is worth about as much as doubling the
record's information about the trend. p-values are `p_decision` with `n_boot=499`.

**Nitrate without controls.**
- beta-hat 0.8–1.7, median 1.0.
- No site has a trend at p < 0.05 in its main window except the Delaware at Trenton (1945–64,
  +1.8 %/yr, p = 0.036). One of the 20 sub-samples does: the Sacramento months with silica
  (141 months, p = 0.026). About one such result is expected by chance.
- White noise dominates (fitted nugget fraction ≥ 0.2) only at Biscuit Brook and the Platte.

**Variance left by each control set:**

| site | Cl | SC | Cl+SC | Si | Cl+SC+Si | Q | Cl+SC+Q |
|---|---|---|---|---|---|---|---|
| Biscuit Brook NY | 0.79 | 0.93 | 0.87 | 1.02 | 0.87 | – | – |
| Delaware R. Trenton NJ | 0.78 | 0.65 | 0.68 | 0.99 | 0.69 | – | – |
| Potomac R. Chain Bridge DC | 0.94 | 0.99 | 0.93 | 0.92 | 0.87 | 0.74 | 0.31 |
| Maumee R. Waterville OH | 0.69 | 0.96 | 0.74 | – | – | 0.46 | 0.55 |
| Iowa R. Wapello IA | 0.85 | 0.96 | 0.65 | 0.69 | 0.59 | 0.76 | 0.63 |
| Platte R. Louisville NE | 0.49 | 0.95 | 0.42 | 1.01 | 0.73 | 0.51 | 0.54 |
| Missouri R. Hermann MO | 1.00 | 0.96 | 0.98 | 0.38 | 0.35 | 0.76 | 0.62 |
| Mississippi R. Thebes IL | 1.00 | 1.00 | 1.00 | 0.70 | 0.82 | 0.94 | 0.78 |
| Mississippi R. St. Francisville LA | 0.95 | 0.88 | 0.88 | 0.75 | 0.61 | 1.00 | 0.82 |
| Rio Grande Otowi NM | 0.99 | 1.00 | 0.95 | 1.06 | 1.01 | – | – |
| Sacramento R. Freeport CA | 0.98 | 0.98 | 0.98 | 0.93 | 0.98 | 1.01 | 0.99 |
| Willamette R. Portland OR | 0.92 | 0.72 | 0.92 | – | – | 0.99 | 0.98 |
| **median** | 0.93 | 0.96 | 0.90 | 0.93 | 0.77 | 0.76 | 0.63 |

(Cl chloride, SC specific conductance, Si silica, Q instantaneous discharge. Si and Q columns use
the sub-sample where they were measured.)

**What the real data show.**
1. **At the typical site, same-bottle controls remove little.**
   - Chloride or conductance alone leave about 93–96% of the variance.
   - Combining chloride, conductance and discharge leaves 63% at the median. The slope SE shrinks
     by about 20%, which at beta about 1 is worth roughly 4–5 more years on a 20-yr record.
2. **A few sites gain a lot.**
   - Potomac (Cl+SC+Q): 0.31.
   - Missouri at Hermann (silica): 0.35–0.38.
   - Platte (chloride): 0.42–0.49.
   - Maumee (discharge): 0.46.
   That is roughly a doubling of the effective record. Which control works is site-specific and
   cannot be known in advance, so choosing the best set after looking adds a selection effect
   not covered by the p-values.
3. **Strong year-to-year coherence does not imply a large gain.**
   - At Iowa R., the detrended annual means of nitrate and chloride correlate at r = −0.72, and
     those of nitrate and silica at +0.89. Yet the controls leave 0.85 and 0.69.
   - The fit uses one coefficient per control for all timescales. Under persistent residuals,
     GLS sets that coefficient mostly from short-timescale co-variation, where the relation
     differs (dilution during events).
4. **Giving the slow part its own coefficient made things worse.**
   - A second covariate per control was added: its de-seasonalised 12-month running mean.
   - At the median it left more variance: 0.95–0.97 for single controls, against 0.93–0.96.
   - At 5 of 12 sites it leaves more than 1 for at least one control, i.e. the slope is *less*
     precise than without controls. This fits the smooth covariate competing with the trend,
     as in the simulation.
   - At Biscuit Brook it moved the nitrate trend estimate from −0.3 to +9 %/yr.
   - Not recommended.
5. **Controls change the trend estimate, not just its SE.**
   - With controls the test is about nitrate relative to what the controls predict.
   - Iowa R.: +2.3 %/yr alone, −0.5 %/yr with Cl+SC.
   - Delaware: +1.8 %/yr (p = 0.036) alone, +1.2 %/yr (p = 0.07) with chloride, which itself rose
     2.7 %/yr.
6. **That a control has no trend cannot be checked from the data.** The controls' own trends are
   as hard to detect as nitrate's: 2 of 43 control-trend tests (5%, the false-positive rate)
   have p < 0.05. Chloride
   trends of +1 to +2.7 %/yr (road salt, wastewater) are typical and none is significant here.
   The no-trend assumption has to come from knowledge of the catchment.

## Summary

**The question asked matters more than any of the devices tried here.**

1. **The shape of the change is the biggest lever (part 1).**
   - A straight-line trend is the hardest change to tell from persistent wandering, because both
     put their energy at the lowest frequencies.
   - A shift at a known date needs far less. At beta 1.6, 80% power needs a 1.4-SD step but a
     5.5-SD line (beta known).
   - A 2-SD step at an unknown date is found 65–76% of the time, against 17% for a 2-SD line.
   - So a 12–20 yr record can often answer "did it shift when the practice changed?" but not
     "is there a gradual trend?".
   - This needs a Monte Carlo-calibrated step test, which `fgta_scaling` does not have yet. A
     detected shift is also not an attributed one.
2. **Same-bottle controls are a modest lever (parts 2–3).**
   - In simulation they remove the variance theory predicts.
   - Power rises much less. At beta 1.6 with 80% of the wandering shared, it goes from 10.5% to
     18.5–20%, not to the 38.5% that the same controls give with beta known. Removing the
     wandering leaves a residual whose persistence cannot be determined, and a valid test pays
     for that.
   - On 12 USGS records, chloride and conductance left 90% of the trend-masking variance at the
     median, and 63% with discharge added.
   - A few sites gain the equivalent of doubling the record. Which ones cannot be known in
     advance.
3. **Controls bring an assumption that cannot be checked.**
   - They make the test relative: a trend in a control shows up as an opposite trend in the
     target.
   - Whether a control trends is as hard to establish as whether nitrate does.
4. **What did not work:**
   - controls that respond to the same driver on a different timescale;
   - giving each control's slow part its own coefficient.
5. **A calibration flaw in `trend_test` was found and partly fixed along the way.** False trends
   rose to 10–17% when white noise dominated; after the fix the worst cases give 10–11%, and a
   random walk hidden in 82–93% white noise gives 15–16% (studies 7 and 10 of
   `fgta_trend_inference.md`).

**Untested ideas that follow from these results:**
- **A known-date step test** with Monte Carlo calibration, built like `trend_test`.
- **With controls, take beta from the uncontrolled record,** where the wandering dominates and
  beta is identifiable. Then test the controlled residual at that beta.
  - In simulation, four controls with beta known gave 38.5–68.5% power, against 20–26.5%.
  - This is valid only if the residual's persistence matches the record's, and it would need its
    own calibration study.
