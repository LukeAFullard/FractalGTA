# Trend tests on continuous sensor records: results

These results follow [SENSOR_PROTOCOL.md](SENSOR_PROTOCOL.md), which was written before the run. The script is
`sensor_trends.py` and the full output is [sensor_trends_output.txt](sensor_trends_output.txt).

The records are 18 sensor records from McDowell et al. (2025): 6 nitrate and 12 turbidity-derived total P. They
span 3–11 years, with 651–2,944 complete days each.

**Summary.**
- **Calibration.** On daily sensor series the trend tests pass the placebo criterion, on the conservative side.
- **Precision.** Daily data hardly narrows the trend interval compared with monthly grabs: by a median 12%, where
  independent errors would give 81%.
- **Load bands.** The diagnostics point to two reasons why the load bands from monthly grabs are too narrow:
  - monthly samples cannot show how the noise behaves over days to weeks;
  - the noise is larger on high-flow days, which carry most of the load.

## 1. Placebo test (scored)

| Design | False positives at 5% | 95% interval | b = 0.5 | b = 1.0 | b = 1.5 | P1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| as measured | 2.8% | 0.9–5.1% | 2.8% | 4.2% | 1.4% | pass |
| flow-adjusted | 3.2% | 0.9–5.6% | 4.2% | 5.6% | 0.0% | pass |

There are 216 tests per design. With only 18 records, the intervals are wide. The tests err on the safe side, most of
all for the trend-like (b = 1.5) placebos.

## 2. What daily data buys for a trend (descriptive)

The comparison uses the flow-adjusted design throughout.
- **Interval width.** The daily series gives a trend interval a median 0.88 times as wide as monthly grabs (range
  0.38–5.94). If the errors were independent, about 30 times as many samples would give a ratio of 0.19.
- **β.** The β estimate from daily data is a median 0.29 higher than from the monthly grabs. Three of the six nitrate
  records reach the grid's upper limit of 2.0 (1.99–2.00).
- **Wider intervals than monthly.** In 8 of 18 records the daily interval is wider than the monthly one.

**Reading.** At daily resolution, the noise is dominated by storm events and their recessions, which vary steeply at
periods of days to weeks. A single power law fitted to daily data is driven by those many short periods. It then
assumes too much variance at long periods. The result is a test that is conservative and has little power. Long
periods decide a trend, and a sensor adds no information there beyond what monthly grabs give. A model that
separated event-scale dynamics from long-period persistence would be needed to gain from the daily data; none has
been built.

## 3. Load-band diagnostics (descriptive)

| | Median | Range |
| :--- | :---: | :---: |
| share of the record's load carried by the 10% highest-flow days | 63% | 16–78% |
| share of monthly grabs that fall on those days | 11% | 6–12% |
| residual SD on those days ÷ on other days | 1.24 | 0.84–1.83 |
| daily residual correlation at 1 / 3 / 7 / 14 days | 0.74 / 0.54 / 0.38 / 0.28 | |
| correlation implied by the model fitted to monthly grabs | 0.93 / 0.89 / 0.86 / 0.84 | |

- **The grabs are not biased against high-flow days.** Midday grabs on fixed days fall on the 10% highest-flow
  days 11% of the time. But those days carry 63% of the load, and about one grab a year samples them.
- **The variance is larger on high-flow days**: a median 24% larger SD, and 70–83% larger in five total-P records.
  The model assumes one variance at all flows. It therefore gives the days that carry most of the load too little
  uncertainty. Loads are back-transformed from log concentrations, so too little variance on those days also pulls
  the estimate low. This fits the §19 finding that most misses are underestimates.
- **Monthly grabs cannot show the structure at days to weeks.** They contain almost no pairs of samples less than a
  month apart, so the fitted model extends its power law down to short lags. In 13 of 18 records it implies a
  correlation at 7 days well above the real one; it is about right in 2 and too low in 3 (Mangati, Horokiri,
  Pauatahanui).
  - If the implied correlation is too high, the model takes the days between grabs to be nearly fixed by the grabs
    on either side.
  - If it is too low, the model treats storm deviations as independent from day to day, so they average away over
    a year.
  - Either way, the variance of the unsampled days is understated, and the band is too narrow.

These diagnostics explain the §19 result; they do not fix it. A correction would need two things:
- a noise model whose short-scale part and flow-dependent variance are set from outside the grab record, for example
  from sensor records;
- a test on sensor records not used here.

## Follow-up (exploratory): two-slope spectra

The protocol is the follow-up section of SENSOR_PROTOCOL.md, written before this run but after the results above
were seen. The script is `sensor_spectra.py`; the output is [sensor_spectra_output.txt](sensor_spectra_output.txt).
The question is whether the daily spectrum is bilinear on a log-log plot: steep at short periods, less steep at long
ones.

- **Nitrate: yes.** The two-slope fit beats the single power law by BIC in 5 of the 6 nitrate records. Across all
  records, 8 of 18 favour two slopes; for total P it is only 3 of 12.
  - In those 8 records the spectrum steepens to f^−2 to f^−3 at periods shorter than a break of 7–30 days (one
    record at 120). Beyond the break it is close to 1/f (long-period exponent 0–1.5, median 1.0).
  - Short periods are the steeper side in 15 of all 18 best fits.
  - This matches other work. Kirchner and Neal (2013) found solute spectra close to 1/f, with discharge steepening
    to about 1/f² at short periods. Aubert et al. (2014) found 1/f scaling of daily solutes, steeper at sub-daily
    scales.
- **The bend explains most of the inflated β.** One slope fitted to daily data gives a median β 0.35 above the
  monthly grabs. The long-period slope of the two-slope fit sits 0.21 below them instead.
  - Record by record, the two agree poorly (rank correlation 0.30).
  - A long-period slope is weakly determined by 3–11 years of data, whether from grabs or from sensors.
- **With the bend modelled, daily data does sharpen the trend.**
  - Plug-in trend SE, as a median share of the monthly-grab SE: 1.15 under one slope, 0.62 under two slopes.
    Independent errors would give 0.19.
  - These SEs are plug-in values at the best shape. They ignore uncertainty in the shape, and in particular in the
    long-period slope.
  - If that slope is underestimated, the test would claim too much (one record gives 0.09, with a long-period slope
    of 0.25 from 6 years).
  - So these numbers show what the two-slope model could gain. They are not evidence that a test built on it is
    calibrated.

**What would be needed to use it.**
1. A two-slope noise family for dense records in the engine. It would compute one eigendecomposition at a time, not
   store all of them, so that a grid of a few hundred shapes fits in memory.
2. A bootstrap that redraws the shape, as the robust option does.
3. A placebo test on sensor records not used here, written down before they are downloaded. The pass criterion
   would be the same P1.

References: Kirchner, J. W. and Neal, C. (2013), Universal fractal scaling in stream chemistry and its implications
for solute transport and water quality trend detection, PNAS 110, 12213–12218, doi:10.1073/pnas.1304328110.
Aubert, A. H. et al. (2014), Fractal water quality fluctuations spanning the periodic table in an intensively farmed
watershed, Environmental Science & Technology 48, doi:10.1021/es403723r.
