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
