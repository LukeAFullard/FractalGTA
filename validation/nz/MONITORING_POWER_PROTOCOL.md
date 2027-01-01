# Can New Zealand's monitoring detect a 30% fall? Protocol

Written and committed before any code for this study existed and before any power was computed for a New Zealand record
in these scenarios. Changes made later are listed at the end, with dates and reasons.

## The question

McDowell et al. (2024) calculated how many samples New Zealand's river sites need to detect a 30% fall in 5 or 20
years. For 20 years the median answer was monthly sampling for four of eight indicators, fortnightly for two and weekly
for two. Their calculation treats every sample as independent. `fgta_wq` finds that these rivers wander slowly, which
makes trends much harder to detect.

1. How much does the answer change when persistence is included?
2. Does sampling more often help as much as the calculation says?
3. Which description of the noise do real rivers support?

This compares assumptions. It does not show that either calculation was done wrongly, and no method enters or leaves
the package because of it.

## What they did, as read from the full text, the supplement and the code

- Season and a smooth change over time were fitted to the log concentrations of each site. The standard deviation of
  what remained was taken as the noise.
- A falling line plus independent random noise of that size was simulated 10,000 times. Power is the share of
  significant falling slopes at P < 0.05 in a linear regression.
- The supplement compares the standard deviation at 30-minute to monthly sampling for 23 sensor records. It does not
  discuss whether successive values are correlated.
- Two of the authors, with M. Dumont, published the same kind of calculation as a Python package, `gw-detect-power`
  (Dumont et al. 2026; version 2.0.2 read). Its noise is `numpy.random.normal(0, error, ...)`, and it has no option for
  correlated noise.
- Companion papers apply the approach to groundwater (Dumont et al. 2024) and lakes (Patil et al. 2024).

## Theory: what we expect and why

With independent noise of standard deviation σ and n samples spread evenly over the record, the standard error of the
total change is σ sqrt(12/n). Four times as many samples halve it, without limit. Under 1/f noise, most of the
uncertainty comes from wander about as slow as the record is long. More samples do not average that out. They reduce
only the nugget, the part that is independent from sample to sample. So:

- a monthly record has less power than the independent calculation says, by an amount that grows with β;
- sampling more often helps only where the nugget is large;
- an ordinary regression finds significant trends too often, so part of its apparent power is false alarms.

This is not a new idea. Lettenmaier (1978) found that sampling more often than every two weeks adds little
information, and that there is an upper limit to what can be detected. What is new here is its size on these records.

## What was known before this protocol

- **Their results can be reproduced from published numbers.** With the median standard deviations of their Table S5 and
  a one-sided 5% test, the formula gives their published median frequency for 20 years for 7 of 8 indicators (all
  but *E. coli*), and for 5 years for 4 of 8. A one-sided 2.5% test matches fewer (8 of 16 against 11). The
  one-sided 5% test is therefore used here.
- **Fitted noise of the records below** (as measured; from validation §20): median β 0.79 (middle half 0.49 to 1.05),
  median nugget share 0.05, upper quartile 0.67.
- **Our own plans can be pessimistic.** On US records, detectable trends over the whole record were 15% smaller than
  planned from its first half (validation §4). Part 3 can show the same here.
- The records are not new to `fgta_wq`.

## Data

- **Set A:** the 603 LAWA North Island records at 94 gauges of the placebo test, 2004 to March 2024.
- **Set C:** the 1,473 New Zealand record-pairs of TREND_CONTINUATION_STAGE2_PROTOCOL.md, July 2005 – June 2015 and
  July 2015 – June 2025.
- Their own site values are on figshare behind a browser check. If the repository owner downloads the file, it is
  used for an extra table that decides nothing.

## The noise models and the tests

Each set A record is fitted once: level, two harmonics and a trend, in log units (`raw`; the flow-adjusted design
`flow_drift` is reported and decides nothing).

| Noise | Fitted as |
| :--- | :--- |
| **I**, independent | the residual standard deviation of ordinary regression. This is usually larger than theirs, which lowers the power of I and so works against our expectation |
| **C**, short memory | continuous-time AR(1) plus nugget, by REML (`baselines.py`) |
| **F**, long memory | 1/f^β plus nugget, by REML (`fgta_wq`) |

| Test, one-sided 5% | Meaning |
| :--- | :--- |
| **claimed** | ordinary regression, noise I: their calculation |
| **actual** | the same regression when the noise is C or F, and how often it finds a fall when there is none |
| **honest** | the same regression, with its critical value corrected so that it is right 95% of the time under C or F |
| **best** | generalised least squares with the noise known exactly: no linear unbiased method can do better |
| **fgta_wq** | the package's own test, which has to estimate the noise |

**Scenarios:** a steady fall reaching 30% after 5 or 20 years; 4, 12, 26, 52, 104 and 364 evenly spaced samples a year.
Claimed, actual, honest and best come from exact variances, checked by simulation on 30 records (2,000 datasets each;
at most 2 points apart on average). `fgta_wq` is simulated for 20 years monthly and weekly and 5 years monthly, on a
random 100 records (`detectable_trend`, 200 datasets).

**Gate.** `gw-detect-power` is run on the eight published standard deviations. Its power must be within 3 points of the
formula for I in every scenario with at least 10 samples. It tests two-sided and checks the sign, so it is run at
`min_p_value = 0.10`, which is a one-sided 5% test.

## Part 1. How much power is there?

For each record, 20 years of monthly samples and a 30% fall. Intervals at 95% resample gauges.

**The claim "the independent calculation overstates the power" is made** if, among the records where *claimed* is at
least 80%, the median of *best* is at most 70% and the upper end of its interval is below 80%. It is judged for C and F
separately. If it holds for F only, the statement must say that it depends on long memory.

*Best* is used, not our own test, so that the claim cannot come from a weakness of `fgta_wq`.

## Part 2. Do more samples help?

The detectable fall (80% power) with weekly samples divided by that with monthly samples, over 20 years, on the log
scale. Under independence it is sqrt(12/52) = 0.48.

**The claim "sampling more often helps much less than the calculation says" is made** if the median ratio for *best* is
at least 0.75 and the lower end of its interval is above 0.60. It is judged for C and F separately. The same ratio
over 5 years is reported, with the share of records where weekly sampling does reach 80% power.

High frequencies need care: the nugget is estimated from monthly samples and treated as independent at any spacing. Real
fast variation is correlated from day to day, so gains from weekly and daily sampling are, if anything, overstated.

## Part 3. Which noise do real rivers support?

For each set C record, each noise model is fitted to the first decade only. It then predicts how far the second
decade's slope may differ from the first's. z is the observed difference divided by its predicted standard deviation,
including the covariance between the decades. Slopes are estimated by the regression that goes with each model.

- **If a model is right and true trends do not change, |z| exceeds 1.96 in 5% of records.** True changes can only raise
  that share, for all three models alike.
- **Rule:** a noise model is *contradicted* if the lower end of the interval (resampling regions) is above 10%. It is
  *too cautious* if the upper end is below 2.5%.
- Parts 1 and 2 are stated as findings about real rivers only for a model that is neither. If F is contradicted or too
  cautious, that is said first, wherever its power is quoted.

## Reported, without a criterion

- Results by indicator, in the layout of their Table 2: median samples a year needed for 80% power, or "not reached by
  daily sampling".
- Years of monthly sampling needed to detect a 30% fall with 80% power.
- The share of *actual* detections with no change at all.
- What `fgta_wq` loses against *best*, because it must estimate the noise.
- The flow-adjusted design.

## What is expected, said now

- **The gate passes.**
- **Part 1 holds for F,** with a median *best* power between 30% and 60%. For C it probably holds too, with more power.
- **Part 2 holds for F,** with a ratio near 0.9 in the typical record. It may fail for C. Where the nugget is large, a
  quarter of records, weekly sampling does help.
- **In part 3, I is contradicted.** C and F are uncertain. F may prove too cautious, as it was on US records.
- **`fgta_wq` has clearly less power than *best*,** most of all over 5 years.

## What a pass would not show

- That New Zealand's monitoring is useless. It also measures state, and finds larger changes.
- That the 1/f model is true. Part 3 can only fail to contradict it.
- Anything about South Island rivers in parts 1 and 2, or about changes other than a steady fall.

## The notebook

The study is one script, `monitoring_power.py`, and one Colab notebook, `10_fgta_wq/N12_monitoring_power.ipynb`, in the
layout of the others. Its first section needs no data files: it redoes the published table from the published standard
deviations and lets the reader change the fall, years, frequency, β and nugget. The rest uses the New Zealand records of
notebook N04.

## Rules

Seeds are "monitoring power " plus the part and record. Rows are committed before they are scored. Every level in the
code is a named argument or constant. The 70%, 0.75 and 10% limits are judgements, fixed now. Anything decided after a
result is an amendment below, with its reason.

## References

- Dumont, M. H., Etheridge, Z. and McDowell, R. W. (2024). Determining the likelihood and cost of detecting reductions of
  nitrate-nitrogen concentrations in groundwater across New Zealand. *Science of the Total Environment* 927, 171759.
- Dumont, M., Kittridge, M. and McDowell, R. (2026). Gw-detect-power: a Python package to predict the detectability of
  land management changes on freshwater contaminants despite lag. *Journal of Open Source Software* 11(123), 9390.
- Lettenmaier, D. P. (1978). Design considerations for ambient stream quality monitoring. *Water Resources Bulletin*
  14, 884–902. Read as an abstract.
- McDowell, R. W., Noble, A., Kittridge, M., Ausseil, O., Doscher, C. and Hamilton, D. P. (2024). Monitoring to detect
  changes in water quality to meet policy objectives. *Scientific Reports* 14, 1914. Full text and supplement read.
- Patil, R., Hamilton, D., Ausseil, O., Kittridge, M., Özkundakci, D. and McDowell, R. W. (2024). Optimising sampling
  frequency for change detection of variables in lake monitoring programs. *Ecological Indicators* 166, 112321. Title
  and details only.

## Amendments

**1 January 2027, before the gate output was read or any result computed for the records** (the code had been tried on
at most 8 files, for errors and running time):

1. **Daily sampling is 364 consecutive days a year** (7,280 days for 20 years), which allows an exact fast calculation.
   Planned samples are otherwise evenly spaced, rounded to whole days. Quarterly plans use one seasonal harmonic instead
   of two, because four samples a year cannot estimate two.
2. **`fgta_wq` is simulated with 100 datasets per record for the weekly plan** instead of 200, because that plan
   alone would take two hours. The result is a median over 100 records, so little precision is lost.
3. **Simulated plans round β to the package's grid of 0.05**, where the fits already lie.
4. **Years of monthly sampling needed** are searched at 5, 10, 15, 20, 25, 30, 40 and 50 years.
5. **Part 3 uses the exact normal quantile,** of which 1.96 is the rounded value.
6. The scoring script, `monitoring_power_score.py`, was committed together with this amendment, before the runs.
