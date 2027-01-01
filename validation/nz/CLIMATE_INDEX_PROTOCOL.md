# A climate index in the trend model: protocol

Written and committed before the Southern Oscillation Index (SOI) was set against any water-quality record in this
repository, and before any code for this study existed. Changes made later are listed at the end, with dates and
reasons.

## The question

El Niño and La Niña move New Zealand's rivers. Does putting the SOI in `fgta_wq`'s trend model:

1. explain part of the slow wander that the model now treats as noise;
2. make trends easier to detect;
3. make the trends of one decade agree better with those of the next?

## Why ask

- Scarsbrook et al. (2003; 77 rivers, 1989–2001) and Snelder, Larned et al. (2022; 56 rivers, 1989–2019) found that New
  Zealand water-quality trends over 5 to 15 years follow the SOI's own trend. In the first study this held with the
  effect of flow removed.
- Scarsbrook et al. conclude that climate variability must be dealt with explicitly in trend analyses. `fgta_wq`
  deals with it as 1/f noise, which is honest about its size but says nothing about its cause.
- Of 991 New Zealand records, 64% kept their trend direction from one decade to the next (validation §20).

## Theory: what the SOI can and cannot do

The model becomes y = X b + γ s(t) + trend + e, where s is the smoothed SOI and e is 1/f noise plus nugget.

- **Precision.** The uncertainty of a trend comes from the noise at periods near the record's length and longer. If
  the SOI explains a share R² of that slow variance, the trend's standard error falls by at most a factor
  sqrt(1 − R²). A detectable trend 10% smaller therefore needs R² of about 0.19. The strongest mean R² in Scarsbrook
  et al. was 0.20, for water temperature, over all periods and not only the slow ones.
- **Cost.** Where s itself has a trend, it overlaps with time and the standard error grows by 1/sqrt(1 − r²), where r
  is its correlation with time.
- **Meaning.** Without s, the trend is what happened, climate included. With s, it is the change beyond what this
  river's link with the SOI accounts for. Neither is more correct; they answer different questions.
- **Limits.** One index is not the climate. The link is taken as linear, the same in all seasons and unchanging.

## What was known before this protocol

The SOI by itself was examined, with no water-quality value read. From the index below, smoothed as in the next
section (SD 0.81):

| Window | Correlation with time | Trend of the SOI, per decade |
| :--- | :---: | :---: |
| July 2005 – June 2015 | +0.01 | +0.04 |
| July 2015 – June 2025 | +0.46 | +1.23 |
| January 2004 – March 2024 | +0.10 | +0.14 |

- So the SOI cannot bias the first decade's trends, it can bias the second's, and it can hardly bias a 20-year trend.
- Its annual means are correlated at 0.29 one year apart and at −0.19 to 0.07 from two to ten years apart. About 23%
  of their variance is at periods longer than ten years.
- The records are **not new to `fgta_wq`**: their site reports, placebo tests and trend continuation are published
  here. No default was set on them, and none has been compared with the SOI.

## Data

- **Index:** the Climatic Research Unit's monthly SOI, January 1866 on, no month missing before September 2026
  (Ropelewski and Jones 1987; `soi_3dp.dat`, crudata.uea.ac.uk/cru/data/soi/, downloaded 1 January 2027, SHA-256
  starting `0a452042abc6`). That file is frozen for the study.
- **Set A:** the 603 LAWA North Island records at 94 gauges of the placebo test (LAWA_PROTOCOL.md), 2004 to March 2024,
  with flow.
- **Set B, for confirmation:** the 97 Canterbury and Wellington records at 24 gauges of the first New Zealand placebo
  test (PROTOCOL.md), at other gauges, from 2004 on. Set B shares its years and its weather with set A. It is a check
  on other rivers, not on another period.
- **Set C, for question 3:** the record-pairs of TREND_CONTINUATION_STAGE2_PROTOCOL.md: 991 records already scored in
  stage 1 (C1) and 482 others (C2), July 2005 – June 2015 against July 2015 – June 2025.

## The index column, fixed now

`driver_column(day, soi, t, lag_days=0, smooth_days=90)`: monthly values at mid-month, an exponential memory of 90 days,
then standardised. The 90 days are the package's existing short storage memory, so no new constant is tuned. No other
lag or smoothing is tried for any decision. Two alternatives are reported and decide nothing: the SOI unsmoothed, and
the Tripole Index of the Interdecadal Pacific Oscillation (Henley et al. 2015) in its place.

**Two designs are judged separately:** *as measured* (level, season, trend) and *flow-adjusted* (log Q, (log Q)² and
log Q × time added; `flow_drift` in `trend_designs.py`). The flow- and storage-adjusted design is reported and decides
nothing.

## Part 1. Are the tests still honest? (simulation)

1,000 datasets per cell. Each uses the sampling dates and the fitted nugget and variance of a randomly drawn set A
record, a β set by the cell, the as-measured design, no trend, and the real SOI. R² is the share of the slow (1/f)
variance over the window that the SOI term adds, relative to the total of the two.

| Cell | Window | β | Effect of the SOI |
| :--- | :--- | :---: | :--- |
| C1, C2, C3 | 2004–2024 | 0.5, 0.8, 1.2 | none |
| C4 | July 2015 – June 2025 | 0.8 | none |
| C5 | 2004–2024 | 0.8 | R² 0.10 |
| C6, C7 | July 2015 – June 2025 | 0.8 | R² 0.10, 0.20 |
| C8 (limit) | July 2015 – June 2025 | 0.8 | R² 0.20, acting six months late |
| C9 (limit) | July 2015 – June 2025 | 0.8 | R² 0.20, acting only from June to November |

For C4 and C6–C9, whose window ends after the set A records, sample dates are moved forward by a whole number of
years.

- **The level rule:** the trend test with the SOI in the model fails a cell if the exact one-sided binomial p-value of
  its rejections, against 5%, is below 0.005. C1–C7 decide. C8 and C9 show what happens when the column is wrong.
- The same datasets are tested without the SOI. In C5–C9 those rejections are climate read as trend: the harm this
  study might remove.

## Part 2. Are they honest on real rivers?

The package's placebo test on sets A and B (`trend_designs.py placebo`: 12 synthetic 1/f columns per record, B = 199),
with the SOI added to each design. **Rule, for each design in set A:** at most 7.5% false positives at α = 0.05, and a
95% interval (resampling gauges) that is not wholly above 5%. This is a weak check, because one added column rarely
upsets a test that passes without it.

## Part 3. Is the SOI linked with these rivers at all?

Hundreds of records share the same SOI and the same weather, so record-by-record p-values cannot be counted as
separate evidence. The SOI is therefore tested against **its own history.**

- **Statistic D:** the squared GLS t of the SOI column, averaged over the records at a gauge, then over gauges. The
  noise model of each record is fitted once without any index, so that it favours neither the real SOI nor a shifted
  one.
- **Comparison:** D for the SOI moved back by each whole number of years from 3 to 135: 133 histories that kept the
  SOI's rhythm and season but cannot have affected these rivers. Shifts below 3 years are left out because the SOI is
  correlated one year apart.
- **p = (1 + number of shifts with D at least as large) / 134.** All records take the same shift, so weather shared
  between sites is allowed for.
- **Rule:** linked in set A if p ≤ 0.05 after Holm's adjustment over the two designs. **Confirmed** if p ≤ 0.05 in
  set B for a design that was linked in set A.
- **Assumption:** the SOI behaved in the past as it does now. D for shifts within 1869–1935 and after are compared and
  reported.

## Part 4. Is it useful?

- **U1, precision.** For each set A record, the detectable trend (80% power at α = 0.05, on the fitted scale, as
  `signal_test` reports it, B = 499) with the SOI divided by that without. **Useful** if the median ratio is at most
  0.90 and the upper end of its 95% interval (resampling gauges) is below 1. Under independent noise a 10% gain is
  what about 23% more samples would buy. Less than that is not worth an outside dataset and one more choice for the
  analyst.
- **U2, continuation.** In each window of each set C record, the GLS trend as measured, with and without the SOI, each
  window fitted by itself. The measure is the share of records whose trend keeps its sign, with minus without.
  **Useful** if, in C1 and C2 together:
  - the gain is at least 5 percentage points;
  - its 95% interval (resampling regions) excludes zero;
  - it exceeds the gain of at least 95% of the shifted SOIs of part 3;
  - the gain in C2 alone is above zero.

  U2 applies to the as-measured design only, because most set C sites have no flow record.

## Decisions, fixed now

For each design separately:

1. **Honest, linked, confirmed, and useful (U1 or U2):** the guides describe the SOI as an optional second analysis for
   New Zealand records, with an example using the existing `driver_column`, its measured benefit, and the limits from
   C8 and C9. U2 alone supports the as-measured design only.
2. **Honest, linked and confirmed, but not useful:** the guides say that the SOI is linked with these records, and that
   adding it does not noticeably sharpen trends. It is not recommended.
3. **Linked in set A but not confirmed, or not linked:** reported as such. This would not show that climate has no
   effect, only that this index, in this form, was not shown to matter in these records.
4. **Not honest:** reported as a failure, with a warning in the guides against adding the column to this design.
5. **In every case:** no default changes, `site_report` does not add the SOI by itself, and no new function enters the
   package. A default would need its own protocol and records from another period.
6. **The guides will say that the SOI must be chosen before looking,** for all sites of a study, never site by site
   because it was significant or because it moved a trend across a threshold.

An unclear result counts as not passing.

## Reported, without a criterion

- The SOI coefficient's sign and size by region and indicator, and its partial R².
- How far trends move, and how many change confidence category, in 2004–2024 and in July 2015 – June 2025.
- The two alternative indices, and the flow- and storage-adjusted design.
- β and the nugget with and without the SOI.

## What is expected, said now

- **Parts 1 and 2 pass.** A single smooth column costs one degree of freedom.
- **A link is more likely than not as measured,** and less certain once flow is in the model.
- **U1 probably fails.** It needs the SOI to explain about a fifth of the slow variance in the typical record.
- **U2 probably fails.** The SOI had no trend in the first window, so those trends will hardly move. Only the second
  window's can.
- **The likeliest outcome is decision 2:** the climate link is real, and the model already carries the right amount of
  doubt for it. That would be a useful answer to a reviewer, but it would not improve the package.
- **Recent trends are where it may matter.** The largest movements should be in July 2015 – June 2025.

## What a pass would not show

- That the trend left over is caused by land management.
- That trends forecast the next decade.
- That the SOI is right for another country, or that other climate patterns do not matter.

## Rules

Seeds are "climate index " plus the part, cell or record, and dataset. The scripts go to `validation/nz/`, outputs and
row tables to `validation/nz/lawa/`. Simulation rows and real-record rows are committed before they are scored. Every
level in the code is a named argument or constant. The 10%, 5-point and 7.5% limits are judgements, fixed now.
Estimated cost: about 4 processor-hours, so 1 to 2 hours on 4 processors. Anything decided after a result is an
amendment below, with its reason.

## References

- Henley, B. J., Gergis, J., Karoly, D. J., Power, S., Kennedy, J. and Folland, C. K. (2015). A Tripole Index for the
  Interdecadal Pacific Oscillation. *Climate Dynamics* 45, 3077–3090. doi:10.1007/s00382-015-2525-1.
- Ropelewski, C. F. and Jones, P. D. (1987). An extension of the Tahiti–Darwin Southern Oscillation Index. *Monthly
  Weather Review* 115, 2161–2165.
- Scarsbrook, M. R., McBride, C. G., McBride, G. B. and Bryers, G. G. (2003). Effects of climate variability on rivers:
  consequences for long term water quality analysis. *Journal of the American Water Resources Association* 39,
  1435–1447. doi:10.1111/j.1752-1688.2003.tb04429.x.
- Snelder, T. H., Larned, S. T., Fraser, C. and De Malmanche, S. (2022). Effect of climate variability on water quality
  trends in New Zealand rivers. *Marine and Freshwater Research* 73, 20–34. doi:10.1071/MF21087.

Both New Zealand papers were read as abstracts only.

## Amendments

**1 January 2027, before any result.** Made while writing `climate_index.py`. The code was checked on made-up series.
A trial on the first four records of each set was used for timing and row counts only; its values were not read.

1. **Set B is 88 records, not 97.** Counted from 2004 on, 9 of the 97 have fewer than the 100 sample days the package
   asks for.
2. **R² in part 1** is measured after the level and season are removed: the SOI term's variance over the sample dates
   as a share of its own plus the 1/f noise's. The nugget comes on top.
3. **Late-window cells** use the sample dates of a record moved forward until its last date reaches July 2025 or later,
   then cut to the window. A record with fewer than 60 dates in the window is redrawn.
4. **Part 4, U2** uses one noise model per window, fitted without any index, for the trends with no index, with the SOI
   and with each shifted SOI, as in part 3. The trend with the noise model refitted is reported beside it.
5. **Set B is also run through U1,** reported and deciding nothing.
6. **The index file is not copied here,** because its page states how to cite it but no licence. The code stops if the
   file's checksum differs.
7. **A stage was added for the July 2015 – June 2025 confidence categories** that this protocol promises to report: the
   package's trend test on the second window of set C, with and without the SOI, B = 499.

**1 January 2027, after the results.** Four checks were added to explain them (`climate_index_posthoc.py`). They decide
nothing and are labelled as such in [the results](CLIMATE_INDEX_RESULTS.md).
