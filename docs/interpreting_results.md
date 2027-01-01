# Interpreting results

This guide explains every number, verdict and figure panel that `fgta_wq` produces, what each one means, and what
it does not mean. It follows the order of the plain-English report from `site_report`. The statistics behind each
part are in [methods.md](methods.md), and the evidence that each part works is in [validation.md](validation.md).

Contents:
1. [The report at a glance](#1-the-report-at-a-glance)
2. [Persistence (β)](#2-persistence-β)
3. [Trends: three models, one verdict each](#3-trends-three-models-one-verdict-each)
4. [Flow-normalised change](#4-flow-normalised-change)
5. [Abrupt change at an unknown date](#5-abrupt-change-at-an-unknown-date)
6. [Catchment memory](#6-catchment-memory)
7. [The figure, panel by panel](#7-the-figure-panel-by-panel)
8. [The table row](#8-the-table-row)
9. [Decomposition components](#9-decomposition-components)
10. [Common misreadings](#10-common-misreadings)
11. [Before an upgrade: `fixcheck`](#11-before-an-upgrade-fixcheck)

## 1. The report at a glance

A real example: soluble reactive phosphorus (SRP) in the Patuxent River, Maryland, 1995–2025.

```
# Patuxent: SRP
717 samples, 1995-01-09 to 2025-12-08 (31 yr); 3% below the reporting limit (censoring-aware tests); 52% storm-targeted.
Persistence: beta = 1.21 (95% CI 0.96 to 1.50), strongly persistent (1/f-like): standard trend tests would report
false trends several times too often.

Trend (calibrated bootstrap test, alpha = 0.05; % per decade). Margin for 'no change': -20 to +25 % per decade.
Primary model: flow- and storage-adjusted (set before the analysis with `primary`); the others are secondary and
answer different questions.
- as measured: inconclusive: changes from -58 to +6.0 % per decade are consistent with the data; detectable with
  80% power: -47 / +90 % per decade [p = 0.078; highly likely decreasing (C = 0.96)]
- flow-adjusted: change detected: -32 % per decade (95% CI -52 to -2.6); detectable with 80% power: -45 / +80 %
  per decade [p = 0.040; highly likely decreasing (C = 0.97)] Within Monte Carlo error of the 0.05 line (MC
  SE 0.010): treat it as marginal, or rerun with a larger B.
- flow- and storage-adjusted (primary): inconclusive: changes from -55 to +3.2 % per decade are consistent with the data;
  detectable with 80% power: -46 / +87 % per decade [p = 0.058; highly likely decreasing (C = 0.97)] Within
  Monte Carlo error of the 0.05 line (MC SE 0.010): treat it as marginal, or rerun with a larger B.

Flow-normalised change, water years 1995-2025 (90% bands):
- concentration: -68% [-85, -33]; P(decrease) = 0.99
- flux: -64% [-83, -27]; P(decrease) = 0.98

Abrupt change at an unknown date (step scan, experimental):
- a step: none beyond chance (p = 0.17).
- a step beyond a linear trend: none beyond chance (p = 0.60).

Catchment memory:
- A wet or dry spell keeps affecting SRP with a half-life of about 42 days (95% range 16-171 days) ...
- Flow-independent sources ... supply about 34% of time-averaged SRP (95% range 25-80%) ...
- Thought experiment, this site alone: If all inputs stopped, SRP would fall to half after at least 1.6 yr ...
```

Read in plain words: flow-normalised SRP concentration and load in the Patuxent are both down by about two thirds
since 1995. The evidence for a linear trend is marginal. The primary model, with flow and catchment wetness
removed, gives p = 0.058, within Monte Carlo error of the line. The flow-adjusted model, a secondary result, gives
p = 0.040, also within Monte Carlo error, with nearly the same estimate (−32% per decade). Report the primary
result as marginal, with the secondary one in support; do not switch to the flow-adjusted model because it crossed
the line. A run with a larger `B` would settle which side of 0.05 the p-values fall. As measured, the record cannot separate the decline from slow natural
wander. There is no sign of a sudden drop. About a third of SRP comes from sources that do not rise with flow,
which on this river, with large wastewater discharges, is likely effluent.

## 2. Persistence (β)

**What it is.** β is the slope of the record's power spectrum: how much of its variance sits at long periods.

| β | Meaning | Consequence for standard tests |
| :--- | :--- | :--- |
| about 0 | white noise: each sample independent of the last | standard tests are fine |
| 0.3–0.7 | moderately persistent | false trends 2–3 times too often |
| 0.7–1.5 | strongly persistent ("1/f", "pink" or "fractal" noise); typical of nutrients and carbon | false trends 5–15 times too often |
| above 1.5 | very persistent: dominated by multi-year wander | standard tests are nearly meaningless |

Most river constituents fall between 0.7 and 1.1. A persistent record is not a bad record. It means the river
has memory, and that a decade of rising values is weaker evidence of change than it looks.

**How precise it is.** A single 25–30-year monthly record pins β down to about ±0.25. Below about 0.5 it is
poorly identified: the record cannot separate weak persistence from measurement noise. Do not compare two sites'
β unless they differ by more than about 0.3, and do not classify sites by β thresholds. Pooling sites
(`regional_test`) gives much sharper β per site.

**The nugget (`nugget_frac`).** After season, flow and trend are taken out, the model splits what is left into two
parts. The persistent part, described by β, has memory: a wet decade or slow groundwater keeps concentrations high
or low for months or years. The **nugget** has none: laboratory and sampling error, the hour the bottle was
filled, a passing shower. Each sample gets its own scatter, unrelated to the next. (The name comes from mining:
two rock samples taken side by side differ if one holds a gold nugget.) `nugget_frac` is the nugget's share of the
leftover variance.

The split matters because the two kinds of noise behave differently over time. Nugget scatter averages away over
many samples; persistent wander does not, and it is what makes standard tests report false trends. Monthly samples
are rarely close together in time, so the record cannot measure the nugget directly: "very persistent signal plus
a large nugget" and "less persistent signal plus a small nugget" fit almost equally well. The model therefore uses a
mild prior that favours smaller nugget shares and caps the share at 0.8. Field replicates (two bottles from one visit)
measure part of the nugget directly. `estimate_beta`, `decompose` and `predict` can use them as a prior
(`nugget_prior`, [user guide §12](user_guide.md#12-persistence-prediction-and-gap-filling)); the trend tests and
`site_report` do not take it.

**When β is low, check with the robust option.** A record whose variance is mostly nugget hides its persistent
part. The model then reads β too low (0.4–0.8 for a true 1.0 in simulation), underestimates how far the record
can wander on its own, and reports false trends 7–12% of the time instead of 5%. For a record with β below about
0.6, confirm a headline trend with `noise="robust", null="h1post"` (validation §12).

**Routine grabs only.** If storm-targeted samples are flagged, the report also gives β from routine samples. The
two usually agree, which shows the same-day flow term is handling storm sampling. A large difference is a warning
sign that storm samples dominate the record in a way the flow terms do not capture.

## 3. Trends: three models, one verdict each

### Which question each model answers

| Model | Adjusts for | Question it answers | Use it to ask |
| :--- | :--- | :--- | :--- |
| **as measured** | season | Has concentration changed, for any reason? | Is the river better or worse to live in or drink from? |
| **flow-adjusted** | season, flow on the sampling day, and a slowly changing concentration–flow relation | Has concentration changed at a given flow? | Is the change more than this decade's weather? (the WRTDS question) |
| **flow- and storage-adjusted** | the above, plus how wet the catchment has been over the last 3 months and 3 years | Has concentration changed beyond what this river's wet and dry years explain? | Did management work? |

The differences between them are informative:
- **as measured minus flow-adjusted** is the change delivered through the flows that happened to be sampled;
- **flow-adjusted minus storage-adjusted** is the change delivered through catchment storage: a drought,
  a wet decade, slowly filling or draining groundwater.

If a catchment is drying, the storage terms absorb the drying, and the storage-adjusted trend is the change
*beyond* the new hydrology. That is the right question for "did management work?" and the wrong one for "is the
river getting worse?".

**One primary model, chosen before looking.** Three models give three chances of a significant result. The
report marks one as primary: flow- and storage-adjusted by default when flow is given, as measured without flow.
Set `primary` from the question before running the analysis
([user guide §2](user_guide.md#the-primary-trend-model)), lead with that result, and report the other two as
secondary. Choosing the model after seeing which one is significant makes the p-value mean less than it says.

The storage-adjusted model is usually the most informative: the storage terms remove slow wander that would
otherwise look like trend, so its intervals are narrower. For sediment, turbidity, phosphorus and carbon this is
worth about as much as doubling the record length. For nitrate, ammonium and dissolved oxygen the gain is small.

### The numbers

- **Trend**, in % per decade for log-scale constituents (−32% per decade means each decade ends at 0.68 times the
  concentration it started at), or in units per decade for linear ones such as dissolved oxygen. It is the change at
  average flow.
- **95% CI**: the range of trends consistent with the data, from a bootstrap that knows about persistence. It is
  asymmetric in % because the test works in logs.
- **p**: the bootstrap p-value: the share of simulated trend-free records, with this record's sampling dates and
  persistence, that show a trend at least this large. At α = 0.05 a trend-free record should be called "detected"
  5% of the time; in the real-river checks the rate was 3.7–5.1% (validation §13 and §18). In simulation the test
  is close to its level but slightly liberal at some persistence levels and record lengths (6.5–7.4% pooled, up to
  about 10% in single cells, validation §2), because the persistence has to be estimated from the record. Read a
  p-value near 0.05 as near the edge.
- **Confidence in direction** ("highly likely decreasing (C = 0.97)"): C is the confidence that the true trend
  has the estimated sign, from 0.5 (either direction equally likely) to 1. It is a frequentist bootstrap
  confidence, as in the WRTDS bootstrap, computed from the same persistence-aware simulations as p. The words
  follow the scale used in New Zealand trend reporting (Snelder et al. 2022; LWP-TRENDS): *highly likely*
  C > 0.95, *very likely* > 0.90, *likely* > 0.67, *as likely as not* otherwise. `confidence_scale="lawa"` gives
  the five categories of LAWA (Land, Air, Water Aotearoa): *very likely* > 0.90, *likely* > 0.67, otherwise
  *indeterminate*; `confidence_scale="ipcc"` gives the IPCC words, and `better="decrease"` (nutrients, sediment) or `better="increase"` (clarity,
  dissolved oxygen) turns increasing / decreasing into improving / degrading. C is about the direction only, not
  about whether the change matters: a long record can give a high C for a negligible trend, which is what the
  margin and the "no change" verdict are for.
- **C and p tell the same story at different thresholds.** C is about 1 − p/2, so a trend detected at α = 0.05
  has C ≥ 0.975, and "highly likely" (C > 0.95) corresponds to p < 0.10. A trend can therefore be "inconclusive"
  at α = 0.05 and "highly likely decreasing" at once, as the as-measured Patuxent result above is (p = 0.078,
  C = 0.96). Both statements are right: the direction is fairly clear; the evidence does not reach the 0.05 line.
- **Detectable with 80% power** (the minimum detectable trend, MDT): the smallest trend in each direction that this
  record would detect four times out of five. It is computed from the record itself and is right on average; read it
  as an order of magnitude ("about ±40% per decade"), not to two digits.

### The verdict

Each model gets one of four verdicts, at the margin you set. The default for log constituents is a 25% rise per
decade, or the equal fall on the log scale (20%): from −20% to +25% per decade.

| Verdict | Meaning | What to say |
| :--- | :--- | :--- |
| **decrease** / **increase** | p ≤ α | "Concentration fell by X% per decade (95% CI ...)". The interval is the (1 − α) interval: 95% at the default α = 0.05. |
| **no change > margin** | the (1 − 2α) interval, 90% at α = 0.05, lies inside the margin (an equivalence test, TOST) | "Any change is between −20% and +25% per decade." This is a positive finding of stability. |
| **inconclusive** | neither | "The record cannot tell: changes from A to B are consistent with the data. A change of C per decade would have been detected." |

Choose the margin before looking at the results: it is a statement of what size of change matters. Changing the
margin after seeing the data turns the verdict into a choice.

**Close to the line.** The p-value is itself estimated from B simulated records, so it has Monte Carlo error:
about ±0.01 near 0.05 with the default B = 499. When p is within two of those standard errors of 0.05 the report
says so. A rerun with other random numbers could land on the other side, so treat the result as marginal, or
rerun with a larger B (B = 1999 halves the error). The interval is the inverted test, so it always agrees with
the p-value: the 95% interval excludes zero exactly when p ≤ 0.05. With `alpha=0.10`, the report gives 90% intervals,
which exclude zero exactly when p ≤ 0.10. Any other level is available from a test result as `ci(level)`.

### When the models disagree

The three models never give opposite significant directions in the USGS records. The usual disagreements are:
- *detected* in one model, *inconclusive* in another: the evidence is borderline, or the change runs through flow
  or storage (see the differences above);
- *no change* in one model, *inconclusive* in another: the storage terms narrowed the interval enough to rule out
  a large change.

A change found only in the as-measured model, and gone once flow is accounted for, is most likely weather.

### Censored values

If any value is reported as "< limit", the trend tests are censoring-aware: non-detects are imputed from their
neighbours under the fitted model, and every bootstrap replicate is censored at the same limits and re-imputed.
The p-value and interval therefore include what the censoring hides, including a reporting limit that changes
over time. Expect wider intervals when censoring is heavy; that is honest, not a loss.

## 4. Flow-normalised change

This is the WRTDS-style answer to "is the river delivering less, for the same flows?" For each day, the model
is averaged over every flow seen on that calendar day in the record, so wet and dry years stop moving the series.

- **Concentration** and **flux** by water year, with 90% bands (figure panels A and D).
- **Change** from the first to the last full water year, in %, with a 90% band, and **P(decrease)**.
- The flux change weights high flows, the concentration change does not. A drop in concentration with flat flux
  means the river improved at ordinary flows but not in storms (often: point sources removed, while storm-driven
  diffuse loads persist).

How it differs from the trend:
- it includes changes in the concentration–flow relation, not only a shift in the mean, so it can be clear where
  the linear trend is not;
- it is the first-to-last change of the model's steady part: a straight-line trend plus a steadily changing
  concentration–flow relation. An abrupt change is spread along that line, and the line overshoots at the ends:
  across a true 40% step it reports about 47% (validation §14). For the size of a step use the step scan or a
  known-date step test;
- its band is a Bayesian interval, close to calibrated in simulation, but it is not the bootstrap test. Use the
  trend verdicts for "is there a change?" and the flow-normalised change for "how big, in loads?".

P(decrease) ≥ 0.95 or ≤ 0.05 is a clear change. Values in between are not evidence of no change.

The band does not include uncertainty about the shape of the concentration–flow curve at extreme flows, which few
samples see. Flux changes driven by rare high flows are the least certain.

## 5. Abrupt change at an unknown date

**Experimental.** The scan's p-value is calibrated in simulation and on real records, but its date and size intervals are too narrow on real records (the date interval covered the true date in 64–84% of tests against a stated 90%) and the sizes of detected steps are overstated. Use it to find dates worth checking, not to report a step.

The step scan asks two questions:
- **a step**: did the level change abruptly somewhere? (A gradual change can also show up here.)
- **a step beyond a linear trend**: is there an abrupt change on top of a steady trend?

The p-value pays for searching every date: a step is reported only if it is larger than the largest step that
persistent noise alone produces somewhere in a record of this length. Steps cannot be dated in the first or last
15% of the record.

**Read a significant step as a lead, not a finding.** A step is often a change in the laboratory, the method, the
reporting limit or the sampling programme. Before reading it as a change in the river, check the step date
against those records. If a documented event explains it, test that event directly with a known-date test
(`change_tests`), which is far more powerful. Do not reuse the scan's p-value for that test.

The date is usually accurate (within a year for most clear steps), but its 90% interval is too narrow on real
records: it covered the true date 64–84% of the time (validation §14, §18). The size is less accurate: a step that
is found tends to be larger than the truth, because a small step is found only when the noise makes it look
bigger. On real records the 90% size interval covered the true size about 3 times in 4. Read both intervals as
rough.

Under strong persistence (β ≈ 1) the scan is weak: a step of one standard deviation is found only about 1 time in
10. "None beyond chance" therefore does not mean "no step".

## 6. Catchment memory

Three questions that a grab-sample record with daily flow can answer, and one it cannot.

### How long does a wet or dry spell keep acting? (flow memory)

"A wet or dry spell keeps affecting SRP with a half-life of about 42 days" means: 42 days after a wet spell ends,
half of its effect on concentration is still there; after three half-lives, one eighth. The sign of the effect
("+1 SD wetter antecedent conditions shift SRP by −12%") says whether wet spells dilute (negative) or flush
(positive). A second, slower memory is reported when the data support one.

This is about weather acting through the catchment, not about inputs. A short half-life (a few days) means the
river responds to recent flow only.

### How much comes from sources that do not rise with flow? (flow-independent share)

The share of time-averaged concentration and of load from sources whose delivery does not increase with flow.
Effluent and septic systems behave like this, but so does nitrate delivered steadily by groundwater. The data cannot
tell these apart. Call the share "effluent" only with outside knowledge (a wastewater plant upstream). Farm
catchments on permeable ground often read close to 100% for nitrate: that is groundwater, not effluent.

### If all inputs stopped today, how fast would concentration fall? (washout)

**Experimental.** This has been tested only on simulated records that obey its assumptions: inputs without memory, and
a solute that moves with the water. It has never been checked against a real shut-off.

A thought experiment based on the record's long-term memory: concentration would decline along a curve that
falls fast at first and then ever more slowly. Three versions are reported:
- **this site alone**: the memory of the record as it is;
- **if the slow drift is a trend**: the same with a trend term, which shortens the memory. Whether the slow drift
  is memory or trend can change the answer from decades to months, and the record cannot decide;
- **if the flow-independent share is effluent**: that share disappears at once, the rest washes out slowly.

**Read single-site washout times as one-sided limits.** A 25–30-year record almost never bounds the slow end, so
the honest answer is "half gone after *at least* a given time; longer cannot be ruled out". On real records that time
is usually short: a median of 41 days on 68 US records and 25 days on 682 New Zealand records. Pooling catchments that
you have physical reason to group (similar geology, size and land use) with `pool_ttd` gives ranges.

### What share of the water is new, medium or old?

Not answered, and neither is how much of today's concentration dates from the last 12 months. Flow responds to rain
within days through pressure waves while the water itself can be years old, so concentration and flow alone carry no
age information. Water ages need a tracer with a known input (chloride or stable isotopes in rainfall).

## 7. The figure, panel by panel

Every panel is titled with the question it answers, and the answer from this record is written under the title.

| Panel | Question | What is drawn | How to read it |
| :---: | :--- | :--- | :--- |
| A | What was measured? | samples (non-detects as triangles at the limit) and the flow-normalised annual mean with its 90% band | the raw material; the band shows what flow normalisation removes |
| B | Is there a trend once season and flow are removed? | the adjusted samples, their annual medians and the fitted trend with its 95% fan | the trend in context: compare its size with the year-to-year wander |
| C | Do the adjustments agree, and what could be detected? | the three trend estimates with 95% CIs, over grey bars showing the minimum detectable trend, and the "no change" margin | a CI inside the margin lines is "no change"; a CI crossing zero but extending beyond the margin is "inconclusive" |
| D | Is the load changing, at average flows? | flow-normalised flux by water year with its band | the load view of the change |
| E | Was there a sudden shift at some date? | the adjusted samples with the best step as before/after levels (orange if significant, dashed grey if not) | grey means the best step is no larger than noise produces |
| F | Key numbers, in words | record length, β and what it means for ordinary tests, the detectable change, the margin, the wet-spell effect | |
| G | How long does a wet or dry spell keep acting? | the share of a spell's effect remaining against days, with the half-life marked | |
| H | If all inputs stopped today, how fast would it fall? | the washout band on a log time axis (1 day to 30 years); with effluent, the two-speed curve | a band reaching the right edge means "longer cannot be ruled out" |
| I | How much comes from sources that don't rise with flow? | concentration and load shares with 95% ranges | |

Panels that do not apply (no flow record, a constituent such as dissolved oxygen that is not delivered as an
input, no `sources=True`) say so.

## 8. The table row

`rep.row()` returns one flat dictionary per site for multi-site tables. The main columns:

| Columns | Content |
| :--- | :--- |
| `site`, `what`, `N`, `start`, `end`, `years`, `cens_frac`, `storm_frac` | the record |
| `heavily_censored` | more than 40% of values below the limit: do not rely on the p-values or confidence (validation §20) |
| `beta`, `beta_lo`, `beta_hi`, `nugget_frac`, `beta_routine` | persistence |
| `ci_level` | the level of the `_lo` / `_hi` trend intervals: 1 − `alpha` |
| `{raw,flow,sponge}_trend`, `_lo`, `_hi`, `_p`, `_pdir` (C), `_p_decrease`, `_direction`, `_confidence` (C in words), `_p_improving` (with `better`) | each trend model (`raw` = as measured, `flow` = flow-adjusted, `sponge` = flow- and storage-adjusted), in `trend_units` |
| `{raw,flow,sponge}_category`, `_mdt80`, `margin` | the verdict, the minimum detectable trend and the margin |
| `primary_model`, `primary_trend`, `_lo`, `_hi`, `_p`, `_pdir`, `_confidence`, `_category`, `_mdt80` | the primary model's name and results (copies of its columns) |
| `fn_{conc,flux}_change`, `_lo90`, `_hi90`, `_pdecrease` | flow-normalised change, first to last water year |
| `step_p`, `step_day`, `step_size`; `beyond_trend_p`, ... | the step scan |
| `mem_half_life_d`, `mem_lo_d`, `mem_hi_d`, `mem_p`, `mem_effect`, `mem_slow_*` | flow memory |
| `flow_indep_share`, `_lo`, `_hi`, `flow_indep_load_share` | flow-independent share |
| `washout_{flow,trend,two_speed}_{t50,t90}_{fast,slow}`, `_open_*` | washout times in years: the fast and slow ends; `open` marks an end the record cannot bound |
| `errors` | parts that failed, with the reason (a part that fails is recorded, not raised) |

## 9. Decomposition components

`decompose` writes each log-concentration as a sum of parts, fitted jointly:

```
y(t) = level + seasonal + flow + sponge + trend + fractal_slow + fractal_fast + noise
```

| Component | What it represents | Timescale | Human influence it can contain |
| :--- | :--- | :--- | :--- |
| **level** | long-run mean | — | — |
| **seasonal** | the average annual cycle: temperature, biology, growing season | months | fertiliser timing, irrigation season (if constant) |
| **flow** | the dilution or flushing response to the day's discharge. Positive: mobilisation (sediment, phosphorus, carbon). Negative: dilution of a steady source (effluent, groundwater nitrate) | days | anything acting through flow; a change in the shape of the concentration–flow curve is a classic human signature |
| **sponge** | catchment wetness: 90-day and 3-year memories of flow | months to years | mostly climate; also absorbs any flow trend |
| **trend** | change not explained by season, flow or flow history | the record | land use, effluent, management, legacy stores, and any slow natural change unrelated to flow |
| **fractal_slow** | unexplained persistence at periods over a year | years | non-linear human changes (rise then fall, steps) also land here |
| **fractal_fast + noise** | what is left: storm-to-storm differences, sampling and laboratory error | days to months | spills, single events |

Variance shares need not add to 1, because the components covary (wet years have both high flow and high storage).
The trend is almost always the smallest component; that is normal, and it is why the noise model matters. The slow
components (sponge, trend, fractal_slow) compete for the same long-period variance, so show them together, beside
the raw data, and use the calibrated tests for inference about any one of them.

## 10. Common misreadings

| Misreading | Correct reading |
| :--- | :--- |
| "Not significant, so no trend." | Look at the verdict. "Inconclusive" means the record cannot tell; only "no change > margin" rules out a change. |
| "p = 0.04 in one model and 0.07 in another, so the models disagree." | Both are near the line; the evidence is moderate either way. Look at the intervals, which overlap. |
| "The minimum detectable trend is 41.3% per decade." | It is an order-of-magnitude statement: about ±40%. |
| "A step was found in 2002, so something happened in 2002." | Check laboratory, method and reporting-limit changes first. |
| "34% flow-independent, so 34% is effluent." | It may be groundwater. Effluent only with outside evidence. |
| "Half the phosphorus washes out in 1.6 years." | *At least* 1.6 years; the record cannot rule out much longer. |
| "β = 0.8 here and 1.0 there, so the second river has more memory." | Differences below about 0.3 are within the uncertainty. |
| "The flow-normalised flux fell 30%, so loads fell 30%." | Flow-normalised flux removes the effect of the flows that happened. Actual loads also depend on the weather. |
| "The 90% load band contains the true annual load 9 times in 10." | The load bands are experimental. Against loads measured by sensors they did so only 5 to 7 times in 10, mostly missing storm loads (validation §19). Treat the band as too narrow; the size of the shortfall is known only for those records. |
| "Very likely degrading, so it will keep getting worse." | C is about the decade tested, not the next, and a trend can come from a slow climate swing that later reverses (Snelder et al. 2022). On 991 New Zealand records, "very likely" trends from either method kept their direction in the next decade only about two times in three (validation §20). |
| "Adjusted for flow it fell 20% per decade, so it will fall another 20%." | The trend describes its own period. In 505 US and English records, the next decade's flow-adjusted trend differed by more than the model's 95% range 16% of the time (validation §20). Falls often slowed or stopped, in English phosphate largely where the sewage works upstream stopped improving. If you know a date from outside, [`bend_test`](user_guide.md#a-trend-that-changed-at-a-known-date) states the trend since then, which is no forecast either. |
| "Ten sites in this region improved, so that is ten pieces of evidence." | Neighbouring sites change together, partly because they share weather (validation §20). Use `regional_test`, which allows for it. |
| "The trend is significant as measured, so management worked." | Check the flow- and storage-adjusted model; the as-measured trend includes weather. |

## 11. Before an upgrade: `fixcheck`

**Experimental.** `fixcheck` ([user guide §5](user_guide.md#before-an-upgrade-could-a-fix-be-seen)) is separate from the site report. It
answers one question for each discharge and indicator: could a fix be seen in the river?

| Verdict | Meaning | What to do |
| :--- | :--- | :--- |
| Yes: removing half would show | the fall needed is at most half of the discharge's whole effect | a good indicator to judge the upgrade by |
| Only if most of the effect goes | the fall needed is between half and all of the whole effect | river samples can confirm a near-complete fix, not a partial one |
| No: even a complete fix would not show | the fall needed is larger than the whole effect | wait longer if `years_for_whole` gives a number; otherwise judge the upgrade by the effluent |
| No: no effect on the river to remove | downstream is typically no worse than upstream | use another indicator, or the effluent |
| Can't tell: too few same-day samples | fewer than 36 months, in the last 8 years, with both sites sampled on the same day | sample both sites on the same day |
| Can't tell: too many values below the limit | 30% or more of the downstream values are at or below the detection limit | use a lower limit, or another indicator |
| Can't tell: upstream and downstream are identical | the two sites have the same values | check that the pair is really two sites |

The numbers behind the verdict:

| Column | Meaning |
| :--- | :--- |
| `ratio`, `ratio_low`, `ratio_high` | typical (geometric mean) downstream / upstream, with a 95% range from the yearly means. For clarity and other indicators where higher is better it is upstream / downstream, so above 1 always means worse downstream |
| `whole_effect` | the % fall downstream if it became the same as upstream |
| `need` | the smallest % fall found 80% of the time with the planned samples, margin included |
| `share_needed` | `need` / `whole_effect`: the share of the effect that must go. Above 1, not even a complete fix would show |
| `years_for_whole` | the first of 2, 4, 6, 8 and 10 years after which a complete fix would show; `>10` if none; empty without an effect |
| `months`, `last`, `at_limit` | months used, the last one, and the share of downstream values at or below the limit |

What it does not mean:
- **"No" does not mean that the upgrade is not worth doing**, or that it does nothing. It means that river samples would
  not show it.
- **"Yes" is not a forecast that the upgrade will work.** It says that a change of that size would be seen if it came.
- **80% is not certainty.** One time in five, a fall of exactly the size needed is missed.
- **A verdict close to a boundary is not firm.** `ratio_low` and `ratio_high` show how uncertain the present effect is.
