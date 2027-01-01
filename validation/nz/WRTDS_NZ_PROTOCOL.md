# WRTDS on New Zealand records: protocol

Written and committed before WRTDS was run on any New Zealand record and before any code for this study existed.
Changes made later are listed at the end, with dates and reasons.

## The question

Should someone testing trends in New Zealand rivers use WRTDS with its bootstrap test, or `fgta_wq`?

The head-to-head of validation §15 ([protocol](../wrtds/HEAD_TO_HEAD_PROTOCOL.md)) used US records only. Its main
finding, that WRTDS's test over-reports trends when noise is persistent, has been assumed to hold in New Zealand
because β is similar there. That is an inference, not a test. New Zealand records also differ in ways that could
change the answer: about 12 samples a year, about 20 years, smaller and flashier rivers, and indicators such as
E. coli and clarity that WRTDS was not developed on.

## Theory: what we expect, and why

- **WRTDS's bootstrap resamples 200-day blocks.** It reproduces correlation within a block and destroys correlation
  between blocks. Noise that wanders over several years is therefore under-represented in the replicates, the
  spread of the trend is too small, and the test rejects too often. This depends on the noise at periods of years,
  not on the country or the sampling rate.
- **It need not hold.** WRTDS's 7-year window absorbs some slow variation, and a shorter, sparser record gives each
  method less information. If New Zealand noise had little variance at periods of years, WRTDS's test would be
  right and `fgta_wq` too cautious, as under generators G2 and G4 in the US study.

## What was known before this protocol

- `fgta_wq`'s results on these same LAWA records: site reports for 682 records, and false positives of 4.8%
  (flow-adjusted) in the placebo test on 603 (validation §20). These records are therefore **not new to `fgta_wq`**.
  No default was set or changed on them, but this is weaker than the fresh records of the US study.
- The US results in full.
- For this protocol, a count of eligible records from sample dates, censoring flags and flow dates only.
- Nothing about WRTDS on any New Zealand record.

## Fairness rules

- **WRTDS is the USGS's own software** (EGRET and EGRETci; versions recorded), with the settings of the US study:
  windowY 7, windowQ 2, windowS 0.5; `runPairs` and `runPairsBoot` between the first and last water year,
  stationary flow normalisation, 200-day blocks, 100 replicates.
- **`fgta_wq` uses its released defaults** (`site_report`, B = 499) at the commit recorded in the output. The
  flow-adjusted model is the comparison model, because it asks WRTDS's question. The flow- and storage-adjusted
  model is reported alongside and decides nothing.
- Neither method is changed during or after the study.
- **Failures are paired:** a dataset where either method fails is reported and dropped for both.
- **Every result is published,** including any where WRTDS is the better choice.

## Records

- **Source:** the LAWA North Island records paired with CAMELS-NZ daily flow
  ([LAWA_PROTOCOL.md](LAWA_PROTOCOL.md)); eight indicators (NO3, NH4, TN, TP, DRP, turbidity, E. coli, clarity).
- **Window:** water years 2007–2023 (1 October 2006 to 30 September 2023), 17 years. Starting in 2005 would leave 39
  gauges instead of 58.
- **Eligible records:**
  - more than 100 sample days, at least 60 of them uncensored, at most 40% censored (WRTDS needs 100 and 50);
  - samples in every quarter of the first two and last two water years, and of at least 70% of all water years;
  - daily flow with no gap longer than 30 days in the window (shorter gaps filled by log-linear interpolation, as in
    §15's arena C, for both methods), and flow on at least 90% of days from 6 years before the window to its end.
- **Count:** 367 records at 58 gauges; median 200 samples.
- **Templates:** two records per gauge (one where only one is eligible), drawn with a fixed seed, taking at each
  step the indicator with the fewest templates so far: at most 116. All intervals resample **gauges**, because two
  records at one gauge share its flow.

## Arena A: records with no trend

Built as in the US study, with the same code adapted to the window:

- **Truth:** WRTDS's own fitted surface for the record, read at the middle year (2015), so that it has WRTDS's
  concentration–flow–season shape and no trend.
- **Noise:** the same five generators.

| | Generator | Whose assumption |
| :--- | :--- | :--- |
| G1 | independent | WRTDS's surface fit |
| G2 | daily AR(1), ρ = 0.9 | WRTDS-K |
| G3 | 1/f^β + nugget, fitted by `fgta_wq` to the record | `fgta_wq` |
| G4 | the record's own WRTDS residuals, resampled in blocks of whole water years | neither |
| G5 | G3, plus a concentration–flow slope that rotates, with no end-to-end change | WRTDS's strength |

- **G4's blocks:** four target blocks (5, 4, 4 and 4 water years), each filled from a run of the same number of water
  years starting at a random water year. G4 is lenient to WRTDS, as before: WRTDS's residuals have already lost the
  slow variation its 7-year window absorbed.
- **Size:** 3 draws per template and generator: up to 348 datasets per generator, 1,740 in all.
- **Reported** per generator and method: the share significant at α = 0.05 and 0.10, the share "highly likely"
  (expected 10%) and p-value quantiles.

**Reading a rate at α = 0.05** (the same rule for both methods):

| Verdict | Rule |
| :--- | :--- |
| over-reports | rate above 6.5% and the 95% interval wholly above 5% |
| too cautious | rate below 3.5% and the 95% interval wholly below 5% |
| calibrated | rate within 3.5–6.5% |
| unclear | anything else |

**G3 is `fgta_wq`'s own assumption,** so over-reporting under G3 alone shows what happens *if* New Zealand noise is
like that. The evidence that it is comes from elsewhere: on 603 LAWA records with their real noise, the test
built on that assumption held its 5% rate (§20). A single record's fitted β is also uncertain, and very high
fitted values would count against WRTDS, so the G3 rates are also reported by thirds of fitted β. If the
over-reporting appears only in the highest third, the write-up says so and verdict 1 below is not claimed.

## Arena B: known changes added to the real records

Real noise, dates, flows, censoring and limits; a known change added to log concentration, both signs.

| Change, first to last water year | Why |
| :--- | :--- |
| linear, ±40% (±ln 1.4) | the size used in the US study |
| linear, factor 2 (±ln 2) | New Zealand records rarely detect 40%; a size both methods can find |
| step at mid-window, factor 2 | curved in time, where WRTDS should have the advantage |
| late ramp (flat for two-thirds), factor 2 | the same |

- **Size:** 116 × 4 × 2 = 928 changed records, plus the 116 originals.
- **Detection:** significant in the added direction, averaged over both signs; at α = 0.05 as stated, and at the α
  that gives each method 5% false positives. That α is set twice, under G3 and under G4, and both are reported.
  The US study used G4 only, where `fgta_wq` is very cautious; using both stops the choice of generator from
  deciding the result.
- **Size recovery:** estimate on the changed record minus estimate on the original, against the added change.

## Arena C: the real trends, side by side (descriptive)

Both methods on all eligible records, unchanged: the share in each confidence class, agreement in direction, and
the rank correlation of the sizes. The true trends are unknown, so no verdict rests on this. It shows how much a New
Zealand trend assessment would change with the method.

## Arena D: predicting held-out samples

As in §15: 5 random folds, and 5 folds of water years, on the templates. WRTDS, WRTDS-K and `fgta_wq` (kriged
residual, with and without storage terms). Reported: skill against WRTDS, the share of records each predicts best,
and 90% interval coverage. A record whose training sets fall below WRTDS's minimum is dropped for all.

## Not tested, and why

- **Annual loads.** Measured loads exist for only six New Zealand nitrate records, of 3–11 years (§19). That is too
  few and too short to judge WRTDS fairly.
- **Longer bootstrap blocks.** The study tests WRTDS as its authors distribute it and as the USGS used it.
- **The South Island,** for which no harmonised file is in the repository's LAWA set.

## Decisions, fixed in advance

1. **"Prefer `fgta_wq`'s flow-adjusted test to WRTDS's bootstrap test on New Zealand records"** requires all of:
   - WRTDS over-reports under G3, and not only in the highest third of fitted β;
   - `fgta_wq` flow-adjusted over-reports under none of G1–G5;
   - for linear changes of factor 2, at equal false positives, `fgta_wq`'s detection is no more than 5 points below
     WRTDS's and the 95% interval of the difference excludes a loss of more than 10 points. This must hold with α
     set under G3 and under G4.
2. **If WRTDS also over-reports under G4,** the statement is made without condition. If only under G3, it carries the
   condition "where noise persists for years", with the placebo evidence cited.
3. **If WRTDS does not over-report under G3,** the US finding does not carry over. The documentation then says that
   WRTDS's test is sound on New Zealand records, and the advice against it is withdrawn for them.
4. **If `fgta_wq` over-reports under any generator,** that is reported in the README as a fault of `fgta_wq`.
5. **If `fgta_wq` is too cautious under G4 or G2,** the cost in detection is stated next to verdict 1, as in §15.
6. **Curved changes and prediction** are reported as they fall. Where WRTDS is better, the README says so and, for
   dated changes, points to the step test.
7. **Anything unclear is called unclear,** and the current advice stays labelled as resting on US records.

No outcome changes the package.

## Predictions

- WRTDS under G3 and G5: 20–40% significant. Under G4: 5–10%. Under G1 and G2: about 5%.
- `fgta_wq` under G1, G3 and G5: 3.5–6.5%. Under G2 and G4: below 3.5%, too cautious.
- Linear changes at equal false positives: within 5 points of each other. Steps and late ramps: WRTDS finds 5–15
  points more.
- At α = 0.05, both methods find far fewer 40% changes than on US records.
- Arena C: WRTDS calls two to three times as many real trends "highly likely" as `fgta_wq`.

## Limits, stated in advance

- No real record has a known zero trend, so arena A is simulated. G4 uses real residuals; the others are models.
- The truth surface is WRTDS's own, which favours WRTDS.
- The records are not new to `fgta_wq` (above), and the study is run by `fgta_wq`'s authors.
- With 58 gauges, intervals are wider than in the US study: about ±2.5 points at a 5% rate.
- North Island, and mostly monthly samples.

## Running it

- **Cost.** The US runs took a mean of 410 s of one processor per WRTDS bootstrap test. Arenas A, B and C need about
  3,000 tests, so about 340 processor-hours; arena D and the fits add about 15, `fgta_wq` about 15.
- **Where.** On 16 GitHub Actions jobs of 4 processors, resumable, in the same way as `validation-long.yml`: about
  6 hours of elapsed time, in two rounds if a job reaches its limit. LAWA's data are CC BY 4.0; the workflow uses
  only the templates' dates, values and flows that it needs, as an artifact, and nothing raw is committed.
- **Order.**
  1. The code is written and checked on throwaway seeds: the window, the blocks of G4, that the injected changes have
     the stated size, and that `fgta_wq`'s estimate moves by exactly the injected slope on uncensored records.
  2. The timing of 4 templates is checked. Only run time and failures are looked at.
  3. The template list and code are committed, then the full run starts.
  4. Results are scored by one script, and written up whatever they are.

## Amendments

None yet.
