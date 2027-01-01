# Did this river change more than rivers like it? A dated change judged against comparison rivers — protocol

Written before any code or result of this study. Before it, only run time and sample dates were checked: one test of a
20-year monthly record takes about 0.4 s, and each of the 603 LAWA North Island records of
BANDS_VS_MEMORY_PROTOCOL.md has at least 22 other sites (median 46) with enough samples of the same constituent on both
sides of a date between 35% and 65% of its span.

## Why

The package tests a change at a known date with `signal_test` and `step_column`, against noise simulated from a model
fitted to the same record. Two things are out of its reach:

1. **Noise the model cannot represent.** Noise that steepens beyond a few years defeats trend tests (validation §12),
   and one record cannot show that it has this shape. Whether it also defeats the step test is not known; this study
   measures it.
2. **Changes that other rivers share.** A wet decade, or a new laboratory method at a date, moves many rivers at once.
   A test on one river is right to report a change, but the upgrade did not cause it.

Rivers without the upgrade carry both. Comparing with unaffected places is standard in impact assessment
(Stewart-Oaten et al. 1986; Underwood 1991) and in economics (Conley and Taber 2011; Abadie et al. 2010). `fixcheck`
already compares downstream with upstream, but one pair does not show how much two unaffected rivers drift apart.

**How this differs from tests that failed here.** The test of two sites' trends failed (validation §22) when their
persistence differed: the stated SEs were too large by a factor that depends on β, and with two sites nothing in the
data can show it. With many comparison rivers, the spread of their own changes measures how wrong the SEs are on
average. What is left is the part of the error that differs between the river and its comparisons, so that is what this
protocol tests hardest.

## The question it answers

**Null hypothesis:** at the date t0, the river changed no more than comparable rivers do. This is not "no change". A
change shared with the comparison rivers is not counted, and the ordinary unexplained changes of those rivers set the
scale.

## The method

For the river (i = 0) and K comparison rivers (i = 1 … K), same constituent, log10 concentration, all records cut to
the years of river 0:

1. **Change at each river.** b_i is the `signal_test` coefficient of `step_column(t, t0)`, with X0 = intercept, linear
   trend, two annual harmonics, and for real records the river's own log Q and its square. The trend stays in X0
   because upgrades are not placed at random: a river that was already getting worse or better is not comparable
   without it.
2. **Its SD.** s_i is the SD of the coefficient over that test's B = 199 bootstrap replicates, not the stated SE. The
   stated SE overstates the real spread by a factor that depends on β, which is how the two-site trend test failed.
3. **Comparison.** With weights w_i = 1 / s_i² over the K comparison rivers, c = Σ w b / Σ w is their mean change, and
   φ = Σ w (b − c)² / (K − 1) is the Birge (1932) ratio: how much the changes really scatter relative to their SDs.

   T = (b_0 − c) / sqrt(φ (s_0² + 1 / Σ w)).

   φ is not floored at 1. It falls below 1 when rivers share weather, because shared noise does not scatter them, and
   that is where any gain in power comes from. It rises above 1 when the noise model understates the slow noise, and
   that is the protection against steepening.
4. **Two reference distributions:**
   - **T-t:** Student's t with K − 1 degrees of freedom. Exact if b_i ~ N(m, φ s_i²) independently with s_i known.
     Gives an interval for b_0 − c: the change beyond that of the comparison rivers.
   - **T-perm:** each of the K + 1 rivers takes the role of river 0 in turn, with the other K as its comparisons.
     p = the share of the K + 1 values of |T_i| that are at least |T_0|. At level α it needs K ≥ 1/α − 1 rivers
     (19 at 5%).

## The trap in checking this: a placebo test that cannot fail

If river 0 is as likely to be any of the K + 1 rivers, T-perm has the right level **by arithmetic**, for any noise,
any persistence and any correlation. Giving every river its turn and averaging the false-positive rate would return
about 5% even if the method were useless for a particular kind of river. So a pooled placebo rate is **not evidence**
for T-perm.

What can go wrong is the level for a river that is *unlike* its comparisons: more or less persistent, noisier, sampled
less often, or under different weather. Ferman and Pinto (2019) show this problem for groups of unequal size. An
analyst has one such river, not a random one. The checks below therefore fix what is different about river 0.

## Part A: simulation

Records of 20 years, monthly (day 15 ± 5), with the season, persistent noise (SD 0.15 log10) and nugget (SD 0.075) of
`flow_timescales.make`, without flow. t0 is uniform between 35% and 65% of the record. Shared weather of coherence ρ:
persistent noise = sqrt(ρ) × a common series + sqrt(1 − ρ) × the river's own, both of the cell's noise shape. Residual
coherence between real sites was 0.14–0.62 (validation §8) and 0.27–0.45 (§22); ρ = 0.4 is used. 400 datasets per cell,
K = 19, and the first 9 of them for K = 9. No river changes at t0.

| Cell | Comparison rivers | River 0 |
| :--- | :--- | :--- |
| N1 | β 1.0, ρ 0 | the same |
| N2 | β 1.0, ρ 0.4 | the same |
| N3 | β 0.5, ρ 0.4 | the same |
| N4 | β 1.5, ρ 0.4 | the same |
| N5 | steepening (f^−0.3 to 2.5 years, f^−1.8 beyond), ρ 0 | the same |
| N6 | steepening, ρ 0.4 | the same |
| N7 | β uniform on 0.4–1.6, ρ 0 | β 1.5 |
| N8 | β uniform on 0.4–1.6, ρ 0 | β 0.5 |
| N9 | β 1.0, ρ 0.4 | sampled quarterly |
| N10 | β 1.0, ρ 0.4 | all noise twice as large |

**Limits, reported and not scored** (the method is expected to fail the first three; the docs must say so if it is
added):
- **X1:** river 0 has steepening noise, its comparisons β 1.0 (ρ 0).
- **X2:** comparisons share weather (ρ 0.6), river 0 lies outside it.
- **X3:** river 0 is *chosen* because it looked bad. In the N2 datasets, it is the river whose mean over the 3 years
  before t0 is highest relative to its earlier mean. A return to normal then looks like an improvement. Reported for
  the package's test too.
- **X4:** 3 of the 19 comparison rivers also improved by 0.155 log10 (30%), in the N2 datasets: the loss of power.

A change shared by all rivers needs no cell: adding the same step to every river leaves T unchanged exactly. The
package's test on such data (a shared 0.155 step, N2) is reported, but does not count as evidence for the method,
because it follows from the definition.

**Power needs no extra simulation.** Adding a step δ to river 0 changes b_0 by exactly δ and leaves every SD unchanged
(t0's column is in the model). Power is read from the null datasets for falls of 10, 20, 30 and 50%.

## Part B: real records

The 603 LAWA North Island records at 94 sites, 8 constituents. Each record is river 0 twice, at two dates drawn
uniformly between 35% and 65% of its span. The 19 comparison rivers are drawn at random from the other sites with the
same constituent and, within river 0's years: samples reaching within a year of both ends, and at least 24 samples in
at least 3 different years on each side of t0. River 0 must meet the same rule. No change is known at these dates, so a
rejection is a false positive, apart from real changes nobody recorded.

**Strata.** Scored by what makes river 0 unlike its comparisons: the lowest and highest thirds of β̂_0 minus the median
β̂ of its comparisons; of log(s_0 / median s_i); and of log(n_0 / median n_i). Six strata.

## Scoring

- **Simulation level:** a cell fails if its rate is above 5% by a one-sided exact binomial test at 0.05/10. Rates that
  are too low are reported as lost power.
- **Real level:**
  - pooled (T-t only, since T-perm's is arithmetic): fails above 7.5%, or if the 95% interval (2,000 resamples of whole
    sites) lies wholly above 5%.
  - each stratum: fails above 10%, or if its interval at level 1 − 0.05/6 lies wholly above 5%. The stratum ceiling is
    wider because a stratum holds only a third of the tests: at 7.5%, a sound method would often fail one of six by
    chance.
- **Gain on real records:** the share of records in which a 30% fall is found, minus the same for the package's step
  test on river 0 alone, each at the critical value that gives it 5% false positives on these same records without a
  fall. 95% interval from resampling sites. Raw power at p ≤ 0.05 is also reported.

## Decisions, fixed now

1. **Honest.** T-t or T-perm is a candidate only if it passes all ten N cells at K = 19 and its real-record level
   checks.
2. **Worth having.** A candidate is added only if at least one holds:
   - **(a) more power:** it finds a 30% fall in at least 10 percentage points more real records, with the 95% lower
     limit above 0. Below that, collecting 19 comparison records is not worth the work;
   - **(b) protection:** the package's step test fails the level rule in N5 or N6, where the candidate passes.
3. **Which one.** If both are added candidates, the one with more raw power for a 30% fall on the real records; T-t if
   they are within 1 point, since it also gives an interval.
4. **How many rivers.** The documented minimum K is 9 if T-t also passes all ten cells at K = 9, else 19.
5. **If added:** one function taking the river, its comparison rivers and t0, labelled experimental until it has been
   shown on real dated changes, with the limits X1–X4 and their measured rates in the documentation.
6. **If not:** nothing enters the package. The study stays in `validation/`. An unclear result counts as not.
7. If the package's own step test fails in any N cell, that is documented whatever happens to the new method.

## What is expected, said now

- **The gain in power is modest and may miss the bar.** With equal rivers and coherence ρ, the SE of b_0 − c is
  sqrt((1 − ρ)(1 + 1/K)) times that of b_0, and the critical value rises from 1.96 to 2.10 (t, 18 df). At K = 19 the
  two cancel near ρ = 0.17. At ρ = 0.35, a fall the package finds half the time would be found about 60% of the time.
  Real rivers also differ in their own changes, which lowers this.
- **At ρ = 0 it loses power**, in exchange for protection.
- **The step test may not need protection.** The trend term in X0 already absorbs most of what steepening noise does.
  If so, 2(b) fails.
- **N7 and N8 are the likeliest failures:** the misstatement of the SE that depends on β.
- **T-perm has less power than T-t** at K = 19, because river 0 must be the most extreme of all 20.

## What a pass would not show

- That the upgrade caused the change: something else at that river at that date would look the same.
- That it finds real dated changes. Two attempts to collect those found too few with enough power
  (DATED_CHANGE_RESULTS.md), and this study adds none.
- That any set of rivers will do. Comparison rivers must not be affected by the change (not downstream of it), and must
  be chosen without looking at their values after t0.

## Rules

Seeds are "comparison rivers " plus the part, cell or site, and dataset. Each dataset's 20 rivers are tested with
B = 199. The levels, cells, thirds and the 10-point, 7.5% and 10% limits are judgements, fixed now. Every level in the
code is a named argument or constant. Anything decided after a result is an amendment below, with its reason.

## References

- Abadie, A., Diamond, A. and Hainmueller, J. (2010). Synthetic control methods for comparative case studies:
  estimating the effect of California's tobacco control program. *Journal of the American Statistical Association*
  105(490), 493–505. doi:10.1198/jasa.2009.ap08746.
- Birge, R. T. (1932). The calculation of errors by the method of least squares. *Physical Review* 40(2), 207–227.
  doi:10.1103/PhysRev.40.207.
- Conley, T. G. and Taber, C. R. (2011). Inference with "difference in differences" with a small number of policy
  changes. *Review of Economics and Statistics* 93(1), 113–125. doi:10.1162/REST_a_00049.
- Ferman, B. and Pinto, C. (2019). Inference in differences-in-differences with few treated groups and
  heteroskedasticity. *Review of Economics and Statistics* 101(3), 452–467. doi:10.1162/rest_a_00759.
- Stewart-Oaten, A., Murdoch, W. W. and Parker, K. R. (1986). Environmental impact assessment: "pseudoreplication" in
  time? *Ecology* 67(4), 929–940. doi:10.2307/1939815.
- Underwood, A. J. (1991). Beyond BACI: experimental designs for detecting human environmental impacts on temporal
  variations in natural populations. *Marine and Freshwater Research* 42(5), 569–587. doi:10.1071/MF9910569.

## Amendments

No rule was changed after a result was seen. One departure was found afterwards:

- **The simulation did not cut the comparison records to river 0's first and last sample day.** The real-record script
  and the package function do. All simulated records cover the same 20 years, so the cut removes only 0–4 of 240
  samples. In four datasets run both ways, steps of records with nothing cut were identical, the others moved by at
  most 0.019 log10, and p moved by at most one river in 20. The simulation was not rerun.

## Result

Run and scored on 1 January 2027. Full output: `comparison_rivers_output.txt` and `comparison_rivers_real_output.txt`.
The write-up is in docs/validation.md §6. All 4,800 simulated datasets and all 1,206 record-dates were used.

| Rule | T-t | T-perm |
| :--- | :--- | :--- |
| 1. Passes all ten N cells at K = 19 | **no**: N9 9.8% | yes: 3.2–7.5% |
| 1. Passes on real records | **no**: fails where river 0 has the most samples (8.2%, 5.1–12.0%) | yes: strata 2.7–7.7% |
| 2(a). 10 points more power at a 30% fall | no: +6.2 (4.0–8.5) | no: +4.6 (2.6–6.7) |
| 2(b). Passes N5 or N6 where the package's step test fails | (failed rule 1) | **yes**: 4.2% and 3.5%, against 10.0% and 8.5% |

- **Decision:** T-perm is added as `step_against_rivers`, experimental, with at least 19 comparison rivers and no
  interval. T-t is not.
- **Rule 7:** the package's known-date step test fails N5 and N6. This is documented.

**How strong is the case for adding it?** Weaker than the table suggests, for a reason this protocol gave for
placebo rates but did not apply to its own rule 2(b). In N5 and N6, river 0 has the same noise as its comparisons, so
T-perm's rate there is right by arithmetic. What the two cells do show is that the package's test fails. The evidence
that T-perm holds for a river *unlike* its comparisons is N7–N10, X1 and the strata:
- N9, a river sampled quarterly against monthly ones, gave 7.5%. That passes the rule (p = 0.019 against 0.005), but
  it is the highest of the ten and may be a small real excess.
- X1, where only river 0 steepens, gave 6.0%, better than expected.
- X2, comparisons that share weather river 0 does not have, gave 15.8%: a real limit.

**Predictions.** Right: a modest gain that misses the 10-point bar; less power for T-perm than T-t. Wrong: N7 and N8
were named as the likeliest failures, and both passed; the step test was expected not to need protection, and it
does.
