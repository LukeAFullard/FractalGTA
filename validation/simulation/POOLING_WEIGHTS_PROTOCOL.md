# Protocol: pooled regional trends that do not depend on the random seed

*Written on 2 January 2027, before any code for the change. Anything decided later is listed under "Amendments" at the end.*

## The problem

`regional_test` pools the trends of several rivers. **Its pooled estimate changes with the random seed.** This was found when the R05 notebook was run on
Colab and compared with the committed output. For nitrate in the nine Chesapeake rivers:

| Run (same data, 499 draws) | Common trend, % a decade |
| :--- | :---: |
| committed output | −6.2 |
| Colab, same seed | −4.1 |
| here, same seed | −4.8 |
| here, nine other seeds | −4.0 to −6.4 (mean −5.4, SD 0.7) |

The trend of each single river does not change. The weights do: a river's share of the pooled estimate moved by up to 0.08 between runs. Even the same seed gives
different answers on different computers, because rounding differences grow through the refits.

One of the 48 pooled results crossed p = 0.05 on Colab (suspended sediment, 0.060 to 0.038).

## Theory

**Where it comes from.** The common estimate weights the K rivers by the inverse of Σ, the covariance of their trend errors. Σ needs the correlation of those
errors between rivers. The package estimates that correlation from its B bootstrap draws and then inverts it. Inverting an estimated matrix is a known
source of error when many simulations stand behind few numbers (Hartlap et al. 2007; Dodelson and Schneider 2013).

**How large it is.** For normal errors and B much larger than K, the draws move the estimate around its B → ∞ value with a standard deviation of about

> √(Q / B) standard errors, where Q is the heterogeneity statistic of the rivers, and K − 1 on average if they share one trend.

For the nine rivers and 499 draws that is 0.13 standard errors on average. The nine seeds gave about 0.12.

**It also makes the test too ready to find a trend.** The weights are fitted to the same draws that form the null distribution. They suit those draws better
than they suit the real data, so the null is too narrow. More rivers and fewer draws make it worse.

**Planning calculation** (4,000 regions a row; normal t-values, no package code; single-river SEs differing by up to a factor of 2; correlation 0.5):

| Rivers K | Draws B | SD from the draws, in standard errors | False positives at 5%: estimated correlation | the exact correlation |
| :---: | :---: | :---: | :---: | :---: |
| 8 | 199 | 0.14 | 5.4% | 5.0% |
| 9 | 499 | 0.09 | 5.1% | 4.8% |
| 20 | 199 | 0.27 | 6.8% | 5.3% |
| 20 | 499 | 0.16 | 5.4% | 4.8% |
| 50 | 199 | 0.54 | 13.5% | 5.3% |
| 50 | 499 | 0.30 | 7.4% | 5.0% |

Without correlation the numbers are similar (20 rivers, 199 draws: 0.31 and 7.6%). **The documented North Island regions have up to 20 sites and 199 draws.**
§8 reports 7–9.5% false positives for the pooled tests with correlated noise; for its 8 sites this explains only a small part of the excess.

**The random-effects estimate has the same fault**, because it uses the same Σ. So do the shrunken site estimates.

## The change to test

**E: compute the correlation exactly instead of estimating it.** The noise model already fixes it. Given the noise parameters of each river, the trend estimate is a
weighted sum of its samples, aᵢ′yᵢ, with known weights. In the model the shared part of two rivers' noise has the cross-spectrum
ρ·√(SᵢSⱼ), a power law with the average of their two β. So

> Cov(θ̂ᵢ, θ̂ⱼ) = ρ · sᵢ sⱼ · aᵢ′ K₍βᵢ₊βⱼ₎⸝₂ aⱼ

where K holds the autocovariance at the distances in time between the samples of river i and those of river j. Nuggets are independent and count only in
the variances. The correlation follows by division.

- **Nothing new is assumed.** It is the value that the present method approaches with endless draws, except that the draws also re-estimate β and the exact
  formula holds β at the value the null is simulated with. That difference is measured in gate G2.
- **The p-values still come from the bootstrap.** The draws still re-estimate β and the nugget, each with its own ρ. Only the weights are fixed before the draws.
- **No setting is added.**
- ρ itself is corrected with 200 pilot draws. This leaves a little dependence on the seed, which S1 measures.

**F, the fallback, tested only if E fails G1, G2, S1 or S3:** estimate the correlation from separate draws, B_w = (K − 1)/x² of them, with x = 0.05 the accepted
SD in standard errors (a documented argument). Eight sites need 2,800 draws and 20 need 7,600, so it is slow.

**W, for comparison only:** weights by the inverse variance of each river, ignoring the correlation, tested against the same bootstrap. Its estimate does not
depend on the draws at all. It cannot be adopted from this study, because it is another estimator. It is reported because GLS weights can be negative, which
users find hard to accept. If W loses almost nothing, that is a reason for a later protocol.

## What has been seen already

- The runs in the first table, and the full Colab output of R05.
- The published pooled results of §8 and §20.
- Nothing with exact weights has been computed for any record, simulated or real.

## Gates: is the formula right and coded correctly?

- **G1.** In 20 simulated regions of 8 rivers (`coh05` and `storage`, ten each), draw 5,000 joint noise records, apply the fixed weights aᵢ, and compare the
  correlations with the formula. Passes if at least 93% of the pairs agree within 2 Monte Carlo standard errors and all within 5.
- **G2.** In the same regions, compare the formula with the correlation of the refitted t-values from 2,000 draws at the same fixed ρ. Passes if the mean difference is at
  most 0.03 and the common estimates with both weights differ by at most 0.1 standard errors in at least 90% of the regions.

## Stage 1: simulation

The generator and noises of §8 (`regional_pooling.py`) with new seeds. Present and exact weights are applied to **the same draws** in every region, so the
comparison is paired. α = 0.05, 95% intervals, B = 199.

| Part | Regions |
| :--- | :--- |
| no trend, 8 rivers | 500 each of `indep`, `coh05`, `coh08`, `twoscale`, `storage` |
| no trend, 20 rivers | 500 each of `coh05`, `twoscale`, `storage` |
| trend of 1 SD at every river | 300 each of `coh05` with 8 and 20 rivers |
| seeds | 20 regions of 8 and 20 of 20 rivers (`coh05`), 10 seeds each |

Criteria, each for the common and the random-effects estimate:

- **S1, the seed.** The SD of the estimate over seeds is at most 0.05 standard errors in at least 90% of regions, for 8 and for 20 rivers.
  For the random-effects estimate the criterion is 0.10, because its between-river SD is read off a grid.
- **S2, false positives.** The rate with exact weights is not higher than with the present ones: the upper end of the 95% interval of the paired difference is at most
  +1 percentage point, pooled over noises, for 8 and for 20 rivers.
- **S3, accuracy.** The RMSE of the estimate, over all regions, is at most 1.02 times the present one. Theory says it falls (by 1–3%).

Prediction, not a criterion: with 20 rivers the common test's false positives fall by about 1.5 points. If they do not, the theory above is incomplete, and
that is reported.

The levels themselves are reported whatever they are, with the coverage and power of both, and they replace the table of §8.

## Stage 2: real rivers never pooled before

**The pooled tests have never had a placebo test on real rivers.** The national US records of Oelsner et al. (2017) allow one. They were used here for single
rivers, and never for pooling.

- **Groups:** records of one variable whose gauges share the first two digits of the gauge number (a major river basin), without non-detects, with at
  least 100 samples over at least 15 years, one record per site (the longest). Groups of at least 4 gauges: 89, with 4 to 67 sites (median 11). Only these counts have been
  looked at.
- **Placebo:** one random daily series for each group and β = 0.5, 1, 1.5, standardised once and sampled on the dates of every site. All sites share it, so a
  true pooled effect of zero is tested against a shared signal, like a regional trend. 267 tests.
- **Design:** level, season, log flow and its square, linear trend, then the placebo. B = 499, the package default.
- **P1, not worse:** the rate with exact weights is at most 1 point above the present one (upper end of the 95% interval of the paired difference, resampling
  basins).
- **P2, valid on real rivers:** for the exact weights, the rate is at most 7.5% for the common and for the random-effects test. This decides the wording of
  the documentation, not the adoption.
- **Prediction:** in groups of 20 sites or more, the present weights give more false positives than the exact ones.

## Decision, fixed now

| Result | What happens |
| :--- | :--- |
| G1, G2, S1, S2, S3 and P1 pass | Exact weights replace the estimated ones in `regional_test`. There is no option to go back, because the present weights are a noisy version of the same quantity. |
| G1, G2, S1 or S3 fails | F is tested with the same criteria and new seeds. |
| S2 or P1 fails, or F fails | No change. The documentation and the printed result state the error from the draws, √(Q/B) standard errors, and advise a B to keep it small. |
| P2 fails | The documentation says that the pooled test finds too many regional changes on real rivers, with the rate. |

**After adoption,** every documented pooled result is computed again and replaced, whichever way it moves: §8 (simulation and Chesapeake), the C_T check of §8 as far
as it uses the correlation, and the North Island regions of §20. Every conclusion that changes is listed. The notebooks S09, S10, R05 and N05 then compare with the new
outputs.

## Limits known in advance

- The exact weights are exact for the model: one ρ for all pairs, or one for each pair, at all time scales. `twoscale` tests a region that breaks it.
- The weights do not allow for the uncertainty of ρ and β. The bootstrap null does.
- This removes the dependence of the estimate on the draws. The p-value keeps its usual Monte Carlo error, at p = 0.05 a standard error of 0.010 with 499 draws.

## Code

`validation/simulation/pooling_weights.py` (gates, stage 1), `validation/usgs/pooling_placebo.py` (stage 2); rows are committed before they are scored. Expected time: about
8 hours for stage 1 and 1–2 hours for stage 2 on 4 cores.

## References

- Dodelson, S. and Schneider, M. D. (2013). The effect of covariance estimator error on cosmological parameter constraints. *Physical Review D* 88, 063537.
  doi:10.1103/PhysRevD.88.063537.
- Hartlap, J., Simon, P. and Schneider, P. (2007). Why your model parameter confidences might be too optimistic. Unbiased estimation of the inverse covariance matrix.
  *Astronomy & Astrophysics* 464, 399–404. doi:10.1051/0004-6361:20066170.
- Oelsner, G. P., Sprague, L. A., Murphy, J. C. and others (2017). Water-quality trends in the Nation's rivers and streams, 1972–2012. *USGS Scientific Investigations Report*
  2017–5006. doi:10.3133/sir20175006.

## Amendments

**Details, decided on 2 January 2027 before any result:**

1. `regional_test` is split inside the package into the draws and the pooling, so that several weights can use the same draws. Its results are
   bit-identical to those before (checked in three simulated regions).
2. The weights aᵢ and the exact correlation use the noise parameters with which the null is simulated: each river's pooled β, with its nugget and scale.
3. S2 uses a normal interval for the mean paired difference. Regions are drawn with seeds from 50 million upwards; the draws of `regional_test` have a seed of
   their own. S1 divides the SD over the 10 seeds by the mean standard error over those seeds.
4. W is the same code with the correlation set to zero in the weights, tested against the same draws.
5. Stage 2: records are filtered first, and then the one with most samples is kept for each gauge. That gives 92 groups (1,337 records), not 89: the first count kept one
   record per site before filtering. Sample days without a positive daily flow are left out; a record must keep 100.

**After the gates (2 January 2027):**

6. **G1 passed, G2 failed.** The formula matches simulation for fixed weights (95.2% of 560 pairs within 2 standard errors). The refitted t-values are less
   correlated than the formula says, by 0.056 on average (limit 0.03), and the common estimates agreed within 0.1 standard errors in 85% of 20 regions (limit 90%).
   **The theory above was wrong on one point:** the exact correlation is not the limit of the present one. In four of the gate regions, looked at afterwards, the mean correlation
   was 0.59 by the formula, 0.57 for the refitted estimates and 0.51 for the refitted t-values. The package uses t-values, and their standard errors vary from draw to
   draw, which lowers the correlation. E is therefore another weighting, not an exact version of the present one. By the decision table it is not adopted here.
7. **The second part of G2 was too strict.** With 2,000 draws the √(Q/B) noise alone puts about 9% of regions outside 0.1 standard errors. The first part fails
   regardless, so the decision stands.
8. **F cannot pass S1 as written.** x = 0.05 sets the *average* SD to 0.05, while S1 asks that 90% of regions stay below 0.05. In the best case about 60% do, and S1 passes with a chance of
   0.5%. Half of x would pass, but needs 11,200 draws for 8 sites and 30,400 for 20, about an hour of computing for one region of 20. That is not usable, so x is not
   changed. F is still run on S1 for 8 rivers, and one failed criterion decides.
9. **Stage 1 (S2, S3) and stage 2 are not run.** Their purpose was to decide on a change, and no candidate is left. The real-river groups stay unused, so a later
   protocol can test on them.
10. **Check of the error formula, decided before its run.** The decision table says that the printed result states the error from the draws. In the S1 regions (present weights, 8 and 20 rivers,
    B = 199, 10 seeds) the observed SD over seeds is compared with √(Q/B) × SE. For the random-effects estimate Q uses the covariance with the between-river variance added.
    The formula is printed for an estimate only if the ratio of root mean squares, observed over predicted, lies between 0.8 and 1.25 for both numbers of rivers.

**After the first seed study (2 January 2027):**

11. **F passed S1 for 8 rivers; amendment 8 was wrong.** The SD over seeds was within the limit in 18 of 20 regions for the common estimate (exactly the 90% needed) and in all 20 for the
    random-effects estimate. Amendment 8 took Q to average K − 1. In these regions it averaged 0.63–0.66 of that, because the single-river standard errors include the uncertainty of β and are
    wider than the scatter of the estimates. F therefore stays a candidate, and amendment 9 is withdrawn for it: S1 for 20 rivers comes next, and S2, S3 and
    stage 2 follow if it passes.
12. **Faster draws for F's weights.** They are drawn at the sample dates only, from the covariance checked in G1, and not as full daily series. The distribution is the same: with 6,000
    draws for each method in two regions the mean correlations differ by 0.005 (SE 0.009) and 0.004 (SE 0.008). F for 20 rivers uses the same regions and seeds as the present weights.
13. **Error formula (amendment 10):** the ratio was 0.87 and 0.96 for the common estimate (passes), and 0.78 and 0.86 for the random-effects estimate (fails at 8 rivers, where the formula is too
    large). If the formula is needed, it is printed for the common estimate only.
14. **The run for 20 rivers stopped after 160 of its 200 fits**, at a region whose coherence draws include negative values, which the faster draws of amendment 12 could not make. Such draws now come
    from the package's own sampler. The 160 finished fits are unaffected and were committed before scoring. They already decide S1: three of the 16 complete regions are above the limit, and
    at most two of 20 may be. The other 40 fits are run to complete the record.
15. **The documented regional results are computed again with more draws (2 January 2027, before any new value was seen).** The method stays the same. Only B changes, by a rule
    that does not look at the estimates or p-values:
    - Each group of rivers is first run with 499 draws, the package default. If `draws_needed(0.05)` is larger, the group is run again with that number. There is no upper limit.
    - It covers the 24 Chesapeake tests (§8, 499 draws before) and the 58 North Island groups (§20, 199 before). The seed labels stay as they were.
    - **The new values replace the old ones, whichever way they move.** Every estimate that moves by more than 0.2 of its standard error, and every p-value that crosses 0.05, is listed.
    - **Check with a second seed.** Everything is run once more with another seed label, fixed now (`second`). For the common and random-effects estimates the SD between seeds, estimated from
      the differences as root mean square / √2, should be at most 0.05 and 0.10 standard errors. The second run is a check only. Its values are not used, and results whose p-value
      lies on both sides of 0.05 in the two runs are marked as borderline.
