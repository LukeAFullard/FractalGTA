# Results: do the pooled regional trends have to depend on the random seed?

Protocol: [POOLING_WEIGHTS_PROTOCOL.md](POOLING_WEIGHTS_PROTOCOL.md), written first; its amendments 6–14 list everything decided later. Output:
[pooling_weights/output.txt](pooling_weights/output.txt).

## In short

- **The method does not change.** Two other ways to set the rivers' weights were tested, and both missed a criterion fixed in advance.
- **`regional_test` now prints how much its common estimate depends on the seed,** and how many draws make that small. The estimates, intervals and p-values themselves are
  unchanged for a given seed and B.
- **Use more draws for many rivers.** An SD of 0.05 standard errors needs about 1,400 draws with 8 rivers and 5,200 with 20. The default of 499 gives about 0.08 and 0.16.

## The two candidates

| | Idea | Result |
| :--- | :--- | :--- |
| **E, exact weights** | compute the correlation of the trend errors from the noise model | **fails gate G2** |
| **F, separate draws** | estimate it from extra draws that the test does not use (2,800 with 8 rivers, 7,600 with 20) | passes S1 with 8 rivers, **fails with 20** |

**E.** The formula is right: it matches brute-force simulation for fixed weights (95.2% of 560 pairs within 2 standard errors). The present method, though, correlates refitted
*t-values*. Their standard errors vary from draw to draw, which lowers the correlation by 0.056 on average (limit 0.03). E is therefore a different weighting, and not the present one without its
noise, as the protocol had assumed.

**F.** SD of the estimate over 10 seeds, in standard errors:

| | Rivers | Present, 199 draws: median (largest) | F: median (largest) | F: regions within the limit | Needed |
| :--- | :---: | :---: | :---: | :---: | :---: |
| common (limit 0.05) | 8 | 0.121 (0.239) | 0.032 (0.056) | 90% | 90%: passes |
| common (limit 0.05) | 20 | 0.237 (0.387) | 0.037 (0.061) | 80% | 90%: **fails** |
| random effects (limit 0.10) | 8 | 0.105 (0.195) | 0.029 (0.051) | 100% | 90%: passes |
| random effects (limit 0.10) | 20 | 0.185 (0.374) | 0.033 (0.072) | 100% | 90%: passes |

**F misses narrowly, and the protocol set it up badly.** Its number of draws aims at an *average* SD of 0.05, while the criterion asks nearly every region to be below 0.05. It is still
four to seven times steadier than the present estimate with 199 draws, mostly because it uses many more draws. The present method gets the same gain from a larger B, without a second set of draws.

## The error formula

√(Q/B) standard errors, with Q the heterogeneity statistic of the rivers. Root mean square over the 20 regions, present weights, B = 199:

| | Rivers | Observed | Formula | Ratio (accepted: 0.8–1.25) |
| :--- | :---: | :---: | :---: | :---: |
| common | 8 | 0.132 | 0.152 | 0.87 |
| common | 20 | 0.256 | 0.267 | 0.96 |
| random effects | 8 | 0.111 | 0.141 | **0.78** |
| random effects | 20 | 0.203 | 0.235 | 0.86 |

It is printed for the common estimate only. It errs on the large side.

**What it means for a p-value.** With 20 rivers and 199 draws, 4 of the 20 trend-free regions had a common p-value on both sides of 0.05 in their ten seeds.

## The documented regional results, computed again (amendment 15)

The 24 Chesapeake tests and the 58 North Island groups were run again with the number of draws that the formula asks for. What changed is in
[docs/validation.md](../../docs/validation.md) §8, and every moved value is in [rerun_output.txt](pooling_weights/rerun_output.txt). The check with a second seed
is also there.

## Not tested

- **S2, S3 and stage 2 were not run,** because no candidate was left. The planning calculation says that the present weights give too many false positives when rivers are many and draws
  few (6.8–7.6% for 20 rivers and 199 draws, 5.4–5.6% with 499). That is a calculation with ideal normal numbers. The package was not tested for it.
- **The pooled tests still have no placebo test on real rivers.** The 92 groups of US rivers chosen for it ([pooling_placebo.py](../usgs/pooling_placebo.py)) have not been used.
- The regions are simulated with coherence 0.5 and no trend.

## Mistakes in the protocol, for the record

1. E was described as the limit of the present method. It is not (amendment 6).
2. F was predicted to fail with 8 rivers with near certainty. It passed (amendments 8 and 11).
3. F's number of draws did not match its criterion (amendment 8).
