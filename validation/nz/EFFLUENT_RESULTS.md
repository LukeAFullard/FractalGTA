# Do measured changes at sewage works explain the change in river phosphate trends? Results

Protocol: [EFFLUENT_PROTOCOL.md](EFFLUENT_PROTOCOL.md), written first. Output: [stage 0](effluent/stage0_output.txt),
[decision and other reports](effluent/effluent_output.txt), and [checks added later](effluent/effluent_posthoc_output.txt).

## In short

- **Supported.** English river phosphate trends changed between the 2000s and the 2010s where the effluent of the sewage works upstream did,
  and more where it changed more. In 46 records never looked at before, the slope of observed on predicted change is
  **0.42 [0.15, 0.80]**. 0 would mean no relation, 1 exactly the predicted change.
- **Both controls pass.** The works of a neighbouring river do not explain it, and nitrate at the same sites does not follow it.
- **In English phosphate, most of the extra misses go away.** At all 98 sites, 24.5% of the changes fell outside the model's 95% range where
  10.1% were expected. After subtracting the predicted change it is 13.3%.
- **This covers English phosphate only.** The extra misses in nitrate and in the US are not explained by it.
- **The package does not change.** A flow-adjusted trend still describes its own period and is not a forecast.

![Left: observed change of trend against the change predicted from sewage effluent, 98 river sites, close to the 1:1 line for large
predicted changes. Right: misses fall from 24% to 13% after taking out the predicted change; 10% are expected](../figures/effluent_misses.png)

## Data

The predicted change uses the measured effluent, the size of the works and the median river flow, never the river's own concentrations.

| | Number |
| :--- | :---: |
| English orthophosphate records with flow, 2000–2009 and 2010–2019 | 168 |
| left out: river point could not be placed on the river network | 20 |
| left out: less than 80% of the works' flow sampled, or a sampled works of unknown size | 50 |
| **used** | **98** |
| of these fresh, no trend computed before | 46 |
| of these scored in the [flow-misses study](FLOW_MISSES_RESULTS.md) | 52 |
| of the 98, no works upstream (predicted change 0) | 21 |

## Stage 0. Is the test good enough?

1,000 simulated studies for each truth, fresh records:

| Simulated truth | "Supported" | Lower end above 0 | Mean slope found |
| :--- | :---: | :---: | :---: |
| no effect | 1.0% | 3.4% | 0.00 |
| no effect, changes shared by regions | 1.0% | 2.3% | −0.01 |
| half the predicted effect | 41% | 60% | 0.46 |
| the full predicted effect | 94% | 98% | 0.92 |

**The fresh records decide,** by the rule set in advance. They were too few to find half the effect reliably (60% against the 80% asked for).
That would have mattered for a "not decided".

## The decision

Fresh records, 95% intervals from 2,000 draws of whole hydrometric areas, one intercept for each region:

| | Slope | Needed |
| :--- | :---: | :--- |
| **Observed on predicted change, 46 records** | **+0.42 [+0.15, +0.80]** | lower end above 0: **yes** |
| Same, with the works of the nearest unconnected river beside it | +0.32 [+0.06, +0.69] | lower end above 0: **yes** |
| Nitrate on the predicted phosphate change, 40 records | −0.06 [−0.24, +0.09] | |
| Phosphate slope less nitrate slope | +0.49 [+0.19, +0.91] | lower end above 0: **yes** |

**Verdict: supported.** The first control passes narrowly.

## Also reported, not deciding

| Flow-adjusted change on predicted change | Slope | Records |
| :--- | :---: | :---: |
| fresh | +0.42 [+0.15, +0.80] | 46 |
| scored before | +0.81 [+0.72, +1.02] | 52 |
| all | +0.70 [+0.56, +0.80] | 98 |
| all, trends as measured | +0.64 [+0.52, +0.78] | 98 |
| all, trend of the first decade on its predicted trend | +0.70 [+0.59, +0.83] | 98 |
| all, only sites with works upstream | +0.72 [+0.55, +0.86] | 77 |

- **Other choices for the prediction** (background 0.01 or 0.1 mg/l, orthophosphate share 0.7 or 1, half of the works' flow sampled) give
  0.35 to 0.56 in the fresh records and 0.64 to 0.85 in all. Every lower end is above 0.
- **The slope is below 1.** That was expected: noise in the effluent data takes off about a tenth, and riverbed sediment buffers phosphorus.
  Works sizes are permitted flows and not real ones, which also blurs the prediction. This study cannot separate these reasons.

**Do the extra misses go away?** The predicted change itself is subtracted, without fitting anything:

| Misses | Expected | As observed | After subtracting | Fall, points |
| :--- | :---: | :---: | :---: | :---: |
| fresh, 46 | 10.4% | 23.9% | 15.2% | +8.7 [+2.2, +15.4] |
| scored before, 52 | 9.9% | 25.0% | 11.5% | +13.5 [+2.4, +25.6] |
| **all, 98** | **10.1%** | **24.5%** | **13.3%** | **+11.2 [+3.4, +19.1]** |

What is left at all 98 sites is +3.1 points [−3.5, +11.8], which can be chance or other changes.

## Checks added after the result

- **No single river or area carries it.** Leaving out one hydrometric area at a time gives 0.32 to 0.59 in the fresh records, 0.68 to 0.72 in
  all.
- **Shuffled predictions rarely do as well.** With the predictions exchanged between rivers of the same region, a slope as large comes up
  with p = 0.009 in the fresh records and 0.0002 in all.
- **Ranks agree:** correlation 0.56 and 0.59 about the regional means.
- **Few rivers were predicted to turn down.** Only 4 of the 98 had a predicted change below −0.02 log₁₀ units a year. They did turn down on average
  (predicted −0.034, observed −0.040). But the evidence is mainly about *how much* a fall slowed, not about both directions.
- **Some misses remain where little change was predicted:** 10 of 58 sites, where about 6 are expected.

## What it means

- **A trend that stops can be a real event.** The data fit a simple account: in many English rivers phosphate fell in the 2000s as the sewage works
  discharged less, and the fall ended when the effluent stopped improving. The model's range only allows for noise, so it cannot foresee this.
- **The flow-misses study is better explained, for one part.** There, real changes were the best explanation but not proven. They are now supported
  by separate measurements for English phosphate.
- **It is an association with two controls, not an experiment.** A cause that changed the effluent and the river of the same catchments, but not
  their neighbours or their nitrate, would look the same.

## Limits

- England and phosphate only. Nitrate and the US need their own sources of evidence.
- 46 fresh records: the size of the effect is known only roughly.
- The fresh records have a few non-detects (up to 5% of months), entered at half their limit.
- Most works have no effluent data after 2009. They are taken as unchanged if no phosphorus limit started in 2010–2019.
- River and effluent samples may share laboratories. Regional intercepts and the controls make this an unlikely reason.

## References

Given in the [protocol](EFFLUENT_PROTOCOL.md#references).

Data: Environment Agency Water Quality Archive, Open Government Licence v3.0; Environment Agency register of consented discharges (conditional
licence, not redistributed); UK National River Flow Archive, UK Centre for Ecology & Hydrology; OS Open Rivers, contains OS data © Crown
copyright and database right 2026.
