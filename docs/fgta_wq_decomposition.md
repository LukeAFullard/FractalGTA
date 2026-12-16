# Reading the fgta_wq decomposition, and using it to look for human-caused change

`fgta_wq.decompose()` writes each log-concentration as a sum of parts:

```
y(t) = level + seasonal + flow + sponge + trend + fractal_slow + fractal_fast + noise
```

The parts are fitted **jointly**. The regression terms are estimated by generalised least squares under the fitted
1/f^β + nugget noise model, and the two fractal parts are the best linear prediction of the leftover persistent noise.
"Jointly" matters. Each term is estimated *after accounting for* every other term, and because the noise model knows that
slow wander is normal, slow regression terms are not credited with variance that persistence alone would produce.

## 1. What each component represents

| Component | How it is built | What it represents physically | Timescale | Human influence it can contain |
| :--- | :--- | :--- | :--- | :--- |
| **level** | intercept | long-run mean of the record | — | — |
| **seasonal** | 2 annual harmonics (fixed shape and amplitude) | the average annual cycle: temperature, biology, growing season, seasonal flow paths | 6–12 months | fertiliser timing, irrigation season (only if constant over the record) |
| **flow** (same-day Q) | log Q and (log Q)² on the sample day | the **dilution / flushing response** to today's discharge. This is what WRTDS "flow-normalises" away. Positive slope = mobilisation (sediment, TP, DOC). Negative slope = dilution of a steady source (point sources, groundwater-fed NO₃) | days–weeks (storm scale) | anything acting through Q: dams, abstraction, urbanisation of runoff. A change in the *shape* of the C–Q curve is a classic human signature (see §3) |
| **sponge** | exponential memories of daily log Q with 90-day and 3-year time constants (S90, S1095) | **antecedent wetness / catchment storage**. S90 is the seasonal wetting-up state of soils and shallow groundwater. S1095 is the multi-year wet-or-dry state of deeper stores: a drought deficit or a wet-decade surplus. Drought-then-flush behaviour lives here | 3 months – 3+ years | mostly climatic. It *also* absorbs any flow trend, including climate-change-driven or abstraction-driven drying |
| **trend** | straight line in time | change in the mean **not explained** by season, today's flow or flow history. This is the estimand of the trend test | the whole record | land use, point-source changes, fertiliser and manure management, best-management practices, legacy-store depletion, *plus* any slow natural change that is not a function of flow |
| **fractal_slow** | the 1/f^β residual at periods > 1 year, kriged | **unexplained multi-year persistence**: slow wander that is neither flow-related nor a straight line. This includes 1/f dispersal of past inputs through the catchment (Kirchner & Neal 2013) | 1 year – decades | **non-linear** human changes (rise-then-fall, steps) also show up here, because the model treats anything that is not a straight line as noise |
| **fractal_fast** | the 1/f^β residual at periods < 1 year | storm-to-storm and month-to-month deviations the flow terms do not capture: hysteresis, first flush, event-specific sources | days – 1 year | spills, single events. Rarely useful for trends |
| **noise** | white nugget | sampling and lab error, and grab-scale variation shared with no other day | single sample | none. Monthly grabs usually cannot separate it from fractal_fast, so read fractal_fast + noise together as "what is left" |

**Variance shares** (`Decomposition.variance_share`) are var(component) / var(y) at the sample dates. They need not sum to 1,
because the components covary (wet years have both high flow and high storage). Across the 77 USGS series the median
shares are seasonal 0.20, flow 0.45, sponge 0.06, trend 0.01, slow 1/f 0.03 and what-is-left 0.24. **Trend is almost
always the smallest component.** That is normal, and it is why a careful noise model matters.

**Uncertainty.** The regression parts come with pointwise SEs (`component_se`). They are plug-in SEs, so use
`signal_test` for inference on any one of them. Slow components compete for the same low-frequency variance: the
simulation study recovers same-day flow with R² 0.99 and the sponge with 0.86–0.98, but the trend with only 0.60–0.73 and
the slow fractal with only 0.26–0.57. Show sponge + trend + fractal_slow together, alongside the raw data.

## 2. Three estimands: which trend answers which question

Each extra block removes one natural driver from the trend, and changes what the trend means.

| Trend reported | Mean model | Question it answers |
| :--- | :--- | :--- |
| **raw** | season | Has concentration changed, for any reason? What an ecologist or regulator experiences |
| **flow-adjusted** | season + same-day Q | Has concentration changed at a given flow? (WRTDS-like) Removes year-to-year weather |
| **sponge-normalised** | season + Q + S90 + S1095 | Has concentration changed at a given flow *and* catchment wetness history? Removes multi-year wet/dry cycles as well |

The **differences** between them are an attribution in themselves:
- raw − flow-adjusted ≈ change delivered through today's flow;
- flow-adjusted − sponge-normalised ≈ change delivered through storage and antecedent conditions.

If climate is drying a catchment, the sponge absorbs that drying. The sponge-normalised trend is then the change
*beyond* what the new hydrology explains. That is usually the right estimand for "did management work?". It is the
wrong one for "is the river getting worse?".

## 3. How to look for an anthropogenic change

In a 1/f world, a human change is only distinguishable from natural wander if you say **in advance** what it should
look like. An unspecified "is there any change?" has to compete against all the slow wander the river makes on its
own. That is why power for a generic linear trend is low (about 17% for a 1-SD change over 25 years at β ≈ 1). A
hypothesis with a shape and a date concentrates the evidence. Every option below runs through the same calibrated
`signal_test`, which accepts any single test column `x1`. The helpers in `fgta_wq.changes` build the columns
(`step_column`, `ramp_column`, `driver_column`, `cq_drift`, `cq_step`), and `change_tests` runs a planned set of
them on one series (guide §5).

1. **Start with the sponge-normalised trend, and report all three trends side by side** (§2), with bootstrap
   intervals and P(direction), not just p.
   - If raw and flow-adjusted trends are significant but the sponge-normalised trend is not, the change is
     hydrological: climate, or water management that changes flow.
   - If the change survives sponge normalisation, it is a candidate human or biogeochemical change in sources.
2. **Test the shape you expect, at the date you expect it.**
   - *Known intervention* (treatment-plant upgrade, ban, BMP programme): use a step at the date, or a ramp starting at
     the date, as `x1`, with the season, flow and sponge blocks in `X0`. A step at a known date is far more detectable
     than a 25-year linear trend of the same size, because it has energy outside the lowest frequencies. In
     simulation (`studies/fgta_wq/validation/step_vs_trend_power.py`, β = 1, 25 yr), a 1-SD step tested at its
     known date was detected 63–65% of the time. The same change tested as a linear trend was detected 15% of the time,
     and a 1-SD linear trend 18%. The step test's false-positive rate was 6.7%.
   - *Driver series* (fertiliser sales, livestock numbers, population served, impervious area, point-source load
     returns): use the standardised driver as `x1`. A significant coefficient on a plausible driver is much stronger
     attribution evidence than a time trend.
3. **Look for a change in the C–Q relationship.** Point sources dilute: concentration falls as flow rises. Diffuse
   sources mobilise: concentration rises with flow. Removing a point source therefore flattens or reverses the C–Q
   slope. Use `cq_step(t, logQ, t₀)` (it returns the level step, which goes in `X0`) for a change at a date, or
   `cq_drift(t, logQ)` for a gradual shift.
   - A *gradual* C–Q drift masquerades as a change at the hypothesised date: 17% of the time with the calibrated
     test in `b1_change_tests.py` (review T4 found 28% with a plug-in test). To attribute a change **to the date**,
     put `cq_drift` in `X0` as well. That test stays at 4–5% under a pure drift, at the cost of lower power for a
     real dated change.
4. **Use a control.** Natural forcing (climate, regional deposition) is shared across neighbouring catchments, while
   management is local.
   - Fit the same model to unimpacted reference sites, or add the reference-site residual as a covariate (the
     "twins" idea). The estimand becomes "change relative to the reference behaviour".
   - The review found that this halves the trend SE when the references share the forcing. It also found a
     **22.8% false-trend rate if the references carry their own trend**, so test the references first.
5. **Read fractal_slow as a diagnostic, not a test.** A sustained excursion lining up with a known event (an
   upgrade, a drought) is a lead worth a pre-specified test on other sites or later data. Picking a date by eye from
   the same plot and then testing it there gives invalid p-values.
6. **Report equivalence when nothing is found.** "Not significant" from a low-power persistent series is not evidence
   of no change. Give the 95% CI in % per decade, and state the smallest change the record could have detected.

## 4. Worked example (Choptank NO₃, `studies/fgta_wq/figures/decomposition_Choptank_NO3.png`)

- β = 1.28 (95% CI 0.87–1.80): strongly persistent.
- Same-day flow carries 76% of the variance, with a negative C–Q response: storms dilute NO₃ in this
  groundwater-fed coastal-plain river.
- The sponge carries 4%: wet multi-year periods are slightly lower.
- fractal_slow shows a decade-long rise from 1995 to about 2010 and a decline after 2020. A straight trend cannot
  represent that shape, so the fitted linear trend is near zero: +0.0014 log₁₀/yr, p_boot = 0.60.
- The correct conclusion is *not* "no change". It is "no monotonic change beyond natural persistence; the
  rise-and-fall is within the range a β ≈ 1.3 river produces on its own." Testing whether the post-2010 decline is
  real would need a pre-specified ramp or driver (for example Delmarva poultry-litter or nutrient-management
  records), or confirmation at neighbouring sites.
