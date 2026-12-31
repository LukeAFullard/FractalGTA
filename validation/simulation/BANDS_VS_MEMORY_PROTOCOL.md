# Do the flow bands show anything the package's flow model misses? And does `flow_memory` detect stores that are not there? — protocol

Written before any code or result of this study. Before it, only run time and data coverage were checked (one
`flow_memory` call takes about 3.4 s; 551 of the 603 LAWA records of FLOW_TIMESCALES_PROTOCOL.md R1 have at least 99%
flow coverage from 4 years before the first sample, at 86 sites; 32 of the 35 US sites cover 1990–2024).

## Why

`flow_timescales` passed its protocol: its p-values are honest. That protocol never asked whether it adds anything to
the flow tools the package already has. Those are the same-day flow terms (`flow_features(rich=True)`: log Q, its
square and cube, a seasonal and a drifting concentration–flow slope) and `flow_memory` (one or two exponential stores,
each with its own sign and timescale). This study asks that (part B). The comparison is fair only if `flow_memory`
itself does not report stores that are not there. That has been checked only on simulated 1/f^1 noise (validation §11:
4%), never on real records or on the steepening noise of §12 (part A).

## Where surrogates can add value, and where they cannot

A surrogate keeps what is known about a series and scrambles the rest. The p-value is then right without a model of
everything else. The reasoning, from the results so far:

- **Copies of the response** (concentration) keep its spectrum. They cannot say anything about the spectrum (β,
  persistence, travel times), and they fail for slow signals (SURROGATE_PROTOCOL.md).
- **Copies of a driver** need no model of the concentration noise. This matters most where the package's noise model
  is least able to protect a test: a slow driver under noise that steepens. A flow store with a memory of years is
  that case. Part A uses such copies.
- **The best copy of a river's flow is another river's flow.** Phase-randomised flow loses its storms (skewed,
  sudden). Real flow from an unrelated river keeps storms, seasons and wet and dry spells.

Two further uses are noted, not tested here; each would need its own protocol. *Simulated flow for load risk:* phase
randomisation is an established way to generate streamflow (Brunner et al. 2019), and could show how far annual loads
move through weather alone; it would have to beat replaying the observed years. *Placebo dates for a known-date
change:* compare the step at the real date with the steps at all other dates of the same record.

## Part A: false detections by `flow_memory`

**A1, simulation.** The flow, schedule (20 years, monthly) and noise of `flow_timescales.make`, with 10 years of flow
before the first sample. Noise: β 0.5, 1.0, 1.5, and the steepening shape (f^−0.3 to 2.5 years, f^−1.8 beyond).
Concentration = season + 0.10 per SD of same-day log Q (log10 units) + noise. `flow_memory` with default settings
(B = 199, α = 0.05).
- *First store:* 4 cells (one per noise), no store in the truth, 400 records each.
- *Second store:* 4 cells (one per noise), one true store (τ 30 days, 0.10 per SD), 400 records each; the test scored
  is that of the second store.

**A2, real records with placebo stores.** The 603 LAWA records. X0 = intercept, trend, two harmonics and the record's
*own* rich flow terms. The store is built from the flow of three US rivers per record (drawn without replacement from
the 32 sites with positive flow on at least 99% of the days from 1990 to March 2024, by seed), so no store is real.
Both the first-store and the second-store p-values are scored; neither store exists.

**Scoring.**
- A1: a cell fails if its rate is above 5% by a one-sided exact binomial test at 0.05 / 8. Rates that are too low are
  reported as lost power, not as failures.
- A2: for each of the two tests, the pooled rate with a 95% interval (2,000 resamples of whole sites, since a site's
  constituents share flow and noise). Fails if the rate is above 7.5%, or if the interval lies wholly above 5%.
- Reported, not scored: false detections by detected τ (up to 90 days, 90 days to 1 year, above 1 year). The
  expectation, stated now, is that they concentrate at τ above 1 year and in the steepening cells.

**Decisions.**
1. If A2 fails for a store, that store's detection is labelled experimental, with the measured rate in the
   documentation. No fix is made without its own protocol.
2. If only steepening cells of A1 fail, the documentation states the limit beside that of the trend test (§12).
3. If a power-law cell of A1 fails, the rate is documented and `flow_memory`'s 4% claim corrected.
4. Nothing fails: the documentation says so.

## Part B: do the bands add anything?

**The existing model** for a record: intercept, trend, two harmonics, the rich flow terms, the best single store of
`flow_memory` (always included, whatever its p-value, so the comparison favours the existing model), and the second
store where `flow_memory` detects one.

**The departure test.** Each of the four default bands (`band_flows`) is tested by `signal_test` (B = 199) with the
existing model as X0, one band at a time. The record departs if the smallest of the four p-values is at most 0.05 / 4.
A departure means that the response in that band differs from what the existing model allows.

**B1, simulation** (β 1.0 noise as in A1, 20 years, monthly):

| Cell | Truth, besides season and noise (log10 per SD) | Existing model can represent it | Records |
| :--- | :--- | :---: | ---: |
| N1 | same-day flow 0.10 | yes | 400 |
| N2 | same-day 0.10, store of 60 days 0.10 | yes | 400 |
| N3 | same-day −0.10, store of 365 days +0.10 (dilutes in storms, flushes in wet years) | yes | 400 |
| N4 | same-day 0.10, stores of 7 and 365 days 0.10 each | yes | 400 |
| D1 | the seasonal-to-annual band alone, 0.05 | no | 300 |
| D2 | bands −0.05, 0, +0.05, −0.05 | no | 300 |

**B2, level on real designs.** For each LAWA record with usable own flow: one synthetic record from the fitted
existing model plus noise simulated from its fitted noise model (`FractalEngine.simulate_contrasts`' parameters), at
the real dates and flows, taken through the whole procedure (store search included).

**B3, real records.** The departure test on the same records with their own flow. Then replication, on records with at
least 50 samples in each half of the period: the existing model and the departure test are fitted to the first half
alone; where the first half departs, the sign of its strongest band is compared with the sign of the same band's
coefficient in the second half, fitted alone.

**Decisions.** `flow_timescales` stays in the package only if all of these hold:
1. *Honest:* no N cell is above 5% (one-sided exact binomial at 0.05 / 4), and the B2 rate is at most 7.5%.
2. *Able to see:* D1 and D2 are each detected in at least 50% of records.
3. *Real rivers depart:* the 95% lower limit of the B3 departure rate (resampling sites) is above 10%, twice the rate
   expected by chance.
4. *Departures repeat:* the signs agree in the second half in more than half of the departing records, with the 95%
   lower limit (resampling sites) above 50%, from at least 30 such records.

If any fails, `flow_timescales`, `band_flows` and their tests and documentation are removed from the package; the
studies and this result stay in `validation/`. The burden of proof is on the addition, so an unclear result removes it.

Reported, not scored: which bands depart, in which direction and by how much; departures by constituent.

## What a pass would not show

A departure says the existing model misses something about how concentration follows flow in that band. It does not say
why, and a better flow model might explain it. Records with less than 4 years of earlier flow are not covered.

## Rules

Seeds are "bands vs memory " plus the part, cell or site, and record. The levels, floors, cells and rules are as
stated. The 10%, 50% and 30-record floors are judgements, fixed now. Anything decided after a result is an amendment
below, with its reason. El Niño reaches both New Zealand and US rivers, so the placebo flows are not perfectly
unrelated; the effect would be to raise A2's rate.

## Reference

- Brunner, M. I., Bárdossy, A. and Furrer, R. (2019). Technical note: Stochastic simulation of streamflow time series
  using phase randomization. *Hydrology and Earth System Sciences* 23, 3175–3187. doi:10.5194/hess-23-3175-2019.

## Amendments

None yet.
