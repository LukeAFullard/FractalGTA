# LAWA North Island records by region: results

The protocol is in [LAWA_PROTOCOL.md](LAWA_PROTOCOL.md), committed before any water-quality value was read.
Data: "LAWA River Water Quality Monitoring Data_North Island" (28 October 2026; data sourced from LAWA and LAWA
partner agencies, CC BY 4.0, modified here as described below) with CAMELS-NZ daily discharge.

**In short.** On 682 records from 96 gauges in nine regions:
- **The p-values hold.** All three `site_report` models pass the placebo criterion, at 4.7–4.8% false positives.
- **Regions do not differ detectably** in persistence (β) or the white-noise share. The detectable trend differs
  at p = 0.035, but not after allowing for three tests (Holm p = 0.10).
- **The method needs no regional tuning**, as far as these records can tell.
- **The regional pooled trends** show falling phosphorus and nitrogen in several regions. The few rises are in
  E. coli and ammoniacal nitrogen.

## Data

- **Pairing:** 645 LAWA sites in nine regions, of which 132 pair with 118 CAMELS-NZ gauges.
- **Records:** 942 gauge × constituent candidates, of which 702 records from 96 gauges pass the rules.
  - Excluded: 154 with fewer than 100 sample dates with discharge, 44 shorter than 10 years, and 42 with
    discharge on fewer than 90% of days.
  - Details: [lawa/inventory_output.txt](lawa/inventory_output.txt) and [lawa/inventory.csv](lawa/inventory.csv).
- **Site reports:** 682. The other 20 records have more than 60% non-detects.
- **Placebo test:** 603 records at gauges not used in the first New Zealand test, with at most 40% non-detects.
- **Bay of Plenty has one gauge.** It is described but not in the region test, which needs at least three.

**A bug, found and fixed before any result was written up.** Seven gauges take their constituents from two LAWA
sites, but the record labels named only the gauge. So the selection could not tell the two sites apart, and 51
reports were made from the wrong site of the pair. Labels now name the site at those gauges. The affected
reports and placebo tests were rerun, and everything below is from the corrected run.

## 1. Description by region

From [lawa/describe_output.txt](lawa/describe_output.txt). Medians. MDT is the detectable trend at 80% power,
flow- and storage-adjusted, in % per decade. C > 0.90 is the share of records with confidence in direction above
0.90 (flow- and storage-adjusted).

| Region | Gauges | Records | Years | Samples per year | β | Nugget share | MDT | C > 0.90 | Catchment km² |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Northland | 10 | 79 | 20 | 12 | 0.73 | 0.14 | 112 | 15% | 124 |
| Auckland | 10 | 60 | 18 | 12 | 0.93 | 0.00 | 134 | 43% | 15 |
| Waikato | 21 | 150 | 20 | 12 | 0.92 | 0.05 | 86 | 29% | 210 |
| Bay of Plenty | 1 | 7 | 19 | 11 | 1.45 | 0.24 | 139 | 0% | 60 |
| Gisborne | 8 | 40 | 20 | 12 | 0.71 | 0.12 | 124 | 32% | 239 |
| Hawke's Bay | 8 | 55 | 20 | 9 | 0.90 | 0.24 | 158 | 24% | 384 |
| Taranaki | 8 | 64 | 20 | 12 | 0.79 | 0.42 | 102 | 17% | 54 |
| Manawatū-Whanganui | 21 | 159 | 18 | 12 | 0.84 | 0.01 | 141 | 25% | 713 |
| Wellington | 9 | 68 | 18 | 12 | 0.82 | 0.10 | 132 | 34% | 76 |
| **all** | **96** | **682** | **19** | **12** | **0.85** | **0.07** | **114** | **27%** | **166** |

- **Sampling is almost uniform:** monthly for 18–20 years everywhere, except Hawke's Bay at about 9 samples a
  year.
- **Persistence is the same across regions:** β about 0.7–0.95 everywhere (Bay of Plenty is a single gauge). Its
  median, 0.85, matches the US development records (0.86) and the first New Zealand set (0.97 on fewer, mostly
  nutrient records).
- **E. coli is among the least persistent constituents** (median β 0.34–0.85 by region). DRP and ammoniacal
  nitrogen are the most persistent (about 0.95–1.3). The order of the others varies from region to region.
- **Records detect only large trends:** about 115% per decade at the median. That is a doubling or halving over a
  decade, as in the first New Zealand set. Monthly records of 18–20 years cannot confirm modest changes.

## 2. Do regions differ?

From [lawa/test_output.txt](lawa/test_output.txt). Gauge scores are the record value minus its constituent's
median, averaged per gauge. 95 gauges in 8 regions; p-values from 9,999 permutations of region labels across
gauges.

| Quantity | H | Permutation p | Holm-adjusted p |
| :--- | :---: | :---: | :---: |
| persistence β | 7.2 | 0.42 | 0.42 |
| nugget share | 9.6 | 0.20 | 0.41 |
| log10 detectable trend | 14.7 | 0.035 | 0.10 |

- **No regional difference is significant** at the protocol's level once the three tests are allowed for.
- **β medians by region lie within about ±0.1 of the overall median.** Their 90% intervals all include zero. Any
  regional difference in persistence is smaller than the error of a single record's β.
- **Detectable trends are largest in Hawke's Bay and Auckland**, about 1.7–1.9 times the median. Hawke's Bay
  samples less often (9 a year), and Auckland's gauged catchments are very small (median 15 km²). These are
  possible reasons, not tested.
- **Neighbouring regions share climate, so gauges are not fully exchangeable.** The permutation p-values are then
  somewhat too small, which only strengthens the "no difference" reading for β and the nugget.

## 3. Placebo test

From [lawa/placebo_output.txt](lawa/placebo_output.txt): 603 records × 12 placebos per model, B = 199.

| Model | False positives | 95% interval | P1: at most 7.5% and interval includes 5% | p-value, 5% quantile |
| :--- | :---: | :---: | :---: | :---: |
| as measured (`raw`) | 4.8% | 4.3–5.3% | passes | 0.050 |
| flow-adjusted (`flow_drift`) | 4.8% | 4.3–5.3% | passes | 0.050 |
| flow- and storage-adjusted (`sponge_drift`) | 4.7% | 4.2–5.2% | passes | 0.050 |
| for reference: rich flow terms (not in `site_report`) | 4.6% | 4.1–5.1% | — | 0.050 |

By region (no criterion; the flow- and storage-adjusted model):

| Region | Records | False positives |
| :--- | :---: | :---: |
| Northland | 78 | 4.2% |
| **Auckland** | 60 | **7.1%** (95% interval 5.3–8.9%) |
| Waikato | 144 | 4.3% |
| Bay of Plenty | 7 | 2.4% |
| Gisborne | 40 | 5.2% |
| Hawke's Bay | 52 | 3.7% |
| Taranaki | 64 | 4.8% |
| Manawatū-Whanganui | 150 | 4.6% |
| Wellington | 8 | 4.2% |

- **Every constituent is within 3.2–5.8%**, and every placebo persistence within 4.3–5.3%.
- **Auckland is the one region above 5%.** It is 7.1% for the flow- and storage-adjusted model and 7.5% for the
  flow-adjusted one, with intervals just above 5%. With nine regions looked at, one this far out is not
  surprising by chance. It is reported, not corrected. Until it is checked on more Auckland records, read Auckland
  p-values between 0.01 and 0.05 as weaker evidence than elsewhere.

## 4. Regional pooled trends (descriptive)

From [lawa/regional_output.txt](lawa/regional_output.txt) (`regional_test`, flow- and storage-adjusted model, records
with at most 40% non-detects). Computed again in January 2027 with 499 to 27,084 draws instead of 199, so that the random draws
add at most about 0.05 standard errors (last bullets below). Random-effects pooled trend, % per decade (95% interval).

**Pooled trends with p ≤ 0.05:**

| Region | Constituent | Sites | Pooled trend | p | Sites in the modal direction |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Auckland | DRP | 8 | −27% (−40 to −11) | 0.007 | 75% down |
| Auckland | TP | 8 | −23% (−38 to −4) | 0.025 | 100% down |
| Auckland | turbidity | 8 | −23% (−36 to −7) | 0.011 | 100% down |
| Waikato | DRP | 16 | −12% (−19 to −5) | 0.008 | 100% down |
| Manawatū-Whanganui | TN | 20 | −14% (−24 to −4) | 0.012 | 80% down |
| Wellington | TN | 8 | −11% (−17 to −4) | 0.008 | 100% down |
| Wellington | TP | 9 | −17% (−26 to −6) | 0.003 | 89% down |
| Wellington | E. coli | 9 | +35% (+1 to +79) | 0.043 | 78% up |
| Wellington | clarity | 9 | +52% (+4 to +123) | 0.036 (0.051 with a second seed) | 89% up |
| Northland | NH4 | 8 | +29% (+3 to +63) | 0.028 | 62% up |
| Hawke's Bay | E. coli | 8 | +108% (+13 to +283) | 0.023 | 88% up |

- **About 3 of the 58 region × constituent tests would reach p ≤ 0.05 by chance; 11 did.** The pattern is mostly
  consistent: falling phosphorus (Auckland, Waikato, Wellington) and nitrogen (Manawatū-Whanganui, Wellington).
- **The rises are in E. coli** (Hawke's Bay, with a wide interval, and Wellington; Northland, Waikato and Taranaki
  lean upward but are not significant), Northland ammoniacal nitrogen and Wellington clarity (clearer water).
- **Wellington E. coli and clarity are weak evidence.** Both are only just below 0.05 and were above it with 199 draws (0.075
  and 0.065). Clarity is above it again with a second seed (0.051).
- **More draws moved the results a little.** The first version used 199 draws, which left an error of 0.1–0.4 standard errors in
  the common estimate (validation §8). The random-effects trends above moved by 0.13 standard errors (root mean square; at most 0.31), the
  common trends by 0.24 (at most 1.06, Manawatū-Whanganui NO3, not significant before or after). Two random-effects results came below 0.05
  and none left. For the common trend, Auckland NO3 left (p = 0.040 before, 0.081 now), and Taranaki (0.037) and Wellington (0.035)
  E. coli came in. A second seed now moves the estimates by about 0.04 standard errors. All changes:
  [rerun_output.txt](../simulation/pooling_weights/rerun_output.txt).
- **These are flow- and storage-adjusted trends over 2004–2024, with persistence and cross-site correlation
  allowed for.** They are not LAWA's published trends, which are not flow-adjusted and use other periods.
- The three Auckland results (DRP, TP and turbidity) should be read with the Auckland placebo result above in
  mind.

## 5. Exploratory: does persistence differ between constituents?

**This analysis is not in the protocol.** It was added after the results above, to answer whether, for example,
TN and E. coli have the same β. Its findings are leads for a future test with its own protocol, not tested
results. From [lawa/constituents_output.txt](lawa/constituents_output.txt)
(`python validation/nz/lawa_regions.py constituents`).

| Constituent | Records | Median β | 90% interval (bootstrap over gauges) | Interquartile range |
| :--- | :---: | :---: | :---: | :---: |
| E. coli | 91 | 0.56 | 0.46–0.69 | 0.34–0.84 |
| TP | 86 | 0.74 | 0.69–0.86 | 0.53–0.95 |
| turbidity | 88 | 0.79 | 0.74–0.83 | 0.59–1.00 |
| NH4 | 77 | 0.87 | 0.84–0.96 | 0.69–1.16 |
| TN | 86 | 0.88 | 0.81–0.91 | 0.67–1.08 |
| clarity | 79 | 0.89 | 0.80–0.92 | 0.69–1.05 |
| NO3 | 87 | 0.89 | 0.87–0.95 | 0.71–1.08 |
| DRP | 88 | 1.08 | 0.98–1.15 | 0.87–1.28 |

Compared at the same gauge. TN against E. coli was the question asked; the other pairs were chosen after seeing
the medians.

| Pair | Gauges | Median difference | First higher at |
| :--- | :---: | :---: | :---: |
| TN − E. coli | 83 | +0.29 | 70% of gauges |
| DRP − E. coli | 87 | +0.43 | 85% |
| DRP − TP | 82 | +0.29 | 80% |
| TN − TP | 85 | +0.06 | 56% |
| NO3 − TN | 85 | +0.04 | 59% |
| turbidity − clarity | 74 | −0.06 | 42% |

- **β differs between constituents.** The p-value is 0.0005 when constituent labels are shuffled within gauges, so
  the differences are not explained by which gauges measure what. E. coli is the least persistent and DRP the
  most. TN, NO3, NH4 and clarity are alike, near 0.9.
- **The US development records show the same ordering for the constituents they share**
  ([RESULTS.md](RESULTS.md)). Dissolved phosphate (SRP) is the most persistent there too (median 0.98), and TP
  is lower (0.89).
- **Possible reason, not tested.** E. coli, TP and turbidity are driven by event runoff and wash-off, and E. coli
  also dies off, so little long memory is expected. Dissolved phosphate and nitrogen are fed by groundwater and
  catchment stores that carry slow, decade-scale swings.
- **What it means for use.** Standard trend tests over-report least for E. coli, and most for DRP and nitrogen. The
  method already estimates β for each record, so nothing in it depends on this. A single record's β is very
  uncertain: the median 95% interval is about 1.4 wide for these records of about 200 sample dates. Constituent
  patterns appear only across many records.

## Files

| File | Content |
| :--- | :--- |
| `lawa_data.py` | `prep` (splits the LAWA workbooks per site and constituent), `inventory` (pairing and rules), and the data functions for `FGTA_SITES=lawa` |
| `lawa_regions.py` | `describe`, `test` and `pool` (analyses 1, 2 and 4) |
| `lawa/inventory.csv`, `lawa/inventory_output.txt` | records selected and excluded |
| `lawa/results_rows.csv`, `lawa/describe_output.txt` | one row per site report; the description by region |
| `lawa/test_output.txt` | the region test |
| `lawa/constituents_output.txt` | exploratory: β by constituent (§5) |
| `lawa/trend_designs_placebo_rows.csv`, `lawa/placebo_output.txt` | placebo p-values; their summary |
| `lawa/regional_rows.csv`, `lawa/regional_output.txt` | regional pooled trends; `_B199` and `_second`: the first version (199 draws) and the second-seed check |

**Deviation from the protocol.** The protocol lists "the share of pasture in the catchment" as context. CAMELS-NZ
gives one dominant land-cover class per catchment, not shares. The description shows instead the share of gauges
whose dominant class is pasture (code P). This is context only and enters no test.
