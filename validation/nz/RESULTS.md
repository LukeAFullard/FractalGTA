# New Zealand records: results

The protocol is in [PROTOCOL.md](PROTOCOL.md), committed before any water-quality value was downloaded.

**In short.** New Zealand records are shorter and sparser than the US records. They also have a larger
white-noise share and a little more persistence. So they can detect only changes about three times larger.
The p-values hold, as they did on the US records held out until the method was frozen. The two flow models pass
the placebo criterion. The model on the values as measured fails it by being conservative: it reports fewer
false trends than it should, not more.

## Data

Six council Hilltop servers answered, the sources LAWA draws on. The LAWA website itself refuses automated
requests and was not used. 257 council sites paired with 132 CAMELS-NZ gauges, giving 284 candidate records. After
the rules, 118 records remain from 24 gauges: 72 from Wellington and 46 from Canterbury. The other councils'
candidates had too few sample dates with discharge. Details are in [inventory_output.txt](inventory_output.txt)
and [inventory.csv](inventory.csv).

| Analysis | Records |
| :--- | :---: |
| passed the rules | 118 |
| site reports (description) | 109 |
| placebo test (at most 40% non-detects, as in the protocol) | 97 |

**Deviation from the protocol.** The protocol says "for every record". The site-report script used for both
countries (`validation/usgs/site_reports.py`) skips records with more than 60% non-detects. The US records were
described with the same rule, so it was kept, and 9 ammoniacal-nitrogen records (74–99% non-detects) have no
report. None of these 9 is in the placebo test either: their non-detect shares are all above 40%.

The comparison is with the 58 US development records of the same six constituents (from 10 sites). The other 19
of the 77 US records are constituents with no New Zealand counterpart here.

## 1. Description

From [compare_output.txt](compare_output.txt) (`python validation/nz/nz_reports.py compare`). Quartiles
25 / 50 / 75%:

| | New Zealand | US |
| :--- | :---: | :---: |
| sample dates | 166 / 230 / 310 | 447 / 712 / 734 |
| years | 19 / 26 / 29 | 30 / 30 / 31 |
| samples per year | 10 / 12 / 12 | 20 / 23 / 24 |
| share of values below the reporting limit | 0 / 0.6% / 16% | 0 / 0.3% / 3% |
| persistence β | 0.66 / 0.97 / 1.20 | 0.74 / 0.86 / 0.99 |
| nugget (white-noise) share | 0 / 0.09 / 0.44 | 0 / 0 / 0.20 |
| detectable trend (80% power), as measured, % per decade | 55 / 103 / 312 | 34 / 52 / 91 |
| detectable trend, flow- and storage-adjusted, % per decade | 59 / 110 / 303 | 24 / 34 / 55 |
| ratio of the two (below 1: flow helps) | 0.67 / 1.03 / 1.41 | 0.47 / 0.70 / 0.99 |
| records with C > 0.90: as measured / flow-adjusted / flow- and storage-adjusted | 28% / 35% / 30% | 31% / 26% / 40% |

Detectable trends exclude dissolved oxygen, which is not logged. For dissolved oxygen the medians are 0.70
(New Zealand) and 0.42 (US) mg/L per decade.

Medians by constituent, New Zealand vs US:

| | Records | β | Nugget share | Samples per year | Detectable trend, flow- and storage-adjusted |
| :--- | :---: | :---: | :---: | :---: | :---: |
| NO3 | 20 vs 10 | 1.04 vs 0.96 | 0.00 vs 0.01 | 12 vs 24 | 94 vs 32% per decade |
| NH4 | 10 vs 10 | 1.08 vs 0.76 | 0.20 vs 0.00 | 12 vs 24 | 142 vs 33% |
| TP | 20 vs 10 | 1.04 vs 0.89 | 0.50 vs 0.18 | 12 vs 15 | 151 vs 22% |
| SRP | 19 vs 10 | 1.17 vs 0.98 | 0.14 vs 0.03 | 12 vs 24 | 103 vs 59% |
| TURB | 21 vs 8 | 0.91 vs 0.81 | 0.00 vs 0.01 | 12 vs 19 | 91 vs 49% |
| DO | 19 vs 10 | 0.81 vs 0.72 | 0.00 vs 0.00 | 12 vs 23 | 0.70 vs 0.42 mg/L |

- **Sampling is the largest difference.** The records hold about a third as many sample dates. They are monthly,
  against twice-monthly in the US, and most are shorter.
- **Persistence is similar, slightly higher.** The median β is 0.97 against 0.86, and it is higher for every
  constituent. One record's β is uncertain by about ±0.2 (validation §3). So the overall difference of about 0.1
  is modest, and the differences for single constituents (10–21 records) are not individually reliable. Either
  way, standard tests would over-report trends in New Zealand records at least as much as in US ones.
- **More white noise.** The nugget share is larger, most clearly for TP (median 0.50 against 0.18) and NH4.
  Laboratory and sampling error, or values near reporting limits, make up more of the variance.
- **Detectable trends are about three times larger.** The median is 110% per decade against 34%. Records this
  short and sparse can confirm only large changes, or rule out changes larger than about that size.
- **Flow adjustment does not sharpen New Zealand records.** In US records the flow- and storage-adjusted model
  detects a trend about 30% smaller than the model on the values as measured. In New Zealand records it detects
  none smaller: the median ratio is 1.03. A likely reason, not tested: with 12 samples a year, the flow terms cost
  as much precision as they remove.
- About a third of the records in both countries have C > 0.90 under each model.

## 2. Placebo test

From [placebo_output.txt](placebo_output.txt), 97 records × 12 placebos per model, B = 199. An unrelated random
signal is added as a covariate. The share of tests where it comes out significant at α = 0.05 should be 5%.

| Model | False positives | 95% interval | P1: at most 7.5% and interval includes 5% | p-value, 5% quantile |
| :--- | :---: | :---: | :---: | :---: |
| as measured (`raw`) | 3.5% | 2.5–4.6% | **fails** (below 5%) | 0.065 |
| flow-adjusted (`flow_drift`) | 4.6% | 3.4–5.8% | passes | 0.055 |
| flow- and storage-adjusted (`sponge_drift`) | 4.5% | 3.4–5.6% | passes | 0.055 |
| for reference: rich flow terms (not in `site_report`) | 5.1% | 3.8–6.4% | — | 0.046 |

- **No model is liberal.** The highest rate for any constituent is 5.7% (TP, flow- and storage-adjusted).
- **The model on the values as measured is slightly conservative.** A test at α = 0.05 behaves like one at about
  0.035, so it is safe for false trends and slightly less powerful than it could be. The US records held out until
  the method was frozen showed the same pattern (3.7%, validation §18).
- As the protocol requires, the failed criterion is reported and nothing in the method is changed because of it.

## Files

| File | Content |
| :--- | :--- |
| `inventory.py`, `inventory_output.txt`, `inventory.csv` | pairing, rules and the records selected |
| `nz_data.py` | reads the council servers and CAMELS-NZ for the US scripts (`FGTA_SITES=nz`) |
| `nz_reports.py` | site reports (`run`) and the comparison (`compare`) |
| `results_rows.csv`, `compare_output.txt` | one row per site report; the comparison |
| `trend_designs_placebo_rows.csv`, `placebo_output.txt` | placebo p-values; their summary |

The comparison script was changed once after its first run, to keep units apart. The first version pooled
dissolved oxygen (mg/L per decade) with the other constituents (% per decade) in the detectable-trend quartiles.
No criterion depends on it.
