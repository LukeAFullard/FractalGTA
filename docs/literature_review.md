# Related methods: what exists, and what has been tested against `fgta_wq`

This page records the search for methods that do what `fgta_wq` does, or part of it. For each method it says how it
relates to `fgta_wq` and whether the two have been compared. Full references are in [methods.md](methods.md#15-references).

## How the search was done

Searched on 24 December 2026:
- **The latest review of the reference method:** Zhang, Hirsch, DeCicco and Murphy (2026), *Fifteen years of
  WRTDS*. It was read in full, including its reference list.
- **The key papers on 1/f water quality, and the work around them:** Kirchner, Feng and Neal (2000); Kirchner and
  Neal (2013); Kirchner (2005); Zhang, Harman and Kirchner (2018).
- **Agency software, read from its documentation or code:**
  - the USGS models QWTREND, SEAWAVE-Q and SEAWAVE-QEX (their reports);
  - WRTDSplus (its code, version 1.0.0);
  - the CRAN task view for hydrology.
- **Web searches on these topics:**
  - trend tests under long-term persistence;
  - estimating spectral exponents and long memory from irregular samples;
  - water-quality trend method comparisons;
  - newer WRTDS extensions;
  - antecedent-flow covariates.

**Not reached:** the full text of Zhang and Ball (2017). It is paywalled, and only its abstract and the review's
summary were read.

The same steps should be repeated before any new claim of novelty or superiority. Where a method has been missed,
it should be added here.

## Trend tests and their treatment of serial correlation

| Method | Error model | Relation to `fgta_wq` | Compared? |
| :--- | :--- | :--- | :--- |
| Mann–Kendall, Seasonal Kendall (Hirsch, Slack and Smith 1982), LWP-TRENDS | independent samples | the standard tests | yes, validation §2, §13, §20 |
| Hamed and Rao (1998); Hamed (2008) | short-range autocorrelation; fractional Gaussian noise | variance corrections for Mann–Kendall | yes, validation §2 |
| Cohn and Lins (2005) | long memory (likelihood ratio) | the same idea for even, complete series | no; it needs evenly spaced data |
| WRTDS bootstrap (Hirsch, Archfield and De Cicco 2015) | 200-day block bootstrap | the USGS reference test | yes, validation §15 head-to-head |
| GAMs (baytrends; Murphy et al. 2019), with AR(1) errors | short memory | flexible mean model | yes, validation §20 |
| Structural state-space model | random-walk level | Bayesian trend model | yes, validation §20 |
| Regression with AR(1) or CAR(1) errors | short memory | `fgta_wq` with a short-memory noise model | yes, validation §2, §13 |
| QWTREND (Vecchia and Nustad 2020) | periodic ARMA, about 5-day steps; flow anomalies | the closest USGS relative: parametric, maximum likelihood, antecedent flow | yes, validation §15, with disclosed departures from the protocol (its reproduction gate failed narrowly) |
| SEAWAVE-Q and SEAWAVE-QEX (Vecchia, Martin and Gilliom 2008; Vecchia 2018) | exponential correlation; flow anomalies | built for pesticides, with a seasonal pulse | no; its seasonal-wave mean is built for pesticides |
| WRTDSplus bootstrap (DeCicco et al. 2024) | 200-day block bootstrap; a fourth variable | WRTDS with antecedent flow | yes, validation §15 (with the long-term flow anomaly) |

## Antecedent flow (the idea behind the storage terms)

| Method | Antecedent-flow variable | Compared? |
| :--- | :--- | :--- |
| Vecchia flow anomalies (2003, 2005) | trailing means of log flow over 1 year and 45 days | yes, as WRTDSplus's added variable, and in place of `fgta_wq`'s storage terms (validation §15) |
| Loads regression estimator (Wang, Kuhnert and Henderson 2011) | exponentially discounted flow | no; it is a loads method from Australia |
| Murphy, Hirsch and Sprague (2014) | previous year's mean flow | no; analysis of WRTDS residuals |
| Zhang and Ball (2017) | 12 variables, including the long-term flow anomaly and average discounted flow | yes, the average discounted flow, validation §15. The definition (δ = 0.95) is from the R package `adc`, as the full text was not reached |
| WRTDSplus (DeCicco et al. 2024) | any added variable, a fourth dimension of WRTDS | yes, validation §15 |
| `fgta_wq` storage terms | exponential memories of log flow, 90 days and 3 years | — |

## Estimating persistence (β) from irregular samples

| Method | Compared? |
| :--- | :--- |
| Lomb–Scargle periodogram slope | yes, validation §3 |
| Interpolation, then a standard estimator (Whittle, DFA) | no; Zhang, Harman and Kirchner (2018) found it biased |
| Kirchner and Neal (2013) wavelet with aliasing filter (Foster 1996; Kirchner 2005) | yes, validation §3, in Pyleoclim's implementation. That did not reproduce the published results; it was less biased |
| CARFIMA maximum likelihood (Tsai and Chan 2005; R package `carfima`) | yes, validation §3, for β < 1 only |
| Haar structure function (Lovejoy and Schertzer 2012; for irregular series compared with spectral methods by Hébert, Rehfeld and Laepple 2021, who recommend it) | yes, validation §3, added after the other estimators (the first search missed it) |
| `fgta_wq` REML, 1/f^β + nugget | validation §1 and §3, against the truth in simulation |

## Loads and prediction

| Method | Compared? |
| :--- | :--- |
| WRTDS, WRTDS-K (Zhang and Hirsch 2019) | yes, validation §15 and §19 |
| WRTDSplus with antecedent flow | yes, validation §15 |
| LOADEST, Beale's ratio, composite method (loadflex) | no; Lee, Hirsch and Crawford (2019) found WRTDS-K as good or better |
| Machine learning (random forest, XGBoost, LSTM) | no. The 2026 WRTDS review reports that they sometimes predict better than WRTDS-K, mostly with many covariates, but they give no trend test |

## What this means for the claims

- **The ideas behind `fgta_wq` are not new on their own:**
  - long memory in stream chemistry and its effect on trend tests;
  - antecedent-flow covariates;
  - regression with correlated errors;
  - estimating β from irregular samples.
- **What we claim:** the combination, and the evidence that it is calibrated on real records.
- **What to look out for:** none of the trend methods found models long memory in irregular grab-sample records
  with flow terms. The 2026 WRTDS review does not mention fractal scaling or long memory.
- **The comparisons in the protocol are done** (validation §3 and §15;
  [COMPETITORS_PROTOCOL.md](../validation/competitors/COMPETITORS_PROTOCOL.md)). QWTREND was run last, on
  Windows runners, with the departures disclosed there.
