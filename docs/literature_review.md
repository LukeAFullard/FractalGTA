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

**Searched again on 28 December 2026,** this time for the noise model itself rather than for water-quality methods:
- trend estimation under power-law plus white noise with gaps;
- regression with ARFIMA or FARIMA errors;
- Gaussian-process and continuous-time autoregressive models of water quality;
- bootstrap trend intervals for uneven series.

This found the geodesy literature below, which the first search had missed.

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

## Trend estimation under power-law noise in other fields

Geodesy has used `fgta_wq`'s noise model for over twenty years. GNSS (GPS) position records are routinely fitted
with a straight-line trend, seasonal terms, and power-law plus white noise, by maximum likelihood, with gaps
allowed. Sea-level and climate records are analysed the same way.

| Method | Noise model and fit | Relation to `fgta_wq` | Compared? |
| :--- | :--- | :--- | :--- |
| Williams (2003); CATS (Williams 2008) | power law + white; maximum likelihood; the rate's uncertainty from the noise | the same noise model and the same reasoning about rate uncertainty as `fgta_wq`'s monitoring design | no |
| Hector (Bos, Fernandes, Williams and Bastos 2013; Python version 3, `hector-ts`) | power law + white, generalised Gauss–Markov, ARFIMA and others; restricted maximum likelihood; exact handling of gaps on a regular grid | the closest relative: the same model and fit, with the trend's uncertainty from the fitted model rather than a bootstrap; no covariates | yes, validation §3 and §15 ([HECTOR_PROTOCOL.md](../validation/competitors/HECTOR_PROTOCOL.md)), with disclosed departures (both gates failed narrowly) |
| est_noise (Langbein 2004, 2017) | sums of power laws, white noise and others; maximum likelihood | the same model family | no |
| GMWMX (Cucci, Voirol, Kermarrec, Montillet and Guerrier 2023) | trend by weighted least squares, noise by wavelet moments | a fast alternative to likelihood | no |
| Kallache, Rust and Kropp (2005) | FARIMA; likelihood | a trend test under long memory, for evenly spaced series | no; it needs even spacing |
| Graves, Gramacy, Franzke and Watkins (2015) | ARFIMA; Bayesian | estimates long memory, with short memory integrated out | no; it does not test trends |
| Mudelsee (2019, review) | AR(1) on uneven times; bootstrap | trend intervals for uneven series | covered by the CAR(1) comparison, validation §2 |

- **One finding from geodesy matches one of ours:** Bos et al. (2013) report that gaps push the maximum-likelihood
  fit towards pure power-law noise with a higher spectral index, instead of power law plus white noise. `fgta_wq`'s
  β reads high on weekly samples (validation §19).
- **A caution from hydrology:** Laaha and Laimighofer (EGU 2026, abstract only), on annual low flows, find that at
  typical record lengths trends are mistaken for persistence and persistence for trends. This supports
  re-estimating β in every bootstrap replicate rather than treating it as known.
- **Gaussian-process and continuous-time autoregressive models:** no water-quality trend test of either kind was
  found.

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
  - the noise model and its fit: a trend under power-law plus white noise, fitted by (restricted) maximum
    likelihood with gaps, is standard in geodesy (Hector, CATS);
    `fgta_wq`'s difference is the inference. Compared with Hector (validation §15), its bootstrap keeps the false
    positive rate near 5% where Hector's model-based interval gives 6.5–43%;
  - long memory in stream chemistry and its effect on trend tests;
  - antecedent-flow covariates;
  - regression with correlated errors;
  - estimating β from irregular samples.
- **What we claim:** the combination, and the evidence that it is calibrated on real records.
- **What to look out for:** none of the water-quality trend methods found models long memory in irregular
  grab-sample records with flow terms. Whether this is the first use of the geodesy model in water quality is not
  claimed: the search cannot show that. The 2026 WRTDS review does not mention fractal scaling or long memory.
- **The comparisons in the protocol are done** (validation §3 and §15;
  [COMPETITORS_PROTOCOL.md](../validation/competitors/COMPETITORS_PROTOCOL.md)). QWTREND was run last, on
  Windows runners, with the departures disclosed there.
