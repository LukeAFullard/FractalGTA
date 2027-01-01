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

**Searched a third time on 28 December 2026,** because each earlier search had found methods the one before missed.
This time it covered every method we could find that tests or estimates a trend under serial dependence, in any
field, and the software that implements them:
- the classic water-quality corrections (Lettenmaier 1976; Hirsch and Slack 1984) and the reviews (Esterby 1996;
  Kundzewicz and Robson 2004; Khaliq et al. 2009; Helsel et al. 2020);
- pre-whitening, effective sample size and bootstrap versions of Mann–Kendall;
- trend tests in econometrics that are robust to dependence without modelling it (fixed-b and related tests);
- trend significance under long memory in climate science (likelihood, Bayesian and detrended-fluctuation methods);
- red-noise spectra from uneven samples in palaeoclimate and astronomy;
- censored regression with autoregressive errors; intervention analysis; changepoint model selection;
- monitoring design (years needed to detect a trend) and equivalence tests in water quality;
- software: the R packages `trend`, `modifiedmk`, `rkt`, `funtimes`, `EnvCpt`, `carx`, `NADA2` and `INLA`;
  the Python packages `pyMannKendall`, `celerite` and Pioran.

What it found is in [the third search](#found-by-the-third-search) below. None of it has yet been compared with
`fgta_wq`.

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

## Found by the third search

None of these methods has been compared with `fgta_wq` yet. The last column says whether a comparison is needed,
and why; [the test plan](#test-plan-for-the-third-search) below orders the ones that are.

### Trend tests that correct for serial dependence

| Method | How it handles dependence | Data it needs | Comparison needed? |
| :--- | :--- | :--- | :--- |
| Lettenmaier (1976) | effective sample size for lag-1 Markov dependence | evenly spaced | covered by Yue and Wang below |
| Seasonal Kendall with serial dependence (Hirsch and Slack 1984; in `rkt`, `EnvStats`) | covariance of the monthly Kendall scores between seasons, estimated from the data | monthly, gaps allowed | **yes, first.** It is the USGS correction for monthly water quality. Its authors found it robust except under strong long-term persistence (ARMA(1,1) with φ > 0.6) or about 5-year records, which is the case `fgta_wq` is built for |
| Yue and Wang (2004) | Mann–Kendall variance from an effective sample size | evenly spaced | yes, with the next two (they are one package call each) |
| Trend-free pre-whitening (Yue, Pilon, Phinney and Cavadias 2002); corrected version TFPWcu (Serinaldi and Kilsby 2016) | removes lag-1 autocorrelation after removing the trend | evenly spaced | yes. Bayazit and Önöz (2007) and Serinaldi and Kilsby (2016) disagree on when pre-whitening helps |
| Block-bootstrap Mann–Kendall (Önöz and Bayazit 2012; `modifiedmk::bbsmk`) | resamples blocks; block length set from the lag-1 autocorrelation | evenly spaced | yes |
| Sieve-bootstrap t and Mann–Kendall tests (Noguchi, Gel and Duguay 2011; `funtimes::notrend_test`) | fits an autoregression of order chosen by AIC and bootstraps its residuals | evenly spaced | yes. It is the closest bootstrap relative: a fitted dependence model, but short-memory |
| Regression with ARMA errors for water quality (Abaurrea, Asín, Cebrián and García-Vera 2011) | Gaussian ARMA errors, with flow, temperature and rainfall as covariates; irregular sampling handled | monthly | yes. It is the model of `fgta_wq`'s AR(1) comparison (validation §2) with ARMA(p, q) in place of AR(1), and the authors found it better than pre-whitening |
| Fixed-b and related robust tests (Vogelsang 1998; Harvey, Leybourne and Taylor 2007; for a break in trend, Sayginsoy and Vogelsang 2011) | no dependence model: the statistic is scaled so its null distribution holds for stationary and unit-root errors alike | evenly spaced | yes, later. Built for economic series; on monthly water quality it would need a monthly grid with gaps filled. It is the strongest answer to "why model the noise at all?" |

### Trend significance under long memory (climate science)

| Method | Noise model and inference | Comparison needed? |
| :--- | :--- | :--- |
| Bloomfield and Nychka (1992) | long-memory spectra; the trend's standard error inflated by persistence | no; the early statement of the problem, for evenly spaced annual temperatures |
| Craigmile, Guttorp and Percival (2004) | fractionally differenced noise; trend separated by the discrete wavelet transform, with intervals and a test | no; it needs even spacing. Cite as the wavelet route to the same question |
| Rybski and Bunde (2009); Tamazian, Ludescher and Bunde (2015); Ludescher, Bunde and Schellnhuber (2017) | long-term correlations measured by detrended fluctuation analysis; significance by Monte Carlo from the fitted Hurst exponent | no; evenly spaced. Ludescher et al. also correct for testing four seasons at once, a point that applies to any season-by-season trend table |
| Fatichi, Barbosa, Caporali and Silva (2009); Koutsoyiannis and Montanari (2007) | whether a trend or the persistence explains a record | no; it supports `fgta_wq`'s premise. Cite |
| Løvsletten and Rypdal (2016) | fractional Gaussian noise or AR(1), by maximum likelihood; a likelihood-ratio choice between them | no; the same model-based reasoning as Hector, which was compared (validation §15) |
| Bayesian trend with fractional Gaussian noise in R-INLA (Sørbye, Myrvoll-Nilsen and Rue 2019; Myrvoll-Nilsen et al. 2019; R package `INLA.climate`); time-varying Hurst exponent (Sørbye, Myrvoll-Nilsen and Rue, arXiv 2602.09731, 2026) | trend and fractional Gaussian noise fitted jointly; irregular times placed on a finer regular grid | **yes.** The closest Bayesian relative: the same noise idea, uneven sampling, and posterior intervals. No water-quality use was found, and no check of its intervals' coverage on real records |

### Spectral slope from uneven samples (palaeoclimate and astronomy)

| Method | Compared? |
| :--- | :--- |
| REDFIT (Schulz and Mudelsee 2002; in `dplR`) | no; it fits AR(1) red noise, not a power law |
| PSRESP (Uttley, McHardy and Papadakis 2002) | not yet: power-law slope from uneven samples by simulating the sampling, like `fgta_wq` |
| CARMA models (Kelly et al. 2014; `carma_pack`); celerite (Foreman-Mackey, Agol, Ambikasaran and Angus 2017) | partly: CARFIMA was compared (validation §3). Sums of CARMA terms can mimic 1/f over a band of frequencies |
| Gaussian-process fit of a bending power-law spectrum (Lefkir, Vaughan, Huppenkothen, Uttley and Anilkumar 2025; Pioran, in Julia and Python) | **not yet, and it should be:** a power-law spectrum fitted to irregular samples by likelihood, the same job as `fgta_wq`'s β estimate |

### Censored values, changes and steps

| Method | Relation to `fgta_wq` | Comparison needed? |
| :--- | :--- | :--- |
| Censored autoregression with covariates (Wang and Chan 2018; R package `carx`) | quasi-likelihood for left-censored data with AR errors; applied to phosphorus in river water | yes, for records with non-detects (validation §5). Short-memory |
| NADA2 `cenken`, `censeaken` (Helsel) | censored Kendall and Akritas–Theil–Sen | already matched by `fgta_wq`'s `ats` slopes (methods §4); no dependence correction |
| Intervention analysis (Box and Tiao 1975; Hipel and McLeod 1994) | known-date steps and ramps with ARMA noise | the same as `change_tests` (methods §7) with ARMA in place of 1/f. Cite |
| EnvCpt (Beaulieu and Killick 2018) | chooses among mean, trend, changepoints and AR(1)/AR(2) noise by information criteria | maybe, for the step scan (methods §8); evenly spaced |
| Ramp regression, RAMPFIT (Mudelsee 2000) | ramp between two levels on uneven times; bootstrap intervals | no; covered by the ramp column (methods §7) |
| BEAST (Zhao et al. 2019) | Bayesian changepoints, trend and season; irregular data binned to a regular grid | no; independent errors |
| MIDAS (Blewitt, Kreemer, Hammond and Gazeaux 2016) | Theil–Sen on pairs one year apart, for GPS; uncertainty scaled for the pairs' dependence | maybe, beside the Sen slope option (methods §4); it needs dense records |

### Monitoring design and equivalence

| Work | Relation to `fgta_wq` |
| :--- | :--- |
| Weatherhead et al. (1998) | number of years needed to detect a trend under AR(1) noise. `plan` and `mdt` do the same under 1/f noise; Weatherhead's formula should be shown beside them as the short-memory answer |
| McBride (1999, 2005); Cole and McBride (2004) | equivalence tests in New Zealand water-quality and environmental management. `equivalence` and `statement(margin=m)` (methods §5) are this approach applied to trends. Cite |

### Reviews and software (cited; nothing new to compare)

- Reviews: Esterby (1996); Kundzewicz and Robson (2004); Khaliq, Ouarda, Gachon, Sushama and St-Hilaire (2009);
  Helsel et al. (2020), chapter 12.
- Packages: `trend`, `modifiedmk`, `pyMannKendall` (Hussain and Mahmud 2019) and `rkt` (Seasonal and Regional Kendall,
  with a partial test for a covariate such as flow) implement the Mann–Kendall corrections above. None models long
  memory except Hamed's (2008) correction, which was compared (validation §2).
- Spatial models: Guo et al. (2020) built a Bayesian hierarchical model of monthly water quality across 102
  catchments in Victoria, Australia. It explains variation; it is not a trend test.

### Test plan for the third search

Ordered by how likely a water-quality reviewer is to ask. Each would get a protocol, written before any code is
run, in the arenas of [COMPETITORS_PROTOCOL.md](../validation/competitors/COMPETITORS_PROTOCOL.md): simulated
records with known β and known trend, and real placebo records.

1. **The Mann–Kendall family:** Seasonal Kendall with the Hirsch–Slack correction, Yue–Wang, trend-free
   pre-whitening (original and TFPWcu), block-bootstrap Mann–Kendall and the sieve bootstrap. All exist in R
   packages and need monthly values, so they run on the records already used. Scored on false-positive rate and
   power.
2. **Regression with ARMA errors** (Abaurrea et al. 2011), with the same flow terms as `fgta_wq`, so that the only
   difference is the noise model.
3. **Bayesian trend with fractional Gaussian noise in R-INLA:** false-positive rate and interval coverage.
4. **β estimators from astronomy:** Pioran's bending power law and PSRESP, added to validation §3.
5. **Censored autoregression (`carx`)** on the records with non-detects (validation §5).
6. **A fixed-b test** on monthly-binned records.
7. **Weatherhead's formula** beside `plan` and `mdt`: no new runs, only a table.

## Found by the fourth search

**Searched a fourth time on 28 December 2026,** before the validation reruns, for anything still missing: the
Mann–Kendall family under persistence, USGS software for censored and seasonal trends, multisite tests, state-space
and Bayesian water-quality models, change-point tests, and 2025–2026 work. Every reference was checked against
Crossref.

| Work | What it is | Comparison needed? |
| :--- | :--- | :--- |
| Hamed (2009) | exact null distribution of Mann–Kendall's S under persistence (AR(1), fractional Gaussian noise), with a Beta approximation for moderate n | no. It matters for short records (n below about 30); with 100 or more samples the normal approximation of Hamed (2008), already compared (validation §2), is accurate. Cite |
| Hamed (2016) | the same for Spearman's ρ; shows trend tests on Spearman's ρ and Kendall's τ are equivalent under persistence | no; covered by the Hamed (2008) comparison. Cite |
| Darken, Zipper, Holtzman and Smith (2002) | serial correlation in monthly water-quality variables and its effect on trend tests; effective-sample-size corrections | no new method; with Yue and Wang (2004) in the Mann–Kendall comparison. Cite |
| USGS `restrend` (`censSeaken`) and `smwrQW` (`kendallATS.test`) | the USGS R versions of ESTREND: Seasonal Kendall for left-censored data with the Turnbull slope, and Mann–Kendall with the Akritas–Theil–Sen slope | **yes**, with `carx`, on the records with non-detects (validation §5 and §20). No dependence correction |
| Multisite Mann–Kendall (Lettenmaier 1988; `trend::mult.mk.test`); multivariate trend tests (Goutali and Chebana 2024; R `MultivariateTrendAnalysis`) | one test across sites, with the cross-site covariance of the Kendall scores | **yes**, beside `regional_test` (validation §8). Short-memory |
| Pettitt (1979); Buishand (1982) | the standard change-point tests in hydrology; they assume independent values | **yes**, beside the step scan (validation §7): their false-positive rate under 1/f noise is the point |
| Helske, Nyblom, Ekholm and Meissner (2013) | Gaussian state-space model of nutrient concentrations from infrequent samples with daily flow, Kalman smoother, annual fluxes with intervals | no for trends (short-memory state); cite beside the load bands (validation §10 and §19) |
| Beck, de Valpine, Murphy and Wren (2022) | GAMs with error propagation for trends at several time scales, the method behind `baytrends` | already compared through `baytrends` (validation §15); cite |
| LWP-Trends, March 2025 release | the current version of the LWP-TRENDS R functions | check that the Sen slopes still match it (methods §4) |

### Test plan for the fourth search

Added to the test plan of the third search, under its own protocol before any code is run:

8. **USGS censored trend tests** (`censSeaken`, `kendallATS.test`) with `carx`, on the records with non-detects.
9. **Multisite Mann–Kendall** beside `regional_test`, on the simulated regions of validation §8.
10. **Pettitt and Buishand** beside the step scan, on the simulated and placebo records of validation §7.
11. **LWP-Trends 2025:** the Sen slopes recomputed and compared.

## Found by the fifth search

**Searched a fifth time on 1 January 2027,** in areas the first four had not covered: climate variability and trends,
critiques of trend testing, statistical power of monitoring, policy evaluation with comparison rivers, deep learning,
laboratory changes, legacy and lag times, spatial models, and work from 2024–2026. Bibliographic details were checked
against Crossref. The last column says what was read, because several papers were reached only as abstracts.

### Work that bears on what a trend means

| Work | What it says | What it means for `fgta_wq` | Read |
| :--- | :--- | :--- | :--- |
| Serinaldi, Kilsby and Lombardo (2018) | Trend tests cannot show that a process is non-stationary without prior knowledge of it. A rejection may have causes that neither hypothesis includes. Tests are for preliminary screening, to pick out records for attribution | **The most serious omission so far.** It applies to `fgta_wq` too. A small p says that the noise model fitted to this record would seldom drift this far. It does not show a cause, or that the change will go on | abstract and conclusions |
| Scarsbrook, McBride, McBride and Bryers (2003) | 77 New Zealand rivers, 1989–2001. All 13 variables were related to the Southern Oscillation Index (SOI; the strongest mean R² was 0.20). Trends followed the SOI's own trend, even with flow removed and at upstream sites | flow adjustment does not remove all of the climate | abstract |
| Snelder, Larned, Fraser and De Malmanche (2022) | 56 New Zealand rivers, 1989–2019. Trends over rolling 5-, 10- and 15-year windows rose and fell with the SOI's trend over the same window | a direct physical account of the slow wander `fgta_wq` models as 1/f noise | abstract |
| Snelder, Fraser, Larned, Monaghan, De Malmanche and Whitehead (2022) | 1,051 New Zealand sites. In 10-year windows, land-use signals were generally swamped by climate variability. In 20-year windows some land-use indicators contributed consistently | agrees with our finding that one decade's trend says little about the next (validation §20) | abstract |
| Stats NZ, *River water quality* (2022 notes) | its key findings use 20-year trends, to reduce the influence of natural climate cycles | official practice already treats 10-year trends with caution | the 2022 page; a 2026 revision exists |
| Burt, Howden, Worrall and Whelan (2008); Dupas, Minaudo, Gruau, Ruiz and Gascuel-Odoux (2018) | short windows mislead: an English river, and rural French catchments with 5- to 10-year wet–dry cycles | the same point from Europe | search summaries |
| McBride (2019) | the trend direction assessment behind New Zealand's confidence categories | `C` is reported on this scale. It should have been cited before | abstract |
| Franzke (2012) | whether a temperature trend is significant depends on the null model; recommends more than one | supports showing short- and long-memory answers side by side | abstract |
| Onderka, Mrafková, Krein and Hoffmann (2012); Koirala, Gentry, Perfect, Mulholland and Schwartz (2011) | estimates of long-term persistence in stream nitrate and other solutes | independent evidence for the noise model | search summaries |

### Work that bears on methods

| Work | What it is | Comparison needed? |
| :--- | :--- | :--- |
| A climate index as a covariate (Scarsbrook et al. 2003; Snelder et al. 2022) | the SOI beside flow in the trend model | yes, validation §20: not recommended |
| McDowell, Noble, Kittridge, Ausseil, Doscher and Hamilton (2024) | statistical power of New Zealand's river monitoring, by simulation with independent noise. More than 95% of sites had enough power over 20 years *to reach threshold levels*. To detect a 30% fall in 20 years, the median site needed monthly (NH₄-N, TN, DRP, TP), fortnightly (NO₃-N, clarity) or weekly (turbidity, *E. coli*) samples. Full text and supplement now read | **done:** reproduced, then repeated with persistence ([results](../validation/nz/MONITORING_POWER_RESULTS.md)) |
| Wellen, Van Cappellen, Gospodyn, Thomas and Mohamed (2020) | sample sizes for acceptable power in water-quality monitoring | no; not read beyond its title. Cite with McDowell et al. |
| Fang, Caers and Maher (2024) | LSTM against WRTDS, 20 variables, about 500 US catchments; the LSTM "does not markedly outperform WRTDS" | no; prediction, with no trend test |
| Alexander, Smith and Schwarz (1993) | corrects trends for drift in laboratory measurement error | no; it needs quality-assurance data. Cite where the guides say to check laboratory changes |
| Wilks (2016) | false discovery rate for tests at many places | no new runs, but **the guides do not mention it.** They should say how to read p-values from many sites |
| Lamon, Qian and Richter (2004) | a Bayesian dynamic linear model of sediment against flow, where the relation itself can drift | no; short memory. The same question as `cq_drift` |
| Synthetic difference-in-differences and network-spillover designs for nitrate policy (a US state rule; the EU Nitrates Directive) | many comparison rivers, for the average effect of a policy | no; theses and working papers, seen in search summaries only. They warn that a policy's effect can spill downstream into the comparison rivers, which also applies to `step_against_rivers` |

### What the fifth search did not find

- A water-quality trend test with long memory, irregular samples and flow terms, other than those already listed.
- An independent check of WRTDS's false-positive rate on simulated or placebo records.

Absence from a search is not proof, and this one relied on web search and Crossref, not Scopus or Web of Science.
**Not reached:** the full text of the two Snelder papers (the publisher refused automated access), and a Cawthron
Institute report (No. 3948, 2023) on alternative ways to calculate LAWA trends. Search summaries say that it
compares the current method with quantile regression and discusses sites whose trend switched direction between
years. It should be read before publication.

### Test plan for the fifth search

Items 12 and 13 are done.

12. **The SOI as a covariate** on New Zealand records (**done, not recommended:**
    [results](../validation/nz/CLIMATE_INDEX_RESULTS.md)): does it reduce the slow wander, keep the false-positive
    rate at its nominal level, and sharpen the trend? The effect may be small: ENSO's cycles are mostly shorter than a
    decade, and the strongest mean R² in Scarsbrook et al. was 0.20.
13. **Power with and without persistence** at the New Zealand sites, in the scenarios of McDowell et al. (2024)
    (**done:** [results](../validation/nz/MONITORING_POWER_RESULTS.md)).
14. **Documentation only:** how to read p-values from many sites (Wilks 2016).

## Found by the sixth search

**Searched a sixth time on 1 January 2027, in a new way:** by tracing citations instead of keywords. In OpenAlex, the
works citing eleven key papers were listed (Kirchner, Feng and Neal 2000; Kirchner and Neal 2013; Zhang, Harman and
Kirchner 2018; Hirsch, Moyer and Archfield 2010; Hirsch, Archfield and De Cicco 2015; Hirsch and Slack 1984; Cohn and
Lins 2005; Hamed 2008; Serinaldi et al. 2018; Snelder et al. 2022; McDowell et al. 2024). Citing works were narrowed by
topic except for three short lists. This gave 550 works, 522 of them not named here. Most are applications. All titles
of the three short lists and the 130 best keyword matches of the rest were read by eye, and five further topic searches
were run.

| Work | What it is | Comparison needed? |
| :--- | :--- | :--- |
| **Dumont, Kittridge and McDowell (2026), `gw-detect-power`** | a New Zealand Python package for the power of water-quality monitoring, with groundwater lag. Independent normal noise only (code read, version 2.0.2) | **done:** reproduced within 2.6 points ([results](../validation/nz/MONITORING_POWER_RESULTS.md)). The closest rival to `detectable_trend`. It handles lag, which `detectable_trend` does not |
| **Lettenmaier (1978)** | sampling more often than every two weeks adds little information, and there is an upper limit to trend detection | no, but **it must be cited** wherever `fgta_wq`'s documents say the same |
| Dumont, Etheridge and McDowell (2024); Patil et al. (2024) | the same power approach for 948 groundwater sites, and for lakes | no; covered by the protocol |
| **Morton and Henderson (2008)** | nonlinear water-quality trends by GAM with serially correlated errors, flow-adjusted | no new runs; GAMs with AR(1) errors are compared in validation §20. It is the original for water quality and was not cited. James et al. (2026) apply GAMs with autocorrelation to 40 years of Great Barrier Reef rivers |
| Yang and Moyer (2020) | GAM trend test for high-frequency sensor data, with serial correlation handled | **maybe,** against `monthly_signal_test` (validation §19) |
| Clement and Thas (2008) | trend across a river network, AR(1) in time and dependence along the river | no; short memory. Relevant to `regional_trend` |
| Harcum, Loftis and Ward (1992) | choosing trend tests for water quality with serial correlation and missing values | no; covered by the Hirsch–Slack comparison |
| Zetterqvist (1991) | transfer-function-noise and component models for water-quality trends | no; the same family as the ARMA and state-space models above |
| Wang et al. (2015); Uddameri, Singaraju and Hernandez (2018); McLaughlin et al. (2022); Chow et al. (2023) | power to detect trends in sediment loads, farm runoff, Chesapeake loads and herbicides | no; cite beside `detectable_trend`. The first two not read beyond their titles |
| Grey, Hatt, Fletcher, Smith-Miles and Coleman (2024) | how irregular sampling biases trends in stream temperature, by simulation | no; supports modelling season and sample dates explicitly |
| Wang et al. (2020) | power of the Mann–Kendall test, by simulation | no; cite |
| `wqtrends` (CRAN) | GAM trends for estuaries, with a mixed-effects step between years | no; the same family as `baytrends` |

**No trend test was found that combines long memory, irregular samples and flow terms,** other than those already listed.

**What this says about completeness.** Six searches have each found something the one before had missed. Each new find has
been further from the core method: this time a planning tool and older papers, not a rival trend test. A seventh would
probably find more of that kind. Still not covered:

- Scopus, Web of Science and Google Scholar, which could not be searched from here;
- most work not in English;
- consultancy and council reports, including Cawthron Report 3948 (2023);
- package indexes, which were not searched systematically;
- citing works outside the topic filters or below the titles read.

A literature check by someone who works in New Zealand water-quality statistics would do more than another search.

## Loads and prediction

| Method | Compared? |
| :--- | :--- |
| WRTDS, WRTDS-K (Zhang and Hirsch 2019) | yes, validation §15 and §19 |
| WRTDSplus with antecedent flow | yes, validation §15 |
| LOADEST, Beale's ratio, composite method (loadflex) | no; Lee, Hirsch and Crawford (2019) found WRTDS-K as good or better |
| Machine learning (random forest, XGBoost, LSTM) | no. Fang, Caers and Maher (2024) found an LSTM about as good as WRTDS across 20 variables. The 2026 WRTDS review reports that they sometimes predict better than WRTDS-K, mostly with many covariates, but they give no trend test |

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
  grab-sample records with flow terms. The nearest are regression with ARMA errors (Abaurrea et al. 2011), which is
  short-memory, and the Bayesian fractional-Gaussian-noise trend models of climate science (R-INLA), which have
  not been used for water quality or checked on real placebo records. Whether this is the first use of the geodesy model in water quality is not
  claimed: the search cannot show that. The 2026 WRTDS review does not mention fractal scaling or long memory.
- **The comparisons in the protocol are done** (validation §3 and §15;
  [COMPETITORS_PROTOCOL.md](../validation/competitors/COMPETITORS_PROTOCOL.md)). QWTREND was run last, on
  Windows runners, with the departures disclosed there.
