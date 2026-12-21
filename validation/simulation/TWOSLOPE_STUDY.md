# Two slopes in the noise spectrum: why the trend test failed, when two slopes can be used, and how to decide

The two-slope option is not part of the package. The scripts of this study use a frozen copy of the engine that had
it, `twoslope_engine.py`.

**Status: exploratory.** Everything here was done after the two-slope option (`noise="twoslope"`) failed its
pre-written simulation check (`twoslope_calibration.py`; its criterion was written before the first run). Nothing in
this study changes the package. The option is not adopted. The 21 USGS sensor sites selected for its fresh-data
test (`../usgs/SENSOR_TWOSLOPE_PROTOCOL.md`) have not been analysed. They stay unused until a redesigned option has
its own pre-written test.

| Script | What it does | Output |
| :--- | :--- | :--- |
| `twoslope_calibration.py` | the pre-written check that failed | `twoslope_calibration_output.txt` |
| `twoslope_pseudotrue.py` | exact expected-likelihood check: is the grid of shapes the cause? | `twoslope_pseudotrue_output.txt` |
| `twoslope_diagnose.py` | per-record diagnostics of the two-slope fit and test | `twoslope_diagnose_records.csv` |
| `twoslope_aggregate.py` | alternative: weekly or 30-day means tested with the default model | `twoslope_aggregate_records.csv` |
| `twoslope_bergerboos.py` | alternative: p-value maximised over a confidence set of noise shapes | `twoslope_bergerboos_records.csv` |
| `twoslope_study.py` | the tables below, from the three record files | `twoslope_study_output.txt` |

Section numbers (§) below refer to `twoslope_study_output.txt`. Record counts differ by noise, from 10 to 100 (§1),
because runs were cut short to fit the time available. The `nocap` and `oracle` variants of `twoslope_diagnose.py`
were not run, since section 2 already settles what they would test. All records are simulated daily records (3 years
unless stated) with about 10% of days missing in outages, an annual cycle, and no true trend unless stated. The noises
are those of the calibration plus three more:

| Noise | Spectrum | White share |
| :--- | :--- | :--- |
| `pl10` | 1/f at all periods | 25% |
| `pl15` | f^−1.5 at all periods | 10% |
| `ts_typical` | f^−2.5 below 14 d, f^−1.0 beyond | 10% |
| `ts_flat` | f^−2.0 below 30 d, f^−0.5 beyond | 10% |
| `ts_offgrid` | f^−2.2 below 20 d, f^−1.2 beyond | 10% |
| `ts_steep` | f^−2.5 below 7 d, f^−1.5 beyond | 10% |
| `steep0` | as `ts_steep` | 1% |
| `smooth` | f^−1.0 bending smoothly to f^−2.5 around 14 d | 10% |

## 1. What failed

| Noise | Default false positives | Two-slope false positives | Criterion | Interval width, two-slope / default |
| :--- | ---: | ---: | :--- | ---: |
| `pl10` | 3.3% | 5.3% | pass | 0.98 |
| `ts_typical` | 0.0% | 4.0% | pass | 0.48 |
| `ts_flat` | 0.0% | 3.3% | pass | 0.20 |
| `ts_offgrid` | 0.0% | 9.3% (5.2–15.2%) | **fail** | 0.56 |
| `ts_steep` | 4.7% | 8.7% (4.7–14.4%) | **fail** | 0.92 |

150 records each. The criterion was a rate of at most 7.5% with a 95% interval that includes 5%.

## 2. The grid of shapes is not the cause

`twoslope_pseudotrue.py` computes, exactly, where the fit would go with unlimited data of the same design. That is
the candidate model with the highest expected REML likelihood under the true covariance. It also gives the SE ratio
there: the true SD of the trend estimate divided by the SE the test reports.

- The best two-slope candidate has an SE ratio of 0.95–1.01 for every noise above except `smooth`.
- For the two failed noises it is 0.95 and 1.01.

So with enough data the grid represents these spectra well. The failure comes from estimating the noise from one
finite record.

## 3. Why it fails

**The trend's uncertainty is set by the noise at the longest periods.** A linear trend over T years is estimated
mostly from variation at periods of about T to T/3. Its SE depends on how much noise power sits there. A 3-year
record holds only a handful of Fourier ordinates at those periods, and the annual-cycle terms take two of them. So
every model must infer that power from shorter periods.

- A **single power law** infers it along one line fitted to all the roughly 490 ordinates. Its slope is pinned
  down well.
- The **two-slope model** infers it along the long-period slope b_lo. Only the ordinates below the break inform
  b_lo: about T/break of them, so 78 for a 14-day break and 36 for a 30-day break in 3 years. The error in b_lo is
  then multiplied over the distance from the break to the record length.

Three findings explain the failure (§1, §2).

1. **Where b_lo comes out low, the SE comes out too small.** Across records, the SE ratio correlates −0.44 to −0.99
   with the fitted b_lo, for every noise and record length.
2. **b_lo is biased low, more so the steeper it is.** The median fitted b_lo against the truth:

   | Noise | Fitted b_lo | True b_lo |
   | :--- | ---: | ---: |
   | `ts_flat` | 0.43 | 0.5 |
   | `ts_typical` | 0.92 | 1.0 |
   | `ts_offgrid` | 1.03 | 1.2 |
   | `ts_steep` | 1.23 | 1.5 |
   | `pl15` | 1.19 | 1.5 |

   - This is not the grid pulling estimates toward its middle: at 0.5 the bias is also downward.
   - The mean, annual cycle and trend are fitted from the same record. That removes long-period variance, and the
     record cannot tell its own mean well under long memory (Cheung & Diebold 1994).
   - REML corrects for the lost degrees of freedom, but it cannot restore ordinates that hold almost no information.
3. **The bootstrap cannot fix this.** The test's critical value is simulated from the fitted noise. A fit with b_lo
   too low simulates too little long-period noise. The bootstrap then inherits the error it should correct.

So the option fails where the long-period slope is steep, at about 1.2 or more. It passes where that slope is about
1 or flatter. The bend itself is not the problem:

- A **single** steep power law (`pl15`) gives the two-slope test 10.0% false positives (40 records).
- Under that same noise, the fitted long-period slope is 1.19 against a true 1.5.

**White noise hides the bend.** With 1% white noise instead of 10% (`steep0` against `ts_steep`):

- the fitted break moves from 31 days to 9 (true 7);
- the fitted b_lo moves from 1.23 to 1.39;
- the median SE ratio moves from 1.12 to 1.03.

With more white noise, the steep short-period part sinks under the white floor and the break cannot be seen.

The single power law is protected because it borrows its long-period slope from all periods. That is an assumption,
and it is exactly the one the two-slope model drops.

**Record length.** The bias in b_lo shrinks as the record grows, but slowly. The precision of b_lo grows with the
number of ordinates below the break, n_lo. The error it causes at the record length grows with log n_lo. So the error
in log noise power falls only like log(n_lo)/√n_lo.

| Record | `ts_steep`: fitted b_lo (true 1.5) | `ts_steep`: SE ratio | `ts_steep`: false positives | `ts_typical`: fitted b_lo (true 1.0) | `ts_typical`: SE ratio |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 1.5 years (40 records) | 1.05 | 1.15 | 10% | 0.85 | 0.92 |
| 3 years (60–100 records) | 1.23 | 1.12 | 8% | 0.92 | 1.03 |
| 6 years (10 records) | 1.34 | 1.12 | 1 of 10 | 1.00 | 0.99 |

The relation in point 1 holds at every length. In 6-year `ts_typical` it correlates −0.99: 3 of 10 records fit b_lo
at 0.77–0.83 and get SE ratios of 1.42–1.74.

## 4. Can AIC, BIC or mBIC decide when to use two slopes?

No. The rules were applied with 2Δℓ = 2 × (best two-slope REML log-likelihood − best single-slope one):

| Rule | Two slopes chosen when |
| :--- | :--- |
| AIC | 2Δℓ > 4 |
| BIC | 2Δℓ > 2 ln m (m = number of contrasts, 979) |
| mBIC (Zhang & Siegmund 2007), the break treated as a change point among the Fourier ordinates | 2Δℓ > 3 ln m + ln f_lo + ln f_hi, where f_lo and f_hi are the shares of ordinates below and above the break |
| Empirical | 2Δℓ > 5.6, the 95% quantile under single power laws (`pl10`, `pl15`) |

The gated test uses the two-slope p-value when the rule chooses two slopes, and the default otherwise (§3).

1. **The records the rules pick are the overconfident ones.** 2Δℓ correlates +0.54 to +0.86 with the SE ratio in the
   noises that bend, at every record length (§2). The exception is 6-year `ts_steep`, where two slopes never fit
   clearly better. Two slopes fit best exactly where the long-period power happens to be low in the sample, which
   is also where b_lo and the SE come out low.
   - Among records a rule picks, the two-slope test's false-positive rate rises as the rule gets stricter. In
     `ts_offgrid` it is 13% under AIC, 25% under BIC and 40% under mBIC (62, 12 and 5 records picked of 100).
   - By quartile of 2Δℓ in `ts_offgrid`, the SE ratio climbs from 0.71 to 1.29 (§4).
2. **Gated rates that look acceptable are an accident.** Under BIC and mBIC the gated rate looks fine (0–7.5%, and
   10% in `steep0`, where the default alone gave 10% in these 40 records and 5% in 100).
   - That is only because most records fall back on a default that is far too conservative for these noises (0%
     false positives).
   - A procedure whose chosen branch runs at 25–40% false positives cannot be defended, whatever the average.
3. **The penalties are not calibrated anyway.** Under one slope the break location does not exist, so the likelihood
   ratio has no χ² distribution (Davies 1977). AIC, BIC and mBIC penalties are approximations derived elsewhere.
   - The empirical threshold fixes the rate of choosing two slopes wrongly.
   - It does nothing about point 1.

A fit-based rule answers "does the spectrum bend?". The test needs the answer to "is the long-period slope estimated
well enough?". Those are different questions, and on these records the first one is answered "yes" most often when
the answer to the second is "no".

## 5. Alternatives checked

**Monthly or weekly means, tested with the default model** (`twoslope_aggregate.py`; §5, §6).

The idea: averaging over blocks removes the short periods where the spectrum bends, so a single power law needs to
hold only at long periods.

- **Valid everywhere checked.** False positives were 2–6% for all eight noises (100 records each).
- **Power is mixed.** Compared with the daily default:

  | Noise | Effect of monthly means |
  | :--- | :--- |
  | `ts_flat` | much more power: 37% against 0%, interval width 0.28 times |
  | `ts_typical` | a little more power |
  | `pl10` | much less power: 13% against 28%, width 1.88 times |
  | `ts_steep` | much less power: width 1.56 times |

- **They do not recover the long-period slope.** Block averaging bends the spectrum near the block length itself.
  Monthly means of 1/f noise read β ≈ 1.5.

So block means trade one model error for another. They help only where the long-period slope is flat.

**A p-value maximised over a confidence set for the noise shape** (Berger & Boos 1994; `twoslope_bergerboos.py`; §7).

- The method takes every shape and nugget that the likelihood cannot reject at level γ. At each one the GLS
  t-statistic of the trend has an exact t distribution. The p-value reported is the largest over the set, plus γ.
- It is valid by construction: 0 false positives in 60 records.
- But the likelihood cannot reject steep long-period slopes, so the interval is 1.3 to 6 times as wide as the
  default's. That is unusable.
- It quantifies the point of section 3: one 3-year record says little about the noise at its own length.

## 6. How long must a record be, and can a record warn that the test will fail?

**Length.** No length tested makes it reliable.

| Record | `ts_steep` two-slope false positives | Fitted b_lo (true 1.5) |
| :--- | ---: | ---: |
| 1.5 years (40 records) | 10% | 1.05 |
| 3 years (100 records) | 8% | 1.23 |
| 6 years (10 records) | 1 of 10 | 1.34 |

- The bias in b_lo falls roughly as T^−0.75: 0.45, 0.27 and 0.16 for 1.5, 3 and 6 years.
- Carried forward, the bias would fall below 0.05 only after about 25–30 years of daily data. That is an
  extrapolation from three points, not a result.
- Few if any river sensor records are that long.
- So the stated limitation is: the two-slope trend test is not reliable for daily records of up to 6 years, and
  longer records are untested.

**Why longer records were not simulated.**

- The exact engine needs one eigendecomposition per noise shape per record. A 6-year record takes about half an
  hour, and a 10-year record about 2 hours.
- A fast frequency-domain (Whittle) version was tried and abandoned before use. Its SE ratios stayed near 1.0
  where the exact engine's do not. A linear trend's information sits at the zero frequency, where such shortcuts do
  not apply; once the series is differenced to stop long-period leakage, the trend is a constant.

**A warning from the record itself.** None was found (§4b).

- All 460 three-year records were pooled and binned by quantities the record gives: the fitted b_lo, the default
  β, 2Δℓ, the fitted break, and the two-slope weight.
- No bin isolates the failures. Two-slope false positives range from 2% to 15% across bins.
- The highest rate is in records whose fitted long-period slope is 0.6–0.9. That is where a flat slope is real in
  some noises (`ts_flat`, fine) and an underestimate in others (`ts_steep`, `pl15`), and the record cannot tell
  which.
- This matches section 5: the likelihood cannot reject steep long-period slopes, so the record holds no
  information that would flag them.

## 7. When two slopes can and cannot be used

**For trend tests.** Not as a fitted noise model chosen per record.

- It is calibrated when the long-period slope is about 1 or flatter. That is the case in most of the real sensor
  spectra seen so far (docs/validation.md §19: close to 1/f beyond the break).
- It is too liberal when that slope is about 1.2 or steeper.
- One record cannot tell which case it is in: its estimate of that slope is biased low exactly in the bad case.
- No rule based on fit can tell them apart either (section 4).

**What would make it usable.** Knowledge of the long-period slope from outside the record being tested. For example:

- decades of monthly grab samples at the same site;
- a regional estimate for the constituent, as a prior on b_lo.

The short-period slope and the break would then come from the sensor record, which measures them well. That is a
redesign, with a theoretical basis (each slope taken from the data that inform it). It would need its own pre-written
simulation check and the 21 untouched USGS sensor sites.

**Outside trend tests.** The short-period part of the spectrum is what sets daily variability, so two slopes may
still be the right model for daily load bands, the original reason for this work (docs/validation.md §19). That too
would need its own test on sensor records.

## References

- Berger, R. L. & Boos, D. D. (1994). P values maximized over a confidence set for the nuisance parameter. *Journal of
  the American Statistical Association* 89, 1012–1016.
- Cheung, Y.-W. & Diebold, F. X. (1994). On maximum likelihood estimation of the differencing parameter of
  fractionally-integrated noise with unknown mean. *Journal of Econometrics* 62, 301–316.
- Davies, R. B. (1977). Hypothesis testing when a nuisance parameter is present only under the alternative.
  *Biometrika* 64, 247–254.
- Zhang, N. R. & Siegmund, D. O. (2007). A modified Bayes information criterion with applications to the analysis of
  comparative genomic hybridization data. *Biometrics* 63, 22–32.
