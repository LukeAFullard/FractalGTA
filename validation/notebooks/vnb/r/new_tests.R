# The new methods of NEW_METHODS_PROTOCOL.md that are R packages, one record per call, run unchanged with their
# documented defaults.
# Usage: Rscript new_tests.R METHOD IN.csv OUT.csv SEED
# IN.csv columns: r (residuals of the mean model without the trend, in time order), y (the record), flow
# (same-day flow), year, month (calendar month 1-12). OUT.csv: name,value pairs.
a <- commandArgs(TRUE)
method <- a[1]; d <- read.csv(a[2]); out <- a[3]; set.seed(as.integer(a[4]))
res <- list()
num <- function(v, nm) as.numeric(v[[nm]])
if (method == "hirsch_slack_sk") {
  k <- rkt::rkt(d$year, d$r, d$month, correct = TRUE)
  res <- list(p = k$sl.corrected, p_uncorrected = k$sl, S = k$S, varS_corrected = k$varS.corrected,
              tau = k$tau, slope = k$B)
} else if (method == "yue_wang") {
  k <- modifiedmk::mmky(d$r)
  res <- list(p = num(k, "new P-value"), p_uncorrected = num(k, "old P.value"), n_over_nstar = num(k, "N/N*"))
} else if (method == "prewhitening_pw") {
  k <- modifiedmk::pwmk(d$r); res <- list(p = num(k, "P-value"), z = num(k, "Z-Value"))
} else if (method == "prewhitening_bcpw") {
  k <- modifiedmk::bcpw(d$r); res <- list(p = num(k, "P-value"), z = num(k, "Z-Value"))
} else if (method == "tfpw_yue") {
  k <- modifiedmk::tfpwmk(d$r); res <- list(p = num(k, "P-value"), z = num(k, "Z-Value"))
} else if (method == "block_bootstrap_mk") {
  # bbsmk's "P-value" is the ordinary Mann-Kendall p-value; its block-bootstrap decision is whether the observed Z
  # lies outside the bootstrapped 95% interval of Z (the package's documented use)
  k <- modifiedmk::bbsmk(d$r)
  z <- num(k, "Z-Value"); lo <- num(k, "Z-value Empirical Bootstrapped CI Lower Bound")
  hi <- num(k, "Z-value Empirical Bootstrapped CI Upper Bound")
  res <- list(reject = as.numeric(z < lo || z > hi), z = z, z_boot_lo = lo, z_boot_hi = hi,
              p_mk_unadjusted = num(k, "P-value"))
} else if (method == "sieve_t" || method == "sieve_mk") {
  k <- funtimes::notrend_test(d$r, test = if (method == "sieve_t") "t" else "MK")
  res <- list(p = as.numeric(k$p.value), statistic = as.numeric(k$statistic),
              ar_order = as.numeric(k$estimate$AR_order))
} else if (method == "partial_mk") {
  k <- trend::partial.mk.test(d$y, d$flow)
  res <- list(p = as.numeric(k$p.value), statistic = as.numeric(k$statistic))
} else if (method == "pettitt") {
  k <- trend::pettitt.test(d$r)
  res <- list(p = as.numeric(k$p.value), position = as.numeric(k$estimate[1]))
} else if (method == "buishand_range") {
  k <- trend::br.test(d$r); res <- list(p = as.numeric(k$p.value), position = as.numeric(k$estimate[1]))
} else if (method == "buishand_u") {
  k <- trend::bu.test(d$r); res <- list(p = as.numeric(k$p.value), position = as.numeric(k$estimate[1]))
} else if (method == "envcpt") {
  # EnvCpt's twelve models by AIC. A change-point model that finds no change point has the same AIC as its twin
  # without one, so a change is reported only when the best model is a change-point model that is strictly
  # better than its twin (i.e. it contains at least one change point).
  e <- EnvCpt::envcpt(d$r, verbose = FALSE)
  aic <- AIC(e); best <- names(which.min(aic))
  twin <- sub("cpt$", "", best)
  rej <- grepl("cpt$", best) && (aic[[best]] < aic[[twin]] - 1e-8)
  res <- list(reject = as.numeric(rej), best_model = match(best, names(aic)), aic_best = min(aic))
} else if (method == "regional_kendall") {
  # Helsel and Frans (2006): blocks are site x calendar month; correct = TRUE allows for correlation between blocks
  # rep = "m": a site's samples in one calendar month of one year are replaced by their median (one value per
  # block and year, which the correction requires; rkt's default refuses such data)
  k <- rkt::rkt(d$year, d$r, d$block, correct = TRUE, rep = "m")
  res <- list(p = k$sl.corrected, p_uncorrected = k$sl, S = k$S, varS_corrected = k$varS.corrected,
              tau = k$tau, slope = k$B)
} else if (method == "multisite_mk") {
  k <- trend::mult.mk.test(ts(as.matrix(d)))
  res <- list(p = as.numeric(k$p.value), z = as.numeric(k$statistic))
} else if (method == "check_hirsch_slack") {
  # protocol, order step 1: rkt's inter-season covariance correction against trend::csmk.test on complete monthly
  # records (csmk.test refuses missing months). rkt applies the continuity correction (|S| - 1), csmk.test does
  # not, so the check compares S and the corrected variance, and reports the p-values of both.
  set.seed(20261229); rows <- NULL
  for (i in 1:20) {
    n <- 240; x <- as.numeric(arima.sim(list(ar = 0.5), n)) + 0.002 * (1:n)
    k <- rkt::rkt(rep(1:20, each = 12), x, rep(1:12, 20), correct = TRUE)
    b <- trend::csmk.test(ts(x, frequency = 12))
    vb <- (k$S / qnorm(1 - b$p.value / 2))^2
    rows <- rbind(rows, c(S_diff = k$S - as.numeric(b$estimates[1]), var_rel_diff = vb / k$varS.corrected - 1,
                          p_rkt = k$sl.corrected, p_csmk = b$p.value))
  }
  res <- list(max_abs_S_diff = max(abs(rows[, 1])), max_abs_var_rel_diff = max(abs(rows[, 2])),
              max_abs_p_diff = max(abs(rows[, 3] - rows[, 4])))
} else stop("unknown method ", method)
write.csv(data.frame(name = names(res), value = unlist(res)), out, row.names = FALSE)
