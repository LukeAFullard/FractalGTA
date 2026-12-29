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
} else if (method %in% c("estrend_censseaken", "estrend_tobit", "usgs_kendall_ats")) {
  # Censored records (S05, N08). value: the record with censored values at their limit; cens: 1 if censored
  suppressMessages(library(smwrQW))
  if (method == "estrend_censseaken") {
    # the monthly grid from a January, months without a sample NA (censSeaken wants a regular series)
    s <- as.lcens(d$value, censor.codes = d$cens == 1)
    k <- restrend::censSeaken(s, 12)
    res <- list(p = as.numeric(k$p.value), p_raw = as.numeric(k$p.value.raw),
                p_corrected = as.numeric(k$p.value.corrected), tau = as.numeric(k$statistic),
                slope = as.numeric(k$estimate[1]))
  } else if (method == "usgs_kendall_ats") {
    k <- smwrQW::kendallATS.test(d$dec, as.lcens(d$value, censor.codes = d$cens == 1))
    res <- list(p = as.numeric(k$p.value), tau = as.numeric(k$statistic), slope = as.numeric(k$estimate[1]))
  } else {
    # ESTREND's Tobit test inside a restrend project, in a temporary folder (it writes a PDF report there)
    owd <- setwd(tempdir()); on.exit(setwd(owd))
    dd <- data.frame(STAID = "s1", DATES = as.Date(d$date))
    dd$V <- as.lcens(d$value, censor.codes = d$cens == 1)
    flow <- "flow" %in% names(d)
    if (flow) dd$Q <- d$flow
    if (flow) restrend::setProj("p", dd, "STAID", "DATES", "V", FLOW = "Q", type = "tobit") else
      restrend::setProj("p", dd, "STAID", "DATES", "V", type = "tobit")
    # tobitTrends reads Flow with deparse(substitute(Flow)), so it must be the literal TRUE or FALSE
    if (flow) restrend::tobitTrends(use.logs = FALSE, Flow = TRUE, Seasons = TRUE) else
      restrend::tobitTrends(use.logs = FALSE, Flow = FALSE, Seasons = TRUE)
    g <- restrend::getTrends()
    res <- list(p = as.numeric(g$P.value[1]), slope = as.numeric(g$Trend[1]), nobs = as.numeric(g$Nobs[1]))
  }
} else if (method == "inla_fgn") {
  # R-INLA: Gaussian observations (their own iid noise, the nugget) around the design columns x1..xk (the trend is
  # column "trend") plus fractional Gaussian noise on the monthly grid, f(i, model = "fgn"), default priors.
  # p is the two-sided posterior tail probability of the trend coefficient, 2 min(P(b < 0), P(b > 0)): p < 0.05
  # exactly when the equal-tailed 95% credible interval excludes zero, the protocol's decision.
  suppressPackageStartupMessages(library(INLA))
  inla.setOption(num.threads = "1:1")
  xs <- grep("^x[0-9]+$", names(d), value = TRUE)
  f <- as.formula(paste("y ~ -1 +", paste(c(xs, "trend"), collapse = " + "), "+ f(i, model = \"fgn\")"))
  r <- inla(f, data = d, quantiles = c(0.025, 0.05, 0.5, 0.95, 0.975))
  fx <- r$summary.fixed["trend", ]
  pm <- inla.pmarginal(0, r$marginals.fixed$trend)
  hy <- r$summary.hyperpar
  H <- hy[grep("^H ", rownames(hy)), "mean"]
  res <- list(p = 2 * min(pm, 1 - pm), estimate = fx$mean, se = fx$sd, lo95 = fx$`0.025quant`,
              hi95 = fx$`0.975quant`, lo90 = fx$`0.05quant`, hi90 = fx$`0.95quant`,
              H = if (length(H)) H else NA, inla_version = sum(unlist(packageVersion("INLA")) * c(10000, 100, 1)))   # 26.8.7 -> 260807
} else if (method == "seawave_q") {
  # SEAWAVE-Q (seawaveQ 2.0.2), linear trend model (mclass = 1) with its own choice of pulse input (jmod) and
  # half-life; flow anomalies from waterData::compAnom(which = 1): the 30-day (mtfa) and 1-day (stfa) anomalies,
  # named flowa30 and flowa1 as in the package's examples. d: date, flow (every day), value (sample days only).
  suppressPackageStartupMessages({library(seawaveQ); library(waterData)})
  d$date <- as.Date(d$date)
  an <- compAnom(data.frame(staid = "s", dates = d$date, val = d$flow), which = 1)[[1]]
  cav <- data.frame(staid = "s", dates = an$dates, flowa30 = an$mtfa, flowa1 = an$stfa)
  smp <- d[!is.na(d$value), ]
  qw <- data.frame(staid = "s", dates = smp$date, Rconc = "_", Pconc = smp$value)
  cdat <- combineData(qw, cav)
  owd <- setwd(tempdir()); on.exit(setwd(owd))
  f <- fitswavecav(cdat = cdat, cavdat = cav, tanm = "t", pnames = "conc", iwcav = c("flowa30", "flowa1"),
                   dcol = "dates", qwcols = c("R", "P"), mclass = 1, plotfile = FALSE, textfile = FALSE)
  r1 <- f[[1]]
  col <- function(prefix) as.numeric(r1[[grep(paste0("^", prefix, ".*tndlin$"), names(r1), value = TRUE)[1]]])
  res <- list(p = col("pval"), ctnd = col("c"), setnd = col("se"),
              jmod = as.numeric(r1$jmod[1]), hlife = as.numeric(r1$hlife[1]),
              samples_with_anomalies = sum(!is.na(cdat$flowa30) & !is.na(cdat$flowa1)),
              uncensored = nrow(smp))
} else if (method == "estrend_sk") {
  # ESTREND's uncensored route: a seasonal restrend project, flow adjustment by LOWESS (flowAdjust, its default
  # span), then the Seasonal Kendall test on the flow-adjusted values (SKTrends). use.logs = FALSE: the records and
  # the flow are already logarithms.
  owd <- setwd(tempdir()); on.exit(setwd(owd))
  dd <- data.frame(STAID = "s1", DATES = as.Date(d$date), V = d$value, Q = d$flow)
  restrend::setProj("p", dd, "STAID", "DATES", "V", FLOW = "Q", type = "seasonal")
  restrend::flowAdjust(use.logs = FALSE)
  restrend::SKTrends(use.logs = FALSE)
  g <- restrend::getTrends()
  res <- list(p = as.numeric(g$P.value[1]), slope = as.numeric(g$Trend[1]), nobs = as.numeric(g$Nobs[1]),
              nseas = as.numeric(g$NumSeas[1]))
} else if (method %in% c("nada2_cenken", "nada2_censeaken")) {
  if (method == "nada2_cenken") {
    k <- NADA2::cenken(d$value, d$cens == 1, d$dec)
    res <- list(p = as.numeric(k$p), tau = as.numeric(k$tau), slope = as.numeric(k$slope))
  } else {
    k <- NADA2::censeaken(d$dec, d$value, d$cens == 1, d$month, printstat = FALSE)
    res <- list(p = as.numeric(k$pval[1]), tau = as.numeric(k$tau_SK[1]), slope = as.numeric(k$slope[1]))
  }
} else if (method == "carx") {
  # censored regression with AR(1) errors on the monthly grid: columns value, cens (NA where no sample), dl,
  # x1..xk (the design; the last column is the trend). Standard errors from carx's own bootstrap (its default b).
  X <- as.matrix(d[, grep("^x[0-9]+$", names(d))])
  f <- carx::carx(y = d$value, x = X, ci = ifelse(is.na(d$cens), 0, -d$cens), lcl = ifelse(d$cens %in% 1, d$dl, -Inf),
                  p = 1, addMu = FALSE, CI.compute = TRUE)
  cf <- summary(f)$coefficients
  j <- ncol(X)
  res <- list(p = as.numeric(cf[j, "p.value"]), estimate = as.numeric(cf[j, "Estimate"]),
              se = as.numeric(cf[j, "StdErr"]), lo95 = as.numeric(cf[j, "lowerCI"]),
              hi95 = as.numeric(cf[j, "upperCI"]), ar1 = as.numeric(cf[j + 1, "Estimate"]))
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
