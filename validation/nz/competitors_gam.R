# G1 and G2 of validation/nz/COMPETITORS_PROTOCOL.md for one chunk of placebo fits.
# Usage: Rscript --vanilla competitors_gam.R IN.csv OUT.csv
# IN: key, K, cyear, doy, y, x (one row per sample). OUT: key, g1_p, g1_ok, g1_seconds, g2_p, g2_ok, g2_seconds.
suppressPackageStartupMessages({ library(mgcv); library(nlme) })
args <- commandArgs(trailingOnly = TRUE)
d <- read.csv(args[1], stringsAsFactors = FALSE)
out <- list()
for (key in unique(d$key)) {
  s <- d[d$key == key, ]
  K <- s$K[1]
  # G1: baytrends 2.0.14 model gam2, records without non-detects (select = TRUE, default smoothing method)
  t0 <- proc.time()[["elapsed"]]
  g1 <- tryCatch({
    m <- gam(y ~ s(cyear, k = K) + s(doy, bs = "cc") + ti(cyear, doy, bs = c("tp", "cc")) + x,
             knots = list(doy = c(1, 366)), data = s, select = TRUE)
    c(summary(m)$p.table["x", 4], as.numeric(m$converged))
  }, error = function(e) c(NA, 0))
  t1 <- proc.time()[["elapsed"]]
  # G2: GAM with continuous-time AR(1) errors (gamm, REML)
  g2 <- tryCatch({
    m <- gamm(y ~ s(cyear, k = K) + s(doy, bs = "cc") + x, knots = list(doy = c(1, 366)), data = s,
              correlation = corCAR1(form = ~ cyear), method = "REML")
    c(summary(m$gam)$p.table["x", 4], 1)
  }, error = function(e) c(NA, 0))
  t2 <- proc.time()[["elapsed"]]
  out[[key]] <- data.frame(key = key, g1_p = g1[1], g1_ok = g1[2] == 1, g1_seconds = t1 - t0,
                           g2_p = g2[1], g2_ok = g2[2] == 1, g2_seconds = t2 - t1)
}
write.csv(do.call(rbind, out), args[2], row.names = FALSE)
