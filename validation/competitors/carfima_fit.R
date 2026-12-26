# E3 of study 1 (COMPETITORS_PROTOCOL.md): CARFIMA(1, H, 0) maximum likelihood with the R package carfima
# (Tsai and Chan 2005). beta = 2H - 1, the low-frequency slope. Time in days.
#
# Usage: Rscript carfima_fit.R IN_CSV OUT_CSV [ORDER]    IN_CSV: key, t, y (long format, one row per sample)
#   ORDER "rev" works through the keys in reverse, "shuffle" (or "shuffle2", "shuffle3", ...) in a fixed
#   random order with seed 1 (2, 3, ...). Before each fit the output is re-read and keys already there are
#   skipped, so several copies can share one input and one output (scoring keeps the first row of a key).
suppressPackageStartupMessages(library(carfima))
args <- commandArgs(trailingOnly = TRUE)
d <- read.csv(args[1])
done <- if (file.exists(args[2])) read.csv(args[2])$key else character(0)
keys <- setdiff(unique(d$key), done)
if (length(args) > 2 && args[3] == "rev") keys <- rev(keys)
if (length(args) > 2 && startsWith(args[3], "shuffle")) {
  set.seed(if (args[3] == "shuffle") 1 else as.integer(sub("shuffle", "", args[3]))); keys <- sample(keys)
}
for (k in keys) {
  if (file.exists(args[2]) && k %in% read.csv(args[2])$key) next
  s <- d[d$key == k, ]
  s <- s[order(s$t), ]
  t0 <- Sys.time()
  r <- tryCatch({
    invisible(capture.output(f <- carfima(Y = s$y - mean(s$y), time = s$t - min(s$t), method = "mle",
                                          ar.p = 1, ma.q = 0)))
    data.frame(key = k, H = f$mle[2], beta = 2 * f$mle[2] - 1, alpha = f$mle[1], sigma = f$mle[3], error = "")
  }, error = function(e) data.frame(key = k, H = NA, beta = NA, alpha = NA, sigma = NA,
                                    error = substr(conditionMessage(e), 1, 150)))
  r$seconds <- as.numeric(Sys.time() - t0, units = "secs")
  write.table(r, args[2], sep = ",", row.names = FALSE, col.names = !file.exists(args[2]), append = TRUE)
}
