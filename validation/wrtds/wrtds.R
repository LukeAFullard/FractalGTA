# WRTDS and WRTDS-K (EGRET) side of the comparison with fgta_wq (compare_prediction.py).
#
# For each series directory written by compare_prediction.py (daily.csv: date, q_cfs; sample.csv: date, value, remark, folds):
#   * full-record WRTDS fit: flow-normalised concentration by water year (FNConc) for the trend comparison
#   * for each cross-validation scheme and fold: fit WRTDS on the training samples only, then predict the held-out
#     sample days with WRTDS (surfaces: yHat, SE) and WRTDS-K (AR(1) residual kriging, rho = 0.9, EGRET default).
#     WRTDS-K is run through a copy of EGRET::WRTDSKalman that also returns the mean of the LOG concentration over
#     its Monte-Carlo iterations (the log-space conditional mean), so all methods can be scored in log space.
#
# Usage: Rscript wrtds.R SERIES_DIR [niter]
suppressPackageStartupMessages(library(EGRET))

args <- commandArgs(trailingOnly = TRUE)
sdir <- args[1]
niter <- if (length(args) > 1) as.integer(args[2]) else 100

WRTDSKalmanLog <- function(eList, rho = 0.9, niter = 100, seed = 1) {
  # identical to EGRET::WRTDSKalman (3.0.x) except that it also accumulates log concentration
  int_cols <- c("Julian", "Month", "Day", "MonthSeq", "waterYear")
  idx <- which(names(eList$Daily) %in% int_cols)
  eList$Daily[, idx] <- sapply(eList$Daily[, idx], as.integer)
  set.seed(seed)
  localEList <- EGRET:::cleanUp(eList, seed = seed)
  localDaily <- EGRET:::populateDailySamp(localEList)
  numDays <- length(localDaily$Date); numDaysP <- numDays + 1
  GenC <- matrix(0, numDays, niter); GenL <- matrix(0, numDays, niter)
  xP <- c(0, localDaily$stdResid, 0)
  zz <- rle(is.na(xP)); nRuns <- length(zz$lengths); zends <- cumsum(zz$lengths)
  zstarts <- c(0, zends[1:(nRuns - 1)]); doGap <- seq(2, nRuns - 1, 2)
  Lfull <- EGRET:::precompute_L(rho, numDays + 2)
  seeds <- sample(1:5000, niter)
  for (iter in 1:niter) {
    localEList <- EGRET:::cleanUp(eList, seed = seeds[iter])
    localDaily <- EGRET:::populateDailySamp(localEList)
    xxP <- c(0, localDaily$stdResid, 0)
    for (iGap in doGap) {
      s <- zstarts[iGap]; e <- zends[iGap] + 1
      xxP[s:e] <- EGRET:::genmissing(xxP[s], xxP[e], rho, zz$lengths[iGap] + 2, Lfull)
    }
    lc <- xxP[2:numDaysP] * localDaily$SE + localDaily$yHat
    GenL[, iter] <- lc; GenC[, iter] <- exp(lc)
  }
  data.frame(Date = eList$Daily$Date, GenConc = rowMeans(GenC), GenLogConc = rowMeans(GenL),
             GenLog05 = apply(GenL, 1, quantile, 0.05), GenLog95 = apply(GenL, 1, quantile, 0.95))
}

make_elist <- function(daily, samp) {
  Daily <- populateDaily(data.frame(dateTime = as.Date(daily$date), value = daily$q_cfs, code = ""),
                         qConvert = 35.314667, verbose = FALSE)
  Sample <- data.frame(dateTime = as.Date(samp$date), ConcLow = ifelse(samp$remark == "<", 0, samp$value),
                       ConcHigh = samp$value, Uncen = as.integer(samp$remark != "<"))
  Sample <- populateSampleColumns(Sample)
  INFO <- data.frame(param.units = "log", shortName = "site", paramShortName = "c", constitAbbrev = "c",
                     drainSqKm = 1, staAbbrev = "s", paStart = 10, paLong = 12)
  mergeReport(INFO, Daily, Sample, verbose = FALSE)
}

daily <- read.csv(file.path(sdir, "daily.csv"))
samp <- read.csv(file.path(sdir, "sample.csv"), colClasses = c(date = "character", remark = "character"))
samp$remark[is.na(samp$remark)] <- ""
samp <- samp[samp$value > 0, ]
# Daily record: from the water year of the first sample to the last sample (WRTDS convention)
d0 <- as.Date(min(samp$date)); d1 <- as.Date(max(samp$date))
wy0 <- as.Date(sprintf("%d-10-01", as.integer(format(d0, "%Y")) - ifelse(as.integer(format(d0, "%m")) >= 10, 0, 1)))
daily <- daily[as.Date(daily$date) >= wy0 & as.Date(daily$date) <= d1, ]
daily$q_cfs[daily$q_cfs <= 0] <- min(daily$q_cfs[daily$q_cfs > 0])

# ---- full-record trend (flow-normalised concentration)
el <- suppressMessages(suppressWarnings(modelEstimation(make_elist(daily, samp), verbose = FALSE)))
AY <- setupYears(el$Daily, paLong = 12, paStart = 10)
AY <- AY[is.finite(AY$FNConc), ]
write.csv(AY[, c("DecYear", "Conc", "FNConc")], file.path(sdir, "wrtds_annual.csv"), row.names = FALSE)

# ---- cross-validated predictions
out <- list()
for (scheme in grep("^fold_", names(samp), value = TRUE)) {
  for (k in sort(unique(samp[[scheme]]))) {
    tr <- samp[samp[[scheme]] != k, ]; te <- samp[samp[[scheme]] == k, ]
    elk <- suppressMessages(suppressWarnings(modelEstimation(make_elist(daily, tr), verbose = FALSE)))
    D <- elk$Daily
    kal <- WRTDSKalmanLog(elk, niter = niter, seed = k)
    m <- match(as.Date(te$date), D$Date)
    out[[length(out) + 1]] <- data.frame(scheme = scheme, fold = k, date = te$date, value = te$value,
      remark = te$remark, yHat = D$yHat[m], SE = D$SE[m], ConcDay = D$ConcDay[m],
      kLog = kal$GenLogConc[m], kLog05 = kal$GenLog05[m], kLog95 = kal$GenLog95[m], kConc = kal$GenConc[m])
  }
}
write.csv(do.call(rbind, out), file.path(sdir, "wrtds_cv.csv"), row.names = FALSE)
cat("done", sdir, "\n")
