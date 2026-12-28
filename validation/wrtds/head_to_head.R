# WRTDS side of the head-to-head (HEAD_TO_HEAD_PROTOCOL.md), with the USGS's own software (EGRET, EGRETci).
#
# Settings of the USGS national study (De Cicco et al. 2017 release; Oelsner et al. 2017): windowY 7, windowQ as
# in the release (2, or 1 at some sites), windowS 0.5; bootstrap = EGRETci runPairsBoot between water years 1993
# and 2012, stationary flow normalisation (windowSide = 0), 200-day blocks, 100 replicates.
#
# Inputs are plain CSV files written by head_to_head.py:
#   daily.csv   date, q_cfs                       (water years 1993-2012, complete)
#   sample csv  date, value, censored (0/1)       (one value per day; a censored value is its reporting limit)
#
# Usage:
#   Rscript head_to_head.R truth  DAILY SAMPLE WINDOWQ OUT_CSV OUT_JSON
#       full WRTDS fit of the real record: surface yHat at decimal year 2002 + season fraction for every sample,
#       residuals ln(observed) - yHat (EGRET random residuals for censored samples), and the slope of the surface
#       on log flow in 1993 and 2012 (at the median log flow, averaged over the year)
#   Rscript head_to_head.R loads  DAILY SAMPLE WINDOWQ OUT_CSV [SEED]
#       daily flux from WRTDS and WRTDS-K (arena C); SEED seeds WRTDS-K's Monte Carlo iterations
#   Rscript head_to_head.R test   DAILY SAMPLE WINDOWQ SEED OUT_JSON [NBOOT]
#       runPairs + runPairsBoot; writes the change in flow-normalised concentration and the bootstrap result
suppressPackageStartupMessages({library(EGRET); library(EGRETci); library(jsonlite)})

args <- commandArgs(trailingOnly = TRUE)
mode <- args[1]
Y1 <- 1993; Y2 <- 2012

make_elist <- function(daily_csv, sample_csv) {
  d <- read.csv(daily_csv)
  raw <- data.frame(dateTime = as.Date(d$date), value = d$q_cfs, code = "")
  Daily <- populateDaily(raw, qConvert = 35.314667, verbose = FALSE)
  s <- read.csv(sample_csv)
  rawS <- data.frame(dateTime = as.Date(s$date), code = ifelse(s$censored == 1, "<", ""), value = s$value)
  Sample <- populateSampleColumns(compressData(rawS, verbose = FALSE))
  INFO <- data.frame(shortName = "x", paramShortName = "x", constitAbbrev = "x", drainSqKm = 1, staAbbrev = "x",
                     param.units = "mg/l", paStart = 10, paLong = 12)
  mergeReport(INFO, Daily, Sample, verbose = FALSE)
}

if (mode == "truth") {
  wq <- as.numeric(args[4])
  eList <- make_elist(args[2], args[3])
  eList <- modelEstimation(eList, windowY = 7, windowQ = wq, windowS = 0.5, verbose = FALSE)
  set.seed(1)
  eList <- makeAugmentedSample(eList)
  S <- eList$Sample; surf <- eList$surfaces
  LogQ <- attr(surf, "LogQ"); Year <- attr(surf, "Year")
  if (is.null(LogQ)) {
    I <- eList$INFO
    LogQ <- seq(I$bottomLogQ, by = I$stepLogQ, length.out = I$nVectorLogQ)
    Year <- seq(I$bottomYear, by = I$stepYear, length.out = I$nVectorYear)
  }
  interp <- function(lq, yr) fields::interp.surface(list(x = LogQ, y = Year, z = surf[, , 1]), data.frame(lq, yr))
  ymid <- interp(S$LogQ, 2002 + (S$DecYear - floor(S$DecYear)))
  resid <- log(S$rObserved) - S$yHat
  out <- data.frame(date = format(S$Date), logq = S$LogQ, yhat_mid = ymid, yhat = S$yHat, resid = resid)
  write.csv(out, args[5], row.names = FALSE)
  # slope of the surface on log flow at the median log flow, averaged over the year, in water years 1993 and 2012
  mq <- median(eList$Daily$LogQ); h <- 0.25
  slope <- function(y) {
    fr <- (seq(0, 0.98, 0.02))
    mean((interp(rep(mq + h, length(fr)), y + fr) - interp(rep(mq - h, length(fr)), y + fr)) / (2 * h))
  }
  # water year Y starts on 1 October of Y-1: decimal years Y-0.25 .. Y+0.75
  write_json(list(slope_first = slope(Y1 - 0.25), slope_last = slope(Y2 - 0.25), n = nrow(S),
                  sd_resid = sd(resid), egret = as.character(packageVersion("EGRET"))),
             args[6], auto_unbox = TRUE, digits = NA)
} else if (mode == "loads") {
  # arena C: daily flux (kg/day) from WRTDS surfaces and from WRTDS-K (EGRET defaults), over the Daily record
  wq <- as.numeric(args[4])
  eList <- make_elist(args[2], args[3])
  eList <- modelEstimation(eList, windowY = 7, windowQ = wq, windowS = 0.5, verbose = FALSE)
  # WRTDSKalman's own default is seed = NA (an unseeded Monte Carlo run); a seed makes the run reproducible
  kseed <- if (length(args) > 5) as.integer(args[6]) else NA
  k <- WRTDSKalman(eList, verbose = FALSE, seed = kseed)
  D <- k$Daily
  write.csv(data.frame(date = format(D$Date), flux_wrtds = D$FluxDay, flux_k = D$GenFlux), args[5], row.names = FALSE)
} else if (mode == "test") {
  wq <- as.numeric(args[4]); seed <- as.integer(args[5])
  nboot <- if (length(args) > 6) as.integer(args[7]) else 100
  eList <- make_elist(args[2], args[3])
  eList$INFO$windowY <- 7; eList$INFO$windowQ <- wq; eList$INFO$windowS <- 0.5
  t0 <- Sys.time()
  pr <- runPairs(eList, year1 = Y1, year2 = Y2, windowSide = 0, windowY = 7, windowQ = wq, windowS = 0.5,
                 verbose = FALSE)
  # x11 / x22: flow-normalised concentration in the first and last water year
  fn1 <- pr[1, "x11"]; fn2 <- pr[1, "x22"]
  bo <- capture.output(b <- runPairsBoot(eList, pr, nBoot = nboot, blockLength = 200, startSeed = seed))
  bt <- b$bootOut
  write_json(list(fn1 = fn1, fn2 = fn2, logchange = log(fn2 / fn1),
                  pValC = bt$pValC, estC = bt$estC, likeCUp = bt$likeCUp, likeCDown = bt$likeCDown,
                  rejectC = bt$rejectC, nBoot = nboot, seconds = as.numeric(Sys.time() - t0, units = "secs"),
                  egretci = as.character(packageVersion("EGRETci"))),
             args[6], auto_unbox = TRUE, digits = NA)
}
