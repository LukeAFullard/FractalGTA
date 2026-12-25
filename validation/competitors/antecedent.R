# Antecedent-flow WRTDS (COMPETITORS_PROTOCOL.md, study 2), with the USGS's own software: WRTDSplus 1.0.0 on EGRET.
#
#   C1   WRTDSplus four-dimensional, Z = long-term flow anomaly (ltfa); windowZ = 3 SD of Z, nVectorZ = 15
#        (the settings of the package's flow-anomaly vignette)
#   C1b  the same with Z = mid-term flow anomaly (mtfa)
#   C2   Zhang and Ball (2017) average discounted flow: Z = ln ADF as a sixth regression term, with WRTDS's weights in
#        time, flow and season only (windowZ = 1e6, so every weight in Z is 1)
# Flow anomalies from waterData::compAnom(which = 1) (WRTDSplus's route); ADF from adc::sdf (delta = 0.95).
# Other settings as the head-to-head (head_to_head.R): windowY 7, windowQ from the USGS release, windowS 0.5;
# runPairs between water years 1993 and 2012, stationary flow normalisation, 200-day blocks, 100 replicates.
#
# Usage:
#   Rscript antecedent.R z     FLOW_CSV OUT_CSV                    flow anomalies and ln ADF over a gap-free flow record
#   Rscript antecedent.R test  DAILY SAMPLE WINDOWQ Z_CSV KIND SEED OUT_JSON [NBOOT]
#   Rscript antecedent.R loads DAILY SAMPLE WINDOWQ Z_CSV KIND OUT_CSV
#   Rscript antecedent.R cv    SERIES_DIR Z_CSV KIND               arena D folds (sample.csv of prediction_fresh.py)
suppressPackageStartupMessages({library(EGRET); library(WRTDSplus); library(jsonlite)})

args <- commandArgs(trailingOnly = TRUE)
mode <- args[1]
Y1 <- 1993; Y2 <- 2012
NVZ <- 15

zsettings <- function(kind, z) {
  if (kind == "adf") return(1e6)
  3 * sd(z, na.rm = TRUE)
}

add_z <- function(eList, zcsv, kind) {
  z <- read.csv(zcsv)
  col <- c(ltfa = "ltfa", mtfa = "mtfa", adf = "lnadf")[[kind]]
  m <- match(format(eList$Daily$Date), z$date)
  eList$Daily$Z <- z[[col]][m]
  eList$Sample$Z <- z[[col]][match(format(eList$Sample$Date), z$date)]
  if (anyNA(eList$Daily$Z) || anyNA(eList$Sample$Z)) stop("Z missing on some days (flow record too short before 1993)")
  eList
}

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

if (mode == "z") {
  f <- read.csv(args[2])
  q <- f$q_cfs
  q[q <= 0] <- min(q[q > 0])
  a <- waterData::compAnom(data.frame(staid = "x", val = q, dates = as.Date(f$date), qualcode = ""), which = 1)[[1]]
  out <- data.frame(date = f$date, ltfa = a$ltfa, mtfa = a$mtfa, stfa = a$stfa, lnadf = log(adc::sdf(q, delta = 0.95)))
  write.csv(out, args[3], row.names = FALSE)
} else if (mode == "test") {
  wq <- as.numeric(args[4]); kind <- args[6]; seed <- as.integer(args[7])
  nboot <- if (length(args) > 8) as.integer(args[9]) else 100
  eList <- add_z(make_elist(args[2], args[3]), args[5], kind)
  wz <- zsettings(kind, eList$Daily$Z)
  eList$INFO$windowY <- 7; eList$INFO$windowQ <- wq; eList$INFO$windowS <- 0.5
  t0 <- Sys.time()
  pr <- suppressMessages(runPairsPlus(eList, year1 = Y1, year2 = Y2, windowSide = 0, model4D = TRUE, windowZ = wz,
                                      nVectorZ = NVZ, windowY = 7, windowQ = wq, windowS = 0.5, verbose = FALSE))
  fn1 <- pr[1, "x11"]; fn2 <- pr[1, "x22"]
  t1 <- Sys.time()
  bo <- capture.output(b <- suppressMessages(runPairsBoot4D(eList, pr, nBoot = nboot, blockLength = 200,
                                                            startSeed = seed)))
  bt <- b$bootOut
  write_json(list(kind = kind, windowZ = wz, fn1 = fn1, fn2 = fn2, logchange = log(fn2 / fn1),
                  pValC = bt$pValC, estC = bt$estC, likeCUp = bt$likeCUp, likeCDown = bt$likeCDown,
                  rejectC = bt$rejectC, nBoot = nboot,
                  seconds_pairs = as.numeric(t1 - t0, units = "secs"),
                  seconds = as.numeric(Sys.time() - t0, units = "secs"),
                  wrtdsplus = as.character(packageVersion("WRTDSplus"))),
             args[8], auto_unbox = TRUE, digits = NA)
} else if (mode == "loads") {
  wq <- as.numeric(args[4]); kind <- args[6]
  eList <- add_z(make_elist(args[2], args[3]), args[5], kind)
  wz <- zsettings(kind, eList$Daily$Z)
  eList <- suppressMessages(modelEstimationPlus(eList, model4D = TRUE, windowZ = wz, nVectorZ = NVZ,
                                                windowY = 7, windowQ = wq, windowS = 0.5, verbose = FALSE))
  D <- eList$Daily
  write.csv(data.frame(date = format(D$Date), flux = D$FluxDay, conc = D$ConcDay), args[7], row.names = FALSE)
} else if (mode == "cv") {
  sdir <- args[2]; kind <- args[4]
  zc <- read.csv(args[3])
  col <- c(ltfa = "ltfa", mtfa = "mtfa", adf = "lnadf")[[kind]]
  daily <- read.csv(file.path(sdir, "daily.csv"))
  samp <- read.csv(file.path(sdir, "sample.csv"), colClasses = c(date = "character", remark = "character"))
  samp$remark[is.na(samp$remark)] <- ""
  samp <- samp[samp$value > 0, ]
  # Daily record as wrtds.R: from the water year of the first sample to the last sample
  d0 <- as.Date(min(samp$date)); d1 <- as.Date(max(samp$date))
  wy0 <- as.Date(sprintf("%d-10-01", as.integer(format(d0, "%Y")) - ifelse(as.integer(format(d0, "%m")) >= 10, 0, 1)))
  daily <- daily[as.Date(daily$date) >= wy0 & as.Date(daily$date) <= d1, ]
  daily$q_cfs[daily$q_cfs <= 0] <- min(daily$q_cfs[daily$q_cfs > 0])
  mk <- function(dd, ss) {
    Daily <- populateDaily(data.frame(dateTime = as.Date(dd$date), value = dd$q_cfs, code = ""),
                           qConvert = 35.314667, verbose = FALSE)
    Sample <- data.frame(dateTime = as.Date(ss$date), ConcLow = ifelse(ss$remark == "<", 0, ss$value),
                         ConcHigh = ss$value, Uncen = as.integer(ss$remark != "<"))
    Sample <- populateSampleColumns(Sample)
    INFO <- data.frame(param.units = "log", shortName = "site", paramShortName = "c", constitAbbrev = "c",
                       drainSqKm = 1, staAbbrev = "s", paStart = 10, paLong = 12)
    el <- mergeReport(INFO, Daily, Sample, verbose = FALSE)
    el$Daily$Z <- zc[[col]][match(format(el$Daily$Date), zc$date)]
    el$Sample$Z <- zc[[col]][match(format(el$Sample$Date), zc$date)]
    el
  }
  out <- list()
  nmax <- if (length(args) >= 5) as.integer(args[5]) else Inf     # a smoke test may fit only the first folds
  for (scheme in grep("^fold_", names(samp), value = TRUE)) {
    for (k in head(sort(unique(samp[[scheme]])), nmax)) {
      tr <- samp[samp[[scheme]] != k, ]; te <- samp[samp[[scheme]] == k, ]
      el <- mk(daily, tr)
      if (anyNA(el$Daily$Z)) stop("Z missing on some days")
      wz <- zsettings(kind, el$Daily$Z)
      elk <- suppressMessages(suppressWarnings(modelEstimationPlus(el, model4D = TRUE, windowZ = wz, nVectorZ = NVZ,
                                                                   verbose = FALSE)))
      D <- elk$Daily
      m <- match(as.Date(te$date), D$Date)
      out[[length(out) + 1]] <- data.frame(scheme = scheme, fold = k, date = te$date,
                                           yhat = D$yHat[m], se = D$SE[m])
    }
  }
  write.csv(do.call(rbind, out), file.path(sdir, paste0("cv_", kind, ".csv")), row.names = FALSE)
}
