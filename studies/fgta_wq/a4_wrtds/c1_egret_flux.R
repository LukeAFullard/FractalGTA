# Roadmap C1: annual fluxes from EGRET (WRTDS and WRTDS-K) for comparison with fgta_wq.decompose_bands loads.
#
# Uses the series directories written by a4_compare.py (daily.csv: date, q_cfs; sample.csv: date, value, remark).
# Full-record WRTDS fit as in a4_wrtds.R, then by water year: mean daily flux (kg/day) of WRTDS (Flux), its
# flow-normalised version (FNFlux) and WRTDS-K (mean of the Kalman-generated daily flux, EGRET::WRTDSKalman).
# Writes SERIES_DIR/egret_flux.csv.
#
# Usage: Rscript c1_egret_flux.R SERIES_DIR [niter]
suppressPackageStartupMessages(library(EGRET))

args <- commandArgs(trailingOnly = TRUE)
sdir <- args[1]
niter <- if (length(args) > 1) as.integer(args[2]) else 200

make_elist <- function(daily, samp) {
  Daily <- populateDaily(data.frame(dateTime = as.Date(daily$date), value = daily$q_cfs, code = ""),
                         qConvert = 35.314667, verbose = FALSE)
  Sample <- data.frame(dateTime = as.Date(samp$date), ConcLow = ifelse(samp$remark == "<", 0, samp$value),
                       ConcHigh = samp$value, Uncen = as.integer(samp$remark != "<"))
  Sample <- populateSampleColumns(Sample)
  INFO <- data.frame(param.units = "mg/l", shortName = "site", paramShortName = "c", constitAbbrev = "c",
                     drainSqKm = 1, staAbbrev = "s", paStart = 10, paLong = 12)
  mergeReport(INFO, Daily, Sample, verbose = FALSE)
}

daily <- read.csv(file.path(sdir, "daily.csv"))
samp <- read.csv(file.path(sdir, "sample.csv"), colClasses = c(date = "character", remark = "character"))
samp$remark[is.na(samp$remark)] <- ""
samp <- samp[samp$value > 0, ]
d0 <- as.Date(min(samp$date)); d1 <- as.Date(max(samp$date))
wy0 <- as.Date(sprintf("%d-10-01", as.integer(format(d0, "%Y")) - ifelse(as.integer(format(d0, "%m")) >= 10, 0, 1)))
daily <- daily[as.Date(daily$date) >= wy0 & as.Date(daily$date) <= d1, ]
daily$q_cfs[daily$q_cfs <= 0] <- min(daily$q_cfs[daily$q_cfs > 0])

el <- suppressMessages(suppressWarnings(modelEstimation(make_elist(daily, samp), verbose = FALSE)))
ek <- suppressMessages(suppressWarnings(WRTDSKalman(el, niter = niter, verbose = FALSE)))
D <- ek$Daily
wy <- as.integer(format(D$Date, "%Y")) + (as.integer(format(D$Date, "%m")) >= 10)
yrs <- sort(unique(wy))
out <- data.frame(water_year = yrs,
                  n_days = as.integer(table(wy)[as.character(yrs)]),
                  wrtds_flux = as.numeric(tapply(D$FluxDay, wy, mean)[as.character(yrs)]),
                  wrtds_fnflux = as.numeric(tapply(D$FNFlux, wy, mean)[as.character(yrs)]),
                  wrtdsk_flux = as.numeric(tapply(D$GenFlux, wy, mean)[as.character(yrs)]),
                  wrtds_conc = as.numeric(tapply(D$ConcDay, wy, mean)[as.character(yrs)]),
                  wrtdsk_conc = as.numeric(tapply(D$GenConc, wy, mean)[as.character(yrs)]))
write.csv(out, file.path(sdir, "egret_flux.csv"), row.names = FALSE)
