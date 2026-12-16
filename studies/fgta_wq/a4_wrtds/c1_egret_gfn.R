# Generalised flow normalisation in EGRET, for comparison with fgta_wq.decompose_bands(fn_window=...).
#
# Same data and full-record WRTDS fit as c1_egret_flux.R, then EGRET::runSeries on that surface (oldSurface = TRUE)
# with stationary flow normalisation (windowSide = 0) and with a moving flow window (windowSide = W, default 7,
# a 15-yr window). Writes SERIES_DIR/egret_gfn.csv: water_year, fnflux_st, fnconc_st, fnflux_gfn, fnconc_gfn
# (water-year means; flux in kg/day, conc in mg/L).
#
# Usage: Rscript c1_egret_gfn.R SERIES_DIR [W]
suppressPackageStartupMessages(library(EGRET))

args <- commandArgs(trailingOnly = TRUE)
sdir <- args[1]
W <- if (length(args) > 1) as.integer(args[2]) else 7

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
annual <- function(e) {
  D <- e$Daily
  wy <- as.integer(format(D$Date, "%Y")) + (as.integer(format(D$Date, "%m")) >= 10)
  yrs <- sort(unique(wy))
  data.frame(water_year = yrs, n_days = as.integer(table(wy)[as.character(yrs)]),
             fnflux = as.numeric(tapply(D$FNFlux, wy, mean)[as.character(yrs)]),
             fnconc = as.numeric(tapply(D$FNConc, wy, mean)[as.character(yrs)]))
}
st <- annual(suppressMessages(suppressWarnings(runSeries(el, windowSide = 0, oldSurface = TRUE, verbose = FALSE))))
gf <- annual(suppressMessages(suppressWarnings(runSeries(el, windowSide = W, oldSurface = TRUE, verbose = FALSE))))
out <- data.frame(water_year = st$water_year, n_days = st$n_days, fnflux_st = st$fnflux, fnconc_st = st$fnconc,
                  fnflux_gfn = gf$fnflux[match(st$water_year, gf$water_year)],
                  fnconc_gfn = gf$fnconc[match(st$water_year, gf$water_year)])
write.csv(out, file.path(sdir, "egret_gfn.csv"), row.names = FALSE)
