# Loads from LOADEST (rloadest) and the loadflex composite method, for W04C and N01 (NEW_METHODS_PROTOCOL.md).
# Usage: Rscript loads.R METHOD FLOW_UNITS daily.csv sample.csv loads.csv
#   METHOD      loadest | loadflex_composite
#   FLOW_UNITS  cfs | cms (rloadest's names)
#   daily       date, q, grp, scored: every day to predict; scored = 1 on the days whose loads are summed (the
#               days the truth is summed over); grp labels the scored days of each scored period (or is empty)
#   sample      date, value, q: the grab samples (mg/L) with the day's mean discharge
#   loads.csv   grp, days, load (kg over the period's scored days), and lo95, hi95 for LOADEST; one row per grp and
#               one for "record", every scored day
# LOADEST: the best of its nine models by AIC (selBestModel), AMLE (loadReg's default). predLoad with by = "total"
#   over each period's scored days: its Flux is the mean daily load (kg/day) over the days given, so the load is
#   Flux x days, and L95, U95 likewise. (predLoad documents grouping by a column of newdata, but its match.arg check
#   in rloadest 0.4.5 rejects any name outside its fixed list before the code that handles it; by = "total" on
#   each period is the same computation.)
# loadflex: loadComp with that same LOADEST model (refit by loadReg2) and loadComp's defaults otherwise; daily fluxes
#   (kg/day) from predictSolute, summed over the scored days. aggregateSolute in loadflex 1.9.5 gives no interval.
suppressPackageStartupMessages(library(rloadest))
a <- commandArgs(TRUE)
method <- a[1]; fu <- a[2]
daily <- read.csv(a[3], colClasses = c(grp = "character")); smp <- read.csv(a[4])
daily$grp[is.na(daily$grp)] <- ""
cal <- data.frame(DATES = as.Date(smp$date), FLOW = smp$q, CONC = smp$value)
best <- selBestModel("CONC", data = cal, flow = "FLOW", dates = "DATES", flow.units = fu, conc.units = "mg/L",
                     load.units = "kg", station = "s", criterion = "AIC")
k <- best$model.no
s <- daily$scored == 1
groups <- c(sort(unique(daily$grp[s & daily$grp != ""])), "record")
pick <- function(g) s & (if (g == "record") TRUE else daily$grp == g)
if (method == "loadest") {
  out <- do.call(rbind, lapply(groups, function(g) {
    e <- daily[pick(g), ]
    p <- predLoad(best, data.frame(DATES = as.Date(e$date), FLOW = e$q), by = "total")
    nd <- nrow(e)
    data.frame(grp = g, days = nd, load = p$Flux * nd, lo95 = p$L95 * nd, hi95 = p$U95 * nd)
  }))
} else if (method == "loadflex_composite") {
  suppressPackageStartupMessages(library(loadflex))
  f <- as.formula(paste0("CONC ~ model(", k, ")"))
  lr <- loadReg2(loadReg(f, data = cal, flow = "FLOW", dates = "DATES", flow.units = fu, conc.units = "mg/L",
                         load.units = "kg", station = "s"))
  lc <- loadComp(reg.model = lr, interp.data = cal)
  fl <- predictSolute(lc, "flux", data.frame(DATES = as.Date(daily$date), FLOW = daily$q))
  if (is.data.frame(fl)) fl <- fl[[setdiff(names(fl), "date")[1]]]     # the column "flux"
  fl <- as.numeric(fl)
  u <- as.character(getMetadata(lc)@load.rate.units)
  if (u != "kg d^-1") stop("loadflex flux units ", u, ", expected kg d^-1")
  out <- do.call(rbind, lapply(groups, function(g) data.frame(grp = g, days = sum(pick(g)), load = sum(fl[pick(g)]))))
} else stop("unknown method ", method)
write.csv(out, a[5], row.names = FALSE)
cat("MODEL", k, "\n")
