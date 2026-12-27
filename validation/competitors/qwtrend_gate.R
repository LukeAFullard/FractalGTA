# C3 gate (COMPETITORS_PROTOCOL.md, 27 Dec 2026 amendment): reproduce QWTREND's Example 1 (report figure 11B).
# Runs on Windows only (QWTREND's fitting program is a 32-bit Windows executable).
# Usage: Rscript qwtrend_gate.R QWDIR PREPFILE
#   QWDIR   folder with the unzipped QWTREND2018V4 files (the working directory for the run)
#   PREPFILE prepQWdataV4old.txt (gate) or prepQWdataV4.txt (reported only)
a <- commandArgs(trailingOnly = TRUE)
setwd(a[1])
prep <- a[2]
options(warn = 1)
note <- function(title, msg) cat(sprintf("::notice title=%s::%s\n", title, gsub("\n", " | ", msg)))
# Records what the fitting program prints and returns (runQWmodel calls system() on it).
system <- function(command, ...) {
  r <- suppressWarnings(base::system(command, intern = TRUE, ...))
  st <- attr(r, "status"); if (is.null(st)) st <- 0
  note(paste("QWTREND exe", prep), paste0("cmd=", command, " status=", st, " files=",
       paste(list.files(), collapse = ","), " output=", paste(tail(r, 15), collapse = "\n")))
  invisible(st)
}
main <- function() {
suppressPackageStartupMessages({ library(truncnorm); library(survival); library(splines) })
QWModPath <<- "./"
source(prep); source("runQWmodelV4.txt"); source("plotQWtrendV4.txt")
load("QWTrendV4_practice.RData")
unlink("RRFargoQWPnpnN.txt")
RRFargoQWP <- prepQWdata(RRFargo_Prac_QWdata, RRFargo_Prac_DDdata, 1970, 2017)
runQWmodel(RRFargoQWP, "npnN", fullout = FALSE)
runQWmodel(RRFargoQWP, "npnN", monxx = "1975x2015", fullout = FALSE)
runQWmodel(RRFargoQWP, "npnN", monxx = c("1985x2000", "2000x2015"), fullout = FALSE)
# the package writes -2lnLik and ecode for each model to its output file, in run order
out <- readLines("RRFargoQWPnpnN.txt")
field <- function(key) as.numeric(sub(".*=\\s*", "", grep(key, out, value = TRUE, fixed = TRUE)))
ll <- field("-2lnLik ="); ec <- field("ecode =")
res <- list(null = c(ll[1], NA, ec[1]), one = c(ll[2], NA, ec[2]), two = c(ll[3], NA, ec[3]))
note(paste("QWTREND raw", prep), paste(trimws(grep("lnLik|ecode|^\\s*m[0-9]", out, value = TRUE)), collapse = "\n"))
cat("=== output file ===\n"); writeLines(out)
# trend rows from the output tables: variable CV(log) SE(log) Pvalue CV(pct)
row <- function(v, k) {
  l <- grep(paste0("^\\s*", v, "\\s"), out, value = TRUE)[k]
  as.numeric(strsplit(trimws(l), "\\s+")[[1]][2:4])
}
got <- c(null = res$null[1], one = res$one[1], two = res$two[1],
         row("m1975x2015", 1), row("m1985x2000", 1), row("m2000x2015", 1))
tgt <- c(-478.35, -480.5, -483.33, 0.1300, 0.0845, 0.15228, 0.1814, 0.0782, 0.03867, -0.0938, 0.0855, 0.29454)
dig <- c(2, 1, 2, 4, 4, 5, 4, 4, 5, 4, 4, 5)
nm <- c("-2lnLik null", "-2lnLik one", "-2lnLik two",
        paste("m1975x2015", c("CV", "SE", "P")), paste("m1985x2000", c("CV", "SE", "P")),
        paste("m2000x2015", c("CV", "SE", "P")))
units <- abs(round(got, dig) - tgt) * 10^dig
ok <- !is.na(units) & units <= 1 + 1e-6
ecode <- c(res$null[3], res$one[3], res$two[3])
pass <- all(ok) && all(ecode %in% c(1, 2))
tab <- data.frame(value = nm, target = tgt, got = signif(got, 8), last_digit_units = round(units, 3), ok = ok)
cat("=== gate table (", prep, ") ===\n", sep = ""); print(tab, row.names = FALSE)
cat("ecode:", ecode, "\n")
s <- paste0(prep, ": ", if (pass) "PASS" else "FAIL", "; ecode ", paste(ecode, collapse = ","), "; ",
            paste(sprintf("%s=%s", nm, format(signif(got, 8))), collapse = "; "))
cat(sprintf("::notice title=QWTREND gate %s::%s\n", prep, s))
}
tryCatch(main(), error = function(e) {
  cat(sprintf("::error title=QWTREND gate %s::%s\n", prep, gsub("\n", " | ", conditionMessage(e))))
  quit(status = 1)
})
