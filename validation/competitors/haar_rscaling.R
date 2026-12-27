# E5-RS: the Haar structure function as implemented by Hebert, Rehfeld and Laepple (2021), RScaling v1.0.0
# (Zenodo, doi:10.5281/zenodo.5037581), called as in the paper's demo/ComputeHResults.R. The package code is sourced
# unchanged from the downloaded archive (protocol amendment of 27 December 2026).
#   Rscript haar_rscaling.R RSCALING_R_DIR SERIES.csv OUT.csv [NPROC]      (resumable: OUT.csv.parts/)
# SERIES.csv: key, t, y (from beta_estimators.py dump). OUT.csv: key, n, E5RS, error.
args <- commandArgs(TRUE)
rdir <- args[1]; fin <- args[2]; fout <- args[3]
nproc <- if (length(args) > 3) as.integer(args[4]) else 2L
suppressMessages(library(zoo))
for (f in c("Haar.R", "Fit.R", "Fit.haar.R")) source(file.path(rdir, f))
D <- read.csv(fin)
S <- split(D[, c("t", "y")], factor(D$key, levels = unique(D$key)))
one <- function(k) {
  s <- S[[k]]
  o <- order(s$t)
  z <- zoo::zoo(s$y[o], s$t[o])
  r <- tryCatch({
    h <- Haar(z, scales = c(0.5, 1))
    dt <- mean(diff(zoo::index(z)))
    span <- max(zoo::index(z)) - min(zoo::index(z))
    f <- Fit(h, fit = "glm", scales = c(2 * dt, span / 3))
    list(b = unname(f$Beta), e = "")
  }, error = function(e) list(b = NA_real_, e = substr(conditionMessage(e), 1, 200)),
     warning = function(w) list(b = NA_real_, e = paste("warning:", substr(conditionMessage(w), 1, 190))))
  data.frame(key = k, n = nrow(s), E5RS = r$b, error = r$e)
}
# in chunks of 40 series, each saved as it finishes, so an interrupted run resumes where it stopped
keys <- names(S)
chunks <- split(keys, ceiling(seq_along(keys) / 40))
pdir <- paste0(fout, ".parts"); dir.create(pdir, showWarnings = FALSE)
for (i in seq_along(chunks)) {
  pf <- file.path(pdir, sprintf("%05d.csv", i))
  if (file.exists(pf)) next
  r <- parallel::mclapply(chunks[[i]], one, mc.cores = nproc)
  write.csv(do.call(rbind, r), paste0(pf, ".tmp"), row.names = FALSE)
  file.rename(paste0(pf, ".tmp"), pf)
}
res <- do.call(rbind, lapply(file.path(pdir, sprintf("%05d.csv", seq_along(chunks))), read.csv,
                             stringsAsFactors = FALSE, na.strings = "NA"))
res$error[is.na(res$error)] <- ""
write.csv(res, fout, row.names = FALSE)
cat("done", nrow(res), "\n")
