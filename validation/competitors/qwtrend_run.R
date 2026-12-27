# C3 (QWTREND) in arenas A, B and D (COMPETITORS_PROTOCOL.md, 27 Dec 2026 amendments). Windows only: QWTREND's
# fitting program is a 32-bit Windows executable.
# Usage:
#   Rscript qwtrend_run.R check QWDIR                          prediction-formula check on the practice data
#   Rscript qwtrend_run.R run   QWDIR INDIR JOBS OUTDIR NPROC  the jobs in JOBS (a subset of INDIR/jobs.csv)
# QWDIR holds the unzipped QWTREND2018V4 files; INDIR is qwtrend_inputs.py's output.
# Output (run): OUTDIR/trend_rows.csv (one row per arena A/B dataset) and OUTDIR/cv_rows.csv (one row per held-out
# sample, or one error row per template).

MON <- "1992.75x2012.75"   # one monotonic trend over water years 1993-2012
TIMEOUT <- 600             # seconds per call of the fitting program (an error dialog would otherwise hang)

setup_worker <- function(qwdir, base) {
  wd <- file.path(base, paste0("w", Sys.getpid()))
  dir.create(wd, recursive = TRUE, showWarnings = FALSE)
  file.copy(list.files(qwdir, full.names = TRUE), wd, overwrite = TRUE)
  setwd(wd)
  suppressPackageStartupMessages({ library(truncnorm); library(survival); library(splines) })
  assign("QWModPath", "./", envir = globalenv())
  for (f in c("prepQWdataV4.txt", "runQWmodelV4.txt", "plotQWtrendV4.txt")) sys.source(f, envir = globalenv())
  # runQWmodel calls system() on the program and deletes its output files afterwards; keep copies, with a timeout
  assign("system", function(command, ...) {
    unlink(c("keep_mle.txt", "keep_tnd.txt"))
    st <- base::system(command, intern = FALSE, ignore.stdout = TRUE, ignore.stderr = TRUE, timeout = TIMEOUT)
    if (file.exists("datxyzmle.txt")) file.copy("datxyzmle.txt", "keep_mle.txt", overwrite = TRUE)
    if (file.exists("datxyztnd.txt")) file.copy("datxyztnd.txt", "keep_tnd.txt", overwrite = TRUE)
    invisible(st)
  }, envir = globalenv())
  grDevices::pdf(NULL)
  wd
}

# One fit. Returns -2lnLik, ecode, the first trend coefficient and its SE, and the five-day table (frv0, seas, tnd).
fit1 <- function(qwp, monxx, m) {
  for (attempt in 1:2) {                                   # a crash is retried once
    unlink(c("keep_mle.txt", "keep_tnd.txt", "qwpc.txt"))
    r <- tryCatch({
      invisible(capture.output(runQWmodel(qwp, "c", monxx = monxx, fullout = FALSE, modnum = m)))
      if (!file.exists("keep_mle.txt")) stop("the fitting program wrote no results")
      l1 <- scan("keep_mle.txt", nlines = 1, quiet = TRUE)
      cf <- if (is.null(monxx)) c(NA, NA) else c(scan("keep_mle.txt", nlines = 1, skip = 3, quiet = TRUE)[1],
                                                 scan("keep_mle.txt", nlines = 1, skip = 4, quiet = TRUE)[1])
      tnd <- read.table("keep_tnd.txt")
      tnd <- tnd[tnd[, 1] == 2, ]
      list(ll = l1[1], ecode = l1[3], coef = cf[1], se = cf[2],
           tab = data.frame(yr = tnd[, 2], season = tnd[, 3], logc = tnd[, 4], pred = tnd[, 5] + tnd[, 6] + tnd[, 7]))
    }, error = function(e) e)
    if (!inherits(r, "error")) return(r)
  }
  stop(conditionMessage(r))
}

prep <- function(QW, DD) {
  qwp <- NULL
  invisible(capture.output(qwp <- tryCatch(prepQWdata(QW, DD, 1991, 2012), error = function(e) NULL)))
  if (is.null(qwp) || !is.data.frame(qwp) || !("P_c" %in% names(qwp)))
    stop("prepQWdata: data not processed (the package's minimum data or flow requirements)")
  qwp
}

season <- function(date) {
  mo <- as.integer(substr(date, 6, 7)); da <- as.integer(substr(date, 9, 10))
  (mo - 1) * 6 + pmin(6, (da - 1) %/% 5 + 1)
}

read_in <- function(indir, sub, name) {
  read.csv(file.path(indir, sub, paste0(name, ".csv")), colClasses = c(date = "character", R_c = "character"))
}

job_ab <- function(indir, name, tid) {
  t0 <- Sys.time()
  out <- data.frame(name = name, tid = tid, modnum = NA, ll0 = NA, ll1 = NA, ecode0 = NA, ecode1 = NA, coef = NA,
                    se = NA, glr = NA, p = NA, p_wald = NA, seconds = NA, error = "")
  r <- tryCatch({
    QW <- read_in(indir, "ab", name)
    DD <- read.csv(file.path(indir, "flow", paste0(tid, ".csv")), colClasses = c(date = "character"))
    qwp <- prep(QW[, c("date", "P_c", "R_c")], DD)
    ok <- FALSE
    for (m in 3:1) {
      f0 <- fit1(qwp, NULL, m); f1 <- fit1(qwp, MON, m)
      if (f0$ecode %in% 1:2 && f1$ecode %in% 1:2) { ok <- TRUE; break }
    }
    if (!ok) stop(sprintf("no convergence with modnum 3, 2 or 1 (ecode %g, %g)", f0$ecode, f1$ecode))
    g <- f0$ll - f1$ll
    out[1, c("modnum", "ll0", "ll1", "ecode0", "ecode1", "coef", "se", "glr")] <-
      c(m, f0$ll, f1$ll, f0$ecode, f1$ecode, f1$coef, f1$se, g)
    out$p <- if (g > 0) pchisq(g, 1, lower.tail = FALSE) else 1
    out$p_wald <- 2 * pnorm(-abs(f1$coef / f1$se))
    out
  }, error = function(e) { out$error <- gsub("[\r\n,]", " ", conditionMessage(e)); out })
  r$seconds <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
  r
}

job_cv <- function(indir, tid) {
  t0 <- Sys.time()
  r <- tryCatch({
    S <- read_in(indir, "d", tid)
    DD <- read.csv(file.path(indir, "flow", paste0(tid, ".csv")), colClasses = c(date = "character"))
    res <- list()
    for (sc in c("fold_random", "fold_year")) for (k in 0:4) {
      tr <- S[S[[sc]] != k, c("date", "P_c", "R_c")]
      ho <- S[S[[sc]] == k, ]
      qwp <- prep(tr, DD)
      ok <- FALSE
      for (m in 3:1) { f1 <- fit1(qwp, MON, m); if (f1$ecode %in% 1:2) { ok <- TRUE; break } }
      if (!ok) stop(sprintf("%s fold %d: no convergence with modnum 3, 2 or 1", sc, k))
      key <- paste(as.integer(substr(ho$date, 1, 4)), season(ho$date))
      pred <- f1$tab$pred[match(key, paste(f1$tab$yr, f1$tab$season))]
      res[[length(res) + 1]] <- data.frame(tid = tid, scheme = sc, fold = k, date = ho$date, yhat_log10 = pred,
                                           modnum = m, ecode = f1$ecode, error = "")
    }
    do.call(rbind, res)
  }, error = function(e) data.frame(tid = tid, scheme = NA, fold = NA, date = NA, yhat_log10 = NA, modnum = NA,
                                    ecode = NA, error = gsub("[\r\n,]", " ", conditionMessage(e))))
  r$seconds <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
  r
}

a <- commandArgs(trailingOnly = TRUE)
if (a[1] == "check") {
  setup_worker(normalizePath(a[2]), file.path(tempdir(), "check"))
  load("QWTrendV4_practice.RData")
  # total phosphorus: the practice series with no censored values (protocol amendment, 27 Dec 2026)
  qwp <- prepQWdata(RRFargo_Prac_QWdata, RRFargo_Prac_DDdata, 1970, 2017)
  names(qwp)[names(qwp) == "P_PTot"] <- "P_c"; names(qwp)[names(qwp) == "R_PTot"] <- "R_c"
  qwp <- qwp[, c("yr", "mo", "da", names(qwp)[4], "P_c", "R_c")]
  f <- fit1(qwp, NULL, 3)
  obs <- !is.na(qwp$P_c) & substring(qwp$R_c, nchar(qwp$R_c)) == "="
  key <- paste(qwp$yr, (qwp$mo - 1) * 6 + pmin(6, (qwp$da - 1) %/% 5 + 1))
  pred <- f$tab$pred[match(key, paste(f$tab$yr, f$tab$season))]
  res <- log10(qwp$P_c[obs]) - pred[obs]
  ok <- abs(mean(res)) <= 0.05
  msg <- sprintf("%s: -2lnLik %.2f ecode %g; n %d; mean(observed - fitted) %.4f, SD %.4f, cor %.3f, unmatched %d",
                 if (ok) "PASS" else "FAIL", f$ll, f$ecode, sum(obs), mean(res), sd(res),
                 cor(log10(qwp$P_c[obs]), pred[obs]), sum(is.na(pred[obs])))
  cat(sprintf("::notice title=QWTREND prediction check::%s\n", msg))
  if (!ok) quit(status = 1)
} else if (a[1] == "run") {
  qwdir <- normalizePath(a[2]); indir <- normalizePath(a[3]); outdir <- a[5]; np <- as.integer(a[6])
  J <- read.csv(a[4], colClasses = "character")
  dir.create(outdir, showWarnings = FALSE, recursive = TRUE)
  library(parallel)
  cl <- makeCluster(np)
  base <- file.path(tempdir(), "qw")
  clusterExport(cl, c("setup_worker", "fit1", "prep", "season", "read_in", "job_ab", "job_cv", "MON", "TIMEOUT"))
  invisible(clusterCall(cl, setup_worker, qwdir, base))
  run_one <- function(i) if (J$kind[i] == "ab") job_ab(indir, J$name[i], J$tid[i]) else job_cv(indir, J$tid[i])
  clusterExport(cl, c("J", "indir", "run_one"), envir = environment())
  R <- parLapplyLB(cl, seq_len(nrow(J)), run_one)
  stopCluster(cl)
  ab <- R[J$kind == "ab"]; cv <- R[J$kind == "cv"]
  if (length(ab)) write.csv(do.call(rbind, ab), file.path(outdir, "trend_rows.csv"), row.names = FALSE)
  if (length(cv)) write.csv(do.call(rbind, cv), file.path(outdir, "cv_rows.csv"), row.names = FALSE)
  ne <- sum(sapply(R, function(x) any(x$error != "")))
  cat(sprintf("::notice title=QWTREND shard %s::%d jobs, %d with an error, median %.0f s per job\n", basename(outdir),
              nrow(J), ne, median(sapply(R, function(x) x$seconds[1]))))
}
