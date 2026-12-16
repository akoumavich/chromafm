#!/usr/bin/env Rscript
# Standardized headless Bioconductor XCMS (centWave + obiwarp + peakDensity + fillChromPeaks)
# baseline for apples-to-apples Phase 1 feature-detection benchmarking.
#
# Usage:
#   Rscript scripts/run_xcms_baseline.R <input_mzml_dir> <output_csv> [orbitrap|qtof] [workers]

suppressPackageStartupMessages({
  library(xcms)
  library(MSnbase)
  library(BiocParallel)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2) {
  stop("Usage: Rscript run_xcms_baseline.R <input_mzml_dir> <output_csv> [orbitrap|qtof] [workers]")
}

input_dir  <- args[1]
output_csv <- args[2]
analyzer   <- if (length(args) >= 3) tolower(args[3]) else "orbitrap"
workers    <- if (length(args) >= 4) as.integer(args[4]) else 4L
if (is.na(workers) || workers < 1L) workers <- 1L

cat(sprintf("[xcms] version=%s | analyzer=%s | workers=%d\n",
            as.character(packageVersion("xcms")), analyzer, workers))

mzml_files <- sort(list.files(
  input_dir,
  pattern = "\\.(mzML|mzml|mzML\\.gz|mzXML|mzxml)$",
  full.names = TRUE
))
if (length(mzml_files) == 0) {
  stop(sprintf("No mzML/mzXML files found in %s", input_dir))
}

# Configure BiocParallel safely: SnowParam avoids Linux fork()/mzR C++ mutex deadlocks!
if (workers <= 1L || .Platform$OS.type == "windows") {
  register(SerialParam())
} else {
  register(SnowParam(workers = workers, progressbar = FALSE))
}

sample_names <- sub("\\.(mzML|mzml|mzXML|mzxml)(\\.gz)?$", "", basename(mzml_files))
pd <- data.frame(
  sample_name = sample_names,
  sample_group = rep("cohort", length(mzml_files)),
  stringsAsFactors = FALSE
)

cat(sprintf("[xcms] Reading %d mzML files...\n", length(mzml_files))); flush.console()
raw_data <- readMSData(files = mzml_files, pdata = new("NAnnotatedDataFrame", pd),
                       mode = "onDisk", msLevel. = 1L)

# Standard published literature default parameters for Orbitrap vs Q-TOF (zero per-dataset tuning)
if (grepl("tof|qtof", analyzer)) {
  cwp <- CentWaveParam(
    ppm = 20,
    peakwidth = c(3, 35),
    snthresh = 6,
    prefilter = c(3, 100),
    mzdiff = 0.005,
    noise = 0
  )
  bin_size <- 0.015
} else {
  cwp <- CentWaveParam(
    ppm = 10,
    peakwidth = c(2, 30),
    snthresh = 6,
    prefilter = c(3, 100),
    mzdiff = 0.002,
    noise = 0
  )
  bin_size <- 0.005
}

cat("[xcms] Running findChromPeaks (centWave)...\n"); flush.console()
xdata <- findChromPeaks(raw_data, param = cwp)

# RT alignment via obiwarp (with clean fallback if cohort has <3 runs or obiwarp fails)
if (length(mzml_files) >= 3L) {
  cat("[xcms] Running adjustRtime (obiwarp)...\n"); flush.console()
  xdata <- tryCatch(
    adjustRtime(xdata, param = ObiwarpParam(binSize = 0.6)),
    error = function(e) {
      cat(sprintf("[xcms] obiwarp warning (%s); proceeding without RT warp.\n", conditionMessage(e)))
      xdata
    }
  )
}

# Correspondence (PeakDensity) + gap-filling (ChromPeakAreaParam)
cat("[xcms] Running groupChromPeaks + fillChromPeaks...\n"); flush.console()
pdp <- PeakDensityParam(
  sampleGroups = pd$sample_group,
  minFraction = 0.1,
  minSamples = 1,
  bw = 5,
  binSize = bin_size
)
xdata <- groupChromPeaks(xdata, param = pdp)

xdata <- tryCatch(
  fillChromPeaks(xdata, param = ChromPeakAreaParam()),
  error = function(e) {
    cat(sprintf("[xcms] fillChromPeaks warning (%s); exporting unfilled table.\n", conditionMessage(e)))
    xdata
  }
)

fdef <- featureDefinitions(xdata)
fval <- featureValues(xdata, value = "into", method = "maxint")
fval[is.na(fval)] <- 0

if (nrow(fdef) == 0) {
  out_df <- data.frame(mz = numeric(0), rt_sec = numeric(0))
} else {
  out_df <- data.frame(
    mz = as.numeric(fdef$mzmed),
    rt_sec = as.numeric(fdef$rtmed),
    as.data.frame(fval, check.names = FALSE),
    check.names = FALSE
  )
  colnames(out_df)[3:ncol(out_df)] <- sample_names
}

dir.create(dirname(output_csv), recursive = TRUE, showWarnings = FALSE)
write.csv(out_df, file = output_csv, row.names = FALSE)
cat(sprintf("[xcms] Done: %d features x %d samples -> %s\n", nrow(out_df), length(sample_names), output_csv))
