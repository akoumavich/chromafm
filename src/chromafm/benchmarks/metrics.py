"""Objective quantitative metrics for evaluating LC-MS1 feature extractors.

Core evaluation axes:
  1. Pooled-QC technical reproducibility (RSD / CV without post-hoc normalization).
  2. Dilution series linearity (R^2 across known concentration ladders).
  3. Integration-boundary consistency across replicates.
"""

from __future__ import annotations

import numpy as np


def compute_pooled_qc_rsd(qc_matrix: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Compute per-feature Relative Standard Deviation (RSD = std / mean) across pooled QCs.

    Args:
        qc_matrix: Array of shape (N_qc_runs, N_features) with integrated peak areas.
    Returns:
        1D array of shape (N_features,) containing RSD values (NaN where mean <= eps).
    """
    qc = np.asarray(qc_matrix, dtype=np.float64)
    if qc.ndim != 2 or qc.shape[0] < 2:
        raise ValueError("qc_matrix must be 2D with at least 2 QC replicates.")
    means = np.nanmean(qc, axis=0)
    stds = np.nanstd(qc, axis=0, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        rsd = np.where(means > eps, stds / means, np.nan)
    return rsd


def compute_dilution_linearity(
    areas: np.ndarray,
    dilution_factors: np.ndarray,
) -> np.ndarray:
    """Compute per-feature Pearson R^2 between integrated areas and known dilution factors.

    Args:
        areas: Array of shape (N_dilutions, N_features).
        dilution_factors: 1D array of shape (N_dilutions,), e.g. [1.0, 0.5, 0.25, 0.125].
    Returns:
        1D array of shape (N_features,) with R^2 in [0, 1] (NaN for constant/missing features).
    """
    y = np.asarray(areas, dtype=np.float64)
    x = np.asarray(dilution_factors, dtype=np.float64)
    if y.ndim != 2 or y.shape[0] != x.shape[0] or x.shape[0] < 3:
        raise ValueError("areas must be (N, F) matching dilution_factors of length >= 3.")

    x_centered = x - np.mean(x)
    x_norm = np.sqrt(np.sum(x_centered**2))
    if x_norm == 0.0:
        raise ValueError("dilution_factors must have non-zero variance.")

    r2 = np.full(y.shape[1], np.nan, dtype=np.float64)
    for j in range(y.shape[1]):
        col = y[:, j]
        valid = np.isfinite(col)
        if np.sum(valid) < 3:
            continue
        xv = x[valid] - np.mean(x[valid])
        yv = col[valid] - np.mean(col[valid])
        denom = np.sqrt(np.sum(xv**2) * np.sum(yv**2))
        if denom > 0.0:
            r = np.sum(xv * yv) / denom
            r2[j] = float(r**2) if r >= 0.0 else 0.0
    return r2
