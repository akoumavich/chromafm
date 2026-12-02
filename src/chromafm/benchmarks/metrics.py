"""Objective quantitative metrics for evaluating LC-MS1 feature extractors.

Core evaluation axes:
  1. Pooled-QC technical reproducibility (RSD / CV without post-hoc normalization).
  2. Dilution series linearity (R^2 and relative slope accuracy across known concentration ladders).
  3. Integration-boundary consistency across replicates.
  4. Ground-truth standard recovery (F1 and quantitative correlation on asymmetric & co-eluting peaks).
"""

from __future__ import annotations

from dataclasses import dataclass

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


def compute_dilution_slope_accuracy(
    areas: np.ndarray,
    dilution_factors: np.ndarray,
) -> np.ndarray:
    """Compute normalized OLS slope ratio (ideal = 1.0 when area scales proportionally to dilution).

    Normalizes each feature by its highest-concentration dilution point and fits y_norm = slope * x_norm.
    """
    y = np.asarray(areas, dtype=np.float64)
    x = np.asarray(dilution_factors, dtype=np.float64)
    if y.ndim != 2 or y.shape[0] != x.shape[0] or x.shape[0] < 3:
        raise ValueError("areas must be (N, F) matching dilution_factors of length >= 3.")

    max_idx = int(np.argmax(x))
    x_norm = x / max(float(x[max_idx]), 1e-12)
    slopes = np.full(y.shape[1], np.nan, dtype=np.float64)
    for j in range(y.shape[1]):
        ref = float(y[max_idx, j])
        if not np.isfinite(ref) or ref <= 1e-12:
            continue
        y_norm = y[:, j] / ref
        valid = np.isfinite(y_norm)
        if int(np.sum(valid)) < 3:
            continue
        xv = x_norm[valid]
        yv = y_norm[valid]
        denom = float(np.sum(xv * xv))
        if denom > 0.0:
            slopes[j] = float(np.sum(xv * yv) / denom)
    return slopes


def compute_boundary_consistency(
    rt_starts: np.ndarray,
    rt_ends: np.ndarray,
    rt_apices: np.ndarray,
) -> dict[str, float]:
    """Measure integration-boundary consistency across replicates for a feature matrix (N_rep, N_feat).

    Computes median std of (rt_start - rt_apex) and (rt_end - rt_apex) in seconds (0.0 = exact consensus).
    """
    left_offsets = np.asarray(rt_starts, dtype=np.float64) - np.asarray(rt_apices, dtype=np.float64)
    right_offsets = np.asarray(rt_ends, dtype=np.float64) - np.asarray(rt_apices, dtype=np.float64)
    left_std = np.nanstd(left_offsets, axis=0, ddof=1)
    right_std = np.nanstd(right_offsets, axis=0, ddof=1)
    return {
        "median_left_offset_std_sec": float(np.nanmedian(left_std)),
        "median_right_offset_std_sec": float(np.nanmedian(right_std)),
        "median_width_std_sec": float(np.nanmedian(np.nanstd(rt_ends - rt_starts, axis=0, ddof=1))),
    }


@dataclass(frozen=True)
class RecoveryReport:
    """Quantitative recovery report against known ground-truth standards."""

    n_truth: int
    n_extracted: int
    n_matched: int
    precision: float
    recall: float
    f1: float
    median_area_corr: float
    median_relative_area_error: float


def evaluate_feature_recovery(
    truth_mz: np.ndarray,
    truth_rt: np.ndarray,
    truth_areas: np.ndarray,  # shape (N_samples, F_truth)
    pred_mz: np.ndarray,
    pred_rt: np.ndarray,
    pred_areas: np.ndarray,  # shape (N_samples, F_pred)
    *,
    mz_tol_ppm: float = 15.0,
    rt_tol_sec: float = 8.0,
) -> RecoveryReport:
    """Match extracted consensus features 1-to-1 against ground-truth standards and score accuracy."""
    n_t = int(truth_mz.size)
    n_p = int(pred_mz.size)
    if n_t == 0 or n_p == 0:
        return RecoveryReport(n_t, n_p, 0, 0.0, 0.0, 0.0, 0.0, 1.0)

    # Greedy closest bipartite match within (mz_tol_ppm, rt_tol_sec).
    candidates: list[tuple[float, int, int]] = []
    for ti in range(n_t):
        for pi in range(n_p):
            ppm = abs(float(pred_mz[pi] - truth_mz[ti])) / max(float(truth_mz[ti]), 1.0) * 1e6
            drt = abs(float(pred_rt[pi] - truth_rt[ti]))
            if ppm <= mz_tol_ppm and drt <= rt_tol_sec:
                dist = np.hypot(ppm / mz_tol_ppm, drt / rt_tol_sec)
                candidates.append((float(dist), ti, pi))

    candidates.sort(key=lambda x: x[0])
    used_t: set[int] = set()
    used_p: set[int] = set()
    corrs: list[float] = []
    rel_errs: list[float] = []

    for _, ti, pi in candidates:
        if ti in used_t or pi in used_p:
            continue
        used_t.add(ti)
        used_p.add(pi)

        ta = truth_areas[:, ti].astype(np.float64)
        pa = pred_areas[:, pi].astype(np.float64)
        if ta.size >= 3 and np.std(ta) > 1e-9 and np.std(pa) > 1e-9:
            r = float(np.corrcoef(ta, pa)[0, 1])
            corrs.append(r if np.isfinite(r) else 0.0)
        pos = ta > 1e-6
        if np.any(pos):
            rel_errs.append(float(np.median(np.abs(pa[pos] - ta[pos]) / ta[pos])))

    n_match = len(used_t)
    prec = n_match / max(n_p, 1)
    rec = n_match / max(n_t, 1)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return RecoveryReport(
        n_truth=n_t,
        n_extracted=n_p,
        n_matched=n_match,
        precision=float(prec),
        recall=float(rec),
        f1=float(f1),
        median_area_corr=float(np.median(corrs)) if corrs else 0.0,
        median_relative_area_error=float(np.median(rel_errs)) if rel_errs else 1.0,
    )
