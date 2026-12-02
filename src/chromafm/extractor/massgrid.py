"""Cohort-first 2D EIC tensor construction (m/z-first MassGrid + nonlinear RT warping)."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class CohortEICTensor:
    """Aligned 2D EIC tensor X in R^(N_samples x T_aligned) for a single m/z mass track."""

    track_id: int
    consensus_mz: float
    aligned_rt_sec: np.ndarray  # shape: (T,)
    normalized_time_u: np.ndarray  # shape: (T,), dimensionless u = t / FWHM_0
    intensities: np.ndarray  # shape: (N, T)
    mz_residuals_ppm: np.ndarray  # shape: (N, T)
