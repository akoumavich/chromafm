"""Non-Gaussian consensus peak segmentation & shift-aware multi-sample integration.

Supports:
  - Scale-normalized cohort EIC segmentation (arbitrary asymmetric shapes).
  - Per-sample micro-shift consensus integration against shared profile h_k(t).
  - Local Shift-Invariant NMF / MCR-ALS deconvolution for overlapping/tailing peaks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np


@dataclass
class ConsensusFeature:
    """A single consensus LC-MS1 feature extracted jointly across a cohort."""

    feature_id: str
    consensus_mz: float
    apex_rt_sec: float
    rt_start_sec: float
    rt_end_sec: float
    dqs_score: float  # Data Quality Score in [0, 1]
    asymmetry_factor: float
    consensus_profile: np.ndarray  # shape: (P,), non-parametric h_k(t)
    sample_areas: np.ndarray  # shape: (N,)
    sample_micro_shifts_sec: np.ndarray  # shape: (N,), bounded delta_ik
    eic_patches: np.ndarray | None = None  # shape: (N, 32) compact patches for Phase 2
    paired_ms2_embedding: np.ndarray | None = None  # optional frozen DreaMS vector


@dataclass
class ConsensusResult:
    """Complete Phase 1 extraction output for a study."""

    study_id: str
    sample_ids: list[str]
    features: list[ConsensusFeature] = field(default_factory=list)
