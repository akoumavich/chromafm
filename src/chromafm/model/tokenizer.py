"""Continuous-physics feature tokenization for alignment-free LC-MS1 foundation modeling.

Each sample is represented as an unordered set of M consensus feature tokens carrying:
  - Exact m/z + Kendrick Mass Defect (multi-scale Fourier encoding)
  - Within-run rank-normalized RT / anchor Retention Index
  - Isotope & adduct micro-signature
  - Compact 32-pt local EIC shape patch + DQS
  - Within-study normalized abundance
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SampleFeatureTokens:
    """Continuous-physics token representation of one LC-MS1 run."""

    run_id: str
    study_id: str
    mz: np.ndarray  # shape: (M,)
    relative_rt: np.ndarray  # shape: (M,) in [0, 1]
    normalized_abundance: np.ndarray  # shape: (M,)
    dqs_score: np.ndarray  # shape: (M,)
    eic_patches: np.ndarray | None = None  # shape: (M, 32)
    isotope_features: np.ndarray | None = None  # shape: (M, K_iso)
    paired_ms2_embeddings: np.ndarray | None = None  # shape: (M, D_dreams), training-only
    modality_ids: dict[str, int] | None = None
