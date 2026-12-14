"""ChromaFM-Peak: Physics-grounded Self-Supervised EIC Encoder for Phase 1 peak detection & deconvolution.

Keeps exact physics MassGrid + PCHIP RT warping (preserving 1 ppm mass accuracy and 1,000x
lossless compression) and exact physics trapezoidal/NNLS area integration inside predicted
boundaries, while replacing hand-crafted DQS and K=2 MCR-ALS heuristics with a compact
(~1.1M param) 1D multi-scale Conv + Transformer encoder pretrained via Masked EIC &
Half-Cohort Noise2Noise SSL on unlabeled LC-HRMS cohorts.
"""

from chromafm.peak_ssl.features import (
    EIC_N_CHANNELS,
    EIC_WINDOW_LEN,
    METROLOGY_DIM,
    CohortEICWindow,
    SyntheticEICBatch,
    TrackSlidingPack,
    build_cohort_eic_window,
    build_track_sliding_pack,
    extract_candidate_windows_from_tensor,
    generate_synthetic_eic_samples,
)
from chromafm.peak_ssl.gat import (
    NODE_FEAT_DIM,
    CohortGATOutput,
    CohortMassGATConfig,
    CohortMassGATNet,
    build_gat_node_features,
    cohort_gat_loss,
    compute_component_ids,
    generate_synthetic_cohort_graphs,
    refine_and_annotate_cohort_peaks,
)
from chromafm.peak_ssl.model import (
    ChromaFMPeakConfig,
    ChromaFMPeakNet,
    DecodedPeak,
    ExtractedPeakRecord,
    decode_and_integrate_peaks,
    extract_peaks_from_cohort_tensors,
    peak_finetune_loss,
    peak_ssl_loss,
)

__all__ = [
    "EIC_N_CHANNELS",
    "EIC_WINDOW_LEN",
    "METROLOGY_DIM",
    "NODE_FEAT_DIM",
    "CohortEICWindow",
    "SyntheticEICBatch",
    "TrackSlidingPack",
    "build_cohort_eic_window",
    "build_track_sliding_pack",
    "extract_candidate_windows_from_tensor",
    "generate_synthetic_eic_samples",
    "CohortGATOutput",
    "CohortMassGATConfig",
    "CohortMassGATNet",
    "build_gat_node_features",
    "cohort_gat_loss",
    "compute_component_ids",
    "generate_synthetic_cohort_graphs",
    "refine_and_annotate_cohort_peaks",
    "ChromaFMPeakConfig",
    "ChromaFMPeakNet",
    "DecodedPeak",
    "ExtractedPeakRecord",
    "decode_and_integrate_peaks",
    "extract_peaks_from_cohort_tensors",
    "peak_finetune_loss",
    "peak_ssl_loss",
]
