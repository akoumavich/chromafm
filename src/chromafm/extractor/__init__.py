"""Phase 1: Automatic, parameter-free, non-Gaussian consensus LC-MS1 feature extractor."""

from chromafm.extractor.consensus import (
    ConsensusFeature,
    ConsensusResult,
    compute_asymmetry_factor,
    extract_features_from_tensor,
    project_unimodal_nonnegative,
)
from chromafm.extractor.diagnostics import (
    AuditEICOverlay,
    build_feature_dataframe,
    export_feature_outputs,
    export_html_audit,
)
from chromafm.extractor.grouping import (
    PseudospectrumGroup,
    group_degenerate_features,
    link_paired_ms2,
)
from chromafm.extractor.io import (
    MS1Run,
    MS2Spectrum,
    infer_injection_role,
    load_study,
    read_mzml,
    write_mzml,
)
from chromafm.extractor.massgrid import (
    CohortEICTensor,
    MassGridRow,
    RTWarp,
    RunMassTrack,
    build_aligned_rt_grid,
    build_mass_grid,
    extract_run_mass_tracks,
    fit_cohort_rt_warps,
    iter_cohort_tensors,
    materialize_cohort_tensor,
)
from chromafm.extractor.metrology import StudyMetrology, estimate_study_metrology
from chromafm.extractor.pipeline import StudyExtraction, extract_directory, extract_study

__all__ = [
    "AuditEICOverlay",
    "CohortEICTensor",
    "ConsensusFeature",
    "ConsensusResult",
    "MS1Run",
    "MS2Spectrum",
    "MassGridRow",
    "PseudospectrumGroup",
    "RTWarp",
    "RunMassTrack",
    "StudyExtraction",
    "StudyMetrology",
    "build_aligned_rt_grid",
    "build_feature_dataframe",
    "build_mass_grid",
    "compute_asymmetry_factor",
    "estimate_study_metrology",
    "export_feature_outputs",
    "export_html_audit",
    "extract_directory",
    "extract_features_from_tensor",
    "extract_run_mass_tracks",
    "extract_study",
    "fit_cohort_rt_warps",
    "group_degenerate_features",
    "infer_injection_role",
    "iter_cohort_tensors",
    "link_paired_ms2",
    "load_study",
    "materialize_cohort_tensor",
    "project_unimodal_nonnegative",
    "read_mzml",
    "write_mzml",
]
