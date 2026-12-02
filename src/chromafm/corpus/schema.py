"""Typed metadata schemas for global public LC-HRMS corpus curation."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, Field


class InjectionRole(StrEnum):
    """Role of an individual LC-MS injection inside a study."""

    BIOLOGICAL = "biological"
    POOLED_QC = "pooled_qc"
    TECHNICAL_REPLICATE = "technical_replicate"
    BLANK = "blank"
    DILUTION_QC = "dilution_qc"
    REFERENCE_STANDARD = "reference_standard"  # e.g., NIST SRM 1950
    UNKNOWN = "unknown"


class ModalityTag(BaseModel):
    """Acquisition & chromatography conditioning metadata for a run."""

    instrument_model: str = "unknown"
    mass_analyzer: str = "unknown"  # orbitrap | qtof | timstof | fticr
    polarity: str = "unknown"  # positive | negative
    chromatography: str = "unknown"  # rp_c18 | hilic | lipidomics | unknown
    has_dda_ms2: bool = False
    has_dia_ms2: bool = False


class RunMetadata(BaseModel):
    """Harmonized per-run metadata combining mzML headers + repository ontologies."""

    run_id: str
    study_id: str
    repository: str  # metabolights | metabolomics_workbench | massive_gnps | norman
    filename: str
    biospecimen_id: str | None = Field(
        default=None,
        description="Shared biological specimen ID linking multi-method twins (e.g., RP-Pos & HILIC-Neg).",
    )
    role: InjectionRole = InjectionRole.UNKNOWN
    dilution_factor: float | None = None
    injection_timestamp: datetime | None = None
    injection_order: int | None = None
    modality: ModalityTag = Field(default_factory=ModalityTag)

    # Harmonized biological ontologies (Pan-ReDU / ISA-Tab / mwTab)
    ncbi_taxon: str | None = None
    uberon_tissue: str | None = None
    doid_disease: str | None = None
    biological_sex: str | None = None
    life_stage: str | None = None


class StudyCatalog(BaseModel):
    """Collection of harmonized runs belonging to a single public study."""

    study_id: str
    repository: str
    runs: list[RunMetadata] = Field(default_factory=list)
