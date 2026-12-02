"""Typed 4-layer metadata schemas for global public LC-HRMS corpus curation."""

from __future__ import annotations

import json
from datetime import datetime
from enum import StrEnum

import pandas as pd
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
    mass_analyzer: str = "unknown"  # orbitrap | qtof | timstof | fticr | unknown
    polarity: str = "unknown"  # positive | negative | unknown
    chromatography: str = "unknown"  # rp_c18 | hilic | lipidomics | unknown
    has_dda_ms2: bool = False
    has_dia_ms2: bool = False


class RunMetadata(BaseModel):
    """Harmonized 4-layer per-run metadata combining mzML headers + repository ontologies."""

    run_id: str
    study_id: str
    repository: str  # metabolights | metabolomics_workbench | massive_gnps | norman
    filename: str
    assay_id: str = Field(
        default="default",
        description="Single-method assay partition (unique polarity + chromatography) within study_id.",
    )
    download_url: str | None = None
    file_size_mb: float | None = None
    was_profile: bool = False
    biospecimen_id: str | None = Field(
        default=None,
        description="Shared biological specimen ID linking multi-method twins (e.g., RP-Pos & HILIC-Neg).",
    )
    batch_id: str | None = None
    role: InjectionRole = InjectionRole.UNKNOWN
    dilution_factor: float | None = None
    injection_timestamp: datetime | None = None
    injection_order: int | None = None
    n_ms1_scans: int | None = None
    n_ms2_scans: int | None = None
    modality: ModalityTag = Field(default_factory=ModalityTag)

    # Harmonized biological ontologies & within-study phenotypes (Pan-ReDU / ISA-Tab / mwTab)
    ncbi_taxon: str | None = None
    uberon_tissue: str | None = None
    doid_disease: str | None = None
    biological_sex: str | None = None
    life_stage: str | None = None
    phenotype_label: str | None = None
    factors: dict[str, str] = Field(default_factory=dict)


class StudyCatalog(BaseModel):
    """Collection of harmonized runs belonging to a single public study."""

    study_id: str
    repository: str
    title: str | None = None
    runs: list[RunMetadata] = Field(default_factory=list)


def infer_chromatography(text: str) -> str:
    """Normalize free-text chromatography/column descriptions into canonical tags."""
    low = text.lower()
    if any(k in low for k in ("hilic", "amide", "zwitterionic", "zic-", "behamide", "amino", "polar")):
        return "hilic"
    if any(k in low for k in ("lipid", "c30", "csh c18", "lipidomics")):
        return "lipidomics"
    if any(k in low for k in ("c18", "c8", "rp", "reversed", "reverse phase", "hss t3", "beh c18", "octadecyl", "phenyl")):
        return "rp_c18"
    return "unknown"


def infer_polarity(text: str) -> str:
    """Normalize free-text scan polarity descriptions into positive | negative | unknown."""
    low = text.lower()
    has_pos = any(k in low for k in ("positive", "pos", "esi+", "+esi", "_p.", "_p_"))
    has_neg = any(k in low for k in ("negative", "neg", "esi-", "-esi", "_n.", "_n_"))
    if has_pos and not has_neg:
        return "positive"
    if has_neg and not has_pos:
        return "negative"
    return "unknown"


def runs_to_dataframe(runs: list[RunMetadata]) -> pd.DataFrame:
    """Serialize a list of RunMetadata records into a flat Parquet-friendly DataFrame."""
    rows: list[dict[str, object]] = []
    for r in runs:
        rows.append(
            {
                "run_id": r.run_id,
                "study_id": r.study_id,
                "assay_id": r.assay_id,
                "repository": r.repository,
                "filename": r.filename,
                "download_url": r.download_url,
                "file_size_mb": r.file_size_mb,
                "was_profile": r.was_profile,
                "biospecimen_id": r.biospecimen_id,
                "batch_id": r.batch_id,
                "role": r.role.value,
                "dilution_factor": r.dilution_factor,
                "injection_timestamp": r.injection_timestamp.isoformat() if r.injection_timestamp else None,
                "injection_order": r.injection_order,
                "n_ms1_scans": r.n_ms1_scans,
                "n_ms2_scans": r.n_ms2_scans,
                "instrument_model": r.modality.instrument_model,
                "mass_analyzer": r.modality.mass_analyzer,
                "polarity": r.modality.polarity,
                "chromatography": r.modality.chromatography,
                "has_dda_ms2": r.modality.has_dda_ms2,
                "has_dia_ms2": r.modality.has_dia_ms2,
                "ncbi_taxon": r.ncbi_taxon,
                "uberon_tissue": r.uberon_tissue,
                "doid_disease": r.doid_disease,
                "biological_sex": r.biological_sex,
                "life_stage": r.life_stage,
                "phenotype_label": r.phenotype_label,
                "factors_json": json.dumps(r.factors, sort_keys=True) if r.factors else "{}",
            }
        )
    return pd.DataFrame(rows)


def _opt_str(rec: dict[str, object], key: str) -> str | None:
    v = rec.get(key)
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return None
    return str(v)


def _opt_float(rec: dict[str, object], key: str) -> float | None:
    v = rec.get(key)
    if v is None or pd.isna(v):
        return None
    return float(v)  # type: ignore[arg-type]


def _opt_int(rec: dict[str, object], key: str) -> int | None:
    v = rec.get(key)
    if v is None or pd.isna(v):
        return None
    return int(v)  # type: ignore[arg-type]


def dataframe_to_runs(df: pd.DataFrame) -> list[RunMetadata]:
    """Deserialize a flat Parquet DataFrame back into typed RunMetadata records."""
    runs: list[RunMetadata] = []
    if df.empty:
        return runs
    for rec in df.to_dict(orient="records"):
        ts_raw = rec.get("injection_timestamp")
        ts = None
        if isinstance(ts_raw, str) and ts_raw:
            try:
                ts = datetime.fromisoformat(ts_raw)
            except ValueError:
                ts = None
        fac_raw = rec.get("factors_json")
        factors = json.loads(fac_raw) if isinstance(fac_raw, str) and fac_raw else {}

        runs.append(
            RunMetadata(
                run_id=str(rec["run_id"]),
                study_id=str(rec["study_id"]),
                assay_id=str(rec.get("assay_id") or "default"),
                repository=str(rec["repository"]),
                filename=str(rec["filename"]),
                download_url=_opt_str(rec, "download_url"),
                file_size_mb=_opt_float(rec, "file_size_mb"),
                was_profile=bool(rec.get("was_profile", False)),
                biospecimen_id=_opt_str(rec, "biospecimen_id"),
                batch_id=_opt_str(rec, "batch_id"),
                role=InjectionRole(str(rec.get("role") or "unknown")),
                dilution_factor=_opt_float(rec, "dilution_factor"),
                injection_timestamp=ts,
                injection_order=_opt_int(rec, "injection_order"),
                n_ms1_scans=_opt_int(rec, "n_ms1_scans"),
                n_ms2_scans=_opt_int(rec, "n_ms2_scans"),
                modality=ModalityTag(
                    instrument_model=str(rec.get("instrument_model") or "unknown"),
                    mass_analyzer=str(rec.get("mass_analyzer") or "unknown"),
                    polarity=str(rec.get("polarity") or "unknown"),
                    chromatography=str(rec.get("chromatography") or "unknown"),
                    has_dda_ms2=bool(rec.get("has_dda_ms2", False)),
                    has_dia_ms2=bool(rec.get("has_dia_ms2", False)),
                ),
                ncbi_taxon=_opt_str(rec, "ncbi_taxon"),
                uberon_tissue=_opt_str(rec, "uberon_tissue"),
                doid_disease=_opt_str(rec, "doid_disease"),
                biological_sex=_opt_str(rec, "biological_sex"),
                life_stage=_opt_str(rec, "life_stage"),
                phenotype_label=_opt_str(rec, "phenotype_label"),
                factors=factors,
            )
        )
    return runs


def summarize_study_assays(runs: list[RunMetadata]) -> pd.DataFrame:
    """Aggregate run-level metadata into a study-assay extraction catalog (1 row per study_id + assay_id)."""
    if not runs:
        return pd.DataFrame()

    # Count biospecimens appearing in >= 2 distinct assays within the same study (multi-method twins!).
    study_specimen_assays: dict[tuple[str, str], set[str]] = {}
    for r in runs:
        if r.biospecimen_id and r.role == InjectionRole.BIOLOGICAL:
            study_specimen_assays.setdefault((r.study_id, r.biospecimen_id), set()).add(r.assay_id)

    grouped: dict[tuple[str, str], list[RunMetadata]] = {}
    for r in runs:
        grouped.setdefault((r.study_id, r.assay_id), []).append(r)

    rows: list[dict[str, object]] = []
    for (study_id, assay_id), grp in sorted(grouped.items()):
        roles = [r.role for r in grp]
        pols = [r.modality.polarity for r in grp if r.modality.polarity != "unknown"]
        chroms = [r.modality.chromatography for r in grp if r.modality.chromatography != "unknown"]
        analyzers = [r.modality.mass_analyzer for r in grp if r.modality.mass_analyzer != "unknown"]
        taxa = [r.ncbi_taxon for r in grp if r.ncbi_taxon]
        tissues = [r.uberon_tissue for r in grp if r.uberon_tissue]
        phenos = {r.phenotype_label for r in grp if r.phenotype_label}
        twin_count = sum(
            1
            for r in grp
            if r.biospecimen_id and len(study_specimen_assays.get((study_id, r.biospecimen_id), set())) >= 2
        )
        sizes = [r.file_size_mb for r in grp if r.file_size_mb is not None]
        rows.append(
            {
                "study_id": study_id,
                "assay_id": assay_id,
                "unit_id": f"{study_id}__{assay_id}",
                "repository": grp[0].repository,
                "n_runs": len(grp),
                "n_biological": sum(1 for x in roles if x == InjectionRole.BIOLOGICAL),
                "n_pooled_qc": sum(1 for x in roles if x == InjectionRole.POOLED_QC),
                "n_dilution_qc": sum(1 for x in roles if x == InjectionRole.DILUTION_QC),
                "n_blank": sum(1 for x in roles if x == InjectionRole.BLANK),
                "n_multi_method_twins": twin_count,
                "n_distinct_phenotypes": len(phenos),
                "polarity": max(set(pols), key=pols.count) if pols else "unknown",
                "chromatography": max(set(chroms), key=chroms.count) if chroms else "unknown",
                "mass_analyzer": max(set(analyzers), key=analyzers.count) if analyzers else "unknown",
                "dominant_taxon": max(set(taxa), key=taxa.count) if taxa else None,
                "dominant_tissue": max(set(tissues), key=tissues.count) if tissues else None,
                "median_file_size_mb": float(pd.Series(sizes).median()) if sizes else None,
                "has_download_urls": all(bool(r.download_url) for r in grp),
            }
        )
    return pd.DataFrame(rows)
