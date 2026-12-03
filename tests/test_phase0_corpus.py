"""Unit tests for Phase 0 metadata harvesters (ISA-Tab, mwTab, Pan-ReDU) and streaming worker."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from chromafm.benchmarks.synthetic import generate_synthetic_cohort
from chromafm.corpus.metabolights import parse_isa_assay_table, parse_isa_sample_table
from chromafm.corpus.metabolomics_workbench import parse_mwtab_text
from chromafm.corpus.panredu import ingest_panredu_tsv
from chromafm.corpus.schema import (
    InjectionRole,
    ModalityTag,
    RunMetadata,
    dataframe_to_runs,
    runs_to_dataframe,
    summarize_study_assays,
)
from chromafm.corpus.worker import process_study_assay
from chromafm.extractor.io import write_mzml


def test_metabolights_isa_tab_multi_method_twins_and_polarity_split() -> None:
    sample_tsv = "\n".join(
        [
            "Source Name\tCharacteristics[Organism]\tTerm Source REF\tTerm Accession Number\t"
            "Characteristics[Organism part]\tTerm Source REF\tTerm Accession Number\t"
            "Characteristics[Disease]\tCharacteristics[Sex]\tCharacteristics[Age]\tSample Name\tFactor Value[Group]",
            "S1\tHomo sapiens\tNCBITAXON\tNCBITaxon_9606\tblood plasma\tUBERON\tUBERON_0001969\tcolorectal cancer\tFemale\t62\tSUBJ_01\tCase",
            "S2\tHomo sapiens\tNCBITAXON\tNCBITaxon_9606\tblood plasma\tUBERON\tUBERON_0001969\thealthy\tMale\t58\tSUBJ_02\tControl",
            "QC\tHomo sapiens\tNCBITAXON\tNCBITaxon_9606\tblood plasma\tUBERON\tUBERON_0001969\t\t\t\tPool_QC_1\tPooled QC",
        ]
    )
    sample_map = parse_isa_sample_table(sample_tsv)
    assert "SUBJ_01" in sample_map
    assert sample_map["SUBJ_01"]["ncbi_taxon"] == "Homo sapiens"
    assert sample_map["SUBJ_01"]["uberon_tissue"] == "blood plasma"
    assert sample_map["SUBJ_01"]["doid_disease"] == "colorectal cancer"
    assert sample_map["SUBJ_01"]["biological_sex"] == "Female"
    assert sample_map["SUBJ_01"]["phenotype_label"] == "colorectal cancer"

    assay_rp_tsv = "\n".join(
        [
            "Sample Name\tParameter Value[Instrument]\tParameter Value[Column type]\tParameter Value[Scan polarity]\tDerived Spectral Data File",
            "SUBJ_01\tThermo Orbitrap Exploris 480\tBEH C18\tpositive\tS1_RP_POS.mzML",
            "SUBJ_02\tThermo Orbitrap Exploris 480\tBEH C18\tpositive\tS2_RP_POS.mzML",
            "Pool_QC_1\tThermo Orbitrap Exploris 480\tBEH C18\tpositive\tPQC1_RP_POS.mzML",
            "SUBJ_01\tThermo Orbitrap Exploris 480\tBEH C18\tnegative\tS1_RP_NEG.mzML",
            "SUBJ_02\tThermo Orbitrap Exploris 480\tBEH C18\tnegative\tS2_RP_NEG.mzML",
        ]
    )
    url_idx = {
        f: f"https://example.org/{f}"
        for f in ("S1_RP_POS.mzML", "S2_RP_POS.mzML", "PQC1_RP_POS.mzML", "S1_RP_NEG.mzML", "S2_RP_NEG.mzML")
    }
    url_idx.update({k.lower(): v for k, v in url_idx.items()})

    runs = parse_isa_assay_table(
        "MTBLS9999",
        "a_MTBLS9999_LC-MS_reverse-phase.txt",
        assay_rp_tsv,
        sample_map,
        url_idx,
    )
    assert len(runs) == 5
    # Mixed-polarity table must split cleanly into two distinct single-polarity assay_ids!
    assay_ids = {r.assay_id for r in runs}
    assert len(assay_ids) == 2
    assert any("pos" in a for a in assay_ids)
    assert any("neg" in a for a in assay_ids)

    # Check multi-method twin linking via biospecimen_id + summary table.
    summary = summarize_study_assays(runs)
    assert len(summary) == 2
    assert int(summary["n_multi_method_twins"].sum()) == 4  # SUBJ_01 & SUBJ_02 in both POS and NEG!
    assert all(r.modality.mass_analyzer == "orbitrap" for r in runs)
    assert all(r.modality.chromatography == "rp_c18" for r in runs)
    qc_run = [r for r in runs if r.filename == "PQC1_RP_POS.mzML"][0]
    assert qc_run.role == InjectionRole.POOLED_QC

    # NMR assays must be skipped automatically.
    assert parse_isa_assay_table("MTBLS9999", "a_MTBLS9999_NMR_spectroscopy.txt", assay_rp_tsv, sample_map, url_idx) == []


def test_metabolomics_workbench_mwtab_parser() -> None:
    mwtab = "\n".join(
        [
            "ST:STUDY_TITLE\tHuman Plasma HILIC Diabetes Study",
            "SU:SUBJECT_SPECIES\tHomo sapiens",
            "CO:SAMPLE_SOURCE\tPlasma",
            "CH:CHROMATOGRAPHY_TYPE\tHILIC",
            "CH:COLUMN_NAME\tBEH Amide",
            "MS:INSTRUMENT_NAME\tAgilent 6545 Q-TOF",
            "MS:ION_MODE\tNEGATIVE",
            "AN:ANALYSIS_ID\tAN004321",
            "SUBJECT_SAMPLE_FACTORS\tSUBJ_10\tSAMP_10\tDisease:T2D | Sex:Male | Age:55\tRAW_FILE_NAME:SAMP_10.raw",
            "SUBJECT_SAMPLE_FACTORS\tSUBJ_11\tSAMP_11\tDisease:Control | Sex:Female | Age:49\tRAW_FILE_NAME:SAMP_11.raw",
            "SUBJECT_SAMPLE_FACTORS\t-\tQC_Pool_1\tGroup:Pooled QC\tRAW_FILE_NAME:QC_Pool_1.mzML",
        ]
    )
    cat = parse_mwtab_text("ST009999", mwtab)
    assert cat.title == "Human Plasma HILIC Diabetes Study"
    assert len(cat.runs) == 3
    assert cat.runs[0].assay_id == "AN004321"
    assert cat.runs[0].modality.mass_analyzer == "qtof"
    assert cat.runs[0].modality.chromatography == "hilic"
    assert cat.runs[0].modality.polarity == "negative"
    assert cat.runs[0].doid_disease == "T2D"
    assert cat.runs[0].biospecimen_id == "SUBJ_10"
    assert cat.runs[2].role == InjectionRole.POOLED_QC


def test_panredu_tsv_attrition_filter_and_parquet_roundtrip(tmp_path: Path) -> None:
    rows = []
    # 5 valid Orbitrap RP-Pos runs for MSV000099999
    for i in range(5):
        rows.append(
            {
                "filename": f"f.MSV000099999/peak/sample_{i}.mzML",
                "ATTRIBUTE_DatasetAccession": "MSV000099999",
                "MassSpectrometer": "Thermo Q Exactive Orbitrap",
                "ChromatographyAndPhase": "reverse phase (C18)",
                "IonizationSourceAndPolarity": "electrospray ionization (positive)",
                "SampleTypeSub1": "biofluid" if i < 4 else "blank_QC",
                "NCBITaxonomy": "9606|Homo sapiens",
                "UBERONBodyPartName": "blood plasma",
                "DOIDCommonName": "healthy" if i % 2 == 0 else "asthma",
                "BiologicalSex": "female",
                "LifeStage": "adult",
            }
        )
    # Invalid rows that MUST be dropped: GC-MS, Triple-Quad, .mgf, and small 2-run study.
    rows.append(
        {
            "filename": "f.MSV000088888/gc_1.mzML",
            "ATTRIBUTE_DatasetAccession": "MSV000088888",
            "MassSpectrometer": "Thermo Orbitrap",
            "ChromatographyAndPhase": "gas chromatography",
            "IonizationSourceAndPolarity": "positive",
            "SampleTypeSub1": "biofluid",
            "NCBITaxonomy": "9606|Homo sapiens",
            "UBERONBodyPartName": "plasma",
            "DOIDCommonName": "healthy",
            "BiologicalSex": "male",
            "LifeStage": "adult",
        }
    )
    rows.append(
        {
            "filename": "f.MSV000099999/ms2_only.mgf",
            "ATTRIBUTE_DatasetAccession": "MSV000099999",
            "MassSpectrometer": "Thermo Q Exactive Orbitrap",
            "ChromatographyAndPhase": "reverse phase (C18)",
            "IonizationSourceAndPolarity": "positive",
            "SampleTypeSub1": "biofluid",
            "NCBITaxonomy": "9606|Homo sapiens",
            "UBERONBodyPartName": "plasma",
            "DOIDCommonName": "healthy",
            "BiologicalSex": "male",
            "LifeStage": "adult",
        }
    )
    tsv_path = tmp_path / "panredu.tsv"
    pd.DataFrame(rows).to_csv(tsv_path, sep="\t", index=False)

    runs = ingest_panredu_tsv(tsv_path, min_runs_per_study=5)
    assert len(runs) == 5
    assert all(r.study_id == "MSV000099999" for r in runs)
    assert all(r.modality.mass_analyzer == "orbitrap" for r in runs)
    assert runs[-1].role == InjectionRole.BLANK

    # Parquet round-trip
    pq_path = tmp_path / "runs.parquet"
    runs_to_dataframe(runs).to_parquet(pq_path, index=False)
    reloaded = dataframe_to_runs(pd.read_parquet(pq_path))
    assert len(reloaded) == 5
    assert reloaded[0].doid_disease == runs[0].doid_disease
    assert reloaded[0].modality == runs[0].modality


def test_streaming_worker_end_to_end_and_idempotency(tmp_path: Path) -> None:
    cohort = generate_synthetic_cohort(
        n_bio=2,
        n_qc=2,
        dilution_factors=(),
        n_blank=0,
        n_background_peaks=4,
        seed=123,
    )
    src_dir = tmp_path / "remote_sim"
    runs_meta: list[RunMetadata] = []
    for idx, r in enumerate(cohort.runs):
        mzml_p = write_mzml(r, src_dir / f"{r.run_id}.mzML", compress=True)
        runs_meta.append(
            RunMetadata(
                run_id=r.run_id,
                study_id="MTBLS_PILOT",
                assay_id="hilic_pos",
                repository="metabolights",
                filename=mzml_p.name,
                download_url=mzml_p.resolve().as_uri(),
                biospecimen_id=f"SUBJ_{idx}",
                role=r.role,
                modality=ModalityTag(chromatography="hilic", polarity="positive"),
                ncbi_taxon="Homo sapiens",
                uberon_tissue="blood plasma",
                phenotype_label="Case" if idx % 2 == 0 else "Control",
                factors={"Group": "Case" if idx % 2 == 0 else "Control"},
            )
        )

    corpus_dir = tmp_path / "corpus_out"
    work_dir = tmp_path / "work"
    res = process_study_assay(
        runs_meta,
        work_dir=work_dir,
        local_corpus_dir=corpus_dir,
        workers=2,
        download_workers=2,
        keep_raw=False,
    )
    assert res["status"] == "ok"
    assert res["n_runs"] == 4
    assert int(res["n_features"]) >= 8
    assert int(res["n_paired_ms2"]) >= 1

    unit_dir = corpus_dir / "MTBLS_PILOT__hilic_pos"
    for fname in (
        "features.parquet",
        "features_mzmine.csv",
        "eic_patches.npz",
        "paired_ms2.parquet",
        "runs_metadata.parquet",
        "summary.json",
        "audit.html",
    ):
        assert (unit_dir / fname).exists(), f"Missing corpus artifact: {fname}"

    # Verify enriched 4-layer metadata preserved BOTH ISA-Tab biology AND Layer 1 mzML headers!
    meta_df = pd.read_parquet(unit_dir / "runs_metadata.parquet")
    assert len(meta_df) == 4
    assert set(meta_df["ncbi_taxon"]) == {"Homo sapiens"}
    assert set(meta_df["mass_analyzer"]) == {"orbitrap"}
    assert bool(meta_df["has_dda_ms2"].any()) is True

    # Verify paired_ms2.parquet has fragment arrays ready for L4 DreaMS pass.
    ms2_df = pd.read_parquet(unit_dir / "paired_ms2.parquet")
    assert len(ms2_df) >= 1
    assert ms2_df["n_fragments"].iloc[0] == pytest.approx(4)

    # Verify ephemeral raw mzML directory was cleaned up!
    assert not (work_dir / "tmp_raw" / "MTBLS_PILOT__hilic_pos").exists()

    # Verify idempotent skip on second invocation.
    res2 = process_study_assay(
        runs_meta,
        work_dir=work_dir,
        local_corpus_dir=corpus_dir,
        skip_existing=True,
    )
    assert res2["status"] == "skipped_exists"


def test_metabolights_skips_vendor_raw_and_agilent_folders() -> None:
    from chromafm.corpus.metabolights import _is_candidate_mzml_subdir

    assert _is_candidate_mzml_subdir("FILES/") is True
    assert _is_candidate_mzml_subdir("DERIVED_FILES/") is True
    assert _is_candidate_mzml_subdir("HILIC_POS/") is True
    assert _is_candidate_mzml_subdir("Sample_01_POS.raw/") is False
    assert _is_candidate_mzml_subdir("Sample_02_NEG.d/") is False
    assert _is_candidate_mzml_subdir("RAW_001.RAW/") is False
    assert _is_candidate_mzml_subdir("Run01.wiff/") is False
