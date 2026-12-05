"""Unit tests for Phase 0 metadata harvesters (ISA-Tab, mwTab, Pan-ReDU) and streaming worker."""

from __future__ import annotations

from pathlib import Path

import numpy as np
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

    # Placeholder strings must be ignored and fallback Factor Value columns captured.
    s_extra = parse_isa_sample_table(
        "Sample Name\tCharacteristics[Disease]\tFactor Value[Diet]\n"
        "S1\tmissing value\tHigh Fat\n"
        "S2\tnot applicable\tChow\n"
    )
    assert s_extra["S1"]["doid_disease"] is None
    assert s_extra["S1"]["phenotype_label"] == "High Fat"
    assert s_extra["S2"]["phenotype_label"] == "Chow"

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


def test_ms2_mgf_export_and_modified_cosine(tmp_path: Path) -> None:
    from chromafm.corpus.ms2_embed import modified_cosine_similarity, write_paired_ms2_mgf

    df = pd.DataFrame(
        [
            {
                "feature_id": "F00001",
                "precursor_mz": 205.0972,
                "apex_rt_sec": 240.0,
                "ms2_rt_sec": 240.5,
                "fragment_mzs": [118.0651, 146.0600, 159.0917, 188.0706],
                "fragment_intensities": [1200.0, 4500.0, 2200.0, 9500.0],
            }
        ]
    )
    mgf_p = tmp_path / "test.mgf"
    written = write_paired_ms2_mgf(df, mgf_p, polarity="positive")
    assert written == ["F00001"]
    txt = mgf_p.read_text(encoding="utf-8")
    assert "BEGIN IONS" in txt
    assert "PEPMASS=205.097200" in txt
    assert "CHARGE=1+" in txt

    mz_a = np.array([118.0651, 146.0600, 159.0917, 188.0706], dtype=np.float64)
    int_a = np.array([1200.0, 4500.0, 2200.0, 9500.0], dtype=np.float32)
    # Near-identical spectrum from a different instrument (slight m/z + intensity jitter)
    mz_b = mz_a + np.array([0.0012, -0.0008, 0.0015, -0.0005])
    int_b = int_a * np.array([0.9, 1.1, 0.85, 1.05], dtype=np.float32)
    score_same, n_same = modified_cosine_similarity(mz_a, int_a, 205.0972, mz_b, int_b, 205.0978)
    assert score_same > 0.98
    assert n_same == 4

    # Unrelated spectrum
    mz_c = np.array([85.0290, 102.0550, 132.1020, 175.1190], dtype=np.float64)
    int_c = np.array([3000.0, 5000.0, 1500.0, 8000.0], dtype=np.float32)
    score_diff, n_diff = modified_cosine_similarity(mz_a, int_a, 205.0972, mz_c, int_c, 205.0975)
    assert score_diff < 0.10
    assert n_diff == 0


def test_cross_study_alignment_pairs_end_to_end(tmp_path: Path) -> None:
    from chromafm.corpus.ms2_embed import run_corpus_ms2_pipeline

    corpus_dir = tmp_path / "corpus"
    u_a = corpus_dir / "STUDY_A__rp_pos"
    u_b = corpus_dir / "STUDY_B__hilic_pos"
    u_neg = corpus_dir / "STUDY_B__hilic_neg"
    for d in (u_a, u_b, u_neg):
        d.mkdir(parents=True)

    # Two shared molecules across STUDY_A (RP) and STUDY_B (HILIC), plus decoys & opposite polarity.
    trp_mz = [118.0651, 146.0600, 159.0917, 188.0706]
    trp_int = [1500.0, 4800.0, 2500.0, 9900.0]
    phe_mz = [91.0542, 103.0542, 120.0808, 149.0233]
    phe_int = [1800.0, 2200.0, 9500.0, 1200.0]
    decoy_mz = [72.0810, 98.0600, 142.0860, 181.0950]
    decoy_int = [3000.0, 5500.0, 4200.0, 7100.0]

    pd.DataFrame(
        [
            {"feature_id": "FA1", "precursor_mz": 205.0972, "apex_rt_sec": 210.0, "ms2_rt_sec": 210.2, "fragment_mzs": trp_mz, "fragment_intensities": trp_int},
            {"feature_id": "FA2", "precursor_mz": 166.0863, "apex_rt_sec": 150.0, "ms2_rt_sec": 150.1, "fragment_mzs": phe_mz, "fragment_intensities": phe_int},
            {"feature_id": "FA3", "precursor_mz": 205.0975, "apex_rt_sec": 310.0, "ms2_rt_sec": 310.0, "fragment_mzs": decoy_mz, "fragment_intensities": decoy_int},
        ]
    ).to_parquet(u_a / "paired_ms2.parquet", index=False)

    pd.DataFrame(
        [
            {"feature_id": "FB1", "precursor_mz": 205.0979, "apex_rt_sec": 440.0, "ms2_rt_sec": 440.3, "fragment_mzs": [m + 0.0006 for m in trp_mz], "fragment_intensities": [x * 0.92 for x in trp_int]},
            {"feature_id": "FB2", "precursor_mz": 166.0868, "apex_rt_sec": 390.0, "ms2_rt_sec": 390.2, "fragment_mzs": [m - 0.0004 for m in phe_mz], "fragment_intensities": [x * 1.08 for x in phe_int]},
        ]
    ).to_parquet(u_b / "paired_ms2.parquet", index=False)

    # Opposite polarity with identical m/z must NOT be paired with STUDY_A__rp_pos!
    pd.DataFrame(
        [
            {"feature_id": "FN1", "precursor_mz": 205.0972, "apex_rt_sec": 440.0, "ms2_rt_sec": 440.0, "fragment_mzs": trp_mz, "fragment_intensities": trp_int},
        ]
    ).to_parquet(u_neg / "paired_ms2.parquet", index=False)

    res = run_corpus_ms2_pipeline(
        str(corpus_dir),
        backend="highres_proj",
        precursor_tol_ppm=10.0,
        min_embed_cosine=0.85,
        min_mod_cosine=0.70,
        work_dir=tmp_path / "work_ms2",
    )
    assert res["n_embedded_spectra"] == 6
    assert res["n_alignment_pairs"] == 2
    assert (u_a / "ms2_embeddings.parquet").exists()
    assert (u_b / "ms2_embeddings.parquet").exists()

    pairs = pd.read_parquet(corpus_dir / "cross_study_alignment_pairs.parquet")
    assert len(pairs) == 2
    assert (pairs["study_a"] != pairs["study_b"]).all()
    assert set(zip(pairs["feature_a"], pairs["feature_b"], strict=True)) | set(
        zip(pairs["feature_b"], pairs["feature_a"], strict=True)
    ) >= {("FA1", "FB1"), ("FA2", "FB2")}
    assert (pairs["mod_cosine"] >= 0.95).all()


def test_worker_zip_archive_study_extraction(tmp_path: Path) -> None:
    import zipfile

    cohort = generate_synthetic_cohort(
        n_bio=2,
        n_qc=2,
        dilution_factors=(),
        n_blank=0,
        n_background_peaks=3,
        seed=77,
    )
    src_dir = tmp_path / "zip_src"
    zip_path = tmp_path / "ST000999_Rawfiles.zip"
    runs_meta: list[RunMetadata] = []
    with zipfile.ZipFile(zip_path, "w") as zf:
        for idx, r in enumerate(cohort.runs):
            mzml_p = write_mzml(r, src_dir / f"{r.run_id}.mzML", compress=True)
            zf.write(mzml_p, arcname=f"mzML/{mzml_p.name}")
            runs_meta.append(
                RunMetadata(
                    run_id=r.run_id,
                    study_id="ST000999",
                    assay_id="AN000001",
                    repository="metabolomics_workbench",
                    filename=mzml_p.name,
                    download_url=zip_path.resolve().as_uri(),
                    role=r.role,
                    injection_order=idx,
                    modality=ModalityTag(chromatography="rp_c18", polarity="positive"),
                )
            )

    res = process_study_assay(
        runs_meta,
        work_dir=tmp_path / "zip_work",
        local_corpus_dir=tmp_path / "zip_corpus",
        workers=2,
    )
    assert res["status"] == "ok"
    assert res["n_runs"] == 4
    assert (tmp_path / "zip_corpus" / "ST000999__AN000001" / "features.parquet").exists()


def test_redu_massive_https_url_builder() -> None:
    from chromafm.corpus.panredu import _build_massive_download_url
    from chromafm.corpus.worker import _parse_massive_file_spec

    u1 = _build_massive_download_url("f.MSV000084900/ccms_peak/raw/sample 01.mzML", "MSV000084900")
    assert (
        u1
        == "https://massive.ucsd.edu/ProteoSAFe/DownloadResultFile?forceDownload=true&file=f.MSV000084900/ccms_peak/raw/sample%2001.mzML"
    )
    assert _parse_massive_file_spec(u1) == ("MSV000084900", "ccms_peak/raw/sample 01.mzML")
    assert _parse_massive_file_spec("https://ftp.ebi.ac.uk/pub/databases/metabolights/x.mzML") is None
    assert _build_massive_download_url("f.MSV000084900/raw/sample.raw", "MSV000084900") is None


def test_read_mzxml_nested_ms1_ms2_and_probe(tmp_path: Path) -> None:
    import base64
    import zlib

    from chromafm.corpus.worker import _quick_probe_mzml
    from chromafm.extractor.io import read_mzml

    ms1_pairs = np.array([150.055, 12000.0, 300.123, 45000.0], dtype=">f4")
    ms2_pairs = np.array([110.071, 5000.0, 205.097, 18000.0], dtype=">f4")
    b64_ms1 = base64.b64encode(zlib.compress(ms1_pairs.tobytes())).decode("ascii")
    b64_ms2 = base64.b64encode(ms2_pairs.tobytes()).decode("ascii")

    xml_text = f"""<?xml version="1.0" encoding="ISO-8859-1"?>
<mzXML xmlns="http://sashimi.sourceforge.net/schema_revision/mzXML_3.2">
  <msRun scanCount="2">
    <msInstrument msInstrumentID="1">
      <msModel category="msModel" value="Q Exactive HF"/>
      <msMassAnalyzer category="msMassAnalyzer" value="Orbitrap"/>
    </msInstrument>
    <scan num="1" msLevel="1" polarity="+" retentionTime="PT1M5.5S" centroided="1">
      <peaks precision="32" byteOrder="network" compressionType="zlib">{b64_ms1}</peaks>
      <scan num="2" msLevel="2" polarity="+" retentionTime="PT1M6.0S" centroided="1" collisionEnergy="30">
        <precursorMz>300.123</precursorMz>
        <peaks precision="32" byteOrder="network" compressionType="none">{b64_ms2}</peaks>
      </scan>
    </scan>
  </msRun>
</mzXML>
"""
    p = tmp_path / "Sample_QC_01.mzXML"
    p.write_text(xml_text, encoding="utf-8")

    is_prof, has_ms1 = _quick_probe_mzml(p)
    assert is_prof is False
    assert has_ms1 is True

    run = read_mzml(p)
    assert run.run_id == "Sample_QC_01"
    assert run.polarity == "positive"
    assert run.mass_analyzer == "orbitrap"
    assert run.n_scans == 1
    assert float(run.scan_rts_sec[0]) == pytest.approx(65.5)
    assert run.mz.shape == (2,)
    assert float(run.mz[1]) == pytest.approx(300.123, rel=1e-5)
    assert len(run.ms2_spectra) == 1
    assert run.ms2_spectra[0].precursor_mz == pytest.approx(300.123)
    assert run.ms2_spectra[0].collision_energy == pytest.approx(30.0)
    assert run.ms2_spectra[0].mz.shape == (2,)


def test_harvesters_accept_mzxml_formats(tmp_path: Path) -> None:
    # 1) Pan-ReDU / MassIVE .mzXML and .mzXML.gz URLs + mzml_only=True
    rows = [
        {
            "filename": f"f.MSV000077777/ccms_peak/sample_{i}.mzXML"
            if i % 2 == 0
            else f"f.MSV000077777/ccms_peak/sample_{i}.mzxml.gz",
            "ATTRIBUTE_DatasetAccession": "MSV000077777",
            "MassSpectrometer": "Thermo Q Exactive Orbitrap",
            "ChromatographyAndPhase": "reverse phase (C18)",
            "IonizationSourceAndPolarity": "positive",
            "SampleTypeSub1": "biofluid",
        }
        for i in range(5)
    ]
    tsv = tmp_path / "redu_mzxml.tsv"
    pd.DataFrame(rows).to_csv(tsv, sep="\t", index=False)
    redu_runs = ingest_panredu_tsv(tsv, min_runs_per_study=5, mzml_only=True, massive_only=True)
    assert len(redu_runs) == 5
    assert all(r.download_url is not None and "MSV000077777" in r.download_url for r in redu_runs)
    assert [r.run_id for r in redu_runs] == [f"sample_{i}" for i in range(5)]

    # 2) MetaboLights ISA-Tab .mzXML + vendor .raw -> .mzXML.gz stem match
    assay_tsv = "\n".join(
        [
            "Sample Name\tParameter Value[Instrument]\tParameter Value[Scan polarity]\tDerived Spectral Data File",
            "S1\tAgilent 6545 Q-TOF\tpositive\tS1_pos.mzXML",
            "S2\tAgilent 6545 Q-TOF\tpositive\tS2_pos.raw",
        ]
    )
    url_idx = {
        "S1_pos.mzXML": "https://example.org/S1_pos.mzXML",
        "s1_pos.mzxml": "https://example.org/S1_pos.mzXML",
        "S2_pos.mzXML.gz": "https://example.org/S2_pos.mzXML.gz",
        "s2_pos.mzxml.gz": "https://example.org/S2_pos.mzXML.gz",
    }
    mtbls_runs = parse_isa_assay_table("MTBLS8888", "a_MTBLS8888_LC-MS.txt", assay_tsv, {}, url_idx)
    assert len(mtbls_runs) == 2
    assert mtbls_runs[0].run_id == "S1_pos"
    assert mtbls_runs[0].download_url == "https://example.org/S1_pos.mzXML"
    assert mtbls_runs[1].run_id == "S2_pos"
    assert mtbls_runs[1].download_url == "https://example.org/S2_pos.mzXML.gz"

    # 3) Metabolomics Workbench preserves .mzXML filenames
    mwtab = "\n".join(
        [
            "MS:INSTRUMENT_NAME\tThermo Q Exactive Orbitrap",
            "MS:ION_MODE\tPOSITIVE",
            "SUBJECT_SAMPLE_FACTORS\tSUBJ_1\tS1\tGroup:Case\tRAW_FILE_NAME:S1.mzXML",
        ]
    )
    mw_cat = parse_mwtab_text("ST008888", mwtab)
    assert len(mw_cat.runs) == 1
    assert mw_cat.runs[0].filename == "S1.mzXML"


def test_mw_ftp_archive_parser_and_massive_harvester(monkeypatch: pytest.MonkeyPatch) -> None:
    from chromafm.corpus.massive import filter_massive_metabolomics_datasets, harvest_massive_study
    from chromafm.corpus.metabolomics_workbench import parse_mw_ftp_entries

    # 1) MW FTP /Studies parser picks raw archives and ignores *_Results.txt
    idx = parse_mw_ftp_entries(
        [
            "/Studies/ST005208_AN008893_Results.txt",
            "/Studies/ST005216_Rawfiles.zip",
            "/Studies/ST005216_Extra.zip",
            "/Studies/ST005219_Omics-PAH.zip",
            "/Studies/ST005220_results_summary.zip",
        ]
    )
    assert "ST005208" not in idx
    assert "ST005220" not in idx
    assert idx["ST005216"].endswith("/ST005216_Rawfiles.zip")
    assert idx["ST005219"].endswith("/ST005219_Omics-PAH.zip")

    # 2) MassIVE public dataset filter keeps untargeted metabolomics and drops proteomics/GC-MS/existing
    records = [
        {
            "dataset": "MSV000090001",
            "title": "GNPS human plasma untargeted metabolomics",
            "keywords": "DatasetType:Metabolomics, GNPS",
            "instrument": "Q Exactive Orbitrap",
            "species": "Homo sapiens",
            "private": False,
        },
        {
            "dataset": "MSV000090002",
            "title": "Shotgun proteomics TMT HeLa peptides",
            "keywords": "proteomics, TMT",
            "instrument": "Orbitrap Exploris",
            "private": False,
        },
        {
            "dataset": "MSV000090003",
            "title": "GNPS GC-MS volatile metabolomics",
            "keywords": "GNPS, GC-MS",
            "instrument": "Agilent GC-MS",
            "private": False,
        },
        {
            "dataset": "MSV000090004",
            "title": "Already in ReDU lipidomics",
            "keywords": "lipidomics",
            "instrument": "Q-TOF",
            "private": False,
        },
    ]
    kept = filter_massive_metabolomics_datasets(records, exclude_studies={"MSV000090004"})
    assert [r["study_id"] for r in kept] == ["MSV000090001"]
    assert kept[0]["analyzer"] == "orbitrap"

    # 3) harvest_massive_study builds canonical ProteoSAFe download URLs from FTPS peak index
    fake_idx = {
        f"s{i}": (f"/v04/MSV000090001/ccms_peak/S{i}_C18_pos.mzXML", 25 * 1024 * 1024)
        for i in range(6)
    }
    monkeypatch.setattr("chromafm.corpus.massive._index_massive_ftp_peak_files", lambda sid: fake_idx)
    cat = harvest_massive_study(kept[0], min_runs_per_study=5)
    assert len(cat.runs) == 6
    assert all(r.assay_id == "rp_c18_pos" for r in cat.runs)
    assert all(r.file_size_mb == pytest.approx(25.0) for r in cat.runs)
    assert all("f.MSV000090001/ccms_peak/" in (r.download_url or "") for r in cat.runs)


