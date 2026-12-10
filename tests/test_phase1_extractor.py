"""Comprehensive end-to-end tests for ChromaFM Phase 1 consensus LC-MS1 feature extraction."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from chromafm.benchmarks.metrics import (
    compute_dilution_linearity,
    compute_dilution_slope_accuracy,
    compute_pooled_qc_rsd,
    evaluate_feature_recovery,
)
from chromafm.benchmarks.synthetic import generate_synthetic_cohort
from chromafm.corpus.schema import InjectionRole
from chromafm.extractor.io import _centroid_profile_scan, infer_injection_role, read_mzml, write_mzml
from chromafm.extractor.metrology import estimate_study_metrology
from chromafm.extractor.pipeline import extract_directory, extract_study


@pytest.mark.parametrize(
    ("filename", "expected_role", "expected_dil"),
    [
        ("20260115_Plasma_Patient042_RP_Pos.mzML", InjectionRole.BIOLOGICAL, None),
        ("Pooled_QC_05.mzML", InjectionRole.POOLED_QC, None),
        ("PQC_01.mzML.gz", InjectionRole.POOLED_QC, None),
        ("MeOH_Blank_02.mzML", InjectionRole.BLANK, None),
        ("Solvent_Wash_01.mzML", InjectionRole.BLANK, None),
        ("NIST_SRM1950_01.mzML", InjectionRole.REFERENCE_STANDARD, None),
        ("QC1_002.mzML", InjectionRole.POOLED_QC, None),
        ("QC_10_POS.mzML", InjectionRole.POOLED_QC, None),
        ("QC_25_NEG.mzML", InjectionRole.POOLED_QC, None),
        ("Patient01_MeOH_extract_POS.mzML", InjectionRole.BIOLOGICAL, None),
        ("231122DA_HUMAN_DBS_020 MeOH/ACN/H2O", InjectionRole.BIOLOGICAL, None),
        ("Gastric_ACN_Water_012.mzML", InjectionRole.BIOLOGICAL, None),
        ("MeOH_01.mzML", InjectionRole.BLANK, None),
        ("Blanc04.mzML", InjectionRole.BLANK, None),
        ("QC_dil_1_4.mzML", InjectionRole.DILUTION_QC, 0.25),
        ("QC_dil_50pct.mzML", InjectionRole.DILUTION_QC, 0.50),
        ("Dilution_0.125x.mzML", InjectionRole.DILUTION_QC, 0.125),
    ],
)
def test_infer_injection_role(
    filename: str,
    expected_role: InjectionRole,
    expected_dil: float | None,
) -> None:
    role, dil = infer_injection_role(filename)
    assert role == expected_role
    if expected_dil is None:
        assert dil is None
    else:
        assert dil == pytest.approx(expected_dil, rel=1e-3)


def test_mzml_roundtrip_ms1_and_ms2(tmp_path: Path) -> None:
    cohort = generate_synthetic_cohort(
        n_bio=1,
        n_qc=1,
        dilution_factors=(),
        n_blank=0,
        n_background_peaks=4,
        seed=7,
    )
    qc_run = [r for r in cohort.runs if r.role == InjectionRole.POOLED_QC][0]
    mzml_path = tmp_path / f"{qc_run.run_id}.mzML"
    write_mzml(qc_run, mzml_path, compress=True)

    loaded = read_mzml(mzml_path, load_ms2=True)
    assert loaded.n_scans == qc_run.n_scans
    assert loaded.n_centroids == qc_run.n_centroids
    assert loaded.polarity == "positive"
    assert loaded.mass_analyzer == "orbitrap"
    assert loaded.role == InjectionRole.POOLED_QC
    assert loaded.start_timestamp == qc_run.start_timestamp
    assert np.allclose(loaded.scan_rts_sec, qc_run.scan_rts_sec, atol=1e-4)
    assert np.allclose(loaded.mz, qc_run.mz, atol=1e-6)
    assert len(loaded.ms2_spectra) == len(qc_run.ms2_spectra)
    assert len(loaded.ms2_spectra) >= 1
    assert loaded.ms2_spectra[0].precursor_mz == pytest.approx(qc_run.ms2_spectra[0].precursor_mz, abs=1e-4)


def test_self_calibrating_metrology_orbitrap_vs_qtof() -> None:
    orb_cohort = generate_synthetic_cohort(
        n_bio=3,
        n_qc=2,
        dilution_factors=(),
        n_blank=1,
        n_background_peaks=14,
        analyzer="orbitrap",
        sigma_ppm_400=2.0,
        scan_rate_hz=2.5,
        seed=11,
    )
    met_orb = estimate_study_metrology(orb_cohort.runs)
    assert met_orb.scan_rate_hz == pytest.approx(2.5, rel=0.05)
    assert 0.8 <= met_orb.mass_error_ppm_median <= 4.5
    assert 2.5 <= met_orb.median_fwhm_sec <= 7.0
    assert met_orb.analyzer_scaling_exponent >= 0.25

    tof_cohort = generate_synthetic_cohort(
        n_bio=3,
        n_qc=2,
        dilution_factors=(),
        n_blank=1,
        n_background_peaks=14,
        analyzer="qtof",
        sigma_ppm_400=5.0,
        scan_rate_hz=2.0,
        seed=12,
    )
    met_tof = estimate_study_metrology(tof_cohort.runs)
    assert met_tof.scan_rate_hz == pytest.approx(2.0, rel=0.05)
    assert 2.0 <= met_tof.mass_error_ppm_median <= 9.0
    assert met_tof.analyzer_scaling_exponent <= 0.30


def test_phase1_consensus_non_gaussian_mcr_als_and_benchmarks() -> None:
    cohort = generate_synthetic_cohort(
        n_bio=6,
        n_qc=4,
        dilution_factors=(1.0, 0.5, 0.25, 0.125),
        n_blank=2,
        n_background_peaks=10,
        analyzer="orbitrap",
        sigma_ppm_400=2.0,
        max_nonlinear_drift_sec=6.0,
        local_jitter_sec=0.8,
        seed=42,
    )
    ext = extract_study(cohort.runs, study_id="SYNTH_HILIC_ORB")
    features = ext.result.features
    assert len(features) >= len(cohort.truths) - 2

    # 1. Ground-truth recovery across all peaks (including tailing, fronting, co-eluting isomers).
    truth_mz = np.array([t.mz for t in cohort.truths])
    truth_rt = np.array([t.apex_rt_sec for t in cohort.truths])
    truth_areas = np.stack([t.true_areas for t in cohort.truths], axis=1)  # (N, F_t)

    pred_mz = np.array([f.consensus_mz for f in features])
    pred_rt = np.array([f.apex_rt_sec for f in features])
    pred_areas = np.stack([f.sample_areas for f in features], axis=1)  # (N, F_p)

    report = evaluate_feature_recovery(
        truth_mz,
        truth_rt,
        truth_areas,
        pred_mz,
        pred_rt,
        pred_areas,
        mz_tol_ppm=15.0,
        rt_tol_sec=6.0,
    )
    assert report.recall >= 0.90, f"Low recall: {report}"
    assert report.precision >= 0.85, f"Low precision: {report}"
    assert report.f1 >= 0.88, f"Low F1: {report}"
    assert report.median_area_corr >= 0.95, f"Low area corr: {report}"

    # 2. Verify severely tailing HILIC peaks retain As > 1.5 without peak splitting.
    for truth in cohort.truths:
        if truth.shape_kind == "hilic_tailing":
            matches = [
                f
                for f in features
                if abs(f.consensus_mz - truth.mz) / truth.mz * 1e6 < 15.0
                and abs(f.apex_rt_sec - truth.apex_rt_sec) < 6.0
            ]
            assert len(matches) == 1, f"Tailing peak {truth.name} split or missed: {len(matches)} matches"
            assert matches[0].asymmetry_factor > 1.5, f"Expected tailing As>1.5, got {matches[0].asymmetry_factor}"

    # 3. Verify fronting / overloaded shark-fin peak retains As < 0.85.
    front_truth = [t for t in cohort.truths if t.shape_kind == "fronting_overload"][0]
    front_matches = [
        f
        for f in features
        if abs(f.consensus_mz - front_truth.mz) / front_truth.mz * 1e6 < 15.0
        and abs(f.apex_rt_sec - front_truth.apex_rt_sec) < 6.0
    ]
    assert len(front_matches) == 1
    assert front_matches[0].asymmetry_factor < 0.85

    # 4. Verify MCR-ALS deconvolution resolved BOTH co-eluting isomers with opposing biological trends.
    iso_truths = [t for t in cohort.truths if t.is_coeluting]
    iso_mz = iso_truths[0].mz
    iso_preds = sorted(
        [f for f in features if abs(f.consensus_mz - iso_mz) / iso_mz * 1e6 < 15.0],
        key=lambda f: f.apex_rt_sec,
    )
    assert len(iso_preds) == 2, f"Expected 2 deconvolved co-eluting isomers, got {len(iso_preds)}"
    assert all(f.is_deconvolved for f in iso_preds)
    # Check opposing concentration correlations in biological samples (indices 0..5).
    r_a = float(np.corrcoef(iso_preds[0].sample_areas[:6], iso_truths[0].true_areas[:6])[0, 1])
    r_b = float(np.corrcoef(iso_preds[1].sample_areas[:6], iso_truths[1].true_areas[:6])[0, 1])
    assert r_a > 0.90, f"Isomer A quantitative recovery too low: r={r_a:.3f}"
    assert r_b > 0.90, f"Isomer B quantitative recovery too low: r={r_b:.3f}"

    # 5. Pooled-QC median RSD (< 8% without any post-hoc normalization).
    qc_idx = [i for i, r in enumerate(cohort.runs) if r.role == InjectionRole.POOLED_QC]
    qc_rsd = compute_pooled_qc_rsd(pred_areas[qc_idx])
    med_rsd = float(np.nanmedian(qc_rsd))
    assert med_rsd < 0.08, f"Pooled QC median RSD too high: {med_rsd:.4f}"

    # 6. Dilution series linearity (median R^2 > 0.97 & accurate slope near 1.0).
    dil_idx = [i for i, r in enumerate(cohort.runs) if r.role == InjectionRole.DILUTION_QC]
    dil_fac = np.array([cohort.runs[i].dilution_factor for i in dil_idx], dtype=np.float64)
    r2 = compute_dilution_linearity(pred_areas[dil_idx], dil_fac)
    slopes = compute_dilution_slope_accuracy(pred_areas[dil_idx], dil_fac)
    assert float(np.nanmedian(r2)) > 0.97, f"Dilution median R^2 too low: {np.nanmedian(r2):.4f}"
    assert 0.85 <= float(np.nanmedian(slopes)) <= 1.15

    # 7. Isotope (13C) and Adduct ([M+Na]+) grouping for Metab_M.
    metab_m = [f for f in features if abs(f.consensus_mz - 415.21180) < 0.01][0]
    metab_group = [g for g in ext.groups if metab_m.feature_id in g.member_feature_ids][0]
    assert len(metab_group.member_feature_ids) == 3, f"Expected M + M13C + MNa grouped, got {metab_group}"
    assert "M+1/M" in metab_group.isotope_ratios
    assert 0.15 <= metab_group.isotope_ratios["M+1/M"] <= 0.30
    assert any("Na" in v for v in metab_group.inferred_adducts.values())

    # 8. Paired DDA MS2 spectrum linked to Metab_M.
    assert metab_m.feature_id in ext.paired_ms2

    # 9. Compact 32-pt EIC patches ready for Phase 2.
    assert features[0].eic_patches is not None
    assert features[0].eic_patches.shape == (len(cohort.runs), 32)


def test_extract_directory_exports_and_html_audit(tmp_path: Path) -> None:
    cohort = generate_synthetic_cohort(
        n_bio=2,
        n_qc=2,
        dilution_factors=(1.0, 0.5, 0.25),
        n_blank=1,
        n_background_peaks=5,
        seed=99,
    )
    mzml_dir = tmp_path / "study_mzml"
    out_dir = tmp_path / "out"
    for run in cohort.runs:
        write_mzml(run, mzml_dir / f"{run.run_id}.mzML", compress=True)

    ext, paths = extract_directory(mzml_dir, out_dir, study_id="TEST_STUDY", max_workers=2)
    assert len(ext.result.features) >= 10
    for key in ("csv", "parquet", "patches", "summary", "audit_html"):
        assert paths[key].exists()
        assert paths[key].stat().st_size > 100

    df = pd.read_parquet(paths["parquet"])
    assert "mz" in df.columns
    assert "dqs" in df.columns
    assert "asymmetry" in df.columns
    assert len(df) == len(ext.result.features)

    html = paths["audit_html"].read_text(encoding="utf-8")
    assert "ChromaFM Phase 1" in html
    assert "Consensus EIC Visual Audit" in html


def test_profile_scan_auto_centroiding() -> None:
    mz_grid = np.linspace(299.9, 300.3, 401, dtype=np.float64)
    profile_int = (
        50_000.0 * np.exp(-0.5 * ((mz_grid - 300.12345) / 0.004) ** 2)
        + 12_000.0 * np.exp(-0.5 * ((mz_grid - 300.25000) / 0.004) ** 2)
    ).astype(np.float32)
    c_mz, c_int = _centroid_profile_scan(mz_grid, profile_int, min_intensity=100.0)
    assert c_mz.size == 2
    assert c_mz[0] == pytest.approx(300.12345, abs=5e-4)
    assert c_mz[1] == pytest.approx(300.25000, abs=5e-4)
    assert c_int[0] > 45_000.0
    assert c_int[1] > 10_000.0


def test_contiguous_chromatographic_run_rejects_scattered_grass() -> None:
    from chromafm.extractor.massgrid import _has_contiguous_chromatographic_run

    # 4 isolated detector-grass spikes scattered across the gradient -> MUST reject
    assert not _has_contiguous_chromatographic_run(
        np.array([10, 210, 520, 890], dtype=np.int32),
        np.array([600.0, 700.0, 800.0, 650.0], dtype=np.float32),
        min_scans=4,
        min_peak_int=500.0,
    )
    # Real peak with a 1-scan centroid dropout (gap == 2) -> MUST accept
    assert _has_contiguous_chromatographic_run(
        np.array([100, 101, 103, 104], dtype=np.int32),
        np.array([300.0, 900.0, 700.0, 250.0], dtype=np.float32),
        min_scans=4,
        min_peak_int=500.0,
    )
    # High spike isolated from a weak contiguous baseline -> MUST reject
    assert not _has_contiguous_chromatographic_run(
        np.array([10, 11, 12, 13, 500], dtype=np.int32),
        np.array([100.0, 150.0, 120.0, 110.0, 900.0], dtype=np.float32),
        min_scans=4,
        min_peak_int=500.0,
    )


def test_parquet_run_roundtrip_v01_v02_and_profile(tmp_path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    from chromafm.extractor.io import read_parquet_run, write_parquet_run

    # 1. Exact v0.2.0 schema round-trip (MS1 + DDA MS2)
    cohort = generate_synthetic_cohort(n_bio=1, n_qc=0, dilution_factors=(), n_blank=0, n_background_peaks=3, seed=17)
    orig = cohort.runs[0]
    p_v02 = tmp_path / "sample_v02.mzML.parquet"
    write_parquet_run(orig, p_v02, robust_key="MTBLS/MTBLS999/sample_v02.mzML")
    reloaded = read_parquet_run(p_v02.read_bytes(), run_id=orig.run_id, load_ms2=True, polarity="pos", mass_analyzer="orbitrap")
    assert reloaded.n_scans == orig.n_scans
    assert reloaded.n_centroids == orig.n_centroids
    assert len(reloaded.ms2_spectra) == len(orig.ms2_spectra)
    assert reloaded.polarity == "positive"
    assert reloaded.mass_analyzer == "orbitrap"
    assert np.allclose(reloaded.scan_rts_sec, orig.scan_rts_sec, atol=1e-5)
    assert np.allclose(reloaded.mz, orig.mz, atol=1e-6)

    # 2. v0.1.0 schema (MS1-only, no ms_level column, rt in minutes + rt_s) + profile auto-centroiding
    mz_grid = np.linspace(150.0, 152.0, 1001, dtype=np.float64)
    prof_int = (20_000.0 * np.exp(-0.5 * ((mz_grid - 150.5) / 0.005) ** 2)).astype(np.float64)
    prof_int[prof_int < 5.0] = 0.0  # zero-padded baseline characteristic of profile Parquet exports
    t_v01 = pa.table(
        {
            "robust_key": pa.array(["ST/ST999/prof.mzML"] * 3, type=pa.string()),
            "scan_id": pa.array([1, 2, 3], type=pa.int32()),
            "rt": pa.array([0.5, 1.0, 1.5], type=pa.float64()),
            "rt_unit": pa.array(["minute"] * 3, type=pa.string()),
            "rt_s": pa.array([30.0, 60.0, 90.0], type=pa.float64()),
            "tic": pa.array([1e6] * 3, type=pa.float64()),
            "mz_array": pa.array([mz_grid, mz_grid, mz_grid], type=pa.list_(pa.float64())),
            "intensity_array": pa.array([prof_int, prof_int, prof_int], type=pa.list_(pa.float64())),
            "n_peaks": pa.array([1001] * 3, type=pa.int32()),
        }
    )
    p_v01 = tmp_path / "sample_v01_prof.mzML.parquet"
    pq.write_table(t_v01, p_v01, compression="zstd")
    r_prof = read_parquet_run(p_v01, is_profile_hint=None)
    assert r_prof.was_profile is True
    assert r_prof.n_scans == 3
    assert r_prof.n_centroids == 3  # 1 clean centroid peak per scan
    assert float(r_prof.mz[0]) == pytest.approx(150.5, abs=1e-3)


