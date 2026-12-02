"""Smoke tests verifying ChromaFM schemas, metrology helpers, and benchmark metrics."""

import numpy as np
import pytest

from chromafm.benchmarks.metrics import compute_dilution_linearity, compute_pooled_qc_rsd
from chromafm.corpus.schema import InjectionRole, ModalityTag, RunMetadata
from chromafm.extractor.metrology import StudyMetrology


def test_run_metadata_schema() -> None:
    meta = RunMetadata(
        run_id="MTBLS0001_01",
        study_id="MTBLS0001",
        repository="metabolights",
        filename="sample_01.mzML",
        biospecimen_id="SUBJ_01",
        role=InjectionRole.BIOLOGICAL,
        modality=ModalityTag(
            instrument_model="Orbitrap Exploris 480",
            mass_analyzer="orbitrap",
            polarity="positive",
            chromatography="hilic",
            has_dda_ms2=True,
        ),
    )
    assert meta.role == InjectionRole.BIOLOGICAL
    assert meta.modality.has_dda_ms2 is True


def test_study_metrology_scaling() -> None:
    orbitrap = StudyMetrology(
        mass_error_ppm_median=2.0,
        mass_error_ppm_p95=5.0,
        noise_floor_mad=120.0,
        median_fwhm_sec=6.5,
        scan_rate_hz=4.0,
        analyzer_scaling_exponent=0.5,
    )
    tol_400 = float(orbitrap.expected_mz_sigma_da(400.0))
    tol_1600 = float(orbitrap.expected_mz_sigma_da(1600.0))
    assert tol_400 == pytest.approx(400.0 * 2e-6)
    # At 4x m/z with Orbitrap 0.5 scaling, Da tolerance grows by 4 * sqrt(4) = 8x
    assert tol_1600 == pytest.approx(8.0 * tol_400)


def test_pooled_qc_rsd_and_dilution_linearity() -> None:
    qc = np.array([[100.0, 50.0], [100.0, 100.0], [100.0, 150.0]])
    rsd = compute_pooled_qc_rsd(qc)
    assert rsd[0] == pytest.approx(0.0)
    assert rsd[1] == pytest.approx(0.5)

    dilutions = np.array([1.0, 0.5, 0.25, 0.125])
    areas = np.column_stack([dilutions * 1000.0, np.array([10.0, 50.0, 20.0, 40.0])])
    r2 = compute_dilution_linearity(areas, dilutions)
    assert r2[0] == pytest.approx(1.0)
    assert r2[1] < 0.2
