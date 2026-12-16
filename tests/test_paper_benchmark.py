"""Unit tests for the publication-grade Phase 1 feature-detection benchmark suite."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd

from chromafm.benchmarks.competitors import (
    CompetitorOutput,
    align_qalgorithms_csvs,
    build_mzmine_batch_xml,
    parse_asari_table,
    parse_masscube_table,
    parse_mzmine_csv,
    parse_xcms_csv,
)
from chromafm.benchmarks.paper_metrics import (
    compute_pairwise_matched_cv_matrix,
    score_mtbls733_benchmark,
    score_real_cohort,
    score_synthetic_cohort,
)
from chromafm.benchmarks.synthetic import generate_synthetic_cohort


def test_competitor_table_parsers(tmp_path: Path) -> None:
    sids = ["QC_01", "QC_02", "Bio_01"]

    # 1. asari TSV parser
    asari_p = tmp_path / "preferred_Feature_table.tsv"
    pd.DataFrame(
        {
            "id_number": ["F1", "F2"],
            "mz": [175.119, 312.154],
            "rtime": [55.0, 125.0],
            "emp_compound": ["E1", "E1"],
            "QC_01": [1000.0, 2000.0],
            "QC_02": [1050.0, 1950.0],
            "Bio_01": [800.0, 2500.0],
        }
    ).to_csv(asari_p, sep="\t", index=False)
    mzs, rts, areas, n_cmpd = parse_asari_table(asari_p, sids, expected_rt_max_sec=240.0)
    assert mzs.shape == (2,)
    assert np.allclose(rts, [55.0, 125.0])
    assert areas.shape == (3, 2)
    assert areas[0, 1] == 2000.0
    assert n_cmpd == 1

    # 2. MassCube table parser (RT in minutes -> auto-converted to seconds!)
    mc_p = tmp_path / "aligned_feature_table.txt"
    pd.DataFrame(
        {
            "m/z": [175.119, 312.154],
            "RT": [1.5, 2.5],  # minutes!
            "QC_01.mzML": [900.0, 1800.0],
            "QC_02.mzML": [950.0, 1750.0],
            "Bio_01.mzML": [700.0, 2100.0],
        }
    ).to_csv(mc_p, sep="\t", index=False)
    mzs, rts, areas, _ = parse_masscube_table(mc_p, sids, expected_rt_max_sec=300.0)
    assert np.allclose(rts, [90.0, 150.0])
    assert areas[2, 0] == 700.0

    # 3. MZmine modular CSV parser (minutes -> seconds, Peak area columns)
    mz_p = tmp_path / "mzmine_out.csv"
    pd.DataFrame(
        {
            "id": [1, 2],
            "mz": [175.119, 312.154],
            "rt": [1.0, 2.0],
            "datafile:QC_01.mzML:area": [1100.0, 2200.0],
            "datafile:QC_02.mzML:area": [1120.0, 2180.0],
            "datafile:Bio_01.mzML:area": [900.0, 2600.0],
        }
    ).to_csv(mz_p, index=False)
    mzs, rts, areas, _ = parse_mzmine_csv(mz_p, sids, expected_rt_max_sec=240.0)
    assert np.allclose(rts, [60.0, 120.0])
    assert areas[1, 0] == 1120.0

    # 4. XCMS standardized CSV parser
    xc_p = tmp_path / "xcms_features.csv"
    pd.DataFrame(
        {
            "mz": [175.119, 312.154],
            "rt_sec": [55.5, 124.5],
            "QC_01": [1010.0, 2010.0],
            "QC_02": [1020.0, 1990.0],
            "Bio_01": [820.0, 2400.0],
        }
    ).to_csv(xc_p, index=False)
    mzs, rts, areas = parse_xcms_csv(xc_p, sids, expected_rt_max_sec=240.0)
    assert np.allclose(rts, [55.5, 124.5])
    assert areas[0, 0] == 1010.0

    # 5. qAlgorithms single-file CSV cohort alignment
    qa1 = tmp_path / "QC_01_features.csv"
    qa2 = tmp_path / "QC_02_features.csv"
    pd.DataFrame({"mz": [175.1190, 312.1540], "retentionTime": [55.0, 125.0], "area": [1000.0, 2000.0]}).to_csv(qa1, index=False)
    pd.DataFrame({"mz": [175.1195, 312.1542], "retentionTime": [56.0, 124.5], "area": [1050.0, 1980.0]}).to_csv(qa2, index=False)
    mzs, rts, areas = align_qalgorithms_csvs({"QC_01": qa1, "QC_02": qa2}, sids)
    assert mzs.size == 2
    assert areas[0, 0] == 1000.0 and areas[1, 0] == 1050.0 and areas[2, 0] == 0.0

    # 6. MZmine XML batch builder produces well-formed XML
    xml_str = build_mzmine_batch_xml([tmp_path / "a.mzML", tmp_path / "b.mzML"], tmp_path / "out.csv", analyzer="orbitrap")
    assert "ModularADAPChromatogramBuilderModule" in xml_str
    assert "CSVExportModularModule" in xml_str


def test_real_cohort_and_pairwise_matched_cv_scoring() -> None:
    sids = ["QC1", "QC2", "QC3", "QC4", "Dil100", "Dil50", "Dil25", "Blank1"]
    mzs = np.array([200.1000, 201.103355, 350.2000], dtype=np.float64)
    rts = np.array([60.0, 60.2, 120.0], dtype=np.float64)

    # Tool A: low QC CV (~2%), linear dilution, 13C pair (200.1 & 201.103355)
    areas_a = np.array(
        [
            [1000, 200, 5000],
            [1020, 204, 4950],
            [980, 196, 5050],
            [1010, 202, 5010],
            [1000, 200, 5000],
            [500, 100, 2500],
            [250, 50, 1250],
            [0, 0, 10],
        ],
        dtype=np.float64,
    )
    # Tool B: noisier QC CV (~25%) on exact same peaks
    areas_b = areas_a.copy()
    areas_b[:4] = np.array(
        [
            [700, 150, 3500],
            [1300, 250, 6500],
            [800, 160, 4000],
            [1200, 240, 6000],
        ],
        dtype=np.float64,
    )

    out_a = CompetitorOutput(tool="chromafm_peak_gat", status="ok", wall_sec=2.0, peak_rss_mb=512.0, mzs=mzs, rts_sec=rts, areas=areas_a, sample_ids=sids)
    out_b = CompetitorOutput(tool="asari", status="ok", wall_sec=5.0, peak_rss_mb=800.0, mzs=mzs + 0.0002, rts_sec=rts + 0.3, areas=areas_b, sample_ids=sids)

    sc_a = score_real_cohort(
        out_a,
        qc_idxs=[0, 1, 2, 3],
        blank_idxs=[7],
        dilution_pairs=[(4, 1.0), (5, 0.5), (6, 0.25)],
        ms2_triggers=[(200.1001, 60.5), (500.5000, 180.0)],
        fwhm_sec=3.0,
    )
    assert sc_a["n_c13_pairs"] == 1
    assert sc_a["ms2_precursor_recall"] == 0.5
    assert sc_a["qc_median_cv"] < 0.05
    assert sc_a["qc_n_under_20"] == 3
    assert sc_a["dil_median_r2"] > 0.999
    assert abs(sc_a["dil_median_slope"] - 1.0) < 0.01

    pw = compute_pairwise_matched_cv_matrix({"chromafm_peak_gat": out_a, "asari": out_b}, qc_idxs=[0, 1, 2, 3], fwhm_sec=3.0)
    pair = pw["chromafm_peak_gat"]["asari"]
    assert pair["overlap_n"] == 3
    assert pair["win_rate_self"] == 1.0
    assert pair["median_cv_self"] < pair["median_cv_other"]


def test_mtbls733_differential_and_figures(tmp_path: Path) -> None:
    sids = [f"SA_{i}" for i in range(1, 6)] + [f"SB_{i}" for i in range(1, 6)]
    rng = np.random.default_rng(0)
    mzs = np.array([150.05, 250.10, 350.15, 450.20], dtype=np.float64)
    rts = np.array([40.0, 80.0, 120.0, 160.0], dtype=np.float64)

    # Feature 0 & 1 are strongly differential (4x up, 4x down); Feature 2 & 3 are unchanged (1x)
    base_sa = np.array([4000.0, 1000.0, 2000.0, 3000.0])
    base_sb = np.array([1000.0, 4000.0, 2000.0, 3000.0])
    areas_a = np.vstack([base_sa * rng.normal(1.0, 0.03, (5, 4)), base_sb * rng.normal(1.0, 0.03, (5, 4))])
    areas_b = np.vstack([base_sa * rng.normal(1.0, 0.06, (5, 4)), base_sb * rng.normal(1.0, 0.06, (5, 4))])

    out_a = CompetitorOutput(tool="chromafm_peak_gat", status="ok", wall_sec=3.0, peak_rss_mb=400.0, mzs=mzs, rts_sec=rts, areas=areas_a, sample_ids=sids)
    out_b = CompetitorOutput(tool="xcms", status="ok", wall_sec=12.0, peak_rss_mb=1200.0, mzs=mzs + 0.0001, rts_sec=rts + 0.5, areas=areas_b, sample_ids=sids)

    truth = [
        {"mz": 150.05, "rt_sec": 40.0, "true_log2fc": 2.0, "is_diff": 1.0},
        {"mz": 250.10, "rt_sec": 80.0, "true_log2fc": -2.0, "is_diff": 1.0},
        {"mz": 350.15, "rt_sec": 120.0, "true_log2fc": 0.0, "is_diff": 0.0},
        {"mz": 450.20, "rt_sec": 160.0, "true_log2fc": 0.0, "is_diff": 0.0},
    ]
    res = score_mtbls733_benchmark({"chromafm_peak_gat": out_a, "xcms": out_b}, sa_idxs=[0, 1, 2, 3, 4], sb_idxs=[5, 6, 7, 8, 9], truth_table=truth)
    ma = res["tools"]["chromafm_peak_gat"]
    assert ma["gt_recall"] == 1.0
    assert ma["gt_diff_f1"] == 1.0
    assert ma["gt_log2fc_r"] > 0.99
    assert res["n_consensus_refs"] == 4

    # Synthetic ground-truth stratified scoring + end-to-end figure & markdown generation
    cohort = generate_synthetic_cohort(n_bio=4, n_qc=3, n_blank=1, n_background_peaks=6, seed=7)
    t_mz = np.array([t.mz for t in cohort.truths])
    t_rt = np.array([t.apex_rt_sec for t in cohort.truths])
    t_ar = np.stack([t.true_areas for t in cohort.truths], axis=1)
    perfect = CompetitorOutput(tool="chromafm_peak_gat", status="ok", wall_sec=1.5, peak_rss_mb=300.0, mzs=t_mz, rts_sec=t_rt, areas=t_ar, sample_ids=[r.run_id for r in cohort.runs])
    syn_sc = score_synthetic_cohort(perfect, cohort)
    assert syn_sc["f1"] == 1.0
    assert syn_sc["asymmetric_recall"] == 1.0
    assert syn_sc["coeluting_recall"] == 1.0

    # Smoke-test markdown rendering & publication figures
    scripts_dir = Path(__file__).resolve().parents[1] / "scripts"
    sys.path.insert(0, str(scripts_dir))
    import paper_benchmark_phase1 as pbp
    import plot_phase1_paper_figures as pf

    fake_report = {
        "timestamp_utc": "2026-12-16T00:00:00Z",
        "n_excluded_ssl_studies": 375,
        "leakage_detected": False,
        "tools_requested": ["chromafm_peak_gat", "xcms"],
        "pillar1_mtbls733": res,
        "pillar2_real": {
            "MT02_HILIC_POS": {
                "analyzer": "orbitrap",
                "polarity": "positive",
                "n_runs": 8,
                "tools": {
                    "chromafm_peak_gat": score_real_cohort(out_a, qc_idxs=[0, 1, 2, 3], ms2_triggers=[(150.05, 40.2)], fwhm_sec=3.0),
                    "xcms": score_real_cohort(out_b, qc_idxs=[0, 1, 2, 3], ms2_triggers=[(150.05, 40.2)], fwhm_sec=3.0),
                },
                "pairwise_matched_qc": compute_pairwise_matched_cv_matrix({"chromafm_peak_gat": out_a, "xcms": out_b}, qc_idxs=[0, 1, 2, 3]),
            }
        },
        "pillar3_synthetic": {"Synthetic_ORBITRAP": {"n_truth": len(cohort.truths), "tools": {"chromafm_peak_gat": syn_sc}}},
    }
    md = pbp.render_markdown_report(fake_report)
    assert "Pillar 1" in md and "Pillar 2" in md and "Pillar 3" in md
    figs = pf.generate_all_figures(fake_report, tmp_path / "figs")
    assert len(figs) == 5
    for fp in figs:
        assert fp.exists() and fp.stat().st_size > 10_000


def test_run_chromafm_competitor_end_to_end(tmp_path: Path) -> None:
    from chromafm.benchmarks.competitors import run_chromafm_competitor
    from chromafm.extractor.io import write_mzml

    cohort = generate_synthetic_cohort(n_bio=3, n_qc=2, n_blank=1, n_background_peaks=4, seed=11)
    mzml_dir = tmp_path / "mzml"
    mzml_dir.mkdir()
    for run in cohort.runs:
        write_mzml(run, mzml_dir / f"{run.run_id}.mzML", compress=True)
    sids = [r.run_id for r in cohort.runs]
    out = run_chromafm_competitor(mzml_dir, tmp_path / "out", "TEST_SYN", sids, mode="physics", workers=1)
    assert out.status == "ok", out.error
    assert out.n_features > 0
    assert out.areas.shape == (len(sids), out.n_features)
    assert out.extra["fwhm_sec"] > 0.0
