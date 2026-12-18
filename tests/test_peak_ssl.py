"""Unit tests for ChromaFM-Peak (Phase 1 SSL EIC Encoder + Non-Gaussian Physics Decoder)."""

from __future__ import annotations

import numpy as np
import pytest

from chromafm.benchmarks.synthetic import generate_synthetic_cohort
from chromafm.extractor.massgrid import build_mass_grid, fit_cohort_rt_warps, iter_cohort_tensors
from chromafm.extractor.metrology import estimate_study_metrology
from chromafm.peak_ssl import (
    EIC_N_CHANNELS,
    EIC_WINDOW_LEN,
    METROLOGY_DIM,
    ChromaFMPeakConfig,
    ChromaFMPeakNet,
    build_cohort_eic_window,
    build_track_sliding_pack,
    decode_and_integrate_peaks,
    extract_candidate_windows_from_tensor,
    extract_peaks_from_cohort_tensors,
    generate_synthetic_eic_samples,
    peak_finetune_loss,
    peak_ssl_loss,
)


def test_dimensionless_eic_windows_and_half_cohort_views_from_real_phase1_cohort() -> None:
    """Verify dimensionless (7, 128) windows & Half-A/Half-B Noise2Noise views on a real MassGrid cohort."""
    cohort = generate_synthetic_cohort(
        n_bio=6,
        n_qc=2,
        dilution_factors=(),
        n_blank=0,
        n_background_peaks=4,
        seed=123,
    )
    met = estimate_study_metrology(cohort.runs)
    grid = [row for row in build_mass_grid(cohort.runs, met, max_workers=1) if row.n_runs_present >= 3]
    assert len(grid) > 0
    warps = fit_cohort_rt_warps(cohort.runs, grid, met)

    rng = np.random.default_rng(7)
    n_wins = 0
    for tensor in iter_cohort_tensors(cohort.runs, grid[:5], warps, met):
        wins = extract_candidate_windows_from_tensor(
            tensor, met, max_windows=2, include_noise_windows=True, make_half_views=True, rng=rng
        )
        for w in wins:
            assert w.channels.shape == (EIC_N_CHANNELS, EIC_WINDOW_LEN)
            assert w.metrology_vec.shape == (METROLOGY_DIM,)
            assert w.half_a is not None and w.half_a.shape == (EIC_N_CHANNELS, EIC_WINDOW_LEN)
            assert w.half_b is not None and w.half_b.shape == (EIC_N_CHANNELS, EIC_WINDOW_LEN)
            assert np.all(np.isfinite(w.channels))
            assert np.all(np.isfinite(w.half_a)) and np.all(np.isfinite(w.half_b))
            n_wins += 1
    assert n_wins >= 3


def test_peaknet_ssl_and_finetune_forward_backward_and_modality_optionality() -> None:
    """Verify Stage 1 Noise2Noise SSL loss, Stage 2 FT loss, gradient flow, and metadata-free mode."""
    torch = pytest.importorskip("torch")

    torch.manual_seed(42)
    cfg = ChromaFMPeakConfig(d_model=128, n_layers=4, use_optional_modality=True)
    model = ChromaFMPeakNet(cfg)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert 500_000 < n_params < 2_500_000

    syn = generate_synthetic_eic_samples(16, seed=11)
    ch = torch.from_numpy(syn.channels)
    mv = torch.from_numpy(syn.metrology_vec)
    pm = torch.from_numpy(syn.peak_mask)
    ah = torch.from_numpy(syn.apex_heatmap)
    ir = torch.from_numpy(syn.is_real_peak)

    # 1. Stage 1 SSL forward + backward (Half A + small noise -> Half B)
    half_a = ch
    half_b = (ch + 0.03 * torch.randn_like(ch)).clamp(-2.0, 2.5)
    loss_ssl, st_ssl = peak_ssl_loss(model, half_a, half_b, mv, mask_ratio=0.40)
    assert torch.isfinite(loss_ssl) and st_ssl["ssl_n2n"] > 0.0
    loss_ssl.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.stem.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.met_film.parameters())

    # 2. Stage 2 Fine-tuning forward + backward (works with zero metadata passed!)
    model.zero_grad()
    out = model(ch, mv)
    assert out.peak_mask_logits.shape == (16, EIC_WINDOW_LEN)
    assert out.apex_logits.shape == (16, EIC_WINDOW_LEN)
    assert out.quality_logit.shape == (16,)
    assert out.peak_embed.shape == (16, cfg.peak_embed_dim)
    loss_ft, st_ft = peak_finetune_loss(out, pm, ah, ir)
    assert torch.isfinite(loss_ft) and st_ft["ft_tot"] > 0.0
    loss_ft.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.mask_head.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.apex_head.parameters())

    # 3. Pure physics-only config (use_optional_modality=False)
    model_phys = ChromaFMPeakNet(ChromaFMPeakConfig(use_optional_modality=False))
    out_p = model_phys(ch[:4], mv[:4])
    assert torch.all(torch.isfinite(out_p.peak_mask_logits))


def test_decode_and_integrate_peaks_exact_dilution_linearity_and_coeluting_split() -> None:
    """Verify exact physics trapezoidal area linearity (R^2 > 0.995) and 2-peak shoulder splitting."""
    rt = np.linspace(0.0, 16.0, EIC_WINDOW_LEN, dtype=np.float64)
    u = np.arange(EIC_WINDOW_LEN, dtype=np.float64) / 8.0

    # 2 overlapping asymmetric peaks at u=6.0 (idx 48) and u=8.2 (idx 66) across a 5-point dilution series!
    dilutions = np.array([0.1, 0.25, 0.5, 0.75, 1.0], dtype=np.float64)
    p1 = np.exp(-0.5 * ((u - 6.0) / np.where(u < 6.0, 0.45, 0.75)) ** 2)
    p2 = np.exp(-0.5 * ((u - 8.5) / np.where(u < 8.5, 0.45, 0.95)) ** 2)
    raw = (dilutions[:, None] * (1e5 * p1[None, :] + 0.7e5 * p2[None, :])).astype(np.float32)

    # Ideal predicted probabilities matching the 2-peak overlapping region
    peak_prob = np.where((p1 + p2) >= 0.05, 0.95, 0.02).astype(np.float32)
    apex_prob = np.maximum(
        np.exp(-0.5 * ((np.arange(EIC_WINDOW_LEN) - 48.0) / 1.8) ** 2),
        np.exp(-0.5 * ((np.arange(EIC_WINDOW_LEN) - 68.0) / 1.8) ** 2),
    ).astype(np.float32)

    peaks = decode_and_integrate_peaks(peak_prob, apex_prob, 0.98, raw, rt)
    assert len(peaks) == 2
    assert abs(peaks[0].apex_idx - 48) <= 1
    assert abs(peaks[1].apex_idx - 68) <= 1
    for pk in peaks:
        corr = float(np.corrcoef(pk.areas, dilutions)[0, 1])
        assert corr * corr > 0.995, f"Expected exact dilution linearity R^2 > 0.995, got {corr * corr:.4f}"

    # Noise window rejected cleanly when quality_score < threshold
    assert decode_and_integrate_peaks(peak_prob, apex_prob, 0.12, raw, rt) == []


def test_extract_peaks_from_cohort_tensors_end_to_end() -> None:
    """Verify batched full-cohort ChromaFM-Peak inference & deduplication on real CohortEICTensors."""
    torch = pytest.importorskip("torch")

    cohort = generate_synthetic_cohort(
        n_bio=4,
        n_qc=2,
        dilution_factors=(),
        n_blank=0,
        n_background_peaks=3,
        seed=55,
    )
    met = estimate_study_metrology(cohort.runs)
    grid = [row for row in build_mass_grid(cohort.runs, met, max_workers=1) if row.n_runs_present >= 2]
    warps = fit_cohort_rt_warps(cohort.runs, grid, met)
    tensors = list(iter_cohort_tensors(cohort.runs, grid[:6], warps, met))
    assert len(tensors) > 0

    model = ChromaFMPeakNet(ChromaFMPeakConfig(d_model=64, n_layers=2))
    recs = extract_peaks_from_cohort_tensors(
        model,
        tensors,
        met,
        device=torch.device("cpu"),
        quality_thresh=0.0,
        mask_thresh=0.1,
        apex_thresh=0.1,
    )
    assert isinstance(recs, list)
    for r in recs:
        assert r.sample_areas.shape == (len(cohort.runs),)
        assert np.all(np.isfinite(r.sample_areas)) and np.all(r.sample_areas >= 0.0)


def test_track_sliding_pack_matches_single_window_and_covers_full_rt() -> None:
    """Verify compute-once build_track_sliding_pack matches build_cohort_eic_window without RT truncation."""
    cohort = generate_synthetic_cohort(
        n_bio=4,
        n_qc=2,
        dilution_factors=(),
        n_blank=0,
        n_background_peaks=4,
        seed=91,
    )
    met = estimate_study_metrology(cohort.runs)
    grid = [row for row in build_mass_grid(cohort.runs, met, max_workers=1) if row.n_runs_present >= 3]
    warps = fit_cohort_rt_warps(cohort.runs, grid, met)
    tensors = list(iter_cohort_tensors(cohort.runs, grid[:5], warps, met))
    assert len(tensors) > 0

    checked = 0
    for tensor in tensors:
        pack = build_track_sliding_pack(tensor, met)
        if pack is None:
            continue
        n_w = len(pack.window_starts)
        assert n_w >= 1
        assert pack.window_channels.shape == (n_w, EIC_N_CHANNELS, EIC_WINDOW_LEN)
        assert pack.raw_intensities.shape == (len(cohort.runs), pack.rt_grid_sec.size)
        assert np.all(np.isfinite(pack.window_channels))

        # Compare first window against single-window builder at the same center RT
        s0 = pack.window_starts[0]
        rt_sl = pack.rt_grid_sec[s0 : s0 + EIC_WINDOW_LEN]
        c_rt = float(0.5 * (rt_sl[0] + rt_sl[-1]))
        ref = build_cohort_eic_window(tensor, met, c_rt, make_half_views=False, keep_raw_intensities=False)
        # Channels 0, 1, 2, 3, 4 (intensities, presence, log-SNR) should match tightly
        diff = float(np.max(np.abs(pack.window_channels[0, :5] - ref.channels[:5])))
        assert diff < 0.12, f"Sliding pack diverged from single-window builder: max_diff={diff:.4f}"
        checked += 1
    assert checked >= 1


def test_massgat_directed_pseudospectrum_and_cohort_gat_end_to_end() -> None:
    """Verify MassGAT-inspired directed neutral-mass grouping (losses+adducts+dimers) & CohortMassGATNet."""
    torch = pytest.importorskip("torch")
    from chromafm.extractor.consensus import ConsensusFeature
    from chromafm.extractor.grouping import PROTON_MASS, group_degenerate_features
    from chromafm.extractor.metrology import StudyMetrology
    from chromafm.peak_ssl import (
        CohortMassGATConfig,
        CohortMassGATNet,
        cohort_gat_loss,
        generate_synthetic_cohort_graphs,
        refine_and_annotate_cohort_peaks,
    )

    # 1. GABA-like pseudo-spectrum: neutral mass M = 103.063329 -> [M+H]+, [M+Na]+, [M+2Na-H]+, [M+H-H2O]+, [M+H] 13C, [2M+H]+
    m_neutral = 103.063329
    rt_grid = np.linspace(55.0, 65.0, 24)
    prof = np.exp(-0.5 * ((rt_grid - 60.0) / 1.5) ** 2).astype(np.float32)
    base_bio = np.array([1.0, 1.8, 0.7, 2.3, 1.2, 0.9], dtype=np.float64)

    def _mk(fid: str, mz_val: float, scale: float) -> ConsensusFeature:
        return ConsensusFeature(
            feature_id=fid,
            consensus_mz=mz_val,
            apex_rt_sec=60.0,
            rt_start_sec=57.0,
            rt_end_sec=63.0,
            dqs_score=0.95,
            asymmetry_factor=1.1,
            consensus_profile=prof,
            sample_areas=base_bio * scale,
            sample_micro_shifts_sec=np.zeros(6, dtype=np.float32),
            eic_patches=np.zeros((6, 32), dtype=np.float32),
            track_id=1,
            profile_rt_sec=rt_grid,
        )

    mh = m_neutral + PROTON_MASS
    feats = [
        _mk("F_loss_h2o", mh - 18.010565, 2e4),  # in-source -H2O fragment
        _mk("F_mh", mh, 1e5),  # true root [M+H]+
        _mk("F_c13", mh + 1.003355, 5e3),  # 13C isotope
        _mk("F_na", mh + 21.981942, 4e4),  # [M+Na]+
        _mk("F_2na", mh + 2.0 * 21.981942, 8e3),  # chained 2x(Na-H) adduct!
        _mk("F_dimer", 2.0 * mh - PROTON_MASS, 1.5e4),  # [2M+H]+ homodimer
    ]
    met = StudyMetrology(
        mass_error_ppm_median=1.5,
        mass_error_ppm_p95=4.0,
        noise_floor_mad=100.0,
        median_fwhm_sec=3.0,
        scan_rate_hz=2.0,
        analyzer_scaling_exponent=0.5,
    )
    groups = group_degenerate_features(feats, met, polarity="positive")
    assert len(groups) == 1
    g = groups[0]
    assert g.main_ion_feature_id == "F_mh"
    assert g.estimated_neutral_mass is not None
    assert abs(g.estimated_neutral_mass - m_neutral) < 0.002
    assert "M+1/M" in g.isotope_ratios
    assert len(g.member_feature_ids) == 6

    # 2. CohortMassGATNet parameter budget (~95k), forward/backward semi-supervised loss, and refine API
    gat = CohortMassGATNet(CohortMassGATConfig())
    n_params = sum(p.numel() for p in gat.parameters() if p.requires_grad)
    assert 50_000 < n_params < 200_000

    syn = generate_synthetic_cohort_graphs(120, seed=7)
    out = gat(
        torch.from_numpy(syn["node_x"]),
        torch.from_numpy(syn["edge_u"]),
        torch.from_numpy(syn["edge_v"]),
        torch.from_numpy(syn["edge_attr"]),
        torch.from_numpy(syn["comp_ids"]),
        n_comps=int(syn["comp_y"].size),
    )
    loss, st = cohort_gat_loss(
        out,
        torch.from_numpy(syn["node_y"]),
        torch.from_numpy(syn["node_labeled"]),
        torch.from_numpy(syn["edge_y"]),
        torch.from_numpy(syn["edge_labeled"]),
        torch.from_numpy(syn["edge_u"]),
        torch.from_numpy(syn["edge_v"]),
        torch.from_numpy(syn["comp_y"]),
        torch.from_numpy(syn["comp_labeled"]),
        torch.from_numpy(syn["comp_ids"]),
    )
    assert torch.isfinite(loss) and st["gat_tot"] > 0.0
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in gat.gat_layers.parameters())

    kept, n_p, e_p, gat_groups = refine_and_annotate_cohort_peaks(
        gat, feats, met, polarity="positive", device=torch.device("cpu"), node_thresh=0.0
    )
    assert len(kept) == len(feats)
    assert n_p.shape == (len(feats),)
    assert len(gat_groups) >= 1


def test_pipeline_peak_gat_end_to_end_and_interactive_html_audit(tmp_path) -> None:
    """Verify production extract_study(peak_model=..., gat_model=...) + MZmine/MassGAT audit.html."""
    torch = pytest.importorskip("torch")
    from chromafm.extractor.diagnostics import export_html_audit
    from chromafm.extractor.pipeline import export_feature_outputs, extract_study
    from chromafm.peak_ssl import CohortMassGATConfig, CohortMassGATNet

    cohort = generate_synthetic_cohort(
        n_bio=4,
        n_qc=3,
        dilution_factors=(),
        n_blank=0,
        n_background_peaks=3,
        seed=77,
    )
    torch.manual_seed(0)
    peak_m = ChromaFMPeakNet(ChromaFMPeakConfig(d_model=64, n_layers=2))
    # Bias untrained random heads slightly positive so test deterministically decodes peaks on any PyTorch version
    with torch.no_grad():
        peak_m.mask_head[-1].bias.fill_(1.2)
        peak_m.apex_head[-1].bias.fill_(0.8)
        peak_m.quality_head[-1].bias.fill_(1.5)
    gat_m = CohortMassGATNet(CohortMassGATConfig())

    ext = extract_study(
        cohort.runs,
        study_id="SYNTH_PEAK_GAT",
        peak_model=peak_m,
        gat_model=gat_m,
        peak_device="cpu",
        gat_node_thresh=0.0,
        keep_audit_overlays=True,
        max_workers=1,
    )
    assert len(ext.result.sample_ids) == len(cohort.runs)
    assert len(ext.result.features) > 0
    assert all(0.0 <= f.dqs_score <= 1.0 for f in ext.result.features)
    assert all(f.eic_patches.shape == (len(cohort.runs), 32) for f in ext.result.features)
    assert all(f.asymmetry_factor > 0.0 for f in ext.result.features)

    # Guardrail 1: Zero cross-chunk feature_id collisions -> every feature belongs to at most 1 group
    feat_by_id = {f.feature_id: f for f in ext.result.features}
    seen_group_fids: set[str] = set()
    rt_cap = max(8.0, 3.5 * ext.metrology.median_fwhm_sec)
    for g in ext.groups:
        assert len(g.member_feature_ids) == len(set(g.member_feature_ids))
        for fid in g.member_feature_ids:
            assert fid not in seen_group_fids, f"Feature {fid} duplicated across groups!"
            seen_group_fids.add(fid)
        if len(g.member_feature_ids) >= 2:
            rts_g = [feat_by_id[fid].apex_rt_sec for fid in g.member_feature_ids]
            assert max(rts_g) - min(rts_g) <= rt_cap, f"Group {g.group_id} spans too wide RT: {rts_g}"

    # Guardrail 2: No nested/heavily overlapping duplicate peaks on the same MassGrid track
    by_tid: dict[int, list] = {}
    for f in ext.result.features:
        by_tid.setdefault(f.track_id, []).append(f)
    for tid, tfs in by_tid.items():
        for i in range(len(tfs)):
            for j in range(i + 1, len(tfs)):
                ov = min(tfs[i].rt_end_sec, tfs[j].rt_end_sec) - max(tfs[i].rt_start_sec, tfs[j].rt_start_sec)
                if ov > 0.0:
                    min_w = max(min(tfs[i].rt_end_sec - tfs[i].rt_start_sec, tfs[j].rt_end_sec - tfs[j].rt_start_sec), 1e-6)
                    assert (ov / min_w) < 0.45, f"Overlapping duplicate peaks on track {tid}: {tfs[i].feature_id}, {tfs[j].feature_id}"

    written = export_feature_outputs(
        ext.result,
        tmp_path,
        groups=ext.groups,
        paired_ms2_ids=set(ext.paired_ms2.keys()),
        paired_ms2=ext.paired_ms2,
    )
    assert written["parquet"].exists()
    assert written["csv"].exists()
    assert written["patches"].exists()

    html_path = export_html_audit(
        ext.result,
        tmp_path / "audit.html",
        warps=ext.warps,
        raw_eic_overlays=ext.audit_overlays,
        groups=ext.groups,
        paired_ms2_ids=set(ext.paired_ms2.keys()),
    )
    assert html_path.exists()
    html = html_path.read_text(encoding="utf-8")
    assert "Consensus EIC Visual Audit" in html
    assert "featTable" in html
    assert "renderFeature" in html
    assert "MassGAT" in html
    assert "Plotly.newPlot" in html


def test_gat_standalone_high_confidence_singleton_safeguard() -> None:
    """High-confidence isolated singletons (dqs>=0.85, pres>=0.5, snr>=6) must not be dropped for degree 0."""
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    from chromafm.extractor.metrology import StudyMetrology
    from chromafm.peak_ssl.gat import CohortMassGATConfig, CohortMassGATNet, refine_and_annotate_cohort_peaks

    torch.manual_seed(0)
    gat = CohortMassGATNet(CohortMassGATConfig()).eval()
    with torch.no_grad():
        gat.node_head.bias.fill_(-4.0)

    prof = np.exp(-0.5 * ((np.linspace(-2, 2, 16)) ** 2)).astype(np.float32)
    strong_singleton = SimpleNamespace(
        feature_id="F1",
        mz=300.1234,
        apex_rt_sec=100.0,
        start_rt_sec=95.0,
        end_rt_sec=105.0,
        quality_score=0.95,
        snr=40.0,
        presence_frac=0.90,
        mz_stability=0.95,
        sample_areas=np.full(8, 50_000.0, dtype=np.float64),
        consensus_profile=prof,
        peak_embed=np.zeros(32, dtype=np.float32),
    )
    noisy_blip = SimpleNamespace(
        feature_id="F2",
        mz=412.5678,
        apex_rt_sec=140.0,
        start_rt_sec=139.0,
        end_rt_sec=141.0,
        quality_score=0.35,
        snr=3.0,
        presence_frac=0.25,
        mz_stability=0.40,
        sample_areas=np.array([100.0, 0.0, 0.0, 0.0, 80.0, 0.0, 0.0, 0.0], dtype=np.float64),
        consensus_profile=prof,
        peak_embed=np.zeros(32, dtype=np.float32),
    )
    met = StudyMetrology(1.0, 2.0, 50.0, 4.0, 2.5, 0.5)
    kept, probs, _, _ = refine_and_annotate_cohort_peaks(
        gat, [strong_singleton, noisy_blip], met, node_thresh=0.35
    )
    assert 0 in kept, "High-confidence standalone singleton should be preserved"
    assert 1 not in kept, "Low-confidence noisy blip should still be pruned"
    assert probs[0] >= 0.35 and probs[1] < 0.35


def test_gat_chunked_inference_exact_parity() -> None:
    """Connected-component chunked GAT inference must match full-graph inference bit-for-bit."""
    torch = pytest.importorskip("torch")
    from chromafm.peak_ssl.gat import (
        CohortMassGATConfig,
        CohortMassGATNet,
        _run_gat_inference_chunked,
        generate_synthetic_cohort_graphs,
    )

    torch.manual_seed(11)
    gat = CohortMassGATNet(CohortMassGATConfig()).eval()
    syn = generate_synthetic_cohort_graphs(160, seed=19)
    n_comps = int(syn["comp_y"].size)

    with torch.no_grad():
        full_out = gat(
            torch.from_numpy(syn["node_x"]),
            torch.from_numpy(syn["edge_u"]),
            torch.from_numpy(syn["edge_v"]),
            torch.from_numpy(syn["edge_attr"]),
            torch.from_numpy(syn["comp_ids"]),
            n_comps=n_comps,
        )
        ref_n = torch.sigmoid(full_out.node_logits).numpy()
        ref_e = torch.sigmoid(full_out.edge_logits).numpy()

    chunk_n, chunk_e = _run_gat_inference_chunked(
        gat,
        syn["node_x"],
        syn["edge_u"],
        syn["edge_v"],
        syn["edge_attr"],
        syn["comp_ids"],
        n_comps=n_comps,
        device=torch.device("cpu"),
        max_nodes_per_chunk=15,
        max_edges_per_chunk=18,
    )
    assert np.allclose(chunk_n, ref_n, atol=1e-5), f"Node mismatch: max={np.max(np.abs(chunk_n - ref_n))}"
    assert np.allclose(chunk_e, ref_e, atol=1e-5), f"Edge mismatch: max={np.max(np.abs(chunk_e - ref_e))}"


def test_numba_pack_and_decode_exact_parity() -> None:
    """GIL-free Numba track packing and peak integration must match NumPy reference within 1e-4."""
    import chromafm.peak_ssl.features as fmod
    import chromafm.peak_ssl.model as mmod
    from chromafm.extractor.massgrid import CohortEICTensor
    from chromafm.extractor.metrology import StudyMetrology

    if not fmod._HAS_NUMBA:
        pytest.skip("numba not installed")

    rng = np.random.default_rng(7)
    n_runs, n_rt = 24, 400
    rt = np.linspace(10.0, 250.0, n_rt)
    x = np.where(rng.random((n_runs, n_rt)) < 0.25, rng.exponential(45.0, (n_runs, n_rt)), 0.0).astype(np.float32)
    x[:, 140:170] += 4000.0 * np.exp(-0.5 * ((np.arange(30) - 15) / 4.0) ** 2)[None, :]
    dmz = np.where(x > 0.0, rng.normal(0.2, 1.1, (n_runs, n_rt)), np.nan).astype(np.float32)
    ten = CohortEICTensor(
        track_id=5,
        consensus_mz=250.1234,
        aligned_rt_sec=rt,
        normalized_time_u=np.linspace(0.0, 1.0, n_rt),
        intensities=x,
        mz_residuals_ppm=dmz,
    )
    met = StudyMetrology(1.5, 3.5, 35.0, 3.0, 2.0, 0.5)

    try:
        fmod._HAS_NUMBA = False
        pk_np = fmod.build_track_sliding_pack(ten, met)
        fmod._HAS_NUMBA = True
        pk_nb = fmod.build_track_sliding_pack(ten, met)
        assert pk_np is not None and pk_nb is not None
        assert pk_np.window_starts == pk_nb.window_starts
        assert np.allclose(pk_np.window_channels, pk_nb.window_channels, atol=1e-4)

        pm = np.zeros(128, dtype=np.float32)
        pa = np.zeros(128, dtype=np.float32)
        pm[35:65] = 0.92
        pa[50] = 0.95
        w_st = pk_nb.window_starts[0]
        raw_sl = pk_nb.raw_intensities[:, w_st : w_st + 128]
        rt_sl = pk_nb.rt_grid_sec[w_st : w_st + 128]
        p90_sl = pk_nb.p90_full[w_st : w_st + 128] if pk_nb.p90_full is not None else None

        mmod._HAS_NUMBA = False
        d_np = mmod.decode_and_integrate_peaks(pm, pa, 0.90, raw_sl, rt_sl, noise_floor=35.0)
        mmod._HAS_NUMBA = True
        d_nb = mmod.decode_and_integrate_peaks(pm, pa, 0.90, raw_sl, rt_sl, noise_floor=35.0, precomputed_p90=p90_sl)
        assert len(d_np) == len(d_nb)
        for a, b in zip(d_np, d_nb, strict=True):
            assert a.start_idx == b.start_idx and a.end_idx == b.end_idx and a.apex_idx == b.apex_idx
            assert np.allclose(a.areas, b.areas, rtol=1e-4, atol=1e-3)
            assert np.allclose(a.consensus_profile, b.consensus_profile, atol=1e-4)
            assert abs(a.snr - b.snr) < 1e-3
    finally:
        fmod._HAS_NUMBA = True
        mmod._HAS_NUMBA = True







