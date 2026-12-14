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


