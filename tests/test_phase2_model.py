"""Unit tests for Phase 2 continuous-physics tokenizer, Sinkhorn OT alignment, Set Transformer, and guardrailed losses."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from chromafm.benchmarks.synthetic import generate_synthetic_cohort
from chromafm.extractor.io import write_mzml
from chromafm.extractor.pipeline import extract_directory
from chromafm.model.alignment import align_feature_sets_sinkhorn, evaluate_zero_shot_alignment
from chromafm.model.tokenizer import compute_kendrick_mass_defect, tokenize_extracted_assay


def test_tokenize_extracted_assay_and_within_study_scaling(tmp_path: Path) -> None:
    cohort = generate_synthetic_cohort(
        n_bio=3,
        n_qc=2,
        dilution_factors=(),
        n_blank=1,
        n_background_peaks=5,
        seed=99,
    )
    raw_dir = tmp_path / "raw"
    for r in cohort.runs:
        write_mzml(r, raw_dir / f"{r.run_id}.mzML", compress=True)

    out_dir = tmp_path / "MTBLS_P2__rp_pos"
    extract_directory(raw_dir, out_dir, study_id="MTBLS_P2", assay_id="rp_pos", max_workers=1)

    tokens = tokenize_extracted_assay(out_dir, max_tokens=64, min_dqs=0.20, include_blanks=False)
    # 3 bio + 2 QC = 5 runs (1 blank excluded)
    assert len(tokens) == 5
    for tok in tokens:
        assert tok.study_id == "MTBLS_P2"
        assert tok.role != "blank"
        m = tok.mz.shape[0]
        assert m > 0
        assert tok.kmd is not None and np.all((tok.kmd >= -0.51) & (tok.kmd <= 0.51))
        assert float(np.min(tok.relative_rt)) >= 0.0 and float(np.max(tok.relative_rt)) <= 1.0
        assert tok.eic_patches is not None and tok.eic_patches.shape == (m, 32)
        assert tok.isotope_features is not None and tok.isotope_features.shape == (m, 12)
        assert np.all(np.isfinite(tok.normalized_abundance))


def test_compound_deduplication_and_empirical_isotope_ratios(tmp_path: Path) -> None:
    import pandas as pd

    adir = tmp_path / "STUDY_DEDUP__rp_pos"
    adir.mkdir(parents=True)
    # 1 compound group G001 with 4 degenerate ions + 1 singleton S001 -> must collapse to 2 tokens!
    fdf = pd.DataFrame(
        [
            {
                "feature_id": "F_MH",
                "mz": 300.1234,
                "rt_sec": 120.0,
                "dqs": 0.95,
                "asymmetry": 1.2,
                "mz_stability": 0.99,
                "is_deconvolved": False,
                "group_id": "G001",
                "adduct": "[M+H]+",
                "datafile:run1:area": 1000.0,
                "datafile:run2:area": 2000.0,
            },
            {
                "feature_id": "F_M1",
                "mz": 301.1268,
                "rt_sec": 120.1,
                "dqs": 0.90,
                "asymmetry": 1.2,
                "mz_stability": 0.98,
                "is_deconvolved": False,
                "group_id": "G001",
                "adduct": "[M+13C]",
                "datafile:run1:area": 150.0,
                "datafile:run2:area": 300.0,
            },
            {
                "feature_id": "F_M2",
                "mz": 302.1301,
                "rt_sec": 120.1,
                "dqs": 0.85,
                "asymmetry": 1.1,
                "mz_stability": 0.97,
                "is_deconvolved": False,
                "group_id": "G001",
                "adduct": "[M+2]",
                "datafile:run1:area": 40.0,
                "datafile:run2:area": 80.0,
            },
            {
                "feature_id": "F_NA",
                "mz": 322.1053,
                "rt_sec": 120.0,
                "dqs": 0.92,
                "asymmetry": 1.1,
                "mz_stability": 0.99,
                "is_deconvolved": False,
                "group_id": "G001",
                "adduct": "[M+Na]+",
                "datafile:run1:area": 350.0,
                "datafile:run2:area": 700.0,
            },
            {
                "feature_id": "F_SINGLE",
                "mz": 412.2500,
                "rt_sec": 240.0,
                "dqs": 0.88,
                "asymmetry": 1.0,
                "mz_stability": 0.96,
                "is_deconvolved": True,
                "group_id": "",
                "adduct": "",
                "datafile:run1:area": 500.0,
                "datafile:run2:area": 900.0,
            },
        ]
    )
    fdf.to_parquet(adir / "features.parquet", index=False)

    # Deduplicated mode: 5 raw ions collapse cleanly into 2 compound tokens
    toks_dedup = tokenize_extracted_assay(adir, max_tokens=32, min_dqs=0.20, deduplicate_compounds=True)
    assert len(toks_dedup) == 2
    t0 = toks_dedup[0]
    assert t0.feature_ids == ["F_MH", "F_SINGLE"]
    assert t0.isotope_features is not None and t0.isotope_features.shape == (2, 12)
    # Empirical M+1/M = 0.15, M+2/M = 0.04, has_m1=1, has_m2=1, has_na_or_k=1
    assert float(t0.isotope_features[0, 0]) == pytest.approx(0.15, abs=1e-4)
    assert float(t0.isotope_features[0, 1]) == pytest.approx(0.04, abs=1e-4)
    assert float(t0.isotope_features[0, 2]) == pytest.approx(1.0)
    assert float(t0.isotope_features[0, 3]) == pytest.approx(1.0)
    assert float(t0.isotope_features[0, 4]) == pytest.approx(1.0)

    # Raw-ion fallback mode still retains all 5 ions with 8-dim signatures
    toks_raw = tokenize_extracted_assay(adir, max_tokens=32, min_dqs=0.20, deduplicate_compounds=False)
    assert len(toks_raw[0].mz) == 5
    assert toks_raw[0].isotope_features is not None and toks_raw[0].isotope_features.shape == (5, 8)


def test_sinkhorn_alignment_isomer_disambiguation_and_dustbin() -> None:
    rng = np.random.default_rng(7)
    # 2 exact-mass structural isomers at m/z 205.0972 + 1 distinct molecule + 1 unmatched study-A ion
    mz_a = np.array([205.0972, 205.0973, 312.1450, 450.2000], dtype=np.float64)
    mz_b = np.array([205.0978, 205.0971, 312.1460, 588.3100], dtype=np.float64)

    # Distinct normalized contextual embeddings; B[0] matches A[1], B[1] matches A[0], B[2] matches A[2]
    v0 = rng.standard_normal(32)
    v1 = rng.standard_normal(32)
    v2 = rng.standard_normal(32)
    v_a3 = rng.standard_normal(32)
    v_b3 = rng.standard_normal(32)

    emb_a = np.stack([v0, v1, v2, v_a3], axis=0)
    emb_b = np.stack([v1 + 0.05 * rng.standard_normal(32), v0 + 0.05 * rng.standard_normal(32), v2 + 0.05 * rng.standard_normal(32), v_b3], axis=0)

    matches = align_feature_sets_sinkhorn(
        mz_a,
        emb_a,
        mz_b,
        emb_b,
        feature_ids_a=["FA0", "FA1", "FA2", "FA3_unmatched"],
        feature_ids_b=["FB0", "FB1", "FB2", "FB3_unmatched"],
        mass_tol_ppm=10.0,
    )
    paired = {(m.feature_a, m.feature_b) for m in matches}
    assert ("FA0", "FB1") in paired
    assert ("FA1", "FB0") in paired
    assert ("FA2", "FB2") in paired
    assert all(m.feature_a != "FA3_unmatched" for m in matches)

    metrics = evaluate_zero_shot_alignment(
        mz_a,
        emb_a,
        mz_b,
        emb_b,
        ["FA0", "FA1", "FA2", "FA3_unmatched"],
        ["FB0", "FB1", "FB2", "FB3_unmatched"],
        ground_truth_pairs={("FA0", "FB1"), ("FA1", "FB0"), ("FA2", "FB2")},
    )
    assert metrics["recall_at_1"] == pytest.approx(1.0)
    assert metrics["sinkhorn_recall_at_1"] == pytest.approx(1.0)
    assert metrics["mrr"] == pytest.approx(1.0)
    assert metrics["sinkhorn_mrr"] == pytest.approx(1.0)
    # Isomer pair has FB1 closer to FA0? Let's verify baseline metrics are computed & bounded.
    assert 0.0 <= metrics["mass_only_recall_at_1"] <= 1.0
    assert metrics["mean_mass_candidates"] >= 1.5


def test_kendrick_mass_defect_homologous_series() -> None:
    # CH2 homologous lipid series must share identical CH2 Kendrick Mass Defect!
    ch2 = 14.01565
    series = np.array([300.2897, 300.2897 + ch2, 300.2897 + 2 * ch2], dtype=np.float64)
    kmd = compute_kendrick_mass_defect(series)
    assert np.allclose(kmd, kmd[0], atol=1e-5)


def test_strict_study_level_split_and_pytorch_model() -> None:
    torch = pytest.importorskip("torch")
    from chromafm.model.architecture import ChromaFMConfig, ChromaFMModel
    from chromafm.model.dataset import split_studies_strict
    from chromafm.model.losses import ChromaFMMultiTaskLoss, within_study_phenotype_loss

    # 1. Strict study-level split: disjoint sets covering all studies
    sids = [f"MTBLS{i}" for i in range(1, 21)]
    splits = split_studies_strict(sids, val_frac=0.15, test_frac=0.15, seed=42)
    assert splits["train"].isdisjoint(splits["val"])
    assert splits["train"].isdisjoint(splits["test"])
    assert splits["val"].isdisjoint(splits["test"])
    assert splits["train"] | splits["val"] | splits["test"] == set(sids)

    # 2. GUARDRAIL TEST: Single-phenotype studies (Study 0 = all cancer, Study 1 = all healthy) MUST give 0.0 phenotype loss!
    emb = torch.nn.functional.normalize(torch.randn(6, 32, requires_grad=True), dim=-1)
    study_ids_confounded = torch.tensor([0, 0, 0, 1, 1, 1])
    assay_ids_confounded = torch.tensor([0, 0, 0, 1, 1, 1])
    pheno_confounded = torch.tensor([0, 0, 0, 1, 1, 1])
    loss_conf = within_study_phenotype_loss(emb, study_ids_confounded, assay_ids_confounded, pheno_confounded)
    assert float(loss_conf.item()) == pytest.approx(0.0)

    # Same study containing BOTH cases (0) and controls (1) MUST produce positive finite loss!
    pheno_within = torch.tensor([0, 0, 1, 1, 0, 1])
    study_within = torch.tensor([0, 0, 0, 0, 1, 1])
    assay_within = torch.tensor([0, 0, 0, 0, 1, 1])
    loss_valid = within_study_phenotype_loss(emb, study_within, assay_within, pheno_within)
    assert float(loss_valid.item()) > 0.0

    # 3. Full forward/backward + permutation invariance of Set Transformer sample_embedding!
    cfg = ChromaFMConfig.preset("tiny", ms2_embed_dim=64, n_studies_adv=16)
    model = ChromaFMModel(cfg)
    model.eval()
    b, m = 4, 24
    mz = torch.rand(b, m) * 700.0 + 100.0
    kmd = torch.rand(b, m) - 0.5
    rel_rt = torch.rand(b, m)
    abund = torch.randn(b, m)
    dqs = torch.rand(b, m) * 0.5 + 0.5
    eic = torch.rand(b, m, 32)
    iso = torch.rand(b, m, 12)
    tok_mask = torch.ones(b, m, dtype=torch.bool)
    abund_mask = torch.zeros(b, m, dtype=torch.bool)
    abund_mask[:, :4] = True
    ana = torch.tensor([1, 1, 2, 2])
    pol = torch.tensor([1, 2, 1, 2])
    chr_id = torch.tensor([1, 1, 2, 2])

    out1 = model(
        mz=mz,
        kmd=kmd,
        relative_rt=rel_rt,
        abundance=abund,
        dqs=dqs,
        eic_patches=eic,
        iso_features=iso,
        token_mask=tok_mask,
        analyzer_id=ana,
        polarity_id=pol,
        chrom_id=chr_id,
        abundance_mask=None,
    )
    perm = torch.randperm(m)
    out2 = model(
        mz=mz[:, perm],
        kmd=kmd[:, perm],
        relative_rt=rel_rt[:, perm],
        abundance=abund[:, perm],
        dqs=dqs[:, perm],
        eic_patches=eic[:, perm],
        iso_features=iso[:, perm],
        token_mask=tok_mask[:, perm],
        analyzer_id=ana,
        polarity_id=pol,
        chrom_id=chr_id,
        abundance_mask=None,
    )
    # Exact permutation invariance of sample_embedding h_bio!
    assert torch.allclose(out1.sample_embedding, out2.sample_embedding, atol=1e-4)

    # Full multi-task backward pass
    model.train()
    out_tr = model(
        mz=mz,
        kmd=kmd,
        relative_rt=rel_rt,
        abundance=abund,
        dqs=dqs,
        eic_patches=eic,
        iso_features=iso,
        token_mask=tok_mask,
        analyzer_id=ana,
        polarity_id=pol,
        chrom_id=chr_id,
        abundance_mask=abund_mask,
    )
    crit = ChromaFMMultiTaskLoss()
    loss, mdict = crit(
        out_tr,
        target_abundance=abund,
        abundance_mask=abund_mask,
        token_mask=tok_mask,
        study_int_ids=torch.tensor([0, 0, 1, 1]),
        assay_int_ids=torch.tensor([0, 1, 2, 3]),
        biospecimen_int_ids=torch.tensor([0, 0, 1, 1]),
        is_pooled_qc=torch.tensor([True, True, False, False]),
        phenotype_int_ids=torch.tensor([0, 0, 0, 1]),
        target_ms2=torch.randn(b, m, 64),
        paired_ms2_mask=abund_mask,
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert mdict["loss_abund"] > 0.0
    assert mdict["loss_ms2"] > 0.0
    assert mdict["loss_twin"] > 0.0

    # 4. Verify L3 cross-study feature contrastive loss activates across distinct studies
    from chromafm.model.losses import cross_study_feature_contrastive_loss

    align_cids = torch.full((b, m), -1, dtype=torch.long)
    # Study 0 (samples 0,1) and Study 1 (samples 2,3) share chemical clusters 0 and 1
    align_cids[0, 0] = 0
    align_cids[2, 0] = 0
    align_cids[0, 1] = 1
    align_cids[3, 1] = 1
    l_align = cross_study_feature_contrastive_loss(
        out_tr.feature_embeddings,
        align_cids,
        torch.tensor([0, 0, 1, 1]),
        tok_mask,
    )
    assert float(l_align.item()) > 0.0


def test_sparse_ms2_head_and_pruned_l3_equivalence() -> None:
    """Verify sparse MS2 head, all_valid fast path, and active-column L3 match dense exact results."""
    torch = pytest.importorskip("torch")
    from chromafm.model.architecture import ChromaFMConfig, ChromaFMModel
    from chromafm.model.losses import cross_study_feature_contrastive_loss, ms2_distillation_loss

    torch.manual_seed(7)
    cfg = ChromaFMConfig.preset("tiny", ms2_embed_dim=32, n_studies_adv=8, iso_dim=12)
    cfg.dropout = 0.0
    model = ChromaFMModel(cfg).eval()

    b, m = 4, 14
    mz = torch.linspace(150.0, 600.0, m).unsqueeze(0).repeat(b, 1)
    # Inject a near-mass isomer on token 1 (within 10 ppm of token 0)
    mz[:, 1] = mz[:, 0] + 0.001
    kmd = torch.zeros(b, m)
    rel_rt = torch.linspace(0.1, 0.9, m).unsqueeze(0).repeat(b, 1)
    abund = torch.randn(b, m)
    dqs = torch.full((b, m), 0.9)
    eic = torch.rand(b, m, 32)
    iso = torch.zeros(b, m, 12)
    tok_mask = torch.ones((b, m), dtype=torch.bool)
    an_id = torch.zeros(b, dtype=torch.long)
    pol_id = torch.zeros(b, dtype=torch.long)
    ch_id = torch.zeros(b, dtype=torch.long)

    ms2_b = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    ms2_t = torch.tensor([0, 2, 4, 6], dtype=torch.long)
    ms2_vals = torch.randn(4, 32)

    out_dense = model(
        mz=mz,
        kmd=kmd,
        relative_rt=rel_rt,
        abundance=abund,
        dqs=dqs,
        eic_patches=eic,
        iso_features=iso,
        token_mask=tok_mask,
        analyzer_id=an_id,
        polarity_id=pol_id,
        chrom_id=ch_id,
        all_valid=False,
    )
    out_sparse = model(
        mz=mz,
        kmd=kmd,
        relative_rt=rel_rt,
        abundance=abund,
        dqs=dqs,
        eic_patches=eic,
        iso_features=iso,
        token_mask=tok_mask,
        analyzer_id=an_id,
        polarity_id=pol_id,
        chrom_id=ch_id,
        all_valid=True,
        ms2_batch_idx=ms2_b,
        ms2_tok_idx=ms2_t,
    )
    out_noms2 = model(
        mz=mz,
        kmd=kmd,
        relative_rt=rel_rt,
        abundance=abund,
        dqs=dqs,
        eic_patches=eic,
        iso_features=iso,
        token_mask=tok_mask,
        analyzer_id=an_id,
        polarity_id=pol_id,
        chrom_id=ch_id,
        all_valid=True,
        compute_ms2=False,
    )

    assert torch.allclose(out_dense.sample_embedding, out_sparse.sample_embedding, atol=1e-5)
    assert torch.allclose(out_dense.feature_embeddings, out_sparse.feature_embeddings, atol=1e-5)
    assert out_sparse.pred_ms2.shape == (4, 32)
    assert out_noms2.pred_ms2.shape == (0, 32)
    assert torch.allclose(out_dense.pred_ms2[ms2_b, ms2_t], out_sparse.pred_ms2, atol=1e-5)

    l_ms2_dense = ms2_distillation_loss(
        out_dense.pred_ms2, None, None, tok_mask, ms2_batch_idx=ms2_b, ms2_tok_idx=ms2_t, ms2_target_vals=ms2_vals
    )
    l_ms2_sparse = ms2_distillation_loss(
        out_sparse.pred_ms2, None, None, tok_mask, ms2_batch_idx=ms2_b, ms2_tok_idx=ms2_t, ms2_target_vals=ms2_vals
    )
    assert torch.allclose(l_ms2_dense, l_ms2_sparse, atol=1e-5)

    # Hard-negative L3 with active-column pruning must be finite & positive
    cids = torch.full((b, m), -1, dtype=torch.long)
    cids[0, 0] = 0
    cids[2, 0] = 0
    l3_hard = cross_study_feature_contrastive_loss(
        out_sparse.feature_embeddings, cids, torch.tensor([0, 0, 1, 1]), tok_mask, mz=mz
    )
    assert torch.isfinite(l3_hard) and float(l3_hard.item()) > 0.0


def test_multiquery_pooling_disjoint_view_and_anticollapse_losses() -> None:
    """Verify K=8 pathway readout, L7 disjoint-half InfoNCE, and anti-collapse penalize rank collapse."""
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    from chromafm.model.architecture import ChromaFMConfig, ChromaFMModel
    from chromafm.model.losses import (
        disjoint_view_contrastive_loss,
        sample_embedding_anticollapse_loss,
    )

    torch.manual_seed(11)
    cfg = ChromaFMConfig.preset("tiny", ms2_embed_dim=32, n_studies_adv=8, iso_dim=12)
    cfg.n_pool_queries = 8
    model = ChromaFMModel(cfg)
    assert model.query_proj_w is not None and model.query_proj_w.shape[0] == 8

    b, m = 8, 16
    out_a = model(
        mz=torch.linspace(120.0, 700.0, m).unsqueeze(0).repeat(b, 1),
        kmd=torch.zeros(b, m),
        relative_rt=torch.linspace(0.05, 0.95, m).unsqueeze(0).repeat(b, 1),
        abundance=torch.randn(b, m),
        dqs=torch.full((b, m), 0.9),
        eic_patches=torch.rand(b, m, 32),
        iso_features=torch.zeros(b, m, 12),
        token_mask=torch.ones((b, m), dtype=torch.bool),
        analyzer_id=torch.zeros(b, dtype=torch.long),
        polarity_id=torch.zeros(b, dtype=torch.long),
        chrom_id=torch.zeros(b, dtype=torch.long),
        compute_ms2=False,
    )
    assert out_a.sample_embedding.shape == (b, cfg.d_model)

    sids = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.long)
    aids = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.long)
    bids = torch.full((b,), -1, dtype=torch.long)
    is_qc = torch.tensor([False, False, False, True, False, False, False, False])

    h_b = F.normalize(out_a.sample_embedding + 0.05 * torch.randn_like(out_a.sample_embedding), p=2, dim=-1)
    l_view = disjoint_view_contrastive_loss(out_a.sample_embedding, h_b, sids, aids, bids, is_qc)
    assert torch.isfinite(l_view) and float(l_view.item()) > 0.0

    # Anti-collapse loss MUST strongly penalize a collapsed 1D cone relative to orthogonal vectors
    collapsed = F.normalize(torch.ones((16, 32)) + 0.01 * torch.randn(16, 32), p=2, dim=-1)
    iso_mat, _ = torch.linalg.qr(torch.randn(32, 32))
    isotropic = F.normalize(iso_mat[:16], p=2, dim=-1)
    s16 = torch.arange(16, dtype=torch.long) // 4
    b16 = torch.full((16,), -1, dtype=torch.long)
    q16 = torch.zeros(16, dtype=torch.bool)
    l_col = sample_embedding_anticollapse_loss(collapsed, s16, b16, q16)
    l_iso = sample_embedding_anticollapse_loss(isotropic, s16, b16, q16)
    assert float(l_col.item()) > float(l_iso.item()) + 1.0

    (l_view + sample_embedding_anticollapse_loss(out_a.sample_embedding, sids, bids, is_qc)).backward()
    assert model.query_proj_w.grad is not None and torch.isfinite(model.query_proj_w.grad).all()


def test_l4_penalizes_polarity_modality_gap() -> None:
    """Verify L4 strictly penalizes a constant POS vs NEG shift v_pol (eliminates modality gap)."""
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    from chromafm.model.losses import multi_method_twin_clip_loss

    torch.manual_seed(13)
    # 4 subjects measured in BOTH POS (assay 0) and NEG (assay 1) inside study 0
    u = F.normalize(torch.randn(4, 32), p=2, dim=-1)
    # Orthogonal polarity shift vector v_pol in an extra dimension
    zero_pad = torch.zeros(4, 1)
    h_aligned = torch.cat([torch.cat([u, zero_pad], dim=-1), torch.cat([u, zero_pad], dim=-1)], dim=0)
    h_shifted = F.normalize(
        torch.cat([torch.cat([u, torch.ones(4, 1)], dim=-1), torch.cat([u, -torch.ones(4, 1)], dim=-1)], dim=0),
        p=2,
        dim=-1,
    )
    study_ids = torch.zeros(8, dtype=torch.long)
    assay_ids = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.long)
    bio_ids = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3], dtype=torch.long)

    l_aligned = multi_method_twin_clip_loss(h_aligned, study_ids, assay_ids, bio_ids)
    l_shifted = multi_method_twin_clip_loss(h_shifted, study_ids, assay_ids, bio_ids)
    # Adding a POS vs NEG polarity gap MUST strictly increase L4 loss by a wide margin!
    assert float(l_shifted.item()) > float(l_aligned.item()) + 1.0


def test_variance_stratified_token_selection_retains_low_abundance_biomarker(tmp_path: Path) -> None:
    """Verify 25% unsupervised P90-P10 dispersion slots recover low-abundance class biomarkers."""
    import pandas as pd

    from chromafm.model.tokenizer import tokenize_extracted_assay

    adir = tmp_path / "ST_VAR__rp_pos"
    adir.mkdir()
    n_runs = 10
    n_feats = 40
    rng = np.random.default_rng(123)
    # 38 high-abundance flat housekeeping features (constant across runs)
    areas = rng.uniform(5e5, 9e5, size=(n_feats, n_runs)).astype(np.float32)
    # 2 low-abundance, high-dispersion biomarkers (50x fold change between half the cohort!)
    areas[38, :5] = 50.0
    areas[38, 5:] = 25_000.0
    areas[39, :5] = 20_000.0
    areas[39, 5:] = 40.0

    rows: dict[str, object] = {
        "feature_id": [f"F{i:03d}" for i in range(n_feats)],
        "mz": np.linspace(150.0, 750.0, n_feats),
        "rt_sec": np.linspace(30.0, 600.0, n_feats),
        "dqs": np.full(n_feats, 0.85, dtype=np.float32),
        "group_id": [f"G{i:03d}" for i in range(n_feats)],
        "adduct": ["[M+H]+"] * n_feats,
    }
    for j in range(n_runs):
        rows[f"datafile:S{j}:area"] = areas[:, j]
    pd.DataFrame(rows).to_parquet(adir / "features.parquet", index=False)

    # With abundance-only (var_frac=0), max_tokens=16 drops F038 and F039 completely.
    toks_abund = tokenize_extracted_assay(adir, max_tokens=16, min_dqs=0.35, variance_token_frac=0.0)
    assert "F038" not in (toks_abund[0].feature_ids or [])
    assert "F039" not in (toks_abund[0].feature_ids or [])

    # With variance-stratified (default var_frac=0.25), BOTH low-abundance biomarkers are retained!
    toks_var = tokenize_extracted_assay(adir, max_tokens=16, min_dqs=0.35, variance_token_frac=0.25)
    assert len(toks_var) == n_runs
    assert all(len(t.mz) == 16 for t in toks_var)
    assert "F038" in (toks_var[0].feature_ids or [])
    assert "F039" in (toks_var[0].feature_ids or [])


def test_polarity_and_chrom_adversary_erasure_and_l7_phenotype_deconfliction() -> None:
    """Verify v2.4 polarity/chrom GRL erasure heads and L7 excluding same-phenotype peers."""
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    from chromafm.model.architecture import ChromaFMConfig, ChromaFMModel
    from chromafm.model.losses import (
        ChromaFMMultiTaskLoss,
        LossWeights,
        adversarial_method_erasure_loss,
        disjoint_view_contrastive_loss,
    )

    torch.manual_seed(17)
    cfg = ChromaFMConfig.preset("tiny", ms2_embed_dim=32, n_studies_adv=16, iso_dim=12)
    model = ChromaFMModel(cfg)

    b, m = 8, 12
    pol_id = torch.tensor([1, 1, 1, 1, 2, 2, 2, 2], dtype=torch.long)  # POS vs NEG
    chrom_id = torch.tensor([1, 1, 2, 2, 1, 1, 2, 2], dtype=torch.long)  # RP vs HILIC
    out = model(
        mz=torch.linspace(150.0, 500.0, m).unsqueeze(0).expand(b, -1),
        kmd=torch.zeros(b, m),
        relative_rt=torch.linspace(0.05, 0.95, m).unsqueeze(0).expand(b, -1),
        abundance=torch.randn(b, m),
        dqs=torch.full((b, m), 0.9),
        eic_patches=torch.ones(b, m, 32) / 32.0,
        iso_features=torch.zeros(b, m, 12),
        token_mask=torch.ones(b, m, dtype=torch.bool),
        analyzer_id=torch.ones(b, dtype=torch.long),
        polarity_id=pol_id,
        chrom_id=chrom_id,
        grl_lambda=0.2,
    )
    assert out.polarity_logits is not None and out.chrom_logits is not None
    l_pol = adversarial_method_erasure_loss(out.polarity_logits, pol_id)
    l_chr = adversarial_method_erasure_loss(out.chrom_logits, chrom_id)
    assert float(l_pol.item()) > 0.0 and float(l_chr.item()) > 0.0
    # Single-class or unknown (0) must cleanly return 0.0
    assert float(adversarial_method_erasure_loss(out.polarity_logits, torch.zeros(b, dtype=torch.long)).item()) == 0.0
    assert float(adversarial_method_erasure_loss(out.polarity_logits, torch.ones(b, dtype=torch.long)).item()) == 0.0

    # L7 deconfliction: two identical-class clusters (0 and 1) should have near-zero L7 loss when phenotype_int_ids
    # is passed, whereas passing None penalizes same-class peers heavily!
    c0 = F.normalize(torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(4, -1), p=2, dim=-1)
    c1 = F.normalize(torch.tensor([[0.0, 1.0, 0.0, 0.0]]).expand(4, -1), p=2, dim=-1)
    h = torch.cat([c0, c1], dim=0)
    sids = torch.zeros(8, dtype=torch.long)
    aids = torch.zeros(8, dtype=torch.long)
    bids = torch.full((8,), -1, dtype=torch.long)
    is_qc = torch.zeros(8, dtype=torch.bool)
    phenos = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.long)

    l7_conflict = disjoint_view_contrastive_loss(h, h, sids, aids, bids, is_qc, phenotype_int_ids=None)
    l7_clean = disjoint_view_contrastive_loss(h, h, sids, aids, bids, is_qc, phenotype_int_ids=phenos)
    assert float(l7_conflict.item()) > 1.0
    assert float(l7_clean.item()) < 0.01

    # Full multi-task loss with optional GRL enabled (`study_adversary=0.12`) flows cleanly and backpropagates
    crit = ChromaFMMultiTaskLoss(LossWeights(study_adversary=0.12))
    total, m_dict = crit(
        out,
        target_abundance=torch.randn(b, m),
        abundance_mask=torch.ones(b, m, dtype=torch.bool),
        token_mask=torch.ones(b, m, dtype=torch.bool),
        study_int_ids=torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.long),
        assay_int_ids=torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.long),
        biospecimen_int_ids=bids,
        is_pooled_qc=is_qc,
        phenotype_int_ids=phenos,
        polarity_id=pol_id,
        chrom_id=chrom_id,
    )
    assert "loss_adv_pol" in m_dict and m_dict["loss_adv_pol"] > 0.0
    assert "loss_adv_chrom" in m_dict and m_dict["loss_adv_chrom"] > 0.0
    total.backward()
    assert model.polarity_adversary[0].weight.grad is not None
    assert model.chrom_adversary[0].weight.grad is not None


def test_study_aware_batch_sampler_pairs_same_assay_pooled_qcs() -> None:
    """Verify StudyAwareBatchSampler explicitly pairs >=2 same-assay Pooled-QC replicates when present."""
    from chromafm.model.dataset import ChromaFMDataset, StudyAwareBatchSampler
    from chromafm.model.tokenizer import SampleFeatureTokens

    samples: list[SampleFeatureTokens] = []
    # Study A: 20 biological runs + 3 pooled_qc runs in assay a0
    for i in range(23):
        role = "pooled_qc" if i >= 20 else "biological"
        samples.append(
            SampleFeatureTokens(
                run_id=f"S_{i}",
                study_id="ST_QC",
                assay_id="a0",
                unit_id="ST_QC__a0",
                mz=np.array([200.1, 300.2], dtype=np.float32),
                relative_rt=np.array([0.2, 0.8], dtype=np.float32),
                normalized_abundance=np.array([0.1, -0.1], dtype=np.float32),
                dqs_score=np.array([0.9, 0.9], dtype=np.float32),
                role=role,
            )
        )
    ds = ChromaFMDataset(samples)
    sampler = StudyAwareBatchSampler(ds, studies_per_batch=1, samples_per_study=8, batches_per_epoch=10, seed=7)
    for batch_idxs in sampler:
        assert len(batch_idxs) == 8
        n_qcs = sum(1 for idx in batch_idxs if ds.index_entries[idx].role == "pooled_qc")
        assert n_qcs >= 2


def test_v4_assay_bank_shard_roundtrip_and_compression(tmp_path: Path) -> None:
    """Verify v4 deduplicated assay-bank shards match tokens accurately and compress MS2 assays >=5x vs v3."""
    torch = pytest.importorskip("torch")
    import pandas as pd

    from chromafm.model.dataset import DiskBackedChromaFMDataset, _pack_token_compact
    from chromafm.model.tokenizer import tokenize_extracted_assay

    adir = tmp_path / "ST_V4__rp_pos"
    adir.mkdir()
    n_runs, n_feats, ms2_dim = 30, 80, 512
    rng = np.random.default_rng(77)

    rows: dict[str, object] = {
        "feature_id": [f"F{i:03d}" for i in range(n_feats)],
        "mz": np.linspace(120.0, 850.0, n_feats).astype(np.float32),
        "rt_sec": np.linspace(20.0, 500.0, n_feats).astype(np.float32),
        "dqs": np.full(n_feats, 0.9, dtype=np.float32),
        "group_id": [f"G{i:03d}" for i in range(n_feats)],
        "adduct": ["[M+H]+"] * n_feats,
    }
    for j in range(n_runs):
        rows[f"datafile:R{j:02d}:area"] = rng.uniform(1e3, 1e5, size=n_feats).astype(np.float32)
    pd.DataFrame(rows).to_parquet(adir / "features.parquet", index=False)

    # 60 features with 512-d DreaMS MS2 embeddings (shared across all 30 runs)
    ms2_rows = [
        {"feature_id": f"F{i:03d}", "embedding": rng.standard_normal(ms2_dim).astype(np.float32).tolist()}
        for i in range(60)
    ]
    pd.DataFrame(ms2_rows).to_parquet(adir / "ms2_embeddings.parquet", index=False)
    eic = rng.uniform(0.0, 1000.0, size=(n_feats, n_runs, 32)).astype(np.float32)
    np.savez(adir / "eic_patches.npz", eic_patches=eic)

    # Compare v3 per-run size vs v4 deduplicated assay-bank size
    toks = tokenize_extracted_assay(adir, max_tokens=80, min_dqs=0.35)
    v3_path = tmp_path / "legacy_v3.pt"
    torch.save([_pack_token_compact(t) for t in toks], v3_path)

    cache_dir = tmp_path / "shards"
    ds = DiskBackedChromaFMDataset.from_assay_dirs([adir], max_tokens=80, min_dqs=0.35, token_cache_dir=cache_dir)
    assert len(ds) == n_runs
    assert ds.ms2_embed_dim == ms2_dim
    assert ds.iso_feature_dim == 12

    v4_files = list(cache_dir.glob("*_v4.pt"))
    assert len(v4_files) == 1
    assert v4_files[0].stat().st_size * 5 < v3_path.stat().st_size

    # Round-trip accuracy check on run 0 and run 15
    for r_i in (0, 15):
        ref = toks[r_i]
        got = ds[r_i]
        assert got.run_id == ref.run_id
        assert got.feature_ids == ref.feature_ids
        assert np.allclose(got.mz, ref.mz, atol=1e-5)
        assert np.allclose(got.normalized_abundance, ref.normalized_abundance, atol=1e-2)
        assert got.eic_patches is not None and ref.eic_patches is not None
        assert np.allclose(got.eic_patches, ref.eic_patches, atol=0.01)
        assert got.ms2_sparse_idx is not None and got.ms2_sparse_vals is not None
        assert got.ms2_sparse_idx.shape[0] == 60
        assert ref.paired_ms2_embeddings is not None
        assert np.allclose(got.ms2_sparse_vals.astype(np.float32), ref.paired_ms2_embeddings[got.ms2_sparse_idx], atol=1e-2)


def test_same_study_duplicate_assay_deduplication_preserves_distinct_polarity(tmp_path: Path) -> None:
    """Drop identical same-study duplicate extractions (e.g. MW AN copies) while keeping genuine POS vs NEG assays."""
    import pandas as pd

    from chromafm.model.dataset import DiskBackedChromaFMDataset

    def _write_assay(adir: Path, mz_shift: float) -> None:
        adir.mkdir(parents=True)
        df = pd.DataFrame(
            {
                "feature_id": [f"F{i}" for i in range(6)],
                "mz": np.linspace(150.0, 400.0, 6) + mz_shift,
                "rt_sec": np.linspace(30.0, 300.0, 6),
                "dqs": np.full(6, 0.9),
                "group_id": [f"G{i}" for i in range(6)],
                "adduct": ["[M+H]+"] * 6,
                "datafile:S1:area": np.full(6, 1000.0),
                "datafile:S2:area": np.full(6, 2000.0),
                "datafile:S3:area": np.full(6, 1500.0),
            }
        )
        df.to_parquet(adir / "features.parquet", index=False)

    an1 = tmp_path / "ST9999__AN001"
    an2_dup = tmp_path / "ST9999__AN002"
    an3_neg = tmp_path / "ST9999__AN003_NEG"
    _write_assay(an1, 0.0)
    _write_assay(an2_dup, 0.0)  # exact duplicate of AN001 -> must be dropped!
    _write_assay(an3_neg, 12.3456)  # different m/z with same run basenames -> must be kept!

    ds = DiskBackedChromaFMDataset.from_assay_dirs(
        [an1, an2_dup, an3_neg], max_tokens=16, min_dqs=0.35, token_cache_dir=tmp_path / "shards"
    )
    assays_loaded = sorted({e.assay_id for e in ds.index_entries})
    assert assays_loaded == ["AN001", "AN003_NEG"]
    assert len(ds) == 6


def test_collate_unmasked_mix_produces_both_masked_and_unmasked_samples() -> None:
    """Verify default unmasked_prob=0.5 trains both masked (L1) and exact unmasked (inference-mode) runs."""
    torch = pytest.importorskip("torch")
    from chromafm.model.dataset import ChromaFMDataset, make_collate_fn
    from chromafm.model.tokenizer import SampleFeatureTokens

    torch.manual_seed(42)
    samples = [
        SampleFeatureTokens(
            run_id=f"R{i}",
            study_id="ST_MIX",
            assay_id="a0",
            unit_id="ST_MIX__a0",
            mz=np.linspace(150.0, 450.0, 20, dtype=np.float32),
            relative_rt=np.linspace(0.1, 0.9, 20, dtype=np.float32),
            normalized_abundance=np.zeros(20, dtype=np.float32),
            dqs_score=np.ones(20, dtype=np.float32),
        )
        for i in range(24)
    ]
    ds = ChromaFMDataset(samples)
    collate = make_collate_fn(ds, mask_ratio=0.15, unmasked_prob=0.5, training=True)
    batch = collate(samples)
    per_sample_masked = batch["abundance_mask"].any(dim=1)
    n_masked = int(per_sample_masked.sum().item())
    n_unmasked = int((~per_sample_masked).sum().item())
    assert n_masked >= 4 and n_unmasked >= 4


def test_huber_pearson_l1_and_method_coral_alignment() -> None:
    """Verify v2.6 Huber+Pearson L1 penalizes anti-correlation & Deep CORAL penalizes POS/NEG offsets."""
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    from chromafm.model.losses import masked_abundance_loss, method_coral_alignment_loss

    torch.manual_seed(23)
    target = torch.linspace(-2.0, 2.0, 24).unsqueeze(0).expand(4, -1).clone()
    tmask = torch.ones_like(target, dtype=torch.bool)
    amask = torch.ones_like(target, dtype=torch.bool)

    # Same L1 error magnitude, but positive correlation (+0.5*target) vs inverted (-0.5*target)
    pred_pos = 0.5 * target
    pred_neg = -0.5 * target
    l_pos = masked_abundance_loss(pred_pos, target, amask, tmask, corr_weight=0.25)
    l_neg = masked_abundance_loss(pred_neg, target, amask, tmask, corr_weight=0.25)
    assert float(l_neg.item()) > float(l_pos.item()) + 0.45

    # Deep CORAL: identical POS & NEG distributions -> ~0.0; shifted POS vs NEG -> large penalty
    u = F.normalize(torch.randn(6, 16), p=2, dim=-1)
    pol_ids = torch.tensor([1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2], dtype=torch.long)
    h_aligned = torch.cat([u, u], dim=0)
    h_shifted = F.normalize(
        torch.cat([torch.cat([u, torch.ones(6, 1)], dim=-1), torch.cat([u, -torch.ones(6, 1)], dim=-1)], dim=0),
        p=2,
        dim=-1,
    )
    c_aligned = method_coral_alignment_loss(h_aligned, pol_ids)
    c_shifted = method_coral_alignment_loss(h_shifted, pol_ids)
    assert float(c_aligned.item()) < 1e-5
    assert float(c_shifted.item()) > 1.0


def test_v27_twin_packing_qc_filter_and_within_study_coral() -> None:
    """Verify v2.7 sampler guarantees dense POS<->NEG twin pairs, drops >45% QC studies, and within-study CORAL works."""
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    from chromafm.model.dataset import ChromaFMDataset, StudyAwareBatchSampler
    from chromafm.model.losses import within_study_assay_coral_loss
    from chromafm.model.tokenizer import SampleFeatureTokens

    def _tok(rid: str, sid: str, aid: str, bio: str | None = None, role: str = "biological") -> SampleFeatureTokens:
        return SampleFeatureTokens(
            run_id=rid,
            study_id=sid,
            assay_id=aid,
            unit_id=f"{sid}__{aid}",
            mz=np.array([200.1, 300.2], dtype=np.float32),
            relative_rt=np.array([0.2, 0.8], dtype=np.float32),
            normalized_abundance=np.array([0.1, -0.1], dtype=np.float32),
            dqs_score=np.array([0.9, 0.9], dtype=np.float32),
            biospecimen_id=bio,
            role=role,
        )

    samples: list[SampleFeatureTokens] = []
    # 1. Twin study with 6 patients measured in POS and NEG
    for p in range(6):
        samples.append(_tok(f"P{p}_pos", "ST_TWIN", "rp_pos", bio=f"SUBJ_{p}"))
        samples.append(_tok(f"P{p}_neg", "ST_TWIN", "rp_neg", bio=f"SUBJ_{p}"))
    # 2. Genuine QC study (3 QCs out of 15 = 20% <= 45%)
    for i in range(15):
        samples.append(_tok(f"Q{i}", "ST_GOOD_QC", "a0", role="pooled_qc" if i < 3 else "biological"))
    # 3. Mislabeled all-QC study (12/12 = 100% > 45%) -> must be excluded from qcs_by_study_assay!
    for i in range(12):
        samples.append(_tok(f"BAD{i}", "ST_BAD_QC", "a0", role="pooled_qc"))
    # 4. Plain background study
    for i in range(12):
        samples.append(_tok(f"BG{i}", "ST_BG", "a0"))

    ds = ChromaFMDataset(samples)
    sampler = StudyAwareBatchSampler(ds, studies_per_batch=3, samples_per_study=8, batches_per_epoch=20, seed=11)
    assert "ST_GOOD_QC" in sampler.qc_study_keys
    assert "ST_BAD_QC" not in sampler.qc_study_keys
    assert "ST_TWIN" in sampler.twin_study_keys

    twin_batches = 0
    for batch in sampler:
        assert len(batch) == 24
        twin_entries = [ds.index_entries[i] for i in batch if ds.index_entries[i].study_id == "ST_TWIN"]
        if twin_entries:
            twin_batches += 1
            assert len(twin_entries) == 8
            # All 8 slots in ST_TWIN must form 4 matched (POS, NEG) biospecimen pairs!
            by_bio = {}
            for e in twin_entries:
                by_bio.setdefault(e.biospecimen_id, set()).add(e.assay_id)
            assert len(by_bio) == 4 and all(len(v) == 2 for v in by_bio.values())
    assert twin_batches >= 5

    # Within-study assay CORAL check
    u = F.normalize(torch.randn(4, 16), p=2, dim=-1)
    sids = torch.zeros(8, dtype=torch.long)
    aids = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.long)
    h_same = torch.cat([u, u], dim=0)
    h_off = F.normalize(
        torch.cat([torch.cat([u, torch.ones(4, 1)], dim=-1), torch.cat([u, -torch.ones(4, 1)], dim=-1)], dim=0),
        p=2,
        dim=-1,
    )
    assert float(within_study_assay_coral_loss(h_same, sids, aids).item()) < 1e-5
    assert float(within_study_assay_coral_loss(h_off, sids, aids).item()) > 1.0


def test_qc_standard_mix_sanitization_and_l3_backward(tmp_path: Path) -> None:
    """Verify QC_6mix/SST standard cocktails are reclassified out of pooled_qc and L3 backward is clean."""
    torch = pytest.importorskip("torch")

    from chromafm.corpus.schema import InjectionRole
    from chromafm.extractor.io import infer_injection_role
    from chromafm.model.dataset import DiskBackedChromaFMDataset, _pack_assay_shard_v4
    from chromafm.model.losses import cross_study_feature_contrastive_loss
    from chromafm.model.tokenizer import SampleFeatureTokens

    for name in ("QC_6mix_1", "QC_6mix_P3_P4_end", "QC_SST_01", "QC_NIST_1950", "QC_Calibrant_2"):
        role, _ = infer_injection_role(name)
        assert role == InjectionRole.REFERENCE_STANDARD, f"{name} misclassified as {role}"
    for name in ("QC_Pool_P1_1", "QC_Pool_P3_end", "Pooled_QC_04", "QC_001"):
        role, _ = infer_injection_role(name)
        assert role == InjectionRole.POOLED_QC, f"{name} misclassified as {role}"

    # Verify legacy cached v4 shard with mislabeled `QC_6mix_1` as `pooled_qc` is sanitized on load!
    adir = tmp_path / "MSV000102336__hilic_pos"
    adir.mkdir()
    (adir / "features.parquet").write_bytes(b"stub")
    shards = tmp_path / "_token_shards"
    shards.mkdir()
    stem = "MSV000102336__hilic_pos_m16_d35_cmpdv4_v4"
    toks = [
        SampleFeatureTokens(
            run_id=rid,
            study_id="MSV000102336",
            assay_id="hilic_pos",
            unit_id="MSV000102336__hilic_pos",
            feature_ids=["F1", "F2"],
            mz=np.array([200.1, 350.2], dtype=np.float32),
            relative_rt=np.array([0.2, 0.7], dtype=np.float32),
            normalized_abundance=np.array([0.1, -0.2], dtype=np.float32),
            dqs_score=np.array([0.9, 0.9], dtype=np.float32),
            eic_patches=np.ones((2, 32), dtype=np.float32) * 0.5,
            isotope_features=np.zeros((2, 12), dtype=np.float32),
            role="pooled_qc",
        )
        for rid in ("QC_Pool_P1_1", "QC_6mix_1")
    ]
    torch.save(_pack_assay_shard_v4(toks), shards / f"{stem}.pt")
    ds = DiskBackedChromaFMDataset.from_assay_dirs(
        [adir], max_tokens=16, min_dqs=0.35, deduplicate_compounds=True, token_cache_dir=shards
    )
    roles_idx = {e.run_id: e.role for e in ds.index_entries}
    assert roles_idx["QC_Pool_P1_1"] == "pooled_qc"
    assert roles_idx["QC_6mix_1"] == "reference_standard"
    roles_item = {ds[i].run_id: ds[i].role for i in range(len(ds))}
    assert roles_item["QC_6mix_1"] == "reference_standard"

    # Verify L3 forward + backward with hard-negative mass windowing (zero in-place autograd issues)
    torch.manual_seed(7)
    feat = torch.randn(4, 8, 16, requires_grad=True)
    mz = torch.tensor(
        [
            [200.100, 200.101, 300.2, 400.3, 500.4, 600.5, 700.6, 800.7],
            [200.102, 250.100, 300.2, 400.3, 500.4, 600.5, 700.6, 800.7],
            [200.100, 200.103, 300.2, 400.3, 500.4, 600.5, 700.6, 800.7],
            [200.104, 250.100, 300.2, 400.3, 500.4, 600.5, 700.6, 800.7],
        ],
        dtype=torch.float32,
    )
    cids = torch.full((4, 8), -1, dtype=torch.long)
    cids[0, 0] = 1
    cids[2, 0] = 1
    sids = torch.tensor([0, 0, 1, 1], dtype=torch.long)
    tmask = torch.ones((4, 8), dtype=torch.bool)
    loss = cross_study_feature_contrastive_loss(feat, cids, sids, tmask, mz=mz)
    assert torch.isfinite(loss) and float(loss.item()) > 0.0
    loss.backward()
    assert feat.grad is not None and torch.isfinite(feat.grad).all() and float(feat.grad.abs().sum().item()) > 0.0


def test_fast_mlp_eic_encoder_and_length_bucketed_sampling() -> None:
    """Verify fast MLP EICShapeEncoder, legacy conv1d compatibility, and length-bucketed FlashAttention batches."""
    torch = pytest.importorskip("torch")

    from chromafm.model.architecture import ChromaFMConfig, ChromaFMModel
    from chromafm.model.dataset import ChromaFMDataset, StudyAwareBatchSampler, make_collate_fn
    from chromafm.model.tokenizer import SampleFeatureTokens

    for mode in ("mlp", "conv1d"):
        cfg = ChromaFMConfig.preset("tiny", ms2_embed_dim=16, n_studies_adv=8, iso_dim=12)
        cfg.eic_encoder = mode
        m = ChromaFMModel(cfg)
        out = m(
            mz=torch.linspace(150.0, 500.0, 14).unsqueeze(0).repeat(2, 1),
            kmd=torch.zeros(2, 14),
            relative_rt=torch.linspace(0.1, 0.9, 14).unsqueeze(0).repeat(2, 1),
            abundance=torch.randn(2, 14),
            dqs=torch.full((2, 14), 0.9),
            eic_patches=torch.rand(2, 14, 32),
            iso_features=torch.zeros(2, 14, 12),
            token_mask=torch.ones((2, 14), dtype=torch.bool),
            analyzer_id=torch.zeros(2, dtype=torch.long),
            polarity_id=torch.zeros(2, dtype=torch.long),
            chrom_id=torch.zeros(2, dtype=torch.long),
            all_valid=True,
            compute_ms2=False,
        )
        assert out.sample_embedding.shape == (2, cfg.d_model)
        assert torch.isfinite(out.sample_embedding).all()
        out.sample_embedding.sum().backward()

    # Build 6 full-length studies (14 tokens) and 4 short studies (6 tokens) -> buckets (6, 14)
    samples: list[SampleFeatureTokens] = []
    for s_i in range(10):
        n_t = 14 if s_i < 6 else 6
        for r_i in range(4):
            samples.append(
                SampleFeatureTokens(
                    run_id=f"R{r_i}",
                    study_id=f"ST{s_i}",
                    assay_id="a0",
                    unit_id=f"ST{s_i}__a0",
                    mz=np.linspace(150.0, 400.0, n_t, dtype=np.float32),
                    relative_rt=np.linspace(0.1, 0.9, n_t, dtype=np.float32),
                    normalized_abundance=np.zeros(n_t, dtype=np.float32),
                    dqs_score=np.ones(n_t, dtype=np.float32),
                )
            )
    ds = ChromaFMDataset(samples)
    sampler = StudyAwareBatchSampler(
        ds, studies_per_batch=2, samples_per_study=4, batches_per_epoch=30, seed=7, full_token_threshold=14
    )
    collate = make_collate_fn(ds, mask_ratio=0.0, training=False, bucket_m_sizes=(6, 14))
    seen_shapes: set[int] = set()
    all_valid_cnt = 0
    for idxs in sampler:
        b = collate([ds[i] for i in idxs])
        seen_shapes.add(int(b["mz"].shape[1]))
        if bool(b["token_mask"].all().item()):
            all_valid_cnt += 1
    assert seen_shapes <= {6, 14}
    assert 6 in seen_shapes and 14 in seen_shapes
    assert all_valid_cnt == 30


def test_dion_dino_head_sinkhorn_and_chemical_crops() -> None:
    """Verify v3.0-dIon DINOHead, Sinkhorn-Knopp KL self-distillation, and modality-withheld/chimeric crops."""
    torch = pytest.importorskip("torch")

    import importlib.util

    from chromafm.model.architecture import ChromaFMConfig, ChromaFMModel
    from chromafm.model.losses import ChromaFMMultiTaskLoss, dino_self_distillation_loss

    tp_path = Path(__file__).resolve().parents[1] / "scripts" / "train_phase2.py"
    spec = importlib.util.spec_from_file_location("_train_phase2_mod", tp_path)
    assert spec is not None and spec.loader is not None
    tp_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tp_mod)
    _dion_crop_len = tp_mod._dion_crop_len
    _gather_dion_views = tp_mod._gather_dion_views

    assert _dion_crop_len(1022) == 382
    assert (_dion_crop_len(1022) + 2) % 8 == 0

    torch.manual_seed(13)
    cfg = ChromaFMConfig.preset("tiny", ms2_embed_dim=16, n_studies_adv=8, iso_dim=12)
    cfg.dino_prototypes = 64
    student = ChromaFMModel(cfg)
    teacher = ChromaFMModel(cfg)
    teacher.load_state_dict(student.state_dict())
    teacher.eval()

    b, m = 4, 30
    batch = {
        "mz": torch.linspace(120.0, 800.0, m).unsqueeze(0).repeat(b, 1),
        "kmd": torch.zeros(b, m),
        "relative_rt": torch.linspace(0.05, 0.95, m).unsqueeze(0).repeat(b, 1),
        "abundance": torch.randn(b, m),
        "dqs": torch.full((b, m), 0.9),
        "eic_patches": torch.rand(b, m, 32),
        "iso_features": torch.zeros(b, m, 12),
        "token_mask": torch.ones((b, m), dtype=torch.bool),
        "analyzer_id": torch.ones(b, dtype=torch.long),
        "polarity_id": torch.ones(b, dtype=torch.long),
        "chrom_id": torch.ones(b, dtype=torch.long),
    }

    v_dev, v_all = _gather_dion_views(batch, all_valid_parent=True)
    m_crop = _dion_crop_len(m)
    assert v_all is True
    assert v_dev["mz"].shape == (2 * b, m_crop)
    # View A must have modality withheld (0); View B preserves original modality (1)
    assert bool((v_dev["analyzer_id"][:b] == 0).all().item())
    assert bool((v_dev["polarity_id"][:b] == 0).all().item())
    assert bool((v_dev["chrom_id"][:b] == 0).all().item())
    assert bool((v_dev["polarity_id"][b:] == 1).all().item())

    with torch.no_grad():
        t_out = teacher(
            mz=batch["mz"],
            kmd=batch["kmd"],
            relative_rt=batch["relative_rt"],
            abundance=batch["abundance"],
            dqs=batch["dqs"],
            eic_patches=batch["eic_patches"],
            iso_features=batch["iso_features"],
            token_mask=batch["token_mask"],
            analyzer_id=batch["analyzer_id"],
            polarity_id=batch["polarity_id"],
            chrom_id=batch["chrom_id"],
            abundance_mask=None,
            grl_lambda=0.0,
            compute_ms2=False,
        )
    assert t_out.dino_logits is not None and t_out.dino_logits.shape == (b, 64)
    assert float(t_out.dino_logits.abs().max().item()) <= 1.0001

    s_out = student(
        mz=v_dev["mz"],
        kmd=v_dev["kmd"],
        relative_rt=v_dev["relative_rt"],
        abundance=v_dev["abundance"],
        dqs=v_dev["dqs"],
        eic_patches=v_dev["eic_patches"],
        iso_features=v_dev["iso_features"],
        token_mask=v_dev["token_mask"],
        analyzer_id=v_dev["analyzer_id"],
        polarity_id=v_dev["polarity_id"],
        chrom_id=v_dev["chrom_id"],
        abundance_mask=None,
        grl_lambda=0.0,
        compute_ms2=False,
    )
    assert s_out.dino_logits is not None
    sa, sb = s_out.dino_logits.chunk(2, dim=0)
    ha, hb = s_out.sample_embedding.chunk(2, dim=0)
    l_dino = dino_self_distillation_loss([sa, sb], t_out.dino_logits, student_h_views=[ha, hb], teacher_h=t_out.sample_embedding)
    assert torch.isfinite(l_dino) and float(l_dino.item()) >= 0.0
    l_dino.backward()
    assert student.dino_head is not None and student.dino_head.prototypes.weight.grad is not None
    assert torch.isfinite(student.dino_head.prototypes.weight.grad).all()

    # Verify full ChromaFMMultiTaskLoss integrates dino mode cleanly
    crit = ChromaFMMultiTaskLoss()
    main_out = student(
        mz=batch["mz"],
        kmd=batch["kmd"],
        relative_rt=batch["relative_rt"],
        abundance=batch["abundance"],
        dqs=batch["dqs"],
        eic_patches=batch["eic_patches"],
        iso_features=batch["iso_features"],
        token_mask=batch["token_mask"],
        analyzer_id=batch["analyzer_id"],
        polarity_id=batch["polarity_id"],
        chrom_id=batch["chrom_id"],
        abundance_mask=torch.zeros((b, m), dtype=torch.bool),
        grl_lambda=0.1,
        compute_ms2=False,
    )
    tot, mdict = crit(
        main_out,
        target_abundance=batch["abundance"],
        abundance_mask=torch.zeros((b, m), dtype=torch.bool),
        token_mask=batch["token_mask"],
        study_int_ids=torch.tensor([0, 0, 1, 1]),
        assay_int_ids=torch.tensor([0, 0, 1, 1]),
        biospecimen_int_ids=torch.tensor([-1, -1, -1, -1]),
        is_pooled_qc=torch.zeros(b, dtype=torch.bool),
        phenotype_int_ids=torch.tensor([-1, -1, -1, -1]),
        h_view_a=ha.detach(),
        h_view_b=hb.detach(),
        dino_student_logits_a=sa.detach(),
        dino_student_logits_b=sb.detach(),
        dino_teacher_logits=t_out.dino_logits,
        dino_teacher_h=t_out.sample_embedding,
        polarity_id=batch["polarity_id"],
        chrom_id=batch["chrom_id"],
    )
    assert torch.isfinite(tot) and mdict["loss_view"] >= 0.0
    assert crit._dino_center is not None and crit._dino_center.shape == (1, 64)


def test_koleo_local_repulsion_and_twin_qc_masking() -> None:
    """Verify v3.1 DINOv2 KoLeo separates collapsed distinct subjects while sparing twins and QCs."""
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    from chromafm.model.losses import koleo_sample_loss, sample_embedding_anticollapse_loss

    # 1. Exact orthogonal distinct vectors -> KoLeo == 0.0
    h_orth = torch.eye(4, dtype=torch.float32)
    sids = torch.tensor([0, 0, 1, 1], dtype=torch.long)
    bids = torch.tensor([-1, -1, -1, -1], dtype=torch.long)
    qcs = torch.zeros(4, dtype=torch.bool)
    assert float(koleo_sample_loss(h_orth, sids, bids, qcs).item()) == pytest.approx(0.0, abs=1e-5)

    # 2. Collapsed distinct subjects -> strong positive loss & finite non-vanishing gradient
    h_col = F.normalize(
        torch.tensor(
            [[1.0, 0.0, 0.0, 0.0], [0.999, 0.04, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
            dtype=torch.float32,
        ),
        p=2,
        dim=-1,
    ).requires_grad_(True)
    l_col = koleo_sample_loss(h_col, sids, bids, qcs)
    assert float(l_col.item()) > 1.0
    l_col.backward()
    assert h_col.grad is not None and torch.isfinite(h_col.grad).all()
    assert float(h_col.grad[:2].norm().item()) > 0.5

    # 3. Identical multi-method twins (0 & 1) and identical same-study QCs (2 & 3) orthogonal across groups -> 0.0!
    h_pairs = torch.tensor(
        [[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
        dtype=torch.float32,
    )
    bids_twin = torch.tensor([7, 7, -1, -1], dtype=torch.long)
    qcs_pair = torch.tensor([False, False, True, True], dtype=torch.bool)
    assert float(koleo_sample_loss(h_pairs, sids, bids_twin, qcs_pair).item()) == pytest.approx(0.0, abs=1e-5)

    # 4. Integrated anticollapse loss remains finite and strictly higher for collapsed vs orthogonal
    l_reg_orth = sample_embedding_anticollapse_loss(h_orth, sids, bids, qcs)
    l_reg_col = sample_embedding_anticollapse_loss(h_col.detach(), sids, bids, qcs)
    assert torch.isfinite(l_reg_orth) and torch.isfinite(l_reg_col)
    assert float(l_reg_col.item()) > float(l_reg_orth.item())


def test_preindexed_goal3_alignment_parity_and_no_sinkhorn() -> None:
    """Verify fast preindexed Goal 3 scorer matches legacy API and supports run_sinkhorn=False."""
    from chromafm.model.alignment import (
        evaluate_zero_shot_alignment,
        evaluate_zero_shot_alignment_preindexed,
        preindex_unit,
    )

    rng = np.random.default_rng(7)
    # Two co-mass isomer pairs + one unique mass
    mz_a = np.array([200.1000, 200.1005, 350.2000, 500.3000], dtype=np.float64)
    mz_b = np.array([200.1004, 200.1001, 350.2002, 500.3001], dtype=np.float64)
    emb_a = rng.standard_normal((4, 32)).astype(np.float32)
    emb_b = emb_a.copy()
    # Swap isomer order in study B so embedding distinguishes isomers even when mass favors wrong isomer!
    emb_b[0], emb_b[1] = emb_a[1], emb_a[0]
    fids_a = [f"FA{i}" for i in range(4)]
    fids_b = [f"FB{i}" for i in range(4)]
    gt = {("FA0", "FB1"), ("FA1", "FB0"), ("FA2", "FB2"), ("FA3", "FB3")}

    res_ref = evaluate_zero_shot_alignment(mz_a, emb_a, mz_b, emb_b, fids_a, fids_b, gt)
    ua = preindex_unit(mz_a, emb_a, fids_a)
    ub = preindex_unit(mz_b, emb_b, fids_b)
    res_fast = evaluate_zero_shot_alignment_preindexed(ua, ub, gt, run_sinkhorn=True)
    res_nosk = evaluate_zero_shot_alignment_preindexed(ua, ub, gt, run_sinkhorn=False)

    assert res_fast == res_ref
    assert res_fast["recall_at_1"] == 1.0
    assert res_fast["sinkhorn_recall_at_1"] == 1.0
    assert res_nosk["recall_at_1"] == 1.0
    assert res_nosk["sinkhorn_recall_at_1"] == 1.0


def test_colaus_client_eval_and_4x3_visualization_end_to_end(tmp_path: Path) -> None:
    """Verify CoLaus CSV role/order parsing, paired client eval (Sex + Case/Control), and 4x3 PNG rendering."""
    torch = pytest.importorskip("torch")
    import importlib.util
    import pandas as pd

    from chromafm.model.architecture import ChromaFMConfig, ChromaFMModel
    from chromafm.model.client_eval import evaluate_client_dataset, render_client_embeddings_figures

    # 1. Verify prepare_colaus_client_eval role & batch_order parsing (including _istd_mix immunity!)
    prep_path = Path(__file__).resolve().parents[1] / "scripts" / "prepare_colaus_client_eval.py"
    spec = importlib.util.spec_from_file_location("prepare_colaus_client_eval", prep_path)
    assert spec is not None and spec.loader is not None
    prep_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prep_mod)

    assert prep_mod.infer_colaus_role("qc", "20260923_b6_PooledQC8_istd_mix.mzML", "", "").value == "pooled_qc"
    assert prep_mod.infer_colaus_role("sample", "20260929_b7_DilutedQC1_istd_mix.mzML", "", "").value == "dilution_qc"
    assert prep_mod.infer_colaus_role("sample", "20260929_b7_NIST_istd_mix.mzML", "", "").value == "reference_standard"
    assert prep_mod.infer_colaus_role("sample", "20260820_b1_10_samp1_1232_Control_istd_mix.mzML", "Control", "1232").value == "biological"

    # 2. Build synthetic paired CLIENT_COLAUS__polar_neg and CLIENT_COLAUS__polar_pos units
    client_root = tmp_path / "colaus"
    rng = np.random.default_rng(123)
    n_bio = 24
    n_qc = 4
    n_feats = 20

    for pol_short, pol_full in (("neg", "negative"), ("pos", "positive")):
        udir = client_root / f"CLIENT_COLAUS__polar_{pol_short}"
        udir.mkdir(parents=True, exist_ok=True)
        run_ids = [f"20260820_637_polar_{pol_short}_b{(i % 3) + 1}_{i}_samp_{1000 + i}_istd_mix" for i in range(n_bio)]
        run_ids += [f"20260820_637_polar_{pol_short}_b1_PooledQC{q}_istd_mix" for q in range(n_qc)]
        n_tot = len(run_ids)

        feat_rows: dict[str, object] = {
            "feature_id": [f"F{k:03d}" for k in range(n_feats)],
            "mz": np.linspace(120.0, 650.0, n_feats),
            "rt_sec": np.linspace(40.0, 500.0, n_feats),
            "dqs": np.full(n_feats, 0.85, dtype=np.float32),
            "group_id": [f"G{k:03d}" for k in range(n_feats)],
            "adduct": ["[M-H]-" if pol_short == "neg" else "[M+H]+"] * n_feats,
        }
        areas = rng.uniform(1e4, 5e4, size=(n_feats, n_tot)).astype(np.float32)
        for i in range(n_bio):
            if i % 2 == 0:
                areas[0, i] *= 8.0  # sex signal
            if i >= n_bio // 2:
                areas[1, i] *= 6.0  # case/control signal
        for j, rid in enumerate(run_ids):
            feat_rows[f"datafile:{rid}:area"] = areas[:, j]
        pd.DataFrame(feat_rows).to_parquet(udir / "features.parquet", index=False)

        c_rows = []
        for i, rid in enumerate(run_ids):
            is_bio = i < n_bio
            c_rows.append(
                {
                    "run_id": rid,
                    "filename": f"{rid}.mzML",
                    "study_id": "CLIENT_COLAUS",
                    "assay_id": f"polar_{pol_short}",
                    "polarity": pol_full,
                    "batch": f"b{(i % 3) + 1}" if is_bio else "b1",
                    "batch_num": (i % 3) + 1 if is_bio else 1,
                    "batch_order": i + 1,
                    "samp_number": i + 1,
                    "role": "biological" if is_bio else "pooled_qc",
                    "case_or_control": ("Control" if i < n_bio // 2 else "Case") if is_bio else "",
                    "colaus_identifier": str(1000 + i) if is_bio else "",
                    "biospecimen_id": f"COLAUS_{1000 + i}" if is_bio else "",
                    "sex": ("Man" if i % 2 == 0 else "Woman") if is_bio else "",
                }
            )
        cdf = pd.DataFrame(c_rows)
        cdf.to_csv(udir / "client_metadata.csv", index=False)
        pd.DataFrame(
            {
                "run_id": cdf["run_id"],
                "study_id": "CLIENT_COLAUS",
                "assay_id": f"polar_{pol_short}",
                "role": cdf["role"],
                "biospecimen_id": cdf["biospecimen_id"],
                "batch_id": cdf["batch"],
                "injection_order": cdf["batch_order"],
                "biological_sex": cdf["sex"],
                "phenotype_label": cdf["case_or_control"],
                "polarity": pol_full,
                "chromatography": "hilic",
                "mass_analyzer": "qtof",
            }
        ).to_parquet(udir / "runs_metadata.parquet", index=False)

    # 3. Save a tiny checkpoint and run evaluate_client_dataset + render_client_embeddings_figures
    cfg = ChromaFMConfig.preset("tiny", ms2_embed_dim=32, n_studies_adv=16, iso_dim=12)
    model = ChromaFMModel(cfg).eval()
    ckpt_p = tmp_path / "tiny.pt"
    from dataclasses import asdict

    torch.save({"config": asdict(cfg), "model_state_dict": model.state_dict(), "splits": {}}, ckpt_p)

    embs_npz = tmp_path / "client_embs.npz"
    res = evaluate_client_dataset(
        model,
        str(client_root),
        device=torch.device("cpu"),
        use_bf16=False,
        max_tokens=32,
        min_dqs=0.35,
        cache_dir=tmp_path / "cache",
        run_finetune=True,
        ft_epochs=2,
        ft_fewshot_trials=2,
        save_embeddings_path=str(embs_npz),
    )
    assert "CLIENT_COLAUS__polar_neg" in res["per_polarity"]
    assert "CLIENT_COLAUS__polar_pos" in res["per_polarity"]
    neg_r = res["per_polarity"]["CLIENT_COLAUS__polar_neg"]
    assert neg_r["n_pooled_qc"] == n_qc
    assert neg_r["pooled_qc_cosine"] is not None
    assert neg_r["sex"]["probe_auroc"] is not None
    assert neg_r["sex"]["finetuned_auroc"] is not None
    assert neg_r["sex"]["raw_ms1_auroc"] is not None
    assert neg_r["case_or_control"]["probe_auroc"] is not None
    assert neg_r["case_or_control"]["finetuned_auroc"] is not None
    assert res["paired_cross_polarity"]["cross_polarity_twins"]["n_paired_subjects"] == n_bio
    assert res["paired_cross_polarity"]["cross_polarity_zero_shot_sex"]["mean_xpol_auroc"] is not None
    assert res["paired_cross_polarity"]["cross_polarity_zero_shot_case_or_control"]["mean_xpol_auroc"] is not None
    assert embs_npz.exists()

    viz = render_client_embeddings_figures(
        checkpoint_path=str(ckpt_p),
        client_location=str(client_root),
        output_dir=tmp_path / "figs",
        max_tokens=32,
        min_dqs=0.35,
        cache_dir=tmp_path / "cache",
        load_embeddings_path=str(embs_npz),
    )
    assert len(viz["saved_figures"]) == 3
    for fp in viz["saved_figures"]:
        assert Path(fp).exists() and Path(fp).stat().st_size > 10_000


def test_v4_five_pillar_architecture_intensity_rank_and_mass_tie_honesty() -> None:
    """Verify v4 intensity_rank masking, projection-head separation, zero-GRL, and tie-honest Goal 3 mass_only."""
    torch = pytest.importorskip("torch")
    from chromafm.model.alignment import evaluate_zero_shot_alignment_preindexed, preindex_unit
    from chromafm.model.architecture import ChromaFMConfig, ChromaFMModel
    from chromafm.model.losses import ChromaFMMultiTaskLoss, LossWeights

    # 1. Exact-mass tie honesty: two isomers with IDENTICAL m/z -> mass_only_r1 MUST be 0.5, NOT 1.0!
    mz_tie = np.array([250.1000, 250.1000], dtype=np.float64)
    emb_a = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    emb_b = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32)
    ua = preindex_unit(mz_tie, emb_a, ["A0", "A1"])
    ub = preindex_unit(mz_tie, emb_b, ["B0", "B1"])
    ev = evaluate_zero_shot_alignment_preindexed(ua, ub, {("A0", "B1"), ("A1", "B0")}, run_sinkhorn=True)
    assert ev["recall_at_1"] == 1.0
    assert ev["sinkhorn_recall_at_1"] == 1.0
    assert ev["mass_only_recall_at_1"] == pytest.approx(0.5, abs=1e-6)

    # 2. v4 model: intensity_rank masking prevents leakage & contrastive_embedding separates L4/L6 from h_bio
    torch.manual_seed(99)
    cfg = ChromaFMConfig.preset("tiny", ms2_embed_dim=32, n_studies_adv=16, iso_dim=12)
    assert cfg.use_intensity_rank is True and cfg.use_contrastive_proj is True
    model = ChromaFMModel(cfg).eval()

    b, m = 4, 16
    mz = torch.linspace(150.0, 600.0, m).unsqueeze(0).expand(b, -1)
    kmd = torch.zeros(b, m)
    rt = torch.linspace(0.05, 0.95, m).unsqueeze(0).expand(b, -1)
    abund = torch.randn(b, m)
    dqs = torch.full((b, m), 0.9)
    eic = torch.ones(b, m, 32) / 32.0
    iso = torch.zeros(b, m, 12)
    tmask = torch.ones(b, m, dtype=torch.bool)
    amask = torch.zeros(b, m, dtype=torch.bool)
    amask[:, 0] = True
    aid = torch.ones(b, dtype=torch.long)

    # Changing masked token's intensity_rank MUST produce identical tokenizer output for that masked token!
    ir1 = torch.linspace(0.0, 1.0, m).unsqueeze(0).expand(b, -1).clone()
    ir2 = ir1.clone()
    ir2[:, 0] = 0.99
    tok1, _ = model.tokenizer(mz, kmd, rt, abund, dqs, eic, iso, aid, aid, aid, abundance_mask=amask, intensity_rank=ir1)
    tok2, _ = model.tokenizer(mz, kmd, rt, abund, dqs, eic, iso, aid, aid, aid, abundance_mask=amask, intensity_rank=ir2)
    assert torch.allclose(tok1[:, 0], tok2[:, 0], atol=1e-6)
    # Changing an UNMASKED token's intensity_rank MUST change its representation!
    ir3 = ir1.clone()
    ir3[:, 1] = 0.99
    tok3, _ = model.tokenizer(mz, kmd, rt, abund, dqs, eic, iso, aid, aid, aid, abundance_mask=amask, intensity_rank=ir3)
    assert not torch.allclose(tok1[:, 1], tok3[:, 1], atol=1e-4)

    # 3. Forward + v4 zero-GRL 5-pillar loss check
    model.train()
    out = model(
        mz=mz,
        kmd=kmd,
        relative_rt=rt,
        abundance=abund,
        intensity_rank=ir1,
        dqs=dqs,
        eic_patches=eic,
        iso_features=iso,
        token_mask=tmask,
        analyzer_id=aid,
        polarity_id=aid,
        chrom_id=aid,
        abundance_mask=amask,
        grl_lambda=0.0,
        compute_ms2=False,
    )
    assert out.sample_repr is not None and out.contrastive_embedding is not None
    assert out.polarity_logits is None and out.chrom_logits is None
    crit = ChromaFMMultiTaskLoss(LossWeights())
    assert crit.w.study_adversary == 0.0
    tot, mdict = crit(
        out,
        target_abundance=abund,
        abundance_mask=amask,
        token_mask=tmask,
        study_int_ids=torch.tensor([0, 0, 1, 1]),
        assay_int_ids=torch.tensor([0, 1, 2, 3]),
        biospecimen_int_ids=torch.tensor([1, 1, 2, 2]),
        is_pooled_qc=torch.zeros(b, dtype=torch.bool),
        phenotype_int_ids=torch.tensor([0, 1, 0, 1]),
    )
    assert torch.isfinite(tot) and mdict["loss_adv"] == 0.0
    tot.backward()
    assert model.contrastive_proj is not None
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.contrastive_proj.parameters())

    # 4. v4.2 anticollapse: VICReg diagonal variance floor blocks rank-1 collapse & pre-L2 repr_center penalizes off-center cone
    from chromafm.model.losses import sample_embedding_anticollapse_loss

    assert cfg.use_sample_center is False
    g_iso = torch.Generator().manual_seed(0)
    h_iso = torch.nn.functional.normalize(torch.randn(32, 32, generator=g_iso), p=2, dim=-1)
    # Rank-1 axis-aligned collapsed vectors (+/- e_0): off-diagonal cov == 0, but var_loss catches collapse!
    h_rank1 = torch.zeros(32, 32)
    h_rank1[:16, 0] = 1.0
    h_rank1[16:, 0] = -1.0
    s_ac = torch.arange(32) // 8
    b_ac = torch.full((32,), -1, dtype=torch.long)
    q_ac = torch.zeros(32, dtype=torch.bool)
    loss_iso = sample_embedding_anticollapse_loss(
        h_iso, s_ac, b_ac, q_ac, sample_repr=h_iso * (32**0.5), var_weight=0.5, repr_center_weight=1.5
    )
    loss_r1 = sample_embedding_anticollapse_loss(
        h_rank1, s_ac, b_ac, q_ac, sample_repr=h_rank1 * (32**0.5), var_weight=0.5, repr_center_weight=1.5
    )
    loss_off = sample_embedding_anticollapse_loss(
        h_iso, s_ac, b_ac, q_ac, sample_repr=h_iso * (32**0.5) + 2.0, var_weight=0.5, repr_center_weight=1.5
    )
    assert float(loss_r1.item()) > float(loss_iso.item()) + 0.15
    assert float(loss_off.item()) > float(loss_iso.item()) + 3.0

    # 5. Optional RunningMeanCenter (still supported for legacy/experimental configs)
    from chromafm.model.architecture import RunningMeanCenter

    rc = RunningMeanCenter(8, momentum=0.1).train()
    x1 = torch.randn(16, 8) + 5.0
    y1 = rc(x1, update=True)
    assert torch.allclose(y1.mean(dim=0), torch.zeros(8), atol=1e-5)
    assert bool(rc.initialized.item()) is True
    saved_mean = rc.running_mean.clone()
    _ = rc(x1 + 10.0, update=False)
    assert torch.allclose(rc.running_mean, saved_mean)
    rc.eval()
    y_batch = rc(x1)
    y_single = rc(x1[:1])
    assert torch.allclose(y_batch[:1], y_single, atol=1e-6)


def test_same_matrix_vs_cross_tissue_twin_evaluation() -> None:
    """Verify Same-Matrix twins (CSF_NEG<->CSF_POS, PLASMA_NEG<->PLASMA_POS) are cleanly separated from Cross-Tissue twins (CSF<->PLASMA)."""
    from chromafm.model.twin_eval import (
        canonicalize_tissue_matrix,
        evaluate_multi_method_twins,
        is_cross_tissue_pair,
        is_same_matrix_pair,
    )

    assert canonicalize_tissue_matrix("cerebrospinal fluid", "CSF_NEG_mass_spectrometry") == "csf"
    assert canonicalize_tissue_matrix("", "PLASMA_POS_mass_spectrometry") == "plasma"
    assert canonicalize_tissue_matrix("", "NEG_1_Cecal_metabolite_profiling") == "cecal"
    assert canonicalize_tissue_matrix("", "POS_1_Serum_metabolite_profiling") == "serum"
    assert canonicalize_tissue_matrix("blood", "Serum_POS") == "serum"
    assert canonicalize_tissue_matrix("renal cortex", "a0") == "kidney"
    assert canonicalize_tissue_matrix("adrenal gland", "a0") == "adrenal gland"
    assert canonicalize_tissue_matrix("", "LC-MS_negative_reverse-phase_metabolite_profiling") == ""
    assert is_cross_tissue_pair("csf", "plasma") is True
    assert is_same_matrix_pair("csf", "csf") is True
    assert is_same_matrix_pair("plasma", "") is True  # missing metadata on one side is not cross-tissue

    # Synthetic MTBLS413-style study: 6 subjects x 4 assays (CSF_NEG, CSF_POS, PLASMA_NEG, PLASMA_POS).
    # CSF lives in dims [0..7], Plasma lives in dims [8..15] (orthogonal tissues!),
    # while POS <-> NEG of the SAME tissue share the exact subject vector!
    n_subj = 6
    embs_list: list[np.ndarray] = []
    studies: list[str] = []
    assays: list[str] = []
    bios: list[str | None] = []
    pols: list[int] = []
    mats: list[str] = []
    for subj in range(n_subj):
        v_csf = np.zeros(16, dtype=np.float32)
        v_csf[0] = 1.0  # shared CSF organ axis
        v_csf[1 + subj] = 0.8  # subject identity inside CSF
        v_csf /= np.linalg.norm(v_csf)

        v_pla = np.zeros(16, dtype=np.float32)
        v_pla[8] = 1.0  # shared Plasma organ axis (orthogonal to CSF!)
        v_pla[9 + ((subj + 2) % n_subj)] = 0.8  # scrambled subject axis vs CSF
        v_pla /= np.linalg.norm(v_pla)

        for aid, pol, mat, vec in (
            ("CSF_NEG_mass_spectrometry", 2, "csf", v_csf),
            ("CSF_POS_mass_spectrometry", 1, "csf", v_csf),
            ("PLASMA_NEG_mass_spectrometry", 2, "plasma", v_pla),
            ("PLASMA_POS_mass_spectrometry", 1, "plasma", v_pla),
        ):
            embs_list.append(vec)
            studies.append("MTBLS_SYNTH")
            assays.append(aid)
            bios.append(f"SUBJ_{subj}")
            pols.append(pol)
            mats.append(mat)

    embs = np.stack(embs_list, axis=0)
    res = evaluate_multi_method_twins(embs, studies, assays, bios, pols, mats)
    assert res["same_matrix_twin_n"] == 24
    assert res["same_matrix_twin_r1"] == 1.0
    assert res["same_matrix_cross_polarity_twin_n"] == 24
    assert res["same_matrix_cross_polarity_twin_r1"] == 1.0
    assert res["cross_tissue_twin_n"] == 24
    assert res["cross_tissue_twin_r1"] is not None and float(res["cross_tissue_twin_r1"]) < 1.0
    # Per-study breakdown reports both matrices and separate Same-Matrix vs Cross-Tissue R@1
    by_s = res["twin_by_study"]
    assert isinstance(by_s, dict) and "MTBLS_SYNTH" in by_s
    assert by_s["MTBLS_SYNTH"]["same_matrix_r1"] == 1.0
    assert by_s["MTBLS_SYNTH"]["matrices"] == ["csf", "plasma"]

    # Trivial 1-biospecimen study (all runs share the same biospecimen_id -> random_r1 == 1.0) must be excluded!
    res_triv = evaluate_multi_method_twins(
        embs[:4],
        ["ST_TRIV"] * 4,
        ["A_NEG", "A_POS", "B_NEG", "B_POS"],
        ["SAME_POOL"] * 4,
        [2, 1, 2, 1],
        ["plasma", "plasma", "serum", "serum"],
    )
    assert res_triv["multi_method_twin_n"] == 0
    assert res_triv["same_matrix_twin_n"] == 0
    assert res_triv["cross_tissue_twin_n"] == 0


def test_v43_same_matrix_losses_sampler_and_eval_center() -> None:
    """Verify v4.3: L4, L5c CORAL, and StudyAwareBatchSampler never pull distinct tissues together, and eval_center centers h_bio."""
    torch = pytest.importorskip("torch")
    from chromafm.model.architecture import ChromaFMConfig, ChromaFMModel
    from chromafm.model.dataset import ChromaFMDataset, StudyAwareBatchSampler
    from chromafm.model.losses import multi_method_twin_clip_loss, within_study_assay_coral_loss
    from chromafm.model.tokenizer import SampleFeatureTokens

    # 1. Cross-tissue only batch (CSF matrix=1 vs Plasma matrix=2): L4 and L5c must BOTH be 0.0!
    h_csf = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.98, 0.2, 0.0, 0.0]])
    h_pla = torch.tensor([[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.98, 0.2]])
    h_ct = torch.nn.functional.normalize(torch.cat([h_csf, h_pla], dim=0), p=2, dim=-1)
    sids = torch.zeros(4, dtype=torch.long)
    aids = torch.tensor([0, 0, 1, 1], dtype=torch.long)
    bids = torch.tensor([10, 11, 10, 11], dtype=torch.long)
    mats_diff = torch.tensor([1, 1, 2, 2], dtype=torch.long)
    mats_same = torch.tensor([1, 1, 1, 1], dtype=torch.long)

    assert float(multi_method_twin_clip_loss(h_ct, sids, aids, bids, matrix_int_ids=mats_diff).item()) == 0.0
    assert float(within_study_assay_coral_loss(h_ct, sids, aids, matrix_int_ids=mats_diff).item()) == 0.0
    # Same-matrix assays with shifted centroids must produce strictly positive L4 and L5c!
    assert float(multi_method_twin_clip_loss(h_ct, sids, aids, bids, matrix_int_ids=mats_same).item()) > 0.5
    assert float(within_study_assay_coral_loss(h_ct, sids, aids, matrix_int_ids=mats_same).item()) > 0.5

    # 2. StudyAwareBatchSampler must only register same-matrix assay pairs (CSF<->CSF, PLASMA<->PLASMA), never CSF<->PLASMA
    samples: list[SampleFeatureTokens] = []
    for subj in range(4):
        for aid in ("CSF_NEG", "CSF_POS", "PLASMA_NEG", "PLASMA_POS"):
            samples.append(
                SampleFeatureTokens(
                    run_id=f"{aid}_{subj}",
                    study_id="ST_MT",
                    assay_id=aid,
                    unit_id=f"ST_MT__{aid}",
                    mz=np.array([150.1, 250.2], dtype=np.float32),
                    relative_rt=np.array([0.2, 0.7], dtype=np.float32),
                    normalized_abundance=np.array([0.3, -0.3], dtype=np.float32),
                    dqs_score=np.array([0.9, 0.9], dtype=np.float32),
                    biospecimen_id=f"S{subj}",
                )
            )
    ds = ChromaFMDataset(samples)
    sampler = StudyAwareBatchSampler(ds, studies_per_batch=1, samples_per_study=8, batches_per_epoch=4, seed=1)
    pairs = sampler.twin_assay_pairs_by_study.get("ST_MT", [])
    pair_names = {(a1, a2) for _, a1, a2, _ in pairs}
    assert ("CSF_NEG", "CSF_POS") in pair_names
    assert ("PLASMA_NEG", "PLASMA_POS") in pair_names
    assert ("CSF_NEG", "PLASMA_NEG") not in pair_names
    assert ("CSF_NEG", "PLASMA_POS") not in pair_names

    # 3. Post-training frozen eval_center on ChromaFMModel
    cfg = ChromaFMConfig(d_model=16, n_heads=2, n_layers=1, ms2_embed_dim=8, n_studies_adv=4, dino_prototypes=8)
    m = ChromaFMModel(cfg).eval()
    assert bool(m.use_eval_center.item()) is False
    # Off-center vectors around +e_0
    g = torch.Generator().manual_seed(3)
    raw_u = torch.nn.functional.normalize(torch.randn(64, 16, generator=g) * 0.2 + torch.eye(1, 16), p=2, dim=-1)
    mu = raw_u.mean(dim=0, keepdim=True)
    assert float((mu @ mu.T).item()) > 0.5
    m.set_eval_center(mu)
    assert bool(m.use_eval_center.item()) is True
    centered_u = m._apply_eval_center(raw_u)
    mu_c = centered_u.mean(dim=0, keepdim=True)
    assert float((mu_c @ mu_c.T).item()) < 0.05
    # Single-sample deterministic check
    assert torch.allclose(m._apply_eval_center(raw_u[:1]), centered_u[:1], atol=1e-6)


def test_v44_mvc_zero_leakage_and_hbio_gradients() -> None:
    """Verify v4.4 MVC decoder has zero abundance/intensity_rank leakage and drives gradients into h_bio."""
    torch = pytest.importorskip("torch")
    from chromafm.model.architecture import ChromaFMConfig, ChromaFMModel
    from chromafm.model.losses import ChromaFMMultiTaskLoss, LossWeights

    torch.manual_seed(44)
    cfg = ChromaFMConfig.preset("tiny", ms2_embed_dim=16, n_studies_adv=8, iso_dim=12)
    cfg.n_pool_queries = 4
    cfg.use_mvc_decoder = True
    assert cfg.use_mvc_decoder is True
    model = ChromaFMModel(cfg).eval()

    b, m = 4, 16
    mz = torch.linspace(120.0, 800.0, m).unsqueeze(0).expand(b, -1)
    kmd = torch.zeros(b, m)
    rt = torch.linspace(0.05, 0.95, m).unsqueeze(0).expand(b, -1)
    abund_a = torch.randn(b, m)
    irank_a = torch.rand(b, m)
    dqs = torch.full((b, m), 0.9)
    eic = torch.ones(b, m, 32) / 32.0
    iso = torch.zeros(b, m, 12)
    tmask = torch.ones(b, m, dtype=torch.bool)
    amask = torch.zeros(b, m, dtype=torch.bool)
    amask[:, :4] = True
    aid = torch.ones(b, dtype=torch.long)

    # Perturb ONLY masked positions' abundance & intensity_rank wildly; pred_mvc_abundance must be bit-identical!
    abund_b = abund_a.clone()
    abund_b[amask] = 99.0
    irank_b = irank_a.clone()
    irank_b[amask] = 0.01

    with torch.no_grad():
        out_a = model(
            mz=mz, kmd=kmd, relative_rt=rt, abundance=abund_a, dqs=dqs, eic_patches=eic,
            iso_features=iso, token_mask=tmask, analyzer_id=aid, polarity_id=aid, chrom_id=aid,
            abundance_mask=amask, intensity_rank=irank_a, compute_ms2=False,
        )
        out_b = model(
            mz=mz, kmd=kmd, relative_rt=rt, abundance=abund_b, dqs=dqs, eic_patches=eic,
            iso_features=iso, token_mask=tmask, analyzer_id=aid, polarity_id=aid, chrom_id=aid,
            abundance_mask=amask, intensity_rank=irank_b, compute_ms2=False,
        )
    assert out_a.pred_mvc_abundance is not None and out_b.pred_mvc_abundance is not None
    assert out_a.pred_mvc_abundance.shape == (b * 4,)
    assert torch.allclose(out_a.pred_mvc_abundance, out_b.pred_mvc_abundance, atol=1e-6, rtol=0.0)
    assert torch.allclose(out_a.sample_embedding, out_b.sample_embedding, atol=1e-6, rtol=0.0)

    # Zero-overhead at inference when abundance_mask is None
    with torch.no_grad():
        out_inf = model(
            mz=mz, kmd=kmd, relative_rt=rt, abundance=abund_a, dqs=dqs, eic_patches=eic,
            iso_features=iso, token_mask=tmask, analyzer_id=aid, polarity_id=aid, chrom_id=aid,
            abundance_mask=None, intensity_rank=irank_a, compute_ms2=False,
        )
    assert out_inf.pred_mvc_abundance is None

    # Gradient check: ONLY loss_mvc active -> gradients MUST flow into mvc_decoder, sample_proj, and pool_gate!
    model.train()
    out_tr = model(
        mz=mz, kmd=kmd, relative_rt=rt, abundance=abund_a, dqs=dqs, eic_patches=eic,
        iso_features=iso, token_mask=tmask, analyzer_id=aid, polarity_id=aid, chrom_id=aid,
        abundance_mask=amask, intensity_rank=irank_a, compute_ms2=False,
    )
    mvc_only_w = LossWeights(
        masked_abundance=0.0,
        mvc_abundance=1.0,
        ms2_distillation=0.0,
        cross_study_feature=0.0,
        twin_clip=0.0,
        qc_invariance=0.0,
        study_adversary=0.0,
        method_coral=0.0,
        within_study_phenotype=0.0,
        disjoint_view=0.0,
        anticollapse=0.0,
    )
    crit = ChromaFMMultiTaskLoss(mvc_only_w)
    loss, metrics = crit(
        out_tr,
        target_abundance=abund_a,
        abundance_mask=amask,
        token_mask=tmask,
        study_int_ids=torch.zeros(b, dtype=torch.long),
        assay_int_ids=torch.zeros(b, dtype=torch.long),
        biospecimen_int_ids=torch.full((b,), -1, dtype=torch.long),
        is_pooled_qc=torch.zeros(b, dtype=torch.bool),
        phenotype_int_ids=torch.full((b,), -1, dtype=torch.long),
    )
    assert metrics["loss_mvc"] > 0.0
    loss.backward()
    assert model.mvc_decoder is not None
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.mvc_decoder.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.sample_proj.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.pool_gate.parameters())

    # Backwards-compatible load_state_dict missing mvc_decoder.* keys
    legacy_sd = {k: v for k, v in model.state_dict().items() if not k.startswith("mvc_decoder.")}
    missing, unexpected = ChromaFMModel(cfg).load_state_dict(legacy_sd, strict=False)
    assert any(k.startswith("mvc_decoder.") for k in missing) and not unexpected


def test_v45_clean_loss_defaults_no_invar_collapse() -> None:
    """Verify v4.5 restores v4.3 uncentered invariance weights (no h_invar collapse) alongside MVC and l7-every=1 balance."""
    torch = pytest.importorskip("torch")
    from chromafm.model.losses import ChromaFMMultiTaskLoss, LossWeights

    w = LossWeights()
    assert w.mvc_abundance == pytest.approx(0.0)
    assert w.qc_invariance == pytest.approx(1.8)
    assert w.method_coral == pytest.approx(1.0)
    assert w.disjoint_view == pytest.approx(0.40)
    crit = ChromaFMMultiTaskLoss(w)
    assert not hasattr(crit, "_ema_h_mean")


def test_hybrid_isab_permutation_equivariance_params_and_grads() -> None:
    """Verify HybridISAB is strictly permutation-equivariant/invariant, leaner than SAB, and trains cleanly."""
    torch = pytest.importorskip("torch")
    from chromafm.model.architecture import ChromaFMConfig, ChromaFMModel

    torch.manual_seed(99)
    cfg_sab = ChromaFMConfig.preset("small")
    cfg_isab = ChromaFMConfig.preset("small")
    cfg_isab.backbone_type = "hybrid_isab"
    cfg_isab.n_inducing = 96
    cfg_isab.isab_final_sab = True

    n_sab = sum(p.numel() for p in ChromaFMModel(cfg_sab).parameters())
    n_isab = sum(p.numel() for p in ChromaFMModel(cfg_isab).parameters())
    assert n_isab < n_sab

    for use_tail_sab in (False, True):
        cfg_tiny = ChromaFMConfig.preset("tiny", ms2_embed_dim=16, n_studies_adv=8, iso_dim=12)
        cfg_tiny.backbone_type = "hybrid_isab"
        cfg_tiny.n_inducing = 16
        cfg_tiny.isab_final_sab = use_tail_sab
        cfg_tiny.use_mvc_decoder = True
        model = ChromaFMModel(cfg_tiny).eval()

        b, m = 2, 24
        mz = torch.linspace(120.0, 900.0, m).unsqueeze(0).expand(b, -1).clone()
        kmd = torch.randn(b, m) * 0.05
        rt = torch.linspace(0.05, 0.95, m).unsqueeze(0).expand(b, -1).clone()
        ab = torch.randn(b, m)
        ir = torch.rand(b, m)
        dqs = torch.full((b, m), 0.85)
        eic = torch.ones(b, m, 32) / 32.0
        iso = torch.randn(b, m, 12) * 0.1
        tmask = torch.ones(b, m, dtype=torch.bool)
        tmask[1, -4:] = False
        amask = torch.zeros(b, m, dtype=torch.bool)
        amask[:, :3] = True
        aid = torch.ones(b, dtype=torch.long)

        perm = torch.randperm(m)
        with torch.no_grad():
            out1 = model(
                mz=mz, kmd=kmd, relative_rt=rt, abundance=ab, intensity_rank=ir, dqs=dqs,
                eic_patches=eic, iso_features=iso, token_mask=tmask, analyzer_id=aid,
                polarity_id=aid, chrom_id=aid, abundance_mask=amask, compute_ms2=False,
            )
            out2 = model(
                mz=mz[:, perm], kmd=kmd[:, perm], relative_rt=rt[:, perm], abundance=ab[:, perm],
                intensity_rank=ir[:, perm], dqs=dqs[:, perm], eic_patches=eic[:, perm],
                iso_features=iso[:, perm], token_mask=tmask[:, perm], analyzer_id=aid,
                polarity_id=aid, chrom_id=aid, abundance_mask=amask[:, perm], compute_ms2=False,
            )

        assert torch.allclose(out1.sample_embedding, out2.sample_embedding, atol=1e-5)
        assert torch.allclose(out1.feature_embeddings[:, perm], out2.feature_embeddings, atol=1e-5)

        # Full backward check across inducing_points, stages, final SAB, and MVC decoder
        model.train()
        out_tr = model(
            mz=mz, kmd=kmd, relative_rt=rt, abundance=ab, intensity_rank=ir, dqs=dqs,
            eic_patches=eic, iso_features=iso, token_mask=tmask, analyzer_id=aid,
            polarity_id=aid, chrom_id=aid, abundance_mask=amask, compute_ms2=False,
        )
        loss = out_tr.sample_embedding.pow(2).sum() + out_tr.pred_abundance.pow(2).sum()
        assert out_tr.pred_mvc_abundance is not None
        loss = loss + out_tr.pred_mvc_abundance.pow(2).sum()
        loss.backward()
        assert model.inducing_points is not None and model.inducing_points.grad is not None
        assert model.inducing_points.grad.abs().sum() > 0


def test_hybrid_isab_multi_sab_and_dino_sinkhorn_queue() -> None:
    """Verify multi-layer trailing SAB in Hybrid ISAB, Sinkhorn FIFO queue, and correlated batch-drift views."""
    torch = pytest.importorskip("torch")
    from chromafm.model.architecture import ChromaFMConfig, ChromaFMModel
    from chromafm.model.losses import ChromaFMMultiTaskLoss, LossWeights, _sinkhorn_knopp_teacher_probs

    torch.manual_seed(11)
    # 1. Multi-SAB Hybrid ISAB config & legacy backwards compatibility
    cfg_sab = ChromaFMConfig.preset("small", ms2_embed_dim=1024, n_studies_adv=128, iso_dim=12)
    cfg_h2 = ChromaFMConfig.preset("small", ms2_embed_dim=1024, n_studies_adv=128, iso_dim=12)
    cfg_h2.backbone_type = "hybrid_isab"
    cfg_h2.n_inducing = 96
    cfg_h2.isab_final_sab = True
    cfg_h2.isab_final_sab_layers = 2
    m_h2 = ChromaFMModel(cfg_h2)
    assert len(m_h2.isab_stages) == 2
    assert len(m_h2.blocks) == 2
    assert sum(p.numel() for p in m_h2.parameters()) < sum(p.numel() for p in ChromaFMModel(cfg_sab).parameters())

    cfg_legacy = ChromaFMConfig.preset("small", ms2_embed_dim=1024, n_studies_adv=128, iso_dim=12)
    cfg_legacy.backbone_type = "hybrid_isab"
    cfg_legacy.n_inducing = 96
    cfg_legacy.isab_final_sab = True
    cfg_legacy.isab_final_sab_layers = 0  # legacy v47 checkpoint format
    m_leg = ChromaFMModel(cfg_legacy)
    assert len(m_leg.isab_stages) == 2 and len(m_leg.blocks) == 1

    # 2. Sinkhorn FIFO queue ring buffer fills, wraps cleanly, and preserves Pooled-QC target sharpness at K >> B
    b, k_proto = 8, 64
    t_base = torch.randn(b, k_proto) * 0.4
    # Rows 0 and 1 are identical Pooled-QC replicates peaking strongly on prototype 0
    t_base[0, :] = -0.3
    t_base[0, 0] = 1.0
    t_base[1, :] = t_base[0, :]
    q_diverse = torch.randn(256, k_proto) * 0.4
    p_no_q = _sinkhorn_knopp_teacher_probs(t_base, queue_logits=None, teacher_temp=0.05)
    p_with_q = _sinkhorn_knopp_teacher_probs(t_base, queue_logits=q_diverse, teacher_temp=0.05)
    assert p_with_q.shape == (b, k_proto)
    assert torch.allclose(p_with_q.sum(dim=-1), torch.ones(b), atol=1e-5)
    assert torch.isfinite(p_with_q).all()
    # With Q=256 diverse past runs, prototype 0 keeps much higher peak probability for the 2 identical QCs
    assert float(p_with_q[0, 0]) > float(p_no_q[0, 0]) * 2.0

    # Ring buffer push & wraparound check
    crit = ChromaFMMultiTaskLoss(LossWeights(), dino_queue_size=20)
    assert crit._get_dino_queue() is None
    for step_i in range(4):
        crit._push_dino_queue(torch.randn(8, k_proto))
    q_buf = crit._get_dino_queue()
    assert q_buf is not None and q_buf.shape == (20, k_proto) and torch.isfinite(q_buf).all()

    # 3. Correlated LC-MS batch-drift + LOD warp in _gather_dion_views
    import sys
    from pathlib import Path

    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from train_phase2 import _gather_dion_views

    m = 30
    batch_dev = {
        "mz": torch.linspace(100.0, 950.0, m).unsqueeze(0).repeat(4, 1),
        "kmd": torch.randn(4, m) * 0.05,
        "relative_rt": torch.linspace(0.05, 0.95, m).unsqueeze(0).repeat(4, 1),
        "abundance": torch.randn(4, m),
        "intensity_rank": torch.linspace(0.05, 0.95, m).unsqueeze(0).repeat(4, 1),
        "dqs": torch.full((4, m), 0.9),
        "eic_patches": torch.ones(4, m, 32) / 32.0,
        "iso_features": torch.zeros(4, m, 12),
        "token_mask": torch.ones(4, m, dtype=torch.bool),
        "analyzer_id": torch.ones(4, dtype=torch.long),
        "polarity_id": torch.ones(4, dtype=torch.long),
        "chrom_id": torch.ones(4, dtype=torch.long),
    }
    v_batch, v_av = _gather_dion_views(batch_dev, all_valid_parent=True)
    assert v_av is True
    assert v_batch["abundance"].shape[0] == 8
    assert torch.isfinite(v_batch["abundance"]).all()
    assert float(v_batch["intensity_rank"].min()) >= 0.0
    assert float(v_batch["intensity_rank"].max()) <= 1.0
    # View B (rows 4..7) should be standardized (~0 mean, ~1 std) and bounded
    vb_ab = v_batch["abundance"][4:]
    assert float(vb_ab.mean(dim=1).abs().max()) < 0.05
    assert float(vb_ab.abs().max()) <= 5.01


def test_jepa_continuous_ema_and_lejepa_sigreg() -> None:
    """Verify I-JEPA continuous EMA loss (with cross-technical swaps) and LeJEPA SIGReg."""
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F
    from chromafm.model.architecture import ChromaFMConfig, ChromaFMModel
    from chromafm.model.losses import jepa_continuous_ema_loss, sigreg_isotropic_gaussian_loss

    torch.manual_seed(13)
    # 1. SIGReg must heavily penalize off-center / collapsed embeddings vs isotropic N(0, I)
    x_iso = torch.randn(64, 32)
    x_shifted = x_iso + 2.5
    x_collapsed = torch.randn(64, 1).expand(64, 32).clone()
    s_iso = float(sigreg_isotropic_gaussian_loss(x_iso, n_slices=64))
    s_shift = float(sigreg_isotropic_gaussian_loss(x_shifted, n_slices=64))
    s_coll = float(sigreg_isotropic_gaussian_loss(x_collapsed, n_slices=64))
    assert s_iso < 0.15
    assert s_shift > s_iso * 5.0
    assert s_coll > s_iso * 3.0

    # 2. Cross-technical EMA teacher swap respects same-matrix boundary (never swaps CSF onto Plasma!)
    # Sample 0 (assay 0, bio 0, matrix 0) and Sample 1 (assay 1, bio 0, matrix 0) -> valid same-matrix twin
    # Sample 2 (assay 0, bio 1, matrix 0) and Sample 3 (assay 1, bio 1, matrix 1) -> cross-tissue, MUST NOT swap!
    t_h = F.normalize(
        torch.tensor(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        ),
        dim=-1,
    )
    # Predictions aligned with: row 0 -> partner row 1, row 1 -> partner row 0, row 2 -> self row 2, row 3 -> self row 3
    pred = F.normalize(
        torch.tensor(
            [
                [0.0, 1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            requires_grad=True,
        ),
        dim=-1,
    )
    loss_ct = jepa_continuous_ema_loss(
        [pred],
        t_h,
        study_int_ids=torch.tensor([0, 0, 0, 0]),
        assay_int_ids=torch.tensor([0, 1, 0, 1]),
        biospecimen_int_ids=torch.tensor([0, 0, 1, 1]),
        is_pooled_qc=torch.tensor([False, False, False, False]),
        matrix_int_ids=torch.tensor([0, 0, 0, 1]),
        cross_tech_prob=1.0,
    )
    # Exact 0.0 because rows 0<->1 swapped and rows 2,3 did NOT swap across different matrices!
    assert float(loss_ct.item()) < 1e-5
    loss_ct.backward()

    # 3. Model jepa_predictor forward & grad flow
    cfg = ChromaFMConfig.preset("tiny", ms2_embed_dim=16, n_studies_adv=8, iso_dim=12)
    cfg.backbone_type = "hybrid_isab"
    cfg.n_inducing = 16
    cfg.isab_final_sab = True
    cfg.isab_final_sab_layers = 2
    cfg.dino_prototypes = 0
    cfg.use_jepa_predictor = True
    model = ChromaFMModel(cfg)
    b, m = 4, 24
    out = model(
        mz=torch.linspace(100.0, 900.0, m).unsqueeze(0).repeat(b, 1),
        kmd=torch.zeros(b, m),
        relative_rt=torch.linspace(0.05, 0.95, m).unsqueeze(0).repeat(b, 1),
        abundance=torch.randn(b, m),
        dqs=torch.ones(b, m),
        eic_patches=torch.ones(b, m, 32) / 32.0,
        iso_features=torch.zeros(b, m, 12),
        token_mask=torch.ones(b, m, dtype=torch.bool),
        analyzer_id=torch.ones(b, dtype=torch.long),
        polarity_id=torch.ones(b, dtype=torch.long),
        chrom_id=torch.ones(b, dtype=torch.long),
        compute_ms2=False,
        compute_dino=False,
        compute_jepa=True,
    )
    assert out.dino_logits is None
    assert out.jepa_pred is not None and out.jepa_pred.shape == (b, cfg.d_model)
    assert torch.allclose(out.jepa_pred.norm(dim=-1), torch.ones(b), atol=1e-5)
    (out.jepa_pred.pow(2).sum() + sigreg_isotropic_gaussian_loss(out.sample_repr)).backward()
    assert model.jepa_predictor is not None
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.jepa_predictor.parameters())


def test_tokenizer_pqn_batch_gain_invariance_and_qc_subtracted_dispersion(tmp_path: Path) -> None:
    """Verify PQN removes global per-run batch gain shifts and QC subtraction demotes drifting junk."""
    import pandas as pd

    rng = np.random.default_rng(2026)
    n_feats = 50
    n_bio = 12
    n_qc = 6
    n_runs = n_bio + n_qc
    run_ids = [f"Bio_{i:02d}" for i in range(n_bio)] + [f"Pooled_QC_{i:02d}" for i in range(n_qc)]
    roles = ["biological"] * n_bio + ["pooled_qc"] * n_qc

    # Base housekeeping intensities (features 0..43)
    base_spec = rng.uniform(2e5, 8e5, size=(n_feats, 1)).astype(np.float32)
    clean_areas = base_spec * rng.uniform(0.92, 1.08, size=(n_feats, n_runs)).astype(np.float32)

    # Feature 44-46: Batch-drifting technical contaminants (low-mid abundance, huge drift in BOTH bio & QC!)
    for f_drift in (44, 45, 46):
        clean_areas[f_drift, : n_bio // 2] = 1_000.0
        clean_areas[f_drift, n_bio // 2 : n_bio] = 180_000.0
        clean_areas[f_drift, n_bio : n_bio + n_qc // 2] = 1_000.0
        clean_areas[f_drift, n_bio + n_qc // 2 :] = 180_000.0

    # Feature 47-48: True low-abundance biological biomarkers (strong bio fold-change, tight in Pooled-QC!)
    clean_areas[47, : n_bio // 2] = 1_500.0
    clean_areas[47, n_bio // 2 : n_bio] = 45_000.0
    clean_areas[47, n_bio:] = 10_000.0 * rng.uniform(0.95, 1.05, size=n_qc)

    clean_areas[48, : n_bio // 2] = 40_000.0
    clean_areas[48, n_bio // 2 : n_bio] = 1_200.0
    clean_areas[48, n_bio:] = 9_500.0 * rng.uniform(0.95, 1.05, size=n_qc)

    # Feature 49: Biological metabolite absent in QCs (0 in QCs) — must NOT saturate all bio runs to +6.0!
    clean_areas[49, : n_bio // 2] = 20_000.0
    clean_areas[49, n_bio // 2 : n_bio] = 80_000.0
    clean_areas[49, n_bio:] = 0.0

    def _write_assay(dir_p: Path, area_mat: np.ndarray) -> None:
        dir_p.mkdir(parents=True, exist_ok=True)
        rows: dict[str, object] = {
            "feature_id": [f"F{i:03d}" for i in range(n_feats)],
            "mz": np.linspace(150.0, 850.0, n_feats),
            "rt_sec": np.linspace(40.0, 700.0, n_feats),
            "dqs": np.full(n_feats, 0.90, dtype=np.float32),
            "group_id": [f"G{i:03d}" for i in range(n_feats)],
            "adduct": ["[M+H]+"] * n_feats,
        }
        for j, rid in enumerate(run_ids):
            rows[f"datafile:{rid}:area"] = area_mat[:, j]
        pd.DataFrame(rows).to_parquet(dir_p / "features.parquet", index=False)
        pd.DataFrame(
            [{"run_id": rid, "study_id": "ST_PQN", "assay_id": "rp_pos", "role": r} for rid, r in zip(run_ids, roles)]
        ).to_parquet(dir_p / "runs_metadata.parquet", index=False)

    # 1. Clean assay vs severely batch-gain-shifted assay (0.25x in batch 1, 4.0x in batch 2)
    dir_clean = tmp_path / "ST_PQN_CLEAN__rp_pos"
    dir_shift = tmp_path / "ST_PQN_SHIFT__rp_pos"
    gains = np.array(
        [0.25] * (n_bio // 2) + [4.0] * (n_bio // 2) + [0.3] * (n_qc // 2) + [3.5] * (n_qc // 2),
        dtype=np.float32,
    )
    shifted_areas = clean_areas * gains[None, :]
    _write_assay(dir_clean, clean_areas)
    _write_assay(dir_shift, shifted_areas)

    # Full token set: PQN must make normalized_abundance invariant to the 16x batch sensitivity shift!
    toks_clean = tokenize_extracted_assay(dir_clean, max_tokens=64, min_dqs=0.35)
    toks_shift = tokenize_extracted_assay(dir_shift, max_tokens=64, min_dqs=0.35)
    assert len(toks_clean) == len(toks_shift) == n_runs
    for tc, ts in zip(toks_clean, toks_shift):
        assert tc.feature_ids == ts.feature_ids
        assert np.allclose(tc.normalized_abundance, ts.normalized_abundance, atol=1e-2), (
            f"PQN failed to remove batch gain shift for {tc.run_id}: "
            f"max_diff={np.max(np.abs(tc.normalized_abundance - ts.normalized_abundance)):.4f}"
        )

    # Tight Pooled-QCs (IQR ~ 0.05) must NOT 4x-amplify & clip biological biomarker F047 to +/-6.0!
    f47_idx = toks_clean[0].feature_ids.index("F047")
    f47_lo = float(toks_clean[0].normalized_abundance[f47_idx])
    f47_hi = float(toks_clean[n_bio - 1].normalized_abundance[f47_idx])
    assert abs(f47_lo) < 5.0 and abs(f47_hi) < 5.0 and f47_hi > f47_lo + 0.5

    # Zero-QC feature F049 must retain distinct bio levels rather than saturating to +6.0 everywhere
    f49_idx = toks_clean[0].feature_ids.index("F049")
    f49_lo = float(toks_clean[0].normalized_abundance[f49_idx])
    f49_hi = float(toks_clean[n_bio - 1].normalized_abundance[f49_idx])
    assert f49_hi > f49_lo + 0.5 and f49_lo < 5.5

    # 2. Budget-constrained selection (max_tokens=16 -> 12 abundance + 4 variance slots):
    # True low-abundance biomarkers F047 & F048 MUST beat batch-drifting contaminants F044..F046!
    toks_sel = tokenize_extracted_assay(dir_shift, max_tokens=16, min_dqs=0.35, variance_token_frac=0.25)
    fids_bio0 = set(toks_sel[0].feature_ids or [])
    assert "F047" in fids_bio0 and "F048" in fids_bio0
    assert "F044" not in fids_bio0 and "F045" not in fids_bio0 and "F046" not in fids_bio0


def test_combat_and_qc_rlsc_batch_correction_baselines() -> None:
    """Verify Empirical-Bayes ComBat and Pooled-QC LOESS (QC-RLSC) remove batch/order drift while preserving biology."""
    from chromafm.model.batch_correction import combat_batch_correct, qc_rlsc_drift_correct

    rng = np.random.default_rng(77)
    n_samples, n_feats = 60, 40
    batches = np.array(["b1"] * 20 + ["b2"] * 20 + ["b3"] * 20)
    y_bio = np.tile([0, 1], n_samples // 2)  # balanced biology across batches

    # True signal: first 5 features separate y_bio strongly
    x_true = rng.normal(0.0, 0.3, size=(n_samples, n_feats)).astype(np.float32)
    x_true[y_bio == 1, :5] += 2.0

    # Inject strong batch-specific additive + multiplicative shifts across ALL features
    x_batch = x_true.copy()
    batch_shifts = rng.uniform(-3.0, 3.0, size=(3, n_feats)).astype(np.float32)
    batch_scales = rng.uniform(0.5, 2.2, size=(3, n_feats)).astype(np.float32)
    for b_i, b_name in enumerate(("b1", "b2", "b3")):
        m = batches == b_name
        x_batch[m] = x_batch[m] * batch_scales[b_i] + batch_shifts[b_i]

    x_cb = combat_batch_correct(x_batch, batches)
    assert x_cb.shape == x_batch.shape and np.all(np.isfinite(x_cb))
    # Batch mean spread across b1/b2/b3 must collapse dramatically after ComBat
    raw_b_spread = float(np.mean(np.std([x_batch[batches == b].mean(axis=0) for b in ("b1", "b2", "b3")], axis=0)))
    cb_b_spread = float(np.mean(np.std([x_cb[batches == b].mean(axis=0) for b in ("b1", "b2", "b3")], axis=0)))
    assert cb_b_spread < 0.15 * raw_b_spread
    # Biological separation on features 0..4 must remain intact!
    bio_gap = float(np.mean(x_cb[y_bio == 1, :5] - x_cb[y_bio == 0, :5]))
    assert bio_gap > 1.2

    # Sparse feature (only 1 non-zero value in batch 1) must NEVER explode into +200 PCA outliers!
    x_sparse = x_batch.copy()
    x_sparse[:, -1] = 0.0
    x_sparse[0, -1] = 4.5
    x_sparse[25, -1] = 3.8
    x_cb_sp = combat_batch_correct(x_sparse, batches)
    assert float(np.max(np.abs(x_cb_sp[:, -1]))) < 15.0

    # QC-RLSC test: smooth sinusoidal + linear injection-order drift recovered purely from Pooled-QCs
    t = np.linspace(0.0, 1.0, n_samples)
    qc_mask = np.zeros(n_samples, dtype=bool)
    qc_mask[::6] = True  # Pooled-QCs evenly spaced along injection order + closing QC
    qc_mask[-1] = True
    drift = (2.5 * t[:, None] + 1.2 * np.sin(2.0 * np.pi * t)[:, None]) * rng.uniform(0.6, 1.4, size=(1, n_feats))
    x_clean = rng.normal(0.0, 0.15, size=(n_samples, n_feats))
    x_clean[qc_mask] = rng.normal(0.0, 0.05, size=(int(qc_mask.sum()), n_feats))
    x_drifted = (x_clean + drift).astype(np.float32)

    x_rlsc = qc_rlsc_drift_correct(x_drifted, qc_mask, run_order=t)
    assert x_rlsc.shape == x_drifted.shape and np.all(np.isfinite(x_rlsc))
    # Drift variance along injection order must drop >80% on biological samples!
    bio_m = ~qc_mask
    raw_var = float(np.mean(np.var(x_drifted[bio_m], axis=0)))
    rlsc_var = float(np.mean(np.var(x_rlsc[bio_m], axis=0)))
    assert rlsc_var < 0.20 * raw_var


def test_anticollapse_participation_ratio_blocks_1d_arc_collapse() -> None:
    """Default anticollapse loss must strongly penalize 1D/2D spherical arc collapse (erank ~1.4) even when cone shrinks."""
    torch = pytest.importorskip("torch")
    from chromafm.model.losses import sample_embedding_anticollapse_loss

    torch.manual_seed(0)
    n, d = 32, 256
    sids = torch.arange(n) // 8
    bids = torch.full((n,), -1, dtype=torch.long)
    qcs = torch.zeros(n, dtype=torch.bool)

    # 1. Healthy high-rank cone (mean_cos ~ 0.85, erank >> 12)
    u0 = torch.nn.functional.normalize(torch.randn(1, d), p=2, dim=-1)
    noise = torch.randn(n, d)
    noise = noise - (noise @ u0.T) * u0
    noise = torch.nn.functional.normalize(noise, p=2, dim=-1)
    h_healthy = torch.nn.functional.normalize(0.85 * u0 + 0.52 * noise, p=2, dim=-1)

    # 2. Collapsed 1D arc on the sphere (mean_cos ~ 0.70, erank ~ 1.4) — exact cheat that fooled cone_loss + off-diag cov
    v1 = torch.randn(1, d)
    v1 = v1 - (v1 @ u0.T) * u0
    v1 = torch.nn.functional.normalize(v1, p=2, dim=-1)
    theta = torch.linspace(-0.9, 0.9, n).unsqueeze(-1)
    h_arc = torch.nn.functional.normalize(torch.cos(theta) * u0 + torch.sin(theta) * v1, p=2, dim=-1)
    h_arc.requires_grad_(True)

    loss_healthy = sample_embedding_anticollapse_loss(h_healthy, sids, bids, qcs)
    loss_arc = sample_embedding_anticollapse_loss(h_arc, sids, bids, qcs)
    # 1D arc must NEVER look cheaper than a healthy high-rank cone!
    assert float(loss_arc.item()) > float(loss_healthy.item()) + 0.8
    loss_arc.backward()
    assert h_arc.grad is not None and torch.isfinite(h_arc.grad).all()

    # 3. QC/twin-aware invariance: identical Pooled-QCs & twins must receive IDENTICAL gradients from cov+rank+cone
    #    (tested with koleo_weight=0.0 to avoid arbitrary argmin index tie-breaking on exact-duplicate nearest neighbors)
    h_rep = h_healthy.detach().clone()
    h_rep[1] = h_rep[0]  # Two Pooled-QC replicates in study 0
    h_rep[3] = h_rep[2]  # Two multi-method twins of biospecimen 42 in study 0
    h_rep.requires_grad_(True)
    qcs_rep = torch.zeros(n, dtype=torch.bool)
    qcs_rep[0] = True
    qcs_rep[1] = True
    bids_rep = torch.full((n,), -1, dtype=torch.long)
    bids_rep[2] = 42
    bids_rep[3] = 42
    loss_rep = sample_embedding_anticollapse_loss(h_rep, sids, bids_rep, qcs_rep, koleo_weight=0.0)
    loss_rep.backward()
    assert h_rep.grad is not None
    assert torch.allclose(h_rep.grad[0], h_rep.grad[1], atol=1e-6)
    assert torch.allclose(h_rep.grad[2], h_rep.grad[3], atol=1e-6)























