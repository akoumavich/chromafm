"""Phase 2 multi-task pretraining losses strictly enforcing ChromaFM scientific guardrails.

Guardrails enforced by construction:
1. Disease / phenotype supervision (`within_study_phenotype_loss`) is computed STRICTLY WITHIN
   each study (cases vs. controls in the same study/assay), preventing study-ID shortcut learning.
2. Paired DDA MS2 distillation (`ms2_distillation_loss`) operates ONLY on features carrying paired
   MS2 targets during pretraining; pure MS1 studies contribute cleanly with zero loss.
3. Sample-level batch invariance combines multi-method twin CLIP (`RP-Pos` <-> `RP-Neg` <-> `HILIC`),
   within-study Pooled-QC dispersion minimization, and GRL adversarial study erasure.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from chromafm.model.architecture import ChromaFMOutput


@dataclass
class LossWeights:
    """Relative weights for ChromaFM Phase 2 multi-task pretraining objectives."""

    masked_abundance: float = 1.0
    mvc_abundance: float = 0.0
    ms2_distillation: float = 1.0
    cross_study_feature: float = 1.0
    twin_clip: float = 1.5
    qc_invariance: float = 1.8
    study_adversary: float = 0.0
    method_coral: float = 1.0
    within_study_phenotype: float = 1.0
    disjoint_view: float = 0.40
    anticollapse: float = 0.65
    sigreg: float = 0.0
    temperature: float = 0.10
    l3_max_anchors: int = 512


def masked_abundance_loss(
    pred_abundance: torch.Tensor,
    target_abundance: torch.Tensor,
    abundance_mask: torch.Tensor,
    token_mask: torch.Tensor,
    *,
    corr_weight: float = 0.25,
) -> torch.Tensor:
    """L1: Smooth L1 (Huber) + per-sample Pearson correlation loss on masked valid MS1 abundances.

    Combining Huber with per-sample Pearson correlation (inspired by MS1-MPM) prevents conservative
    shrinkage toward zero while preserving exact calibrated magnitude and relative pathway ordering.
    """
    active = abundance_mask & token_mask
    if not bool(active.any()):
        return pred_abundance.sum() * 0.0
    huber = F.smooth_l1_loss(pred_abundance[active], target_abundance[active], beta=0.5)
    if corr_weight <= 0.0:
        return huber

    m_f = active.float()
    cnt = m_f.sum(dim=1)
    valid_rows = cnt >= 8.0
    if not bool(valid_rows.any()):
        return huber

    p = pred_abundance[valid_rows].float()
    t = target_abundance[valid_rows].float()
    w = m_f[valid_rows]
    c = cnt[valid_rows].unsqueeze(-1)

    p_mean = (p * w).sum(dim=1, keepdim=True) / c
    t_mean = (t * w).sum(dim=1, keepdim=True) / c
    dp = (p - p_mean) * w
    dt = (t - t_mean) * w

    var_p = (dp * dp).sum(dim=1)
    var_t = (dt * dt).sum(dim=1)
    has_var = (var_t > 1e-4) & (var_p > 1e-8)
    if not bool(has_var.any()):
        return huber

    cov = (dp * dt).sum(dim=1)
    r = (cov[has_var] / torch.sqrt(var_p[has_var] * var_t[has_var] + 1e-8)).clamp(-1.0, 1.0)
    corr_loss = (1.0 - r).mean().to(dtype=huber.dtype)
    return huber + corr_weight * corr_loss


def ms2_distillation_loss(
    pred_ms2: torch.Tensor,
    target_ms2: torch.Tensor | None,
    paired_ms2_mask: torch.Tensor | None,
    token_mask: torch.Tensor,
    *,
    ms2_batch_idx: torch.Tensor | None = None,
    ms2_tok_idx: torch.Tensor | None = None,
    ms2_target_vals: torch.Tensor | None = None,
) -> torch.Tensor:
    """L2: Cosine distillation onto frozen DreaMS MS2 embeddings (supports fast sparse indexing)."""
    if ms2_batch_idx is not None and ms2_tok_idx is not None and ms2_target_vals is not None:
        if ms2_batch_idx.numel() == 0:
            return pred_ms2.sum() * 0.0
        p = pred_ms2 if pred_ms2.ndim == 2 else pred_ms2[ms2_batch_idx, ms2_tok_idx]
        t = F.normalize(ms2_target_vals.to(dtype=p.dtype), p=2, dim=-1)
        return torch.mean(1.0 - torch.sum(p * t, dim=-1))

    if target_ms2 is None or paired_ms2_mask is None:
        return pred_ms2.sum() * 0.0
    active = paired_ms2_mask & token_mask
    if not bool(active.any()):
        return pred_ms2.sum() * 0.0
    p = pred_ms2[active]
    t = F.normalize(target_ms2[active].to(dtype=p.dtype), p=2, dim=-1)
    cos = torch.sum(p * t, dim=-1)
    return torch.mean(1.0 - cos)


def cross_study_feature_contrastive_loss(
    feature_embeddings: torch.Tensor,
    align_cluster_ids: torch.Tensor | None,
    study_int_ids: torch.Tensor,
    token_mask: torch.Tensor,
    *,
    mz: torch.Tensor | None = None,
    temperature: float = 0.10,
    max_anchors: int = 512,
    hard_neg_ppm: float = 25.0,
    hard_neg_min_da: float = 0.02,
) -> torch.Tensor:
    """L3: Cross-study MS1 feature InfoNCE + mass-windowed hard-negative isomer discrimination.

    Combines:
      1. Global cross-study InfoNCE over MS2-verified chemical clusters (automatically gathered
         across all DDP GPUs so 4x DDP contrasts across 8 studies per step instead of 2).
      2. Hard mass-gated isomer InfoNCE restricting negatives to tokens within `±25 ppm`
         (or `±0.02 Da`) of the anchor's exact m/z — forcing the transformer to rely on
         RT order, EIC shape, isotopes/adducts, and pathway context rather than m/z alone.
    """
    if align_cluster_ids is None:
        return feature_embeddings.sum() * 0.0

    dev = feature_embeddings.device
    d_emb = int(feature_embeddings.shape[-1])
    active = token_mask & (align_cluster_ids >= 0)
    idx = torch.nonzero(active, as_tuple=False)  # (K_loc, 2) -> (batch_i, tok_j)
    if idx.shape[0] > max_anchors:
        perm = torch.randperm(idx.shape[0], device=dev)[:max_anchors]
        idx = idx[perm]
    k_loc = int(idx.shape[0])

    if k_loc > 0:
        z_loc = F.normalize(feature_embeddings[idx[:, 0], idx[:, 1]], p=2, dim=-1)
        cids_loc = align_cluster_ids[idx[:, 0], idx[:, 1]]
        sids_loc = study_int_ids[idx[:, 0]]
        mz_loc = mz[idx[:, 0], idx[:, 1]].float() if mz is not None else torch.full((k_loc,), -1.0, device=dev)
    else:
        z_loc = feature_embeddings.new_zeros((0, d_emb))
        cids_loc = torch.empty((0,), dtype=torch.long, device=dev)
        sids_loc = torch.empty((0,), dtype=torch.long, device=dev)
        mz_loc = torch.empty((0,), dtype=torch.float32, device=dev)

    use_ddp = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
    if use_ddp:
        # Deadlock-free symmetric collective across ALL ranks (even if a rank has k_loc == 0).
        world_size = dist.get_world_size()
        rank = dist.get_rank()
        k_t = torch.tensor([k_loc], dtype=torch.long, device=dev)
        k_all = [torch.zeros_like(k_t) for _ in range(world_size)]
        dist.all_gather(k_all, k_t)
        ks = [int(x.item()) for x in k_all]
        max_k = max(ks)
        if sum(ks) < 2 or max_k == 0:
            return feature_embeddings.sum() * 0.0

        z_pad = (
            torch.cat([z_loc, feature_embeddings.new_zeros((max_k - k_loc, d_emb))], dim=0)
            if k_loc < max_k
            else z_loc
        )
        cid_pad = torch.full((max_k,), -1, dtype=torch.long, device=dev)
        sid_pad = torch.full((max_k,), -1, dtype=torch.long, device=dev)
        mz_pad = torch.full((max_k,), -1.0, dtype=torch.float32, device=dev)
        if k_loc > 0:
            cid_pad[:k_loc] = cids_loc
            sid_pad[:k_loc] = sids_loc
            mz_pad[:k_loc] = mz_loc

        z_g = [torch.empty_like(z_pad) for _ in range(world_size)]
        cid_g = [torch.empty_like(cid_pad) for _ in range(world_size)]
        sid_g = [torch.empty_like(sid_pad) for _ in range(world_size)]
        mz_g = [torch.empty_like(mz_pad) for _ in range(world_size)]
        with torch.no_grad():
            dist.all_gather(z_g, z_pad.detach())
            dist.all_gather(cid_g, cid_pad)
            dist.all_gather(sid_g, sid_pad)
            dist.all_gather(mz_g, mz_pad)
        # Preserve autograd gradients on local rank's slice (standard OpenCLIP/DDP InfoNCE pattern).
        z_g[rank] = z_pad

        z_parts, cid_parts, sid_parts, mz_parts = [], [], [], []
        rem_z_parts, rem_cid_parts, rem_sid_parts, rem_mz_parts = [], [], [], []
        loc_offset = 0
        for r_i, kr in enumerate(ks):
            if r_i == rank:
                loc_offset = sum(ks[:r_i])
            if kr > 0:
                z_parts.append(z_g[r_i][:kr])
                cid_parts.append(cid_g[r_i][:kr])
                sid_parts.append(sid_g[r_i][:kr])
                mz_parts.append(mz_g[r_i][:kr])
                if r_i != rank:
                    rem_z_parts.append(z_g[r_i][:kr])
                    rem_cid_parts.append(cid_g[r_i][:kr])
                    rem_sid_parts.append(sid_g[r_i][:kr])
                    rem_mz_parts.append(mz_g[r_i][:kr])
        z_pool = torch.cat(z_parts, dim=0)
        cids_pool = torch.cat(cid_parts, dim=0)
        sids_pool = torch.cat(sid_parts, dim=0)
        if rem_z_parts:
            z_rem = torch.cat(rem_z_parts, dim=0)
            cid_rem = torch.cat(rem_cid_parts, dim=0)
            sid_rem = torch.cat(rem_sid_parts, dim=0)
            mz_rem = torch.cat(rem_mz_parts, dim=0)
        else:
            z_rem = feature_embeddings.new_zeros((0, d_emb))
            cid_rem = torch.empty((0,), dtype=torch.long, device=dev)
            sid_rem = torch.empty((0,), dtype=torch.long, device=dev)
            mz_rem = torch.empty((0,), dtype=torch.float32, device=dev)
    else:
        if k_loc < 2:
            return feature_embeddings.sum() * 0.0
        loc_offset = 0
        z_pool, cids_pool, sids_pool = z_loc, cids_loc, sids_loc
        z_rem = feature_embeddings.new_zeros((0, d_emb))
        cid_rem = torch.empty((0,), dtype=torch.long, device=dev)
        sid_rem = torch.empty((0,), dtype=torch.long, device=dev)
        mz_rem = torch.empty((0,), dtype=torch.float32, device=dev)

    if k_loc == 0:
        return feature_embeddings.sum() * 0.0

    same_chem = cids_loc[:, None] == cids_pool[None, :]
    diff_study = sids_loc[:, None] != sids_pool[None, :]
    pos_mask = same_chem & diff_study
    has_pos = pos_mask.any(dim=1)
    if not bool(has_pos.any()):
        return feature_embeddings.sum() * 0.0

    inv_temp = 1.0 / max(temperature, 1e-3)
    sim = (z_loc @ z_pool.T) * inv_temp
    loc_rows = torch.arange(k_loc, device=dev) + loc_offset
    col_idx = torch.arange(z_pool.shape[0], device=dev)
    is_self = loc_rows[:, None] == col_idx[None, :]
    # Exclude self and same-study copies of the same feature from the denominator
    denom_exclude = is_self | (same_chem & (~diff_study))
    sim = sim.masked_fill(denom_exclude, -1e4)
    log_prob = F.log_softmax(sim, dim=-1)
    pos_counts = pos_mask.float().sum(dim=-1).clamp(min=1.0)
    per_anchor = -(log_prob * pos_mask.float()).sum(dim=-1) / pos_counts
    l_global = per_anchor[has_pos].mean()

    if mz is None:
        return l_global

    # Mass-gated hard-negative isomer InfoNCE against ALL local valid tokens + cross-GPU gathered anchors
    valid_idx = torch.nonzero(token_mask, as_tuple=False)
    n_loc_valid = int(valid_idx.shape[0])
    if n_loc_valid + int(z_rem.shape[0]) < 4:
        return l_global

    z_a = z_loc[has_pos]
    mz_a = mz_loc[has_pos]
    cid_a = cids_loc[has_pos]
    sid_a = sids_loc[has_pos]

    mz_loc_all = mz[valid_idx[:, 0], valid_idx[:, 1]].float()
    cid_loc_all = align_cluster_ids[valid_idx[:, 0], valid_idx[:, 1]]
    sid_loc_all = study_int_ids[valid_idx[:, 0]]

    if int(z_rem.shape[0]) > 0:
        mz_all = torch.cat([mz_loc_all, mz_rem], dim=0)
        cid_all = torch.cat([cid_loc_all, cid_rem], dim=0)
        sid_all = torch.cat([sid_loc_all, sid_rem], dim=0)
    else:
        mz_all, cid_all, sid_all = mz_loc_all, cid_loc_all, sid_loc_all

    pos_all = (cid_a[:, None] == cid_all[None, :]) & (sid_a[:, None] != sid_all[None, :])
    tol_a = torch.clamp(mz_a * (hard_neg_ppm * 1e-6), min=hard_neg_min_da)
    near_mass = (mz_all[None, :] > 0.0) & (torch.abs(mz_a[:, None] - mz_all[None, :]) <= tol_a[:, None])
    # Hard negatives: any mass-nearby ion that is NOT the same chemical cluster (includes unaligned cid == -1 isomers!)
    hard_neg = near_mass & (cid_a[:, None] != cid_all[None, :])
    has_both = pos_all.any(dim=1) & hard_neg.any(dim=1)
    if not bool(has_both.any()):
        return l_global

    # Prune inactive columns BEFORE embedding gather/normalize & matmul (~20x smaller & faster, mathematically identical!)
    p_h = pos_all[has_both]
    hn_h = hard_neg[has_both]
    denom_h = p_h | hn_h
    active_cols = denom_h.any(dim=0)
    # active_pos is strictly increasing, so all local (< n_loc_valid) indices precede remote indices -> zero in-place ops!
    active_pos = torch.nonzero(active_cols, as_tuple=False).squeeze(-1)
    loc_sel = active_pos < n_loc_valid
    rem_sel = ~loc_sel
    cand_parts: list[torch.Tensor] = []
    if bool(loc_sel.any()):
        loc_v = valid_idx[active_pos[loc_sel]]
        cand_parts.append(F.normalize(feature_embeddings[loc_v[:, 0], loc_v[:, 1]], p=2, dim=-1))
    if bool(rem_sel.any()):
        cand_parts.append(z_rem[active_pos[rem_sel] - n_loc_valid])
    z_cand = torch.cat(cand_parts, dim=0)
    p_h = p_h[:, active_cols]
    denom_h = denom_h[:, active_cols]

    sim_h = (z_a[has_both] @ z_cand.T) * inv_temp
    sim_h = sim_h.masked_fill(~denom_h, -1e4)
    lp_h = F.log_softmax(sim_h, dim=-1)
    l_hard = (-(lp_h * p_h.float()).sum(dim=-1) / p_h.float().sum(dim=-1).clamp(min=1.0)).mean()
    return 0.5 * l_global + 1.0 * l_hard


def multi_method_twin_clip_loss(
    sample_embedding: torch.Tensor,
    study_int_ids: torch.Tensor,
    assay_int_ids: torch.Tensor,
    biospecimen_int_ids: torch.Tensor,
    *,
    matrix_int_ids: torch.Tensor | None = None,
    temperature: float = 0.10,
) -> torch.Tensor:
    """L4: Within-study, SAME-MATRIX technical-twin CLIP loss across distinct analytical methods.

    Strictly requires identical biological matrix (`matrix_i == matrix_j` or unspecified `0`) so
    different tissues/organs of the same subject (e.g. CSF vs Plasma, Serum vs Cecal) are NEVER
    pulled together. Splits the contrastive objective cleanly into:
      - 0.5 * cross-assay retrieval CLIP (`POS_i` vs `{NEG_i, NEG_j}` -> exact eval ranking task)
      - 0.5 * within-study all-assay CLIP (`POS_i` vs `{POS_j, NEG_i, NEG_j}` -> closes polarity offset)
      - 0.20 * direct twin cosine alignment pull.
    """
    b = sample_embedding.shape[0]
    if b < 2:
        return sample_embedding.sum() * 0.0

    # Positive pairs: identical (study, biospecimen, matrix) with DIFFERENT assay_id
    valid_bio = biospecimen_int_ids >= 0
    same_study = study_int_ids[:, None] == study_int_ids[None, :]
    same_bio = (biospecimen_int_ids[:, None] == biospecimen_int_ids[None, :]) & valid_bio[:, None] & valid_bio[None, :]
    diff_assay = assay_int_ids[:, None] != assay_int_ids[None, :]
    if matrix_int_ids is not None:
        m_i = matrix_int_ids[:, None]
        m_j = matrix_int_ids[None, :]
        same_matrix = (m_i == 0) | (m_j == 0) | (m_i == m_j)
    else:
        same_matrix = torch.ones((b, b), dtype=torch.bool, device=sample_embedding.device)
    pos_mask = same_study & same_bio & diff_assay & same_matrix

    has_pos = pos_mask.any(dim=1)
    if not bool(has_pos.any()):
        return sample_embedding.sum() * 0.0

    cos_mat = sample_embedding @ sample_embedding.T
    sim = cos_mat / max(temperature, 1e-3)
    eye = torch.eye(b, dtype=torch.bool, device=sample_embedding.device)

    # Direct twin cosine alignment pull (closes any global POS<->NEG / RP<->HILIC modality offset).
    l_align_cos = (1.0 - cos_mat[pos_mask]).mean()

    # 1. Within-study same-matrix negatives (both same-assay and cross-assay -> eliminates polarity offset)
    within_neg = same_study & same_matrix & (~same_bio) & (~eye)
    use_within = has_pos & within_neg.any(dim=1)
    # 2. Strictly cross-assay same-matrix negatives (`POS_i` vs `{NEG_i, NEG_j}` -> directly optimizes eval R@1!)
    xassay_neg = within_neg & diff_assay
    use_xassay = has_pos & xassay_neg.any(dim=1)

    if bool(use_within.any()):
        denom_w = (pos_mask | within_neg)[use_within]
        sim_w = sim[use_within].masked_fill(~denom_w, -1e4)
        lp_w = F.log_softmax(sim_w, dim=-1)
        p_w = pos_mask[use_within].float()
        l_within = (-(lp_w * p_w).sum(dim=-1) / p_w.sum(dim=-1).clamp(min=1.0)).mean()
        if bool(use_xassay.any()):
            denom_x = (pos_mask | xassay_neg)[use_xassay]
            sim_x = sim[use_xassay].masked_fill(~denom_x, -1e4)
            lp_x = F.log_softmax(sim_x, dim=-1)
            p_x = pos_mask[use_xassay].float()
            l_xassay = (-(lp_x * p_x).sum(dim=-1) / p_x.sum(dim=-1).clamp(min=1.0)).mean()
            l_clip = 0.5 * l_xassay + 0.5 * l_within
        else:
            l_clip = l_within
        return l_clip + 0.20 * l_align_cos

    sim = sim.masked_fill(eye, -1e4)
    log_prob = F.log_softmax(sim, dim=-1)
    pos_counts = pos_mask.float().sum(dim=-1).clamp(min=1.0)
    per_anchor = -(log_prob * pos_mask.float()).sum(dim=-1) / pos_counts
    return per_anchor[has_pos].mean() + 0.20 * l_align_cos


def pooled_qc_invariance_loss(
    sample_embedding: torch.Tensor,
    study_int_ids: torch.Tensor,
    is_pooled_qc: torch.Tensor,
    assay_int_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """L5a: Minimize cosine dispersion among Pooled QC replicates within the same (study, assay)."""
    qc_idx = torch.nonzero(is_pooled_qc, as_tuple=False).squeeze(-1)
    if qc_idx.numel() < 2:
        return sample_embedding.sum() * 0.0

    qc_emb = sample_embedding[qc_idx]
    qc_studies = study_int_ids[qc_idx]
    same_group = qc_studies[:, None] == qc_studies[None, :]
    if assay_int_ids is not None:
        qc_assays = assay_int_ids[qc_idx]
        same_group = same_group & (qc_assays[:, None] == qc_assays[None, :])
    eye = torch.eye(qc_idx.numel(), dtype=torch.bool, device=sample_embedding.device)
    pair_mask = same_group & (~eye)
    if not bool(pair_mask.any()):
        return sample_embedding.sum() * 0.0

    cos_mat = qc_emb @ qc_emb.T
    return (1.0 - cos_mat[pair_mask]).mean()


def adversarial_study_erasure_loss(
    study_logits: torch.Tensor,
    study_int_ids: torch.Tensor,
) -> torch.Tensor:
    """L5b: Cross-entropy on GRL-reversed study logits to erase study/instrument identity from h_bio."""
    valid = (study_int_ids >= 0) & (study_int_ids < study_logits.shape[-1])
    if int(valid.sum().item()) < 2:
        return study_logits.sum() * 0.0
    # Need at least 2 distinct studies in the batch for meaningful study erasure.
    if torch.unique(study_int_ids[valid]).numel() < 2:
        return study_logits.sum() * 0.0
    return F.cross_entropy(study_logits[valid], study_int_ids[valid])


def adversarial_method_erasure_loss(
    method_logits: torch.Tensor | None,
    method_ids: torch.Tensor | None,
) -> torch.Tensor:
    """L5b-method: Cross-entropy on GRL-reversed polarity/chromatography logits to erase POS/NEG & RP/HILIC splits."""
    if method_logits is None:
        return torch.tensor(0.0, device=method_ids.device if method_ids is not None else "cpu")
    if method_ids is None:
        return method_logits.sum() * 0.0
    # Index 0 is "unknown" in POLARITY_VOCAB / CHROMATOGRAPHY_VOCAB — erase only known analytical modes.
    valid = (method_ids > 0) & (method_ids < method_logits.shape[-1])
    if int(valid.sum().item()) < 2:
        return method_logits.sum() * 0.0
    if torch.unique(method_ids[valid]).numel() < 2:
        return method_logits.sum() * 0.0
    return F.cross_entropy(method_logits[valid], method_ids[valid])


def method_coral_alignment_loss(
    sample_embeddings: torch.Tensor,
    method_ids: torch.Tensor | None,
) -> torch.Tensor:
    """L5c: Deep CORAL 1st+2nd moment alignment (mean + per-dim std) across analytical modes on h_bio.

    Directly closes POS<->NEG and RP<->HILIC mean/variance offsets without GRL's bimodal rank collapse.
    """
    if method_ids is None:
        return sample_embeddings.sum() * 0.0
    h = sample_embeddings.float()
    uniq = [int(c) for c in torch.unique(method_ids).tolist() if int(c) > 0]
    groups: list[tuple[torch.Tensor, torch.Tensor]] = []
    for cid in uniq:
        m = method_ids == cid
        if int(m.sum().item()) >= 2:
            sub = h[m]
            mu = sub.mean(dim=0)
            sd = torch.sqrt(sub.var(dim=0, unbiased=False) + 1e-5)
            groups.append((mu, sd))
    if len(groups) < 2:
        return sample_embeddings.sum() * 0.0

    loss = h.sum() * 0.0
    n_pairs = 0
    for i in range(len(groups)):
        for j in range(i + 1, len(groups)):
            mu_i, sd_i = groups[i]
            mu_j, sd_j = groups[j]
            loss = loss + (mu_i - mu_j).pow(2).sum() + 0.5 * (sd_i - sd_j).pow(2).sum()
            n_pairs += 1
    return (loss / float(max(n_pairs, 1))).to(dtype=sample_embeddings.dtype)


def within_study_assay_coral_loss(
    sample_embeddings: torch.Tensor,
    study_int_ids: torch.Tensor,
    assay_int_ids: torch.Tensor,
    *,
    matrix_int_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Align per-assay centroids of the SAME biological matrix inside each multi-assay study.

    Eliminates within-study technical POS<->NEG / RP<->HILIC shift while strictly preserving
    true biological differences between distinct organs/biofluids (e.g. CSF vs Plasma, Serum vs Cecal).
    """
    h = sample_embeddings.float()
    loss = h.sum() * 0.0
    n_pairs = 0
    for sid in torch.unique(study_int_ids).tolist():
        if int(sid) < 0:
            continue
        s_mask = study_int_ids == int(sid)
        a_ids = [int(a) for a in torch.unique(assay_int_ids[s_mask]).tolist() if int(a) >= 0]
        if len(a_ids) < 2:
            continue
        # Group by (assay_id, matrix_id) so we only align technical assay pairs sharing a biological matrix!
        group_means: list[tuple[int, int, torch.Tensor]] = []
        for aid in a_ids:
            am = s_mask & (assay_int_ids == aid)
            if matrix_int_ids is not None:
                for mid in torch.unique(matrix_int_ids[am]).tolist():
                    m = am & (matrix_int_ids == int(mid))
                    if int(m.sum().item()) >= 2:
                        group_means.append((aid, int(mid), h[m].mean(dim=0)))
            else:
                if int(am.sum().item()) >= 2:
                    group_means.append((aid, 0, h[am].mean(dim=0)))
        for i in range(len(group_means)):
            ai, mi, mu_i = group_means[i]
            for j in range(i + 1, len(group_means)):
                aj, mj, mu_j = group_means[j]
                if ai == aj:
                    continue
                if mi != 0 and mj != 0 and mi != mj:
                    continue
                loss = loss + (mu_i - mu_j).pow(2).sum()
                n_pairs += 1
    if n_pairs == 0:
        return sample_embeddings.sum() * 0.0
    return (loss / float(n_pairs)).to(dtype=sample_embeddings.dtype)


def within_study_phenotype_loss(
    sample_embedding: torch.Tensor,
    study_int_ids: torch.Tensor,
    assay_int_ids: torch.Tensor,
    phenotype_int_ids: torch.Tensor,
    *,
    temperature: float = 0.12,
) -> torch.Tensor:
    """L6: Strictly within-study/assay supervised contrastive phenotype loss.

    CRITICAL GUARDRAIL: Never contrasts cases from Study A against controls from Study B!
    Every anchor's positive AND negative denominator set is strictly restricted to samples
    from the EXACT SAME (study_id, assay_id).
    """
    b = sample_embedding.shape[0]
    if b < 3:
        return sample_embedding.sum() * 0.0

    valid_p = phenotype_int_ids >= 0
    same_unit = (study_int_ids[:, None] == study_int_ids[None, :]) & (assay_int_ids[:, None] == assay_int_ids[None, :])
    eye = torch.eye(b, dtype=torch.bool, device=sample_embedding.device)

    denom_mask = same_unit & (~eye) & valid_p[:, None] & valid_p[None, :]
    pos_mask = denom_mask & (phenotype_int_ids[:, None] == phenotype_int_ids[None, :])
    neg_mask = denom_mask & (phenotype_int_ids[:, None] != phenotype_int_ids[None, :])

    # Anchor must have >=1 same-study positive AND >=1 same-study negative!
    valid_anchor = pos_mask.any(dim=1) & neg_mask.any(dim=1)
    if not bool(valid_anchor.any()):
        return sample_embedding.sum() * 0.0

    sim = (sample_embedding @ sample_embedding.T) / max(temperature, 1e-3)
    sim_within = sim.masked_fill(~denom_mask, -1e4)
    log_prob = F.log_softmax(sim_within, dim=-1)

    pos_counts = pos_mask.float().sum(dim=-1).clamp(min=1.0)
    # Subtract the constant theoretical floor log(|P(i)|) so perfect class separation maps to 0.0 (identical gradients).
    per_anchor = (-(log_prob * pos_mask.float()).sum(dim=-1) / pos_counts - torch.log(pos_counts)).clamp(min=0.0)
    return per_anchor[valid_anchor].mean()


def disjoint_view_contrastive_loss(
    h_view_a: torch.Tensor,
    h_view_b: torch.Tensor,
    study_int_ids: torch.Tensor,
    assay_int_ids: torch.Tensor,
    biospecimen_int_ids: torch.Tensor,
    is_pooled_qc: torch.Tensor,
    *,
    phenotype_int_ids: torch.Tensor | None = None,
    temperature: float = 0.10,
) -> torch.Tensor:
    """L7: Self-supervised within-study InfoNCE across two completely disjoint compound halves of each run.

    Simulates multi-method twin retrieval on 100% of studies with zero labels needed: matches
    Subject i's first 510 compounds to Subject i's OTHER 510 disjoint compounds strictly against
    other biological subjects in the EXACT SAME (study_id, assay_id). When phenotype labels are
    present with >=2 classes in the same unit, same-phenotype peers are excluded from negatives
    so L7 never conflicts with within-study biological clustering (L6).
    """
    b = h_view_a.shape[0]
    if b < 2:
        return h_view_a.sum() * 0.0

    same_unit = (study_int_ids[:, None] == study_int_ids[None, :]) & (assay_int_ids[:, None] == assay_int_ids[None, :])
    eye = torch.eye(b, dtype=torch.bool, device=h_view_a.device)
    valid_bio = biospecimen_int_ids >= 0
    same_bio = (biospecimen_int_ids[:, None] == biospecimen_int_ids[None, :]) & valid_bio[:, None] & valid_bio[None, :]
    not_qc = ~is_pooled_qc

    # Anchor must be non-QC; negatives are strictly different subjects in the SAME (study, assay)
    neg_mask = same_unit & (~eye) & (~same_bio) & not_qc[:, None] & not_qc[None, :]
    if phenotype_int_ids is not None:
        valid_p = phenotype_int_ids >= 0
        same_pheno = (phenotype_int_ids[:, None] == phenotype_int_ids[None, :]) & valid_p[:, None] & valid_p[None, :]
        diff_pheno = (phenotype_int_ids[:, None] != phenotype_int_ids[None, :]) & valid_p[:, None] & valid_p[None, :]
        # Only mask out same-phenotype peers when the anchor has >=1 different-phenotype negative in this unit.
        has_diff_pheno = (neg_mask & diff_pheno).any(dim=1)
        neg_mask = neg_mask & (~(same_pheno & has_diff_pheno[:, None]))
    valid_anchor = not_qc & neg_mask.any(dim=1)
    if not bool(valid_anchor.any()):
        return h_view_a.sum() * 0.0

    denom_mask = eye | neg_mask
    inv_temp = 1.0 / max(temperature, 1e-3)
    sim_ab = (h_view_a @ h_view_b.T) * inv_temp
    sim_ba = sim_ab.T

    lp_ab = F.log_softmax(sim_ab.masked_fill(~denom_mask, -1e4), dim=-1)
    lp_ba = F.log_softmax(sim_ba.masked_fill(~denom_mask, -1e4), dim=-1)
    diag_ab = -torch.diagonal(lp_ab)[valid_anchor]
    diag_ba = -torch.diagonal(lp_ba)[valid_anchor]
    return 0.5 * (diag_ab.mean() + diag_ba.mean())


def koleo_sample_loss(
    sample_embeddings: torch.Tensor,
    study_int_ids: torch.Tensor,
    biospecimen_int_ids: torch.Tensor,
    is_pooled_qc: torch.Tensor,
    *,
    eps: float = 1e-4,
) -> torch.Tensor:
    """DINOv2 Kozachenko-Leonenko (KoLeo) 1-NN hyperspherical entropy regularizer on h_bio.

    Pushes each sample away from ONLY its closest distinct non-twin, non-QC neighbor with 1/d force
    (non-vanishing as d -> 0, unlike Gaussian uniformity) while stopping once orthogonal (d >= sqrt(2))
    so phenotype clusters stay intact and antipodal collapse is never encouraged.
    """
    n = sample_embeddings.shape[0]
    if n < 3:
        return sample_embeddings.sum() * 0.0

    h = F.normalize(sample_embeddings.float(), p=2, dim=-1)
    eye = torch.eye(n, dtype=torch.bool, device=h.device)
    same_study = study_int_ids[:, None] == study_int_ids[None, :]
    both_qc = same_study & is_pooled_qc[:, None] & is_pooled_qc[None, :]
    valid_bio = biospecimen_int_ids >= 0
    same_bio = same_study & (biospecimen_int_ids[:, None] == biospecimen_int_ids[None, :]) & valid_bio[:, None] & valid_bio[None, :]
    distinct_pairs = (~eye) & (~both_qc) & (~same_bio)

    has_nbr = distinct_pairs.any(dim=1)
    if not bool(has_nbr.any()):
        return sample_embeddings.sum() * 0.0

    cos = (h @ h.T).clamp(-1.0, 1.0)
    dist = torch.sqrt((2.0 - 2.0 * cos).clamp(min=1e-6))
    dist_masked = dist.masked_fill(~distinct_pairs, 10.0)
    min_dist = dist_masked[has_nbr].min(dim=1).values
    return (-torch.log(min_dist.clamp(min=eps)) + 0.5 * math.log(2.0)).clamp(min=0.0).mean()


def sigreg_isotropic_gaussian_loss(
    sample_repr: torch.Tensor | None,
    *,
    n_slices: int = 64,
    n_knots: int = 17,
    t_max: float = 3.0,
) -> torch.Tensor:
    """LeJEPA SIGReg (Epps-Pulley 1D sliced characteristic-function isotropic Gaussian regularizer).

    Operates on pre-L2-normalized RMSNorm `sample_repr` `(B, D)` so vectors are gently centered at
    the origin (`Im(ECF) -> 0`) with isotropic unit-variance Gaussian marginals (`Re(ECF) -> exp(-t^2/2)`),
    eliminating off-center cone bias and rank collapse without any norm-division shock.
    """
    if sample_repr is None or sample_repr.shape[0] < 4:
        return sample_repr.sum() * 0.0 if sample_repr is not None else torch.tensor(0.0)

    x_loc = sample_repr.float()
    d = int(x_loc.shape[-1])
    dev = x_loc.device
    # Draw P random unit directions on S^{D-1} (synchronized across DDP ranks via rank-0 broadcast)
    proj_dirs = F.normalize(torch.randn((d, n_slices), device=dev, dtype=torch.float32), p=2, dim=0)
    use_ddp = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
    if use_ddp:
        dist.broadcast(proj_dirs, src=0)
    z_loc = x_loc @ proj_dirs  # (B, P)
    if use_ddp:
        ws = dist.get_world_size()
        rank = dist.get_rank()
        z_g = [torch.empty_like(z_loc) for _ in range(ws)]
        with torch.no_grad():
            dist.all_gather(z_g, z_loc.detach())
        z_g[rank] = z_loc
        z_all = torch.cat(z_g, dim=0)
    else:
        z_all = z_loc

    t_knots = torch.linspace(0.0, float(t_max), int(n_knots), device=dev, dtype=torch.float32)
    dt = float(t_max) / float(max(int(n_knots) - 1, 1))
    trap_w = torch.full_like(t_knots, dt)
    trap_w[0] = 0.5 * dt
    trap_w[-1] = 0.5 * dt
    phi0 = torch.exp(-0.5 * t_knots.pow(2))  # (T,)
    w = phi0 * trap_w  # (T,)

    angles = z_all.unsqueeze(-1) * t_knots.view(1, 1, -1)  # (N, P, T)
    ecf_re = torch.cos(angles).mean(dim=0)  # (P, T)
    ecf_im = torch.sin(angles).mean(dim=0)  # (P, T)
    err = (ecf_re - phi0.view(1, -1)).pow(2) + ecf_im.pow(2)  # (P, T)
    return (err * w.view(1, -1)).sum(dim=-1).mean().to(dtype=sample_repr.dtype)


def jepa_continuous_ema_loss(
    pred_views: list[torch.Tensor],
    teacher_h: torch.Tensor,
    *,
    study_int_ids: torch.Tensor | None = None,
    assay_int_ids: torch.Tensor | None = None,
    biospecimen_int_ids: torch.Tensor | None = None,
    is_pooled_qc: torch.Tensor | None = None,
    matrix_int_ids: torch.Tensor | None = None,
    cross_tech_prob: float = 0.50,
) -> torch.Tensor:
    """L7-JEPA: Continuous EMA latent prediction (I-JEPA / BYOL) with cross-technical teacher targets.

    Student predicts clean full-spectrum EMA teacher `sg(h_teacher)` directly in continuous `h_bio`
    space via spherical MSE `2 - 2 cos(pred, target)` — zero discrete prototypes, zero Sinkhorn
    batch-size sensitivity, and strictly decreasing loss. When a sample has a same-study, same-matrix
    multi-method twin or Pooled-QC replicate in the batch, swaps the EMA teacher target to its
    technical partner with probability `cross_tech_prob` to reinforce cross-method invariance.
    """
    if not pred_views:
        return teacher_h.sum() * 0.0

    t_h = F.normalize(teacher_h.detach().float(), p=2, dim=-1)
    target_h = t_h
    b = int(t_h.shape[0])
    dev = t_h.device

    if (
        cross_tech_prob > 0.0
        and b >= 2
        and study_int_ids is not None
        and assay_int_ids is not None
        and biospecimen_int_ids is not None
        and is_pooled_qc is not None
    ):
        eye = torch.eye(b, dtype=torch.bool, device=dev)
        same_study = study_int_ids[:, None] == study_int_ids[None, :]
        diff_assay = assay_int_ids[:, None] != assay_int_ids[None, :]
        valid_bio = biospecimen_int_ids >= 0
        same_bio = (
            same_study
            & diff_assay
            & valid_bio[:, None]
            & valid_bio[None, :]
            & (biospecimen_int_ids[:, None] == biospecimen_int_ids[None, :])
        )
        if matrix_int_ids is not None:
            known_m = matrix_int_ids >= 0
            diff_matrix = known_m[:, None] & known_m[None, :] & (matrix_int_ids[:, None] != matrix_int_ids[None, :])
            same_bio = same_bio & (~diff_matrix)
        qc_partner = same_study & is_pooled_qc[:, None] & is_pooled_qc[None, :] & (~eye)
        partner_mask = same_bio | qc_partner
        has_partner = partner_mask.any(dim=1)
        if bool(has_partner.any()):
            partner_sum = partner_mask.float() @ t_h
            partner_mean = F.normalize(partner_sum, p=2, dim=-1)
            do_swap = has_partner & (torch.rand(b, device=dev) < float(cross_tech_prob))
            target_h = torch.where(do_swap.unsqueeze(-1), partner_mean, t_h)

    losses: list[torch.Tensor] = []
    for p_v in pred_views:
        p_norm = F.normalize(p_v.float(), p=2, dim=-1)
        losses.append((2.0 - 2.0 * (p_norm * target_h).sum(dim=-1)).mean())
    return torch.stack(losses).mean().to(dtype=pred_views[0].dtype)


def sample_embedding_anticollapse_loss(
    sample_embeddings: torch.Tensor,
    study_int_ids: torch.Tensor,
    biospecimen_int_ids: torch.Tensor,
    is_pooled_qc: torch.Tensor,
    *,
    sample_repr: torch.Tensor | None = None,
    koleo_weight: float = 0.15,
    cov_weight: float = 0.25,
    var_weight: float = 0.0,
    rank_weight: float = 0.65,
    rank_target: float = 10.0,
    cone_hinge_weight: float = 1.5,
    repr_center_weight: float = 0.0,
    sigreg_weight: float = 0.0,
) -> torch.Tensor:
    """De-bloated, QC/twin-aware sample-space regularizer (Gram Participation Ratio + VICReg cov + KoLeo + cone hinge).

    - Technical replicates (same-study Pooled-QCs and same-study multi-method twins) are collapsed to
      mean prototypes before computing `cov_loss`, `var_loss`, and `rank_loss`, guaranteeing IDENTICALLY
      ZERO repulsive gradient (`dL/dh_qc1 == dL/dh_qc2`) between technical replicates!
    - Rotation-invariant Participation Ratio hinge (`log(r_target / PR)` on prototype Gram matrix
      `G = X_c X_c^T`, zero SVD instability) blocks 1D/2D arc collapse while turning completely off (`0.0`)
      once distinct-entity rank reaches `r_target`.
    - Strictly masks out self, multi-method twins, and same-study Pooled-QCs from KoLeo.
    """
    n, d = sample_embeddings.shape
    if n < 3:
        return sample_embeddings.sum() * 0.0

    h = F.normalize(sample_embeddings.float(), p=2, dim=-1)

    eye = torch.eye(n, dtype=torch.bool, device=h.device)
    same_study = study_int_ids[:, None] == study_int_ids[None, :]
    both_qc = same_study & is_pooled_qc[:, None] & is_pooled_qc[None, :]
    valid_bio = biospecimen_int_ids >= 0
    same_bio = same_study & (biospecimen_int_ids[:, None] == biospecimen_int_ids[None, :]) & valid_bio[:, None] & valid_bio[None, :]
    distinct_pairs = (~eye) & (~both_qc) & (~same_bio)

    # Collapse same-study Pooled-QCs and multi-method twins into mean prototypes so cov/var/rank NEVER push them apart!
    same_tech = eye | both_qc | same_bio
    tech_f = same_tech.float()
    proto_w = tech_f / tech_f.sum(dim=1, keepdim=True).clamp(min=1.0)
    is_rep = same_tech.int().argmax(dim=1) == torch.arange(n, device=h.device)
    h_proto = proto_w[is_rep] @ h  # (m, d), m = number of distinct biological entities in batch
    m = int(h_proto.shape[0])

    # 1. Prototype-level VICReg covariance + optional diagonal variance floor + Gram participation-ratio rank floor
    if m >= 3:
        mean_vec = h_proto.mean(dim=0, keepdim=True)
        xc = h_proto - mean_vec
        z = xc * (d**0.5)
        cov = (z.T @ z) / float(max(m - 1, 1))
        off_diag = cov - torch.diag(torch.diag(cov))
        cov_loss = off_diag.pow(2).sum() / float(d)
        if var_weight > 0.0:
            std_z = torch.sqrt(z.var(dim=0, unbiased=False) + 1e-4)
            var_loss = F.relu(0.5 - std_z).mean()
        else:
            var_loss = h.sum() * 0.0

        if rank_weight > 0.0:
            gram = xc @ xc.T  # (m, m) symmetric PSD; same nonzero eigenvalues as X_c^T X_c
            tr_g = torch.diagonal(gram).sum()
            frob_sq = (gram * gram).sum()
            inv_pr = (frob_sq + 1e-8) / (tr_g * tr_g + 1e-8)  # 1 / PR in [1/m, 1.0]
            eff_target = min(float(rank_target), 0.5 * float(max(m - 1, 2)))
            rank_loss = F.relu(torch.log(inv_pr.clamp(min=1e-6) * eff_target))
        else:
            rank_loss = h.sum() * 0.0
    else:
        cov_loss = h.sum() * 0.0
        var_loss = h.sum() * 0.0
        rank_loss = h.sum() * 0.0

    cos = (h @ h.T).clamp(-1.0, 1.0)
    # 2. DINOv2 1-NN KoLeo local spacing (non-vanishing 1/d force at collapse, zero beyond 90 deg)
    has_nbr = distinct_pairs.any(dim=1)
    if koleo_weight > 0.0 and bool(has_nbr.any()):
        sq_dist = (2.0 - 2.0 * cos).clamp(min=1e-6)
        dist = torch.sqrt(sq_dist)
        min_dist = dist.masked_fill(~distinct_pairs, 10.0)[has_nbr].min(dim=1).values
        koleo_loss = (-torch.log(min_dist.clamp(min=1e-4)) + 0.5 * math.log(2.0)).clamp(min=0.0).mean()
    else:
        koleo_loss = h.sum() * 0.0

    # 3. One-sided cross-study cone hinge: penalizes ONLY cos > 0.05 across distinct studies
    diff_study = (~same_study) & (~eye)
    if cone_hinge_weight > 0.0 and bool(diff_study.any()):
        cone_loss = F.relu(cos[diff_study] - 0.05).pow(2).mean()
    else:
        cone_loss = h.sum() * 0.0

    # 4. Gentle pre-L2 rigid centering on un-normalized RMSNorm `sample_repr` (zero Epoch-1 shock, zero banana tail)
    if repr_center_weight > 0.0 and sample_repr is not None:
        repr_center_loss = sample_repr.float().mean(dim=0).pow(2).mean()
    else:
        repr_center_loss = h.sum() * 0.0

    # 5. Optional LeJEPA SIGReg (Epps-Pulley sliced isotropic Gaussianity on pre-L2 sample_repr)
    if sigreg_weight > 0.0 and sample_repr is not None:
        sigreg_loss = sigreg_isotropic_gaussian_loss(sample_repr).float()
    else:
        sigreg_loss = h.sum() * 0.0

    return (
        cov_weight * cov_loss
        + var_weight * var_loss
        + rank_weight * rank_loss
        + koleo_weight * koleo_loss
        + cone_hinge_weight * cone_loss
        + repr_center_weight * repr_center_loss
        + sigreg_weight * sigreg_loss
    )


@torch.no_grad()
def _sinkhorn_knopp_teacher_probs(
    teacher_logits: torch.Tensor,
    *,
    queue_logits: torch.Tensor | None = None,
    center: torch.Tensor | None = None,
    teacher_temp: float = 0.05,
    n_iters: int = 3,
) -> torch.Tensor:
    """DINOv2/SwAV Sinkhorn-Knopp + EMA centering with optional FIFO logit queue `(B + Q, K)`.

    When `queue_logits` is provided (detached past teacher logits), Sinkhorn equilibrates prototype
    load across `B_eff = B_global + Q_global` runs spanning hundreds of studies, preventing small
    batches (e.g., B=32 on 1x L4 with K=512 prototypes) from forcing same-study Pooled-QCs apart.
    """
    t_cur = teacher_logits.float()
    b_cur = int(t_cur.shape[0])
    if queue_logits is not None and queue_logits.numel() > 0:
        t = torch.cat([t_cur, queue_logits.to(device=t_cur.device, dtype=torch.float32)], dim=0)
    else:
        t = t_cur
    if center is not None:
        t = t - center.to(device=t.device, dtype=t.dtype)
    t = t / max(teacher_temp, 1e-3)
    t = t - t.max(dim=-1, keepdim=True).values
    q = torch.exp(t).clamp(min=1e-12)  # (B + Q_loc, K)

    use_ddp = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
    k_dim = float(q.shape[1])
    if use_ddp:
        n_loc_t = torch.tensor([float(q.shape[0])], device=q.device, dtype=torch.float32)
        dist.all_reduce(n_loc_t)
        b_global = float(n_loc_t.item())
    else:
        b_global = float(q.shape[0])

    # Normalize total mass to 1 across global batch+queue before alternating Sinkhorn projections
    tot = q.sum()
    if use_ddp:
        dist.all_reduce(tot)
    q = q / tot.clamp(min=1e-12)

    for _ in range(max(1, int(n_iters))):
        # 1. Column normalization: equal prototype marginal load (1 / K) across all samples+queue
        col_sum = q.sum(dim=0, keepdim=True)
        if use_ddp:
            dist.all_reduce(col_sum)
        q = q / (col_sum.clamp(min=1e-12) * k_dim)
        # 2. Row normalization: each sample sums to 1 / B_global
        row_sum = q.sum(dim=1, keepdim=True)
        q = q / (row_sum.clamp(min=1e-12) * b_global)

    # Slice back only current batch rows and rescale each row to sum to 1.0
    q_cur = q[:b_cur]
    return q_cur / q_cur.sum(dim=1, keepdim=True).clamp(min=1e-12)


def dino_self_distillation_loss(
    student_logits_views: list[torch.Tensor],
    teacher_logits: torch.Tensor,
    *,
    student_h_views: list[torch.Tensor] | None = None,
    teacher_h: torch.Tensor | None = None,
    queue_logits: torch.Tensor | None = None,
    center: torch.Tensor | None = None,
    student_temp: float = 0.10,
    teacher_temp: float = 0.05,
    latent_cos_weight: float = 0.0,
) -> torch.Tensor:
    """L7-dIon: DINOv2 / dIon self-distillation from clean EMA teacher to partial/noisy chemical student crops.

    Uses Sinkhorn-Knopp (with optional SwAV FIFO logit queue) + EMA centering (zero negative pairs ->
    never pushes healthy peers apart!) and subtracts teacher entropy H(P_t) so the prototype term is
    exact KL(P_t || P_s) >= 0.
    """
    if not student_logits_views:
        return teacher_logits.sum() * 0.0

    p_t = _sinkhorn_knopp_teacher_probs(
        teacher_logits.detach(),
        queue_logits=queue_logits,
        center=center,
        teacher_temp=teacher_temp,
    )
    h_t_ent = -(p_t * torch.log(p_t.clamp(min=1e-12))).sum(dim=-1)  # (B,)

    kl_parts: list[torch.Tensor] = []
    for s_log in student_logits_views:
        log_p_s = F.log_softmax(s_log.float() / max(student_temp, 1e-3), dim=-1)
        ce = -(p_t * log_p_s).sum(dim=-1)
        kl_parts.append((ce - h_t_ent).clamp(min=0.0).mean())
    l_kl = torch.stack(kl_parts).mean()

    if student_h_views and teacher_h is not None and latent_cos_weight > 0.0:
        ht = teacher_h.detach().float()
        cos_parts = [(1.0 - (hs.float() * ht).sum(dim=-1)).mean() for hs in student_h_views]
        l_cos = torch.stack(cos_parts).mean()
        return (l_kl + latent_cos_weight * l_cos).to(dtype=student_logits_views[0].dtype)
    return l_kl.to(dtype=student_logits_views[0].dtype)


class ChromaFMMultiTaskLoss(nn.Module):
    """Combined Phase 2 loss module returning (total_loss, scalar_metrics)."""

    def __init__(
        self,
        weights: LossWeights | None = None,
        *,
        dino_center_momentum: float = 0.90,
        dino_queue_size: int = 2048,
    ) -> None:
        super().__init__()
        self.w = weights or LossWeights()
        self.dino_center_momentum = float(dino_center_momentum)
        self.dino_queue_size = max(0, int(dino_queue_size))
        self._dino_center: torch.Tensor | None = None
        self._dino_queue: torch.Tensor | None = None
        self._dino_queue_ptr: int = 0
        self._dino_queue_len: int = 0

    def _get_dino_queue(self) -> torch.Tensor | None:
        if self._dino_queue is None or self._dino_queue_len <= 0:
            return None
        return self._dino_queue[: self._dino_queue_len]

    @torch.no_grad()
    def _push_dino_queue(self, teacher_logits: torch.Tensor) -> None:
        if self.dino_queue_size <= 0:
            return
        ws = dist.get_world_size() if (dist.is_available() and dist.is_initialized()) else 1
        q_cap = max(int(teacher_logits.shape[0]), self.dino_queue_size // max(1, ws))
        t_new = teacher_logits.detach().float()
        k_dim = int(t_new.shape[1])
        if (
            self._dino_queue is None
            or self._dino_queue.shape != (q_cap, k_dim)
            or self._dino_queue.device != t_new.device
        ):
            self._dino_queue = torch.empty((q_cap, k_dim), device=t_new.device, dtype=torch.float32)
            self._dino_queue_ptr = 0
            self._dino_queue_len = 0
        n = int(t_new.shape[0])
        if n >= q_cap:
            self._dino_queue.copy_(t_new[-q_cap:])
            self._dino_queue_ptr = 0
            self._dino_queue_len = q_cap
            return
        end = self._dino_queue_ptr + n
        if end <= q_cap:
            self._dino_queue[self._dino_queue_ptr : end].copy_(t_new)
        else:
            first = q_cap - self._dino_queue_ptr
            self._dino_queue[self._dino_queue_ptr :].copy_(t_new[:first])
            self._dino_queue[: n - first].copy_(t_new[first:])
        self._dino_queue_ptr = end % q_cap
        self._dino_queue_len = min(q_cap, self._dino_queue_len + n)

    @torch.no_grad()
    def _update_dino_center(self, teacher_logits: torch.Tensor) -> torch.Tensor:
        batch_mean = teacher_logits.detach().float().mean(dim=0, keepdim=True)
        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            dist.all_reduce(batch_mean)
            batch_mean = batch_mean / float(dist.get_world_size())
        if self._dino_center is None or self._dino_center.shape != batch_mean.shape or self._dino_center.device != batch_mean.device:
            self._dino_center = batch_mean.clone()
        else:
            m = self.dino_center_momentum
            self._dino_center.mul_(m).add_(batch_mean, alpha=1.0 - m)
        return self._dino_center

    def forward(
        self,
        out: ChromaFMOutput,
        *,
        target_abundance: torch.Tensor,
        abundance_mask: torch.Tensor,
        token_mask: torch.Tensor,
        study_int_ids: torch.Tensor,
        assay_int_ids: torch.Tensor,
        biospecimen_int_ids: torch.Tensor,
        is_pooled_qc: torch.Tensor,
        phenotype_int_ids: torch.Tensor,
        target_ms2: torch.Tensor | None = None,
        paired_ms2_mask: torch.Tensor | None = None,
        ms2_batch_idx: torch.Tensor | None = None,
        ms2_tok_idx: torch.Tensor | None = None,
        ms2_target_vals: torch.Tensor | None = None,
        align_cluster_ids: torch.Tensor | None = None,
        mz: torch.Tensor | None = None,
        h_view_a: torch.Tensor | None = None,
        h_view_b: torch.Tensor | None = None,
        r_view_a: torch.Tensor | None = None,
        r_view_b: torch.Tensor | None = None,
        dino_student_logits_a: torch.Tensor | None = None,
        dino_student_logits_b: torch.Tensor | None = None,
        dino_teacher_logits: torch.Tensor | None = None,
        dino_teacher_h: torch.Tensor | None = None,
        dino_teacher_temp: float = 0.05,
        jepa_pred_a: torch.Tensor | None = None,
        jepa_pred_b: torch.Tensor | None = None,
        polarity_id: torch.Tensor | None = None,
        chrom_id: torch.Tensor | None = None,
        matrix_int_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        l_abund = masked_abundance_loss(out.pred_abundance, target_abundance, abundance_mask, token_mask)
        if (
            self.w.mvc_abundance > 0.0
            and out.pred_mvc_abundance is not None
            and out.mvc_batch_idx is not None
            and out.mvc_tok_idx is not None
        ):
            if out.mvc_batch_idx.numel() > 0:
                t_mvc = target_abundance[out.mvc_batch_idx, out.mvc_tok_idx].float()
                l_mvc = F.smooth_l1_loss(out.pred_mvc_abundance.float(), t_mvc, beta=0.5).to(
                    dtype=out.pred_abundance.dtype
                )
            else:
                l_mvc = out.pred_mvc_abundance.sum() * 0.0
        else:
            l_mvc = out.pred_abundance.sum() * 0.0
        l_ms2 = ms2_distillation_loss(
            out.pred_ms2,
            target_ms2,
            paired_ms2_mask,
            token_mask,
            ms2_batch_idx=ms2_batch_idx,
            ms2_tok_idx=ms2_tok_idx,
            ms2_target_vals=ms2_target_vals,
        )
        l_align = cross_study_feature_contrastive_loss(
            out.feature_embeddings,
            align_cluster_ids,
            study_int_ids,
            token_mask,
            mz=mz,
            temperature=self.w.temperature,
            max_anchors=max(128, int(self.w.l3_max_anchors)),
        )
        # SimCLR / DINOv2 projection-head separation: balance L4 evenly (50/50) across z_proj and h_bio
        # while strictly restricting technical invariance (L4 + L5c CORAL) to same-matrix assay pairs.
        # Keep h_bio free of in-training subtract-and-renormalize (proven to cause bipolar rank collapse);
        # post-training frozen eval_center removes the cone cleanly at inference with zero rank drop.
        h_bio = out.sample_embedding
        z_proj = out.contrastive_embedding if out.contrastive_embedding is not None else h_bio

        l_twin_proj = multi_method_twin_clip_loss(
            z_proj,
            study_int_ids,
            assay_int_ids,
            biospecimen_int_ids,
            matrix_int_ids=matrix_int_ids,
            temperature=self.w.temperature,
        )
        if out.contrastive_embedding is not None:
            l_twin_bio = multi_method_twin_clip_loss(
                h_bio,
                study_int_ids,
                assay_int_ids,
                biospecimen_int_ids,
                matrix_int_ids=matrix_int_ids,
                temperature=self.w.temperature,
            )
            l_twin = 0.50 * l_twin_proj + 0.50 * l_twin_bio
        else:
            l_twin = l_twin_proj
        l_qc = pooled_qc_invariance_loss(h_bio, study_int_ids, is_pooled_qc, assay_int_ids)
        if self.w.study_adversary > 0.0:
            l_adv_study = adversarial_study_erasure_loss(out.study_logits, study_int_ids)
            l_adv_pol = (
                adversarial_method_erasure_loss(out.polarity_logits, polarity_id)
                if out.polarity_logits is not None
                else h_bio.sum() * 0.0
            )
            l_adv_chrom = (
                adversarial_method_erasure_loss(out.chrom_logits, chrom_id)
                if out.chrom_logits is not None
                else h_bio.sum() * 0.0
            )
            l_adv = l_adv_study + 0.75 * l_adv_pol + 0.50 * l_adv_chrom
        else:
            l_adv_pol = h_bio.sum() * 0.0
            l_adv_chrom = h_bio.sum() * 0.0
            l_adv = h_bio.sum() * 0.0
        # Strictly WITHIN-study, SAME-MATRIX cross-assay centroid alignment (never pulls CSF onto Plasma!)
        l_coral = within_study_assay_coral_loss(
            h_bio, study_int_ids, assay_int_ids, matrix_int_ids=matrix_int_ids
        )
        l_pheno = within_study_phenotype_loss(
            z_proj,
            study_int_ids,
            assay_int_ids,
            phenotype_int_ids,
            temperature=self.w.temperature,
        )
        if h_view_a is not None and h_view_b is not None:
            if (
                jepa_pred_a is not None
                and dino_teacher_h is not None
            ):
                # View A (masked RT/m/z chemical band) uses jepa_predictor for predictive latent inference;
                # View B (correlated LC-MS batch-drift + LOD warp) aligns h_view_b DIRECTLY to sg(target_h)
                # with zero predictor escape hatch so h_bio itself is forced to be batch-drift invariant!
                l_view = jepa_continuous_ema_loss(
                    [jepa_pred_a, h_view_b],
                    dino_teacher_h,
                    study_int_ids=study_int_ids,
                    assay_int_ids=assay_int_ids,
                    biospecimen_int_ids=biospecimen_int_ids,
                    is_pooled_qc=is_pooled_qc,
                    matrix_int_ids=matrix_int_ids,
                    cross_tech_prob=0.50,
                )
                if jepa_pred_b is not None:
                    l_view = l_view + jepa_pred_b.sum() * 0.0
            elif (
                dino_teacher_logits is not None
                and dino_student_logits_a is not None
                and dino_student_logits_b is not None
            ):
                center = self._dino_center
                q_logits = self._get_dino_queue()
                l_view = dino_self_distillation_loss(
                    [dino_student_logits_a, dino_student_logits_b],
                    dino_teacher_logits,
                    student_h_views=[h_view_a, h_view_b],
                    teacher_h=dino_teacher_h,
                    queue_logits=q_logits,
                    center=center,
                    student_temp=0.10,
                    teacher_temp=dino_teacher_temp,
                    latent_cos_weight=0.0,
                )
                self._update_dino_center(dino_teacher_logits)
                self._push_dino_queue(dino_teacher_logits)
            else:
                l_view = disjoint_view_contrastive_loss(
                    h_view_a,
                    h_view_b,
                    study_int_ids,
                    assay_int_ids,
                    biospecimen_int_ids,
                    is_pooled_qc,
                    phenotype_int_ids=phenotype_int_ids,
                    temperature=self.w.temperature,
                )
        else:
            l_view = out.sample_embedding.sum() * 0.0
        # Always compute anticollapse on the B genuinely distinct runs (never dilute cov_loss by
        # concatenating 3x near-duplicate crop copies [h_bio, h_view_a, h_view_b] on L7 steps!).
        l_reg = sample_embedding_anticollapse_loss(
            out.sample_embedding,
            study_int_ids,
            biospecimen_int_ids,
            is_pooled_qc,
            sample_repr=out.sample_repr,
            sigreg_weight=float(self.w.sigreg),
        )
        if out.dino_logits is not None:
            l_view = l_view + out.dino_logits.sum() * 0.0
        if out.jepa_pred is not None:
            l_view = l_view + out.jepa_pred.sum() * 0.0

        total = (
            self.w.masked_abundance * l_abund
            + self.w.mvc_abundance * l_mvc
            + self.w.ms2_distillation * l_ms2
            + self.w.cross_study_feature * l_align
            + self.w.twin_clip * l_twin
            + self.w.qc_invariance * l_qc
            + self.w.study_adversary * l_adv
            + self.w.method_coral * l_coral
            + self.w.within_study_phenotype * l_pheno
            + self.w.disjoint_view * l_view
            + self.w.anticollapse * l_reg
        )
        vals = (
            torch.stack(
                [
                    total,
                    l_abund,
                    l_mvc,
                    l_ms2,
                    l_align,
                    l_twin,
                    l_qc,
                    l_adv,
                    l_adv_pol,
                    l_adv_chrom,
                    l_coral,
                    l_pheno,
                    l_view,
                    l_reg,
                ]
            )
            .detach()
            .float()
            .tolist()
        )
        metrics = {
            "loss_total": float(vals[0]),
            "loss_abund": float(vals[1]),
            "loss_mvc": float(vals[2]),
            "loss_ms2": float(vals[3]),
            "loss_align": float(vals[4]),
            "loss_twin": float(vals[5]),
            "loss_qc": float(vals[6]),
            "loss_adv": float(vals[7]),
            "loss_adv_pol": float(vals[8]),
            "loss_adv_chrom": float(vals[9]),
            "loss_coral": float(vals[10]),
            "loss_pheno": float(vals[11]),
            "loss_view": float(vals[12]),
            "loss_reg": float(vals[13]),
        }
        return total, metrics
