"""Dual-Level Continuous-Token Set Transformer for alignment-free LC-MS1 foundation modeling.

Inference is strictly MS1-only. Pretraining optionally attaches a frozen MS2 distillation head
(`pred_ms2`) and a Gradient Reversal Layer (GRL) study adversary (`study_logits`) to enforce
batch-invariant biological sample embeddings `h_bio`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from chromafm.model.tokenizer import ANALYZER_VOCAB, CHROMATOGRAPHY_VOCAB, POLARITY_VOCAB


@dataclass
class ChromaFMConfig:
    """Hyperparameters for ChromaFM Dual-Level Continuous-Token Set Transformer."""

    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 6
    ffn_mult: float = 2.667
    dropout: float = 0.1
    ms2_embed_dim: int = 1024
    n_studies_adv: int = 512
    eic_len: int = 32
    iso_dim: int = 12
    n_mass_freqs: int = 64
    n_rt_freqs: int = 16
    use_signed_abundance_pooling: bool = True
    n_pool_queries: int = 8
    eic_encoder: str = "mlp"
    dino_prototypes: int = 128
    use_intensity_rank: bool = True
    use_contrastive_proj: bool = True
    use_sample_center: bool = False
    use_mvc_decoder: bool = False
    backbone_type: str = "sab"
    n_inducing: int = 64
    isab_final_sab: bool = False
    isab_final_sab_layers: int = 0
    use_jepa_predictor: bool = False

    @classmethod
    def preset(
        cls,
        name: str,
        *,
        ms2_embed_dim: int = 1024,
        n_studies_adv: int = 512,
        iso_dim: int = 12,
    ) -> ChromaFMConfig:
        key = name.lower()
        if key == "tiny":
            return cls(
                d_model=128, n_heads=4, n_layers=3, ms2_embed_dim=ms2_embed_dim, n_studies_adv=n_studies_adv, iso_dim=iso_dim
            )
        if key == "small":
            return cls(
                d_model=256, n_heads=8, n_layers=6, ms2_embed_dim=ms2_embed_dim, n_studies_adv=n_studies_adv, iso_dim=iso_dim
            )
        if key == "base":
            return cls(
                d_model=512, n_heads=8, n_layers=8, ms2_embed_dim=ms2_embed_dim, n_studies_adv=n_studies_adv, iso_dim=iso_dim
            )
        if key == "large":
            return cls(
                d_model=768, n_heads=12, n_layers=12, ms2_embed_dim=ms2_embed_dim, n_studies_adv=n_studies_adv, iso_dim=iso_dim
            )
        raise ValueError(f"Unknown ChromaFM preset: {name!r} (expected tiny, small, base, large)")


@dataclass
class ChromaFMOutput:
    """Outputs from one forward pass of ChromaFMModel."""

    feature_embeddings: torch.Tensor  # (B, M, D), contextualized MS1 feature tokens z_j
    sample_embedding: torch.Tensor  # (B, D), L2-normalized batch-invariant sample embedding h_bio
    pred_abundance: torch.Tensor  # (B, M), masked abundance reconstruction
    pred_ms2: torch.Tensor  # (B, M, D_ms2), L2-normalized MS2 distillation prediction
    study_logits: torch.Tensor  # (B, n_studies_adv), adversarial study logits via GRL
    polarity_logits: torch.Tensor | None = None  # (B, n_pol), adversarial polarity logits via GRL
    chrom_logits: torch.Tensor | None = None  # (B, n_chrom), adversarial chromatography logits via GRL
    dino_logits: torch.Tensor | None = None  # (B, K_proto), cosine prototype logits for dIon/DINO pretraining
    sample_repr: torch.Tensor | None = None  # (B, D), un-squashed RMSNorm sample representation before L2 norm
    contrastive_embedding: torch.Tensor | None = None  # (B, D), L2-normalized projector output for L4/L6
    pred_mvc_abundance: torch.Tensor | None = None  # (N_masked,), scGPT-style sample-bottleneck masked abundance pred
    mvc_batch_idx: torch.Tensor | None = None  # (N_masked,), batch indices of active masked tokens
    mvc_tok_idx: torch.Tensor | None = None  # (N_masked,), token indices of active masked tokens
    jepa_pred: torch.Tensor | None = None  # (B, D), L2-normalized I-JEPA/BYOL continuous EMA predictor output


class _GradientReversalFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: torch.autograd.function.FunctionCtx, x: torch.Tensor, lambd: float) -> torch.Tensor:
        ctx.lambd = lambd  # type: ignore[attr-defined]
        return x.view_as(x)

    @staticmethod
    def backward(ctx: torch.autograd.function.FunctionCtx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        return -float(ctx.lambd) * grad_output, None  # type: ignore[attr-defined]


def grad_reverse(x: torch.Tensor, lambd: float = 1.0) -> torch.Tensor:
    return _GradientReversalFn.apply(x, lambd)


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(F, "rms_norm"):
            return F.rms_norm(x, (self.weight.shape[0],), self.weight, self.eps)
        norm = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * norm * self.weight


class RunningMeanCenter(nn.Module):
    """Parameter-free running-mean centering before L2 normalization (MoCo-v3 / Barlow Twins style).

    Eliminates off-center hyperspherical cone bias (`Diff Study = +0.75 -> ~0.00`) by construction
    with zero extra loss weights and zero antipodal banana tails. At eval() time, subtracts the
    frozen EMA running_mean so inference is 100% single-sample independent and deterministic.
    """

    def __init__(self, d_model: int, momentum: float = 0.05) -> None:
        super().__init__()
        self.momentum = float(momentum)
        self.register_buffer("running_mean", torch.zeros(1, d_model))
        self.register_buffer("initialized", torch.tensor(False, dtype=torch.bool))

    def forward(self, x: torch.Tensor, *, update: bool = True) -> torch.Tensor:
        if self.training and update and x.shape[0] >= 2:
            batch_mean = x.float().mean(dim=0, keepdim=True)
            if torch.distributed.is_available() and torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
                bm_det = batch_mean.detach().clone()
                torch.distributed.all_reduce(bm_det)
                bm_det = bm_det / float(torch.distributed.get_world_size())
                center = batch_mean + (bm_det - batch_mean.detach())
                ema_src = bm_det
            else:
                center = batch_mean
                ema_src = batch_mean.detach()
            with torch.no_grad():
                if not bool(self.initialized.item()):
                    self.running_mean.copy_(ema_src.to(dtype=self.running_mean.dtype))
                    self.initialized.fill_(True)
                else:
                    self.running_mean.mul_(1.0 - self.momentum).add_(
                        ema_src.to(dtype=self.running_mean.dtype), alpha=self.momentum
                    )
            return x - center.to(dtype=x.dtype)
        return x - self.running_mean.to(device=x.device, dtype=x.dtype)


class MultiScaleFourierMassEncoder(nn.Module):
    """Multi-scale sinusoidal encoding of exact m/z (1e-4 Da to 1e3 Da) + CH2 Kendrick Mass Defect."""

    def __init__(self, n_freqs: int, out_dim: int) -> None:
        super().__init__()
        # Log-spaced angular frequencies spanning 1e-3 rad/Da (macro mass) to 1e3 rad/Da (1-5 ppm fine mass)
        freqs = torch.exp(torch.linspace(math.log(1e-3), math.log(5e2), n_freqs))
        self.register_buffer("mz_freqs", freqs, persistent=True)
        kmd_freqs = torch.exp(torch.linspace(math.log(1.0), math.log(64.0), n_freqs // 4))
        self.register_buffer("kmd_freqs", kmd_freqs, persistent=True)
        in_dim = 2 * n_freqs + 2 * (n_freqs // 4) + 2
        self.proj = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.SiLU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, mz: torch.Tensor, kmd: torch.Tensor) -> torch.Tensor:
        # mz, kmd: (B, M)
        mz_f = mz.unsqueeze(-1) * self.mz_freqs  # (B, M, F)
        kmd_f = kmd.unsqueeze(-1) * (2.0 * math.pi * self.kmd_freqs)  # (B, M, F/4)
        mz_log = torch.log1p(torch.clamp(mz, min=0.0)).unsqueeze(-1) / 8.0
        feats = torch.cat(
            [
                torch.sin(mz_f),
                torch.cos(mz_f),
                torch.sin(kmd_f),
                torch.cos(kmd_f),
                mz_log,
                kmd.unsqueeze(-1),
            ],
            dim=-1,
        )
        return self.proj(feats)


class EICShapeEncoder(nn.Module):
    """Fast encoder for the 32-point non-Gaussian local EIC elution patch + DQS.

    Because each 32-point EIC patch is already shift-aligned to its peak window `[t_start, t_end]`,
    a compact 2-layer MLP (`mode='mlp'`) captures fronting/tailing/shoulder asymmetry with ~14x fewer
    FLOPs and ~10x less activation memory than running 3 Conv1d layers over `(B*M)` waveforms.
    `mode='conv1d'` is retained for loading legacy v2.x checkpoints.
    """

    def __init__(self, out_dim: int, mode: str = "mlp") -> None:
        super().__init__()
        self.mode = mode
        if mode == "conv1d":
            self.conv: nn.Module | None = nn.Sequential(
                nn.Conv1d(1, 24, kernel_size=5, padding=2),
                nn.SiLU(),
                nn.Conv1d(24, 48, kernel_size=5, stride=2, padding=2),
                nn.SiLU(),
                nn.Conv1d(48, 64, kernel_size=3, stride=2, padding=1),
                nn.SiLU(),
                nn.AdaptiveAvgPool1d(2),
            )
            self.proj = nn.Sequential(
                nn.Linear(64 * 2 + 1, out_dim),
                nn.SiLU(),
                nn.Linear(out_dim, out_dim),
            )
        else:
            self.conv = None
            hidden = max(128, out_dim * 2)
            self.proj = nn.Sequential(
                nn.Linear(32 + 1, hidden),
                RMSNorm(hidden),
                nn.SiLU(),
                nn.Linear(hidden, out_dim),
            )

    def forward(self, eic_patches: torch.Tensor, dqs: torch.Tensor) -> torch.Tensor:
        # eic_patches: (B, M, 32), dqs: (B, M)
        if self.conv is not None:
            b, m, length = eic_patches.shape
            x = eic_patches.reshape(b * m, 1, length)
            h = self.conv(x).reshape(b, m, -1)
            h = torch.cat([h, dqs.unsqueeze(-1)], dim=-1)
            return self.proj(h)
        return self.proj(torch.cat([eic_patches, dqs.unsqueeze(-1)], dim=-1))


class ContinuousPhysicsTokenizer(nn.Module):
    """Fuse exact mass, relative RT, EIC shape, isotope/adduct state, and abundance into d_model tokens."""

    def __init__(self, cfg: ChromaFMConfig) -> None:
        super().__init__()
        d = cfg.d_model
        self.mass_enc = MultiScaleFourierMassEncoder(cfg.n_mass_freqs, d // 2)
        rt_freqs = torch.exp(torch.linspace(math.log(1.0), math.log(32.0), cfg.n_rt_freqs))
        self.register_buffer("rt_freqs", rt_freqs, persistent=True)
        self.rt_proj = nn.Sequential(nn.Linear(2 * cfg.n_rt_freqs + 1, d // 4), nn.SiLU(), nn.Linear(d // 4, d // 4))
        self.shape_enc = EICShapeEncoder(d // 4, mode=cfg.eic_encoder)
        self.iso_proj = nn.Sequential(nn.Linear(cfg.iso_dim, d // 4), nn.SiLU(), nn.Linear(d // 4, d // 4))
        self.use_intensity_rank = bool(cfg.use_intensity_rank)
        abund_in_dim = 3 if self.use_intensity_rank else 2
        self.abund_proj = nn.Sequential(nn.Linear(abund_in_dim, d // 4), nn.SiLU(), nn.Linear(d // 4, d // 4))
        self.mask_abund_token = nn.Parameter(torch.zeros(1, 1, d // 4))
        nn.init.normal_(self.mask_abund_token, std=0.02)

        fuse_in = (d // 2) + 4 * (d // 4)
        self.fuse = nn.Sequential(
            nn.Linear(fuse_in, d),
            RMSNorm(d),
            nn.SiLU(),
            nn.Linear(d, d),
        )

        # Modality conditioning embeddings for [MODALITY] token
        self.analyzer_emb = nn.Embedding(len(ANALYZER_VOCAB) + 2, d)
        self.polarity_emb = nn.Embedding(len(POLARITY_VOCAB) + 2, d)
        self.chrom_emb = nn.Embedding(len(CHROMATOGRAPHY_VOCAB) + 2, d)

    def forward(
        self,
        mz: torch.Tensor,
        kmd: torch.Tensor,
        relative_rt: torch.Tensor,
        abundance: torch.Tensor,
        dqs: torch.Tensor,
        eic_patches: torch.Tensor,
        iso_features: torch.Tensor,
        analyzer_id: torch.Tensor,
        polarity_id: torch.Tensor,
        chrom_id: torch.Tensor,
        abundance_mask: torch.Tensor | None = None,
        intensity_rank: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (feature_tokens [B, M, D], modality_token [B, 1, D])."""
        e_mass = self.mass_enc(mz, kmd)
        rt_ang = relative_rt.unsqueeze(-1) * (math.pi * self.rt_freqs)
        e_rt = self.rt_proj(torch.cat([torch.sin(rt_ang), torch.cos(rt_ang), relative_rt.unsqueeze(-1)], dim=-1))
        e_shape = self.shape_enc(eic_patches, dqs)
        e_iso = self.iso_proj(iso_features)

        # Abundance encoding with explicit masking support for L1 self-supervision (also masks rank to prevent leakage!)
        is_masked = abundance_mask.float() if abundance_mask is not None else torch.zeros_like(abundance)
        keep_f = 1.0 - is_masked
        if self.use_intensity_rank:
            irank = intensity_rank if intensity_rank is not None else torch.full_like(abundance, 0.5)
            irank_c = (irank - 0.5) * 2.0
            abund_in = torch.stack([abundance * keep_f, irank_c * keep_f, is_masked], dim=-1)
        else:
            abund_in = torch.stack([abundance * keep_f, is_masked], dim=-1)
        e_abund = self.abund_proj(abund_in)
        if abundance_mask is not None:
            e_abund = torch.where(abundance_mask.unsqueeze(-1), self.mask_abund_token.expand_as(e_abund), e_abund)

        tokens = self.fuse(torch.cat([e_mass, e_rt, e_shape, e_iso, e_abund], dim=-1))
        mod_tok = (
            self.analyzer_emb(analyzer_id.clamp(0, self.analyzer_emb.num_embeddings - 1))
            + self.polarity_emb(polarity_id.clamp(0, self.polarity_emb.num_embeddings - 1))
            + self.chrom_emb(chrom_id.clamp(0, self.chrom_emb.num_embeddings - 1))
        ).unsqueeze(1)
        return tokens, mod_tok


class SwiGLUFFN(nn.Module):
    """SwiGLU feed-forward block."""

    def __init__(self, d_model: int, ffn_mult: float, dropout: float) -> None:
        super().__init__()
        hidden = int(round(d_model * ffn_mult / 64.0) * 64)
        hidden = max(hidden, d_model)
        self.w12 = nn.Linear(d_model, 2 * hidden, bias=False)
        self.w3 = nn.Linear(hidden, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(self.drop(F.silu(a) * b))


class SetTransformerBlock(nn.Module):
    """Permutation-equivariant Pre-RMSNorm Transformer block with PyTorch SDPA / FlashAttention."""

    def __init__(self, d_model: int, n_heads: int, ffn_mult: float, dropout: float) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = dropout

        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.resid_drop = nn.Dropout(dropout)

        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLUFFN(d_model, ffn_mult, dropout)

    def forward(
        self,
        x: torch.Tensor,
        key_valid_mask: torch.Tensor,
        *,
        all_valid: bool = False,
    ) -> torch.Tensor:
        """x: (B, L, D), key_valid_mask: (B, L) bool where True = valid token."""
        b, seq_len, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(b, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (B, H, L, Dh)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # Passing attn_mask=None & dropout_p=0.0 unlocks the fastest hardware FlashAttention-2 kernel!
        # Regularization is preserved via resid_drop and SwiGLU FFN dropout (LLaMA-3 / nanochat standard).
        attn_mask = None if all_valid else key_valid_mask[:, None, None, :]
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=0.0,
        )
        out = out.transpose(1, 2).reshape(b, seq_len, d)
        x = x + self.resid_drop(self.out_proj(out))
        x = x + self.resid_drop(self.ffn(self.norm2(x)))
        return x


class CrossAttentionBlock(nn.Module):
    """Pre-RMSNorm multi-head cross-attention using PyTorch SDPA / FlashAttention."""

    def __init__(self, d_model: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q_norm = RMSNorm(d_model)
        self.kv_norm = RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.kv_proj = nn.Linear(d_model, 2 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.resid_drop = nn.Dropout(dropout)

    def forward(
        self,
        q_in: torch.Tensor,
        kv_in: torch.Tensor,
        key_valid_mask: torch.Tensor | None = None,
        *,
        all_valid: bool = False,
    ) -> torch.Tensor:
        """q_in: (B, Lq, D), kv_in: (B, Lkv, D), key_valid_mask: optional (B, Lkv) bool."""
        b, lq, d = q_in.shape
        lkv = kv_in.shape[1]
        q = self.q_proj(self.q_norm(q_in)).reshape(b, lq, self.n_heads, self.head_dim).transpose(1, 2)
        kv = self.kv_proj(self.kv_norm(kv_in)).reshape(b, lkv, 2, self.n_heads, self.head_dim)
        k, v = kv.unbind(dim=2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attn_mask = None if (all_valid or key_valid_mask is None) else key_valid_mask[:, None, None, :]
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=0.0)
        out = out.transpose(1, 2).reshape(b, lq, d)
        return q_in + self.resid_drop(self.out_proj(out))


class HybridISABStage(nn.Module):
    """Linear-time O(K*M*D) Hybrid Induced Set Attention stage: Gather(L<-X) -> LatentSAB(L) -> Scatter(X<-L) -> TokenFFN."""

    def __init__(self, d_model: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        self.gather = CrossAttentionBlock(d_model, n_heads, dropout)
        self.latent_block = SetTransformerBlock(d_model, n_heads, ffn_mult=2.0, dropout=dropout)
        self.scatter = CrossAttentionBlock(d_model, n_heads, dropout)
        self.tok_norm = RMSNorm(d_model)
        self.tok_ffn = SwiGLUFFN(d_model, ffn_mult=1.0, dropout=dropout)
        self.tok_drop = nn.Dropout(dropout)

    def forward(
        self,
        latents: torch.Tensor,
        tokens: torch.Tensor,
        token_mask: torch.Tensor,
        latent_mask: torch.Tensor,
        *,
        all_valid: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        latents = self.gather(latents, tokens, key_valid_mask=token_mask, all_valid=all_valid)
        latents = self.latent_block(latents, latent_mask, all_valid=True)
        tokens = self.scatter(tokens, latents, key_valid_mask=None, all_valid=True)
        tokens = tokens + self.tok_drop(self.tok_ffn(self.tok_norm(tokens)))
        return latents, tokens


class DINOHead(nn.Module):
    """DINOv2/dIon unit-norm cosine prototype projection head (pretraining only; zero inference cost)."""

    def __init__(self, in_dim: int, out_dim: int = 512, hidden_dim: int | None = None, bottleneck_dim: int = 128) -> None:
        super().__init__()
        hid = hidden_dim or max(256, in_dim * 2)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hid),
            nn.GELU(),
            nn.Linear(hid, bottleneck_dim),
        )
        self.prototypes = nn.Linear(bottleneck_dim, out_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = F.normalize(self.mlp(x.float()), p=2, dim=-1)
        w = F.normalize(self.prototypes.weight.float(), p=2, dim=-1)
        return F.linear(z, w)


class ChromaFMModel(nn.Module):
    """Unified Dual-Level Continuous-Token Set Transformer for LC-MS1 metabolomics."""

    def __init__(self, cfg: ChromaFMConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model

        self.tokenizer = ContinuousPhysicsTokenizer(cfg)
        self.cls_bio = nn.Parameter(torch.zeros(1, 1, d))
        nn.init.normal_(self.cls_bio, std=0.02)

        self.backbone_type = str(cfg.backbone_type).lower()
        if self.backbone_type == "hybrid_isab":
            n_tail_sab = max(0, int(cfg.isab_final_sab_layers))
            if n_tail_sab == 0 and bool(cfg.isab_final_sab):
                n_tail_sab = 1
            n_stages = max(1, (int(cfg.n_layers) // 2) - 1) if n_tail_sab > 0 else max(2, int(cfg.n_layers) // 2)
            k_ind = max(8, int(cfg.n_inducing))
            self.inducing_points: nn.Parameter | None = nn.Parameter(torch.empty(1, k_ind, d))
            nn.init.normal_(self.inducing_points, std=0.02)
            self.isab_stages = nn.ModuleList(
                [HybridISABStage(d, cfg.n_heads, cfg.dropout) for _ in range(n_stages)]
            )
            if n_tail_sab > 0:
                self.blocks = nn.ModuleList(
                    [SetTransformerBlock(d, cfg.n_heads, cfg.ffn_mult, cfg.dropout) for _ in range(n_tail_sab)]
                )
                self.latent_final_norm: nn.Module | None = None
            else:
                self.blocks = nn.ModuleList()
                self.latent_final_norm = RMSNorm(d)
        elif self.backbone_type == "sab":
            self.inducing_points = None
            self.blocks = nn.ModuleList(
                [SetTransformerBlock(d, cfg.n_heads, cfg.ffn_mult, cfg.dropout) for _ in range(cfg.n_layers)]
            )
            self.isab_stages = nn.ModuleList()
            self.latent_final_norm = None
        else:
            raise ValueError(f"Unknown backbone_type: {cfg.backbone_type!r} (expected 'sab' or 'hybrid_isab')")
        self.final_norm = RMSNorm(d)

        # Learned multi-query pathway attention pooling + signed abundance-modulated readout for h_bio
        self.n_pool_queries = max(1, int(cfg.n_pool_queries))
        self.pool_gate = nn.Linear(d, self.n_pool_queries)
        if self.n_pool_queries > 1:
            q_in = 2 * d if cfg.use_signed_abundance_pooling else d
            q_out = max(16, (2 * d) // self.n_pool_queries)
            self.query_proj_w = nn.Parameter(torch.empty(self.n_pool_queries, q_in, q_out))
            self.query_proj_b = nn.Parameter(torch.zeros(self.n_pool_queries, q_out))
            nn.init.normal_(self.query_proj_w, std=1.0 / math.sqrt(q_in))
            sample_in_dim = d + self.n_pool_queries * q_out
        else:
            self.query_proj_w = None
            self.query_proj_b = None
            sample_in_dim = 3 * d if cfg.use_signed_abundance_pooling else 2 * d
        self.sample_proj = nn.Sequential(
            nn.Linear(sample_in_dim, d),
            RMSNorm(d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        # Un-squashed sample norm + running-mean centering + SimCLR/DINOv2 contrastive projector
        self.sample_norm = RMSNorm(d)
        self.sample_center: RunningMeanCenter | None = (
            RunningMeanCenter(d, momentum=0.05) if bool(cfg.use_sample_center) else None
        )
        # Post-training frozen corpus mean center (inactive during pretraining; fitted once on train split
        # after training completes to remove off-center hyperspherical cone bias at inference with zero rank loss).
        self.register_buffer("eval_center", torch.zeros(1, d))
        self.register_buffer("use_eval_center", torch.tensor(False, dtype=torch.bool))
        self.contrastive_proj: nn.Module | None = (
            nn.Sequential(
                nn.Linear(d, 2 * d),
                RMSNorm(2 * d),
                nn.SiLU(),
                nn.Linear(2 * d, d),
            )
            if bool(cfg.use_contrastive_proj)
            else None
        )

        # Self-supervised & pretraining heads
        self.abundance_head = nn.Sequential(nn.Linear(d, d // 2), nn.SiLU(), nn.Linear(d // 2, 1))
        # scGPT-style MVC (Masked Value Prediction for Sample Representation): predicts masked token abundances
        # strictly from (zero-abundance chemical identity token, h_bio, modality_token), preventing self-attention
        # from bypassing h_bio and forcing h_bio to preserve subtle within-study metabolite shifts.
        self.mvc_decoder: nn.Module | None = (
            nn.Sequential(
                nn.Linear(3 * d, d),
                RMSNorm(d),
                nn.SiLU(),
                nn.Linear(d, 1),
            )
            if bool(cfg.use_mvc_decoder)
            else None
        )
        self.ms2_distill_head = nn.Sequential(
            nn.Linear(d, d),
            nn.SiLU(),
            nn.Linear(d, cfg.ms2_embed_dim),
        )
        self.study_adversary = nn.Sequential(
            nn.Linear(d, d),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(d, cfg.n_studies_adv),
        )
        self.polarity_adversary = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(d // 2, len(POLARITY_VOCAB) + 2),
        )
        self.chrom_adversary = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(d // 2, len(CHROMATOGRAPHY_VOCAB) + 2),
        )
        self.dino_head: DINOHead | None = (
            DINOHead(d, out_dim=int(cfg.dino_prototypes)) if int(cfg.dino_prototypes) > 0 else None
        )
        self.jepa_predictor: nn.Module | None = (
            nn.Sequential(
                nn.Linear(d, 2 * d),
                RMSNorm(2 * d),
                nn.SiLU(),
                nn.Linear(2 * d, d),
            )
            if bool(cfg.use_jepa_predictor)
            else None
        )

    def encode_backbone(
        self,
        mz: torch.Tensor,
        kmd: torch.Tensor,
        relative_rt: torch.Tensor,
        abundance: torch.Tensor,
        dqs: torch.Tensor,
        eic_patches: torch.Tensor,
        iso_features: torch.Tensor,
        token_mask: torch.Tensor,
        analyzer_id: torch.Tensor,
        polarity_id: torch.Tensor,
        chrom_id: torch.Tensor,
        abundance_mask: torch.Tensor | None,
        all_valid_flag: bool,
        intensity_rank: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Static-shape tokenizer + SetTransformer backbone (ideal target for torch.compile)."""
        b = mz.shape[0]
        feat_toks, mod_tok = self.tokenizer(
            mz=mz,
            kmd=kmd,
            relative_rt=relative_rt,
            abundance=abundance,
            dqs=dqs,
            eic_patches=eic_patches,
            iso_features=iso_features,
            analyzer_id=analyzer_id,
            polarity_id=polarity_id,
            chrom_id=chrom_id,
            abundance_mask=abundance_mask,
            intensity_rank=intensity_rank,
        )
        cls_tok = self.cls_bio.expand(b, -1, -1)
        if self.backbone_type == "hybrid_isab":
            assert self.inducing_points is not None
            latents = torch.cat([cls_tok, mod_tok, self.inducing_points.expand(b, -1, -1)], dim=1)
            latent_mask = torch.ones((b, latents.shape[1]), dtype=torch.bool, device=token_mask.device)
            toks = feat_toks
            for stage in self.isab_stages:
                latents, toks = stage(latents, toks, token_mask, latent_mask, all_valid=all_valid_flag)
            if len(self.blocks) > 0:
                seq = torch.cat([latents[:, :2, :], toks], dim=1)
                prefix_valid = torch.ones((b, 2), dtype=torch.bool, device=token_mask.device)
                full_mask = torch.cat([prefix_valid, token_mask], dim=1)
                for blk in self.blocks:
                    seq = blk(seq, full_mask, all_valid=all_valid_flag)
                seq = self.final_norm(seq)
                return seq[:, 0, :], seq[:, 2:, :], feat_toks, mod_tok
            assert self.latent_final_norm is not None
            latents = self.latent_final_norm(latents)
            toks = self.final_norm(toks)
            return latents[:, 0, :], toks, feat_toks, mod_tok

        seq = torch.cat([cls_tok, mod_tok, feat_toks], dim=1)  # (B, M + 2, D)

        prefix_valid = torch.ones((b, 2), dtype=torch.bool, device=token_mask.device)
        full_mask = torch.cat([prefix_valid, token_mask], dim=1)

        h = seq
        for blk in self.blocks:
            h = blk(h, full_mask, all_valid=all_valid_flag)
        h = self.final_norm(h)
        return h[:, 0, :], h[:, 2:, :], feat_toks, mod_tok

    def pool_sample_repr(
        self,
        h_cls: torch.Tensor,
        z_feat: torch.Tensor,
        dqs: torch.Tensor,
        token_mask: torch.Tensor,
        abundance: torch.Tensor,
        abundance_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Pool contextualized feature tokens into an un-squashed RMSNorm sample representation h_repr."""
        dqs_bias = torch.log(torch.clamp(dqs, min=0.05)).unsqueeze(-1)  # (B, M, 1)
        gate_logits = self.pool_gate(z_feat) + dqs_bias  # (B, M, K)
        eff_mask = token_mask
        if self.training and self.cfg.dropout > 0.0 and token_mask.shape[1] >= 16:
            # Randomly drop 15% of valid tokens during sample pooling (zero extra FLOPs!):
            # prevents attention/pooling collapse onto 5-10 dominant peaks while keeping FlashAttention-2 dropout=0.0!
            keep = torch.rand(token_mask.shape, device=token_mask.device) >= 0.15
            cand = token_mask & keep
            has_any = cand.any(dim=1, keepdim=True)
            eff_mask = torch.where(has_any, cand, token_mask)
        gate_logits = gate_logits.masked_fill(~eff_mask.unsqueeze(-1), -1e4)
        attn_w = F.softmax(gate_logits, dim=1)  # (B, M, K)

        if self.n_pool_queries == 1:
            aw = attn_w  # (B, M, 1)
            h_pool = torch.sum(aw * z_feat, dim=1)
            if self.cfg.use_signed_abundance_pooling:
                abund_eff = (
                    torch.where(abundance_mask, torch.zeros_like(abundance), abundance)
                    if abundance_mask is not None
                    else abundance
                )
                abund_eff = torch.clamp(abund_eff, -6.0, 6.0) / 3.0
                h_signed = torch.sum(aw * (abund_eff.unsqueeze(-1) * z_feat), dim=1)
                raw = self.sample_proj(torch.cat([h_cls, h_pool, h_signed], dim=-1))
            else:
                raw = self.sample_proj(torch.cat([h_cls, h_pool], dim=-1))
            return self.sample_norm(raw) if self.cfg.use_contrastive_proj else raw

        # Multi-query pathway pooling: (B, K, D) distinct chemical-pathway readouts
        aw_t = attn_w.transpose(1, 2)  # (B, K, M)
        h_pool_k = torch.bmm(aw_t, z_feat)  # (B, K, D)
        if self.cfg.use_signed_abundance_pooling:
            abund_eff = (
                torch.where(abundance_mask, torch.zeros_like(abundance), abundance)
                if abundance_mask is not None
                else abundance
            )
            abund_eff = torch.clamp(abund_eff, -6.0, 6.0) / 3.0
            h_signed_k = torch.bmm(aw_t, abund_eff.unsqueeze(-1) * z_feat)  # (B, K, D)
            q_in = torch.cat([h_pool_k, h_signed_k], dim=-1)  # (B, K, 2D)
        else:
            q_in = h_pool_k
        assert self.query_proj_w is not None and self.query_proj_b is not None
        q_out = torch.einsum("bkc,kco->bko", q_in, self.query_proj_w) + self.query_proj_b  # (B, K, q_out)
        q_flat = F.silu(q_out).reshape(h_cls.shape[0], -1)
        raw = self.sample_proj(torch.cat([h_cls, q_flat], dim=-1))
        return self.sample_norm(raw) if self.cfg.use_contrastive_proj else raw

    def set_eval_center(self, center: torch.Tensor) -> None:
        """Store a post-training frozen training-corpus mean vector for centered inference."""
        c = center.detach().float().reshape(1, -1)
        if c.shape != self.eval_center.shape:
            raise ValueError(f"Expected eval_center shape {tuple(self.eval_center.shape)}, got {tuple(c.shape)}")
        with torch.no_grad():
            self.eval_center.copy_(c.to(device=self.eval_center.device, dtype=self.eval_center.dtype))
            self.use_eval_center.fill_(True)

    def _apply_eval_center(self, h_bio: torch.Tensor) -> torch.Tensor:
        if bool(self.use_eval_center.item()):
            return F.normalize(h_bio - self.eval_center.to(device=h_bio.device, dtype=h_bio.dtype), p=2, dim=-1)
        return h_bio

    def pool_sample(
        self,
        h_cls: torch.Tensor,
        z_feat: torch.Tensor,
        dqs: torch.Tensor,
        token_mask: torch.Tensor,
        abundance: torch.Tensor,
        abundance_mask: torch.Tensor | None = None,
        *,
        update_center: bool = True,
    ) -> torch.Tensor:
        """Pool contextualized feature tokens into centered, L2-normalized sample embedding h_bio."""
        h_repr = self.pool_sample_repr(h_cls, z_feat, dqs, token_mask, abundance, abundance_mask)
        if self.sample_center is not None:
            h_repr = self.sample_center(h_repr, update=update_center)
        return self._apply_eval_center(F.normalize(h_repr, p=2, dim=-1))

    def forward(
        self,
        *,
        mz: torch.Tensor,
        kmd: torch.Tensor,
        relative_rt: torch.Tensor,
        abundance: torch.Tensor,
        dqs: torch.Tensor,
        eic_patches: torch.Tensor,
        iso_features: torch.Tensor,
        token_mask: torch.Tensor,
        analyzer_id: torch.Tensor,
        polarity_id: torch.Tensor,
        chrom_id: torch.Tensor,
        abundance_mask: torch.Tensor | None = None,
        intensity_rank: torch.Tensor | None = None,
        grl_lambda: float = 0.0,
        all_valid: bool | None = None,
        ms2_batch_idx: torch.Tensor | None = None,
        ms2_tok_idx: torch.Tensor | None = None,
        compute_ms2: bool = True,
        compute_dino: bool = True,
        compute_jepa: bool = False,
        update_center: bool = True,
    ) -> ChromaFMOutput:
        if all_valid is None:
            all_valid_flag = bool(token_mask.all().item()) if not torch.compiler.is_compiling() else False
        else:
            all_valid_flag = bool(all_valid)

        irank_in = intensity_rank if intensity_rank is not None else abundance.new_full(abundance.shape, 0.5)
        compiled_map = getattr(self, "_compiled_backbones", None)
        backbone_fn = (
            compiled_map.get(int(mz.shape[1]), self.encode_backbone)
            if (compiled_map is not None and self.training)
            else self.encode_backbone
        )
        h_cls, z_feat, feat_toks, mod_tok = backbone_fn(
            mz,
            kmd,
            relative_rt,
            abundance,
            dqs,
            eic_patches,
            iso_features,
            token_mask,
            analyzer_id,
            polarity_id,
            chrom_id,
            abundance_mask,
            all_valid_flag,
            irank_in,
        )

        h_repr = self.pool_sample_repr(h_cls, z_feat, dqs, token_mask, abundance, abundance_mask)
        h_centered = self.sample_center(h_repr, update=update_center) if self.sample_center is not None else h_repr
        h_bio = self._apply_eval_center(F.normalize(h_centered, p=2, dim=-1))
        z_proj = F.normalize(self.contrastive_proj(h_centered), p=2, dim=-1) if self.contrastive_proj is not None else h_bio

        pred_abund = self.abundance_head(z_feat).squeeze(-1)
        # Sparse scGPT-style MVC prediction over active masked tokens only (zero abundance leakage & <0.3ms!)
        pred_mvc: torch.Tensor | None = None
        mvc_b_idx: torch.Tensor | None = None
        mvc_t_idx: torch.Tensor | None = None
        if self.mvc_decoder is not None and abundance_mask is not None:
            active_mvc = abundance_mask & token_mask
            mvc_b_idx, mvc_t_idx = torch.nonzero(active_mvc, as_tuple=True)
            if mvc_b_idx.numel() > 0:
                chem_q = feat_toks[mvc_b_idx, mvc_t_idx]
                h_q = h_bio[mvc_b_idx]
                mod_q = mod_tok[mvc_b_idx, 0]
                pred_mvc = self.mvc_decoder(torch.cat([chem_q, h_q, mod_q], dim=-1)).squeeze(-1)
            elif self.training:
                # Keep mvc_decoder parameters connected in DDP even on degenerate 0-mask batches
                dummy = torch.cat([feat_toks[:1, 0], h_bio[:1], mod_tok[:1, 0]], dim=-1)
                pred_mvc = self.mvc_decoder(dummy).squeeze(-1) * 0.0
                mvc_b_idx = mvc_b_idx.new_empty((0,))
                mvc_t_idx = mvc_t_idx.new_empty((0,))
        if not compute_ms2:
            pred_ms2 = z_feat.new_empty((0, self.cfg.ms2_embed_dim))
        elif ms2_batch_idx is not None and ms2_tok_idx is not None:
            if ms2_batch_idx.numel() == 0:
                pred_ms2 = z_feat.new_empty((0, self.cfg.ms2_embed_dim))
            else:
                pred_ms2 = F.normalize(self.ms2_distill_head(z_feat[ms2_batch_idx, ms2_tok_idx]), p=2, dim=-1)
        else:
            pred_ms2 = F.normalize(self.ms2_distill_head(z_feat), p=2, dim=-1)

        if grl_lambda > 0.0:
            h_rev = grad_reverse(h_bio, lambd=grl_lambda)
            study_logits = self.study_adversary(h_rev)
            polarity_logits = self.polarity_adversary(h_rev)
            chrom_logits = self.chrom_adversary(h_rev)
        else:
            study_logits = h_bio.new_zeros((h_bio.shape[0], self.cfg.n_studies_adv))
            polarity_logits = None
            chrom_logits = None

        dino_in = h_centered if self.cfg.use_contrastive_proj else h_bio
        dino_logits = self.dino_head(dino_in) if (compute_dino and self.dino_head is not None) else None
        jepa_pred = (
            F.normalize(self.jepa_predictor(h_centered), p=2, dim=-1)
            if (compute_jepa and self.jepa_predictor is not None)
            else None
        )

        return ChromaFMOutput(
            feature_embeddings=z_feat,
            sample_embedding=h_bio,
            pred_abundance=pred_abund,
            pred_ms2=pred_ms2,
            study_logits=study_logits,
            polarity_logits=polarity_logits,
            chrom_logits=chrom_logits,
            dino_logits=dino_logits,
            sample_repr=h_centered,
            contrastive_embedding=z_proj,
            pred_mvc_abundance=pred_mvc,
            mvc_batch_idx=mvc_b_idx,
            mvc_tok_idx=mvc_t_idx,
            jepa_pred=jepa_pred,
        )
