"""ChromaFMPeakNet: ~1.1M-param Multi-Scale 1D Conv + Transformer for Phase 1 SSL & Peak Detection.

Supports:
  - Stage 1 (Self-Supervised Pretraining on unlabeled S3 Parquet EICs):
      1. Contiguous Span-Masked EIC Modeling (reconstructs masked apexes, tails, and Δppm jumps)
      2. Half-Cohort Noise2Noise Cross-Reconstruction (Half A -> Half B disjoint run halves!)
      3. Half-Cohort Representation Consistency
  - Stage 2 (Fine-Tuning on synthetic ground-truth + real pseudo-labels):
      1. Arbitrary non-Gaussian peak boundary segmentation (`peak_mask_logits`)
      2. Multi-peak co-eluting apex heatmap (`apex_logits`, supports K = 1, 2, 3+ shoulders)
      3. Learned Peak Quality Score (`quality_logit`, replacing hand-crafted DQS)
      4. Compact 32-D L2-normalized peak morphology embedding (`peak_embed`)
  - Exact Physics Integration (`decode_and_integrate_peaks`):
      Integrates raw cohort intensities inside predicted non-Gaussian boundaries with exact
      trapezoidal integration (zero neural area hallucination).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from numba import njit as _numba_njit

    _HAS_NUMBA = True
except Exception:  # pragma: no cover
    _HAS_NUMBA = False

    def _numba_njit(*_args, **_kwargs):
        def _wrap(fn):
            return fn

        return _wrap


from chromafm.peak_ssl.features import EIC_N_CHANNELS, EIC_WINDOW_LEN, METROLOGY_DIM


@dataclass
class ChromaFMPeakConfig:
    """Architecture configuration for ChromaFMPeakNet."""

    in_channels: int = EIC_N_CHANNELS
    window_len: int = EIC_WINDOW_LEN
    metrology_dim: int = METROLOGY_DIM
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 4
    ffn_mult: int = 3
    dropout: float = 0.05
    peak_embed_dim: int = 32
    use_optional_modality: bool = True
    n_analyzers: int = 8
    n_chroms: int = 8
    n_polarities: int = 4
    modality_dropout: float = 0.50


@dataclass
class PeakNetOutput:
    """Outputs from ChromaFMPeakNet forward pass."""

    frame_repr: torch.Tensor  # (B, L, D)
    global_repr: torch.Tensor  # (B, D)
    peak_embed: torch.Tensor  # (B, peak_embed_dim) L2-normalized
    ssl_recon: torch.Tensor  # (B, C, L) reconstructed 7 channels
    peak_mask_logits: torch.Tensor  # (B, L)
    apex_logits: torch.Tensor  # (B, L)
    quality_logit: torch.Tensor  # (B,)


@dataclass
class DecodedPeak:
    """One decoded non-Gaussian consensus peak with exact physics-integrated sample areas."""

    start_idx: int
    apex_idx: int
    end_idx: int
    apex_rt_sec: float
    start_rt_sec: float
    end_rt_sec: float
    quality_score: float
    apex_confidence: float
    areas: np.ndarray  # (N_runs,) float32 exact physics integrated areas
    snr: float = 0.0
    presence_frac: float = 1.0
    consensus_profile: np.ndarray | None = None  # (L_peak,) float32
    profile_rt_sec: np.ndarray | None = None  # (L_peak,) float64


class _MultiScaleConvStem(nn.Module):
    """Parallel k=3, 7, 15 convolutions capturing sharp apexes, FWHM cores, and HILIC tails."""

    def __init__(self, in_ch: int, d_model: int) -> None:
        super().__init__()
        c1 = d_model // 3
        c2 = d_model // 3
        c3 = d_model - c1 - c2
        self.b3 = nn.Conv1d(in_ch, c1, kernel_size=3, padding=1)
        self.b7 = nn.Conv1d(in_ch, c2, kernel_size=7, padding=3)
        self.b15 = nn.Conv1d(in_ch, c3, kernel_size=15, padding=7)
        self.norm = nn.LayerNorm(d_model)
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, L) -> (B, L, D)
        h = torch.cat([self.b3(x), self.b7(x), self.b15(x)], dim=1).transpose(1, 2)
        h = F.gelu(self.norm(h))
        return self.proj(h)


class _TransformerBlock1D(nn.Module):
    """Pre-Norm 1D Transformer block with GELU FFN."""

    def __init__(self, d_model: int, n_heads: int, ffn_mult: int = 3, dropout: float = 0.05) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        hidden = d_model * ffn_mult
        self.ffn = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x


class ChromaFMPeakNet(nn.Module):
    """Compact ~1.1M-param Self-Supervised EIC Encoder + Non-Gaussian Peak Detector."""

    def __init__(self, cfg: ChromaFMPeakConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or ChromaFMPeakConfig()
        d = self.cfg.d_model

        self.stem = _MultiScaleConvStem(self.cfg.in_channels, d)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, d))
        nn.init.normal_(self.mask_token, std=0.02)
        self.pos_emb = nn.Parameter(torch.zeros(1, self.cfg.window_len, d))
        nn.init.normal_(self.pos_emb, std=0.02)

        # Parameter-free continuous metrology FiLM (always active)
        self.met_film = nn.Sequential(
            nn.Linear(self.cfg.metrology_dim, d),
            nn.GELU(),
            nn.Linear(d, 2 * d),
        )
        # Optional categorical modality FiLM with 50% training dropout (0 = unknown works seamlessly!)
        if self.cfg.use_optional_modality:
            self.an_emb = nn.Embedding(self.cfg.n_analyzers, 16)
            self.ch_emb = nn.Embedding(self.cfg.n_chroms, 16)
            self.po_emb = nn.Embedding(self.cfg.n_polarities, 8)
            self.mod_proj = nn.Sequential(
                nn.Linear(40, d),
                nn.GELU(),
                nn.Linear(d, d),
            )
        else:
            self.an_emb = None
            self.ch_emb = None
            self.po_emb = None
            self.mod_proj = None

        self.blocks = nn.ModuleList(
            [
                _TransformerBlock1D(d, self.cfg.n_heads, self.cfg.ffn_mult, self.cfg.dropout)
                for _ in range(self.cfg.n_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d)

        # Attention pooling for global window representation & quality score
        self.pool_gate = nn.Linear(d, 1)
        self.embed_proj = nn.Linear(d, self.cfg.peak_embed_dim)

        # Stage 1 SSL head: reconstruct all 7 physics channels per frame
        self.ssl_recon_head = nn.Sequential(
            nn.Linear(d, d),
            nn.GELU(),
            nn.Linear(d, self.cfg.in_channels),
        )

        # Stage 2 fine-tuning heads: dense non-Gaussian mask, co-eluting apex heatmap, peak quality
        self.mask_head = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))
        self.apex_head = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))
        self.quality_head = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))

    def forward(
        self,
        channels: torch.Tensor,
        metrology: torch.Tensor,
        *,
        span_mask: torch.Tensor | None = None,
        analyzer_id: torch.Tensor | None = None,
        chrom_id: torch.Tensor | None = None,
        polarity_id: torch.Tensor | None = None,
    ) -> PeakNetOutput:
        """Forward pass on `(B, 7, L)` EIC windows + `(B, 5)` metrology scalars.

        Args:
            channels: `(B, 7, L)` dimensionless EIC channels.
            metrology: `(B, 5)` self-measured metrology scalars.
            span_mask: Optional `(B, L)` boolean mask (True = masked positions replaced by mask_token).
            analyzer_id / chrom_id / polarity_id: Optional `(B,)` int64 IDs (0 = unknown).
        """
        b, _, l_win = channels.shape
        x_in = channels
        if span_mask is not None:
            # Zero out masked input frames BEFORE conv stem so masked values never leak through k=7/15 kernels!
            x_in = channels.masked_fill(span_mask.unsqueeze(1), 0.0)

        h = self.stem(x_in)  # (B, L, D)
        if span_mask is not None:
            h = torch.where(span_mask.unsqueeze(-1), self.mask_token.expand(b, l_win, -1), h)

        # FiLM modulation from continuous self-measured metrology
        film = self.met_film(metrology)  # (B, 2D)
        scale, shift = film.chunk(2, dim=-1)
        h = h * (1.0 + 0.25 * torch.tanh(scale).unsqueeze(1)) + shift.unsqueeze(1)

        # Optional categorical metadata conditioning with 50% training dropout -> never required at inference
        if self.mod_proj is not None and self.an_emb is not None and self.ch_emb is not None and self.po_emb is not None:
            dev = channels.device
            an = analyzer_id if analyzer_id is not None else torch.zeros(b, dtype=torch.long, device=dev)
            ch = chrom_id if chrom_id is not None else torch.zeros(b, dtype=torch.long, device=dev)
            po = polarity_id if polarity_id is not None else torch.zeros(b, dtype=torch.long, device=dev)
            if self.training and self.cfg.modality_dropout > 0.0:
                drop_m = torch.rand(b, device=dev) < self.cfg.modality_dropout
                an = an.masked_fill(drop_m, 0)
                ch = ch.masked_fill(drop_m, 0)
                po = po.masked_fill(drop_m, 0)
            m_cat = torch.cat([self.an_emb(an), self.ch_emb(ch), self.po_emb(po)], dim=-1)
            h = h + 0.25 * self.mod_proj(m_cat).unsqueeze(1)

        if l_win == self.pos_emb.shape[1]:
            h = h + self.pos_emb
        else:
            pos = F.interpolate(self.pos_emb.transpose(1, 2), size=l_win, mode="linear", align_corners=False).transpose(1, 2)
            h = h + pos

        for blk in self.blocks:
            h = blk(h)
        h = self.final_norm(h)  # (B, L, D)

        attn_w = F.softmax(self.pool_gate(h).squeeze(-1), dim=-1)  # (B, L)
        global_repr = torch.einsum("bl,bld->bd", attn_w, h)
        peak_embed = F.normalize(self.embed_proj(global_repr), dim=-1)

        ssl_recon = self.ssl_recon_head(h).transpose(1, 2)  # (B, C, L)
        peak_mask_logits = self.mask_head(h).squeeze(-1)  # (B, L)
        apex_logits = self.apex_head(h).squeeze(-1)  # (B, L)
        quality_logit = self.quality_head(global_repr).squeeze(-1)  # (B,)

        return PeakNetOutput(
            frame_repr=h,
            global_repr=global_repr,
            peak_embed=peak_embed,
            ssl_recon=ssl_recon,
            peak_mask_logits=peak_mask_logits,
            apex_logits=apex_logits,
            quality_logit=quality_logit,
        )


def sample_contiguous_span_mask(
    batch_size: int,
    window_len: int,
    *,
    mask_ratio: float = 0.40,
    min_span: int = 4,
    max_span: int = 12,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Vectorized `(B, L)` boolean contiguous-span masks covering ~`mask_ratio` of each EIC window."""
    dev = torch.device(device)
    mean_span = 0.5 * float(min_span + max_span)
    # Expected union coverage of n_spans random spans of mean length s in L is 1 - (1 - s/L)^n_spans.
    p_one = min(0.95, max(1e-3, mean_span / float(max(window_len, 1))))
    n_spans = max(1, int(round(np.log(max(1.0 - float(mask_ratio), 0.05)) / np.log(1.0 - p_one))))

    lens = torch.randint(min_span, max_span + 1, (batch_size, n_spans), device=dev)
    max_start = max(1, window_len - min_span + 1)
    starts = torch.randint(0, max_start, (batch_size, n_spans), device=dev)
    ends = (starts + lens).clamp(max=window_len)
    pos = torch.arange(window_len, device=dev).view(1, 1, window_len)
    mask = ((pos >= starts.unsqueeze(-1)) & (pos < ends.unsqueeze(-1))).any(dim=1)
    return mask


def peak_ssl_loss(
    model: ChromaFMPeakNet,
    half_a: torch.Tensor,
    half_b: torch.Tensor,
    metrology: torch.Tensor,
    *,
    mask_ratio: float = 0.40,
    analyzer_id: torch.Tensor | None = None,
    chrom_id: torch.Tensor | None = None,
    polarity_id: torch.Tensor | None = None,
    return_tensors: bool = False,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Stage 1 SSL loss: Masked Cross-Half Noise2Noise EIC Reconstruction + View Consistency.

    Given two disjoint run halves `(half_a, half_b)` of the same cohort EIC track:
      - Mask 40% contiguous spans in `half_a` and reconstruct the CLEAN unmasked `half_b`
        (and symmetrically `half_b -> half_a`!).
      - Real chromatographic peaks appear identically in both halves; random spikes/noise do not ->
        the optimal predictor mathematically learns non-Gaussian Wiener peak denoising & morphology
        with ZERO manual labels!
    """
    b, _, l_win = half_a.shape
    mask_ab = sample_contiguous_span_mask(2 * b, l_win, mask_ratio=mask_ratio, device=half_a.device)
    mask_a, mask_b = mask_ab[:b], mask_ab[b:]

    # Single fused 2*B forward pass (halves kernel-launch overhead and doubles Tensor Core occupancy)
    x_ab = torch.cat([half_a, half_b], dim=0)
    m_ab = torch.cat([metrology, metrology], dim=0)
    an_ab = torch.cat([analyzer_id, analyzer_id], dim=0) if analyzer_id is not None else None
    ch_ab = torch.cat([chrom_id, chrom_id], dim=0) if chrom_id is not None else None
    po_ab = torch.cat([polarity_id, polarity_id], dim=0) if polarity_id is not None else None
    out_ab = model(
        x_ab,
        m_ab,
        span_mask=mask_ab,
        analyzer_id=an_ab,
        chrom_id=ch_ab,
        polarity_id=po_ab,
    )
    recon_a, recon_b = out_ab.ssl_recon[:b], out_ab.ssl_recon[b:]
    emb_a, emb_b = out_ab.peak_embed[:b], out_ab.peak_embed[b:]

    # Up-weight active peak frames (ch1 = P90 shape, ch3 = detection fraction) so model can't cheat with zeros
    def _weighted_recon(pred: torch.Tensor, target: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        active_w = 1.0 + 4.0 * torch.maximum(target[:, 1, :], target[:, 3, :]).clamp(0.0, 1.0)  # (B, L)
        err = F.smooth_l1_loss(pred, target, reduction="none", beta=0.15).mean(dim=1)  # (B, L)
        # 75% weight on masked spans (inpainting peak apexes/tails/Δppm) + 25% on unmasked cross-half denoising
        w_masked = m.float() * active_w
        w_unmasked = (~m).float() * active_w
        l_m = (err * w_masked).sum() / w_masked.sum().clamp_min(1.0)
        l_u = (err * w_unmasked).sum() / w_unmasked.sum().clamp_min(1.0)
        return 0.75 * l_m + 0.25 * l_u

    loss_n2n = 0.5 * (_weighted_recon(recon_a, half_b, mask_a) + _weighted_recon(recon_b, half_a, mask_b))

    # Cross-half global embedding invariance + VICReg-style variance floor against collapse
    loss_inv = (1.0 - (emb_a * emb_b.detach()).sum(dim=-1)).mean() * 0.5 + (
        1.0 - (emb_b * emb_a.detach()).sum(dim=-1)
    ).mean() * 0.5
    std_a = torch.sqrt(emb_a.float().var(dim=0, unbiased=False) + 1e-4)
    target_std = 1.0 / (float(emb_a.shape[-1]) ** 0.5)
    loss_var = F.relu(0.8 * target_std - std_a).mean()

    total = loss_n2n + 0.20 * loss_inv + 0.50 * loss_var
    if return_tensors:
        stats: dict[str, Any] = {
            "ssl_tot": total.detach(),
            "ssl_n2n": loss_n2n.detach(),
            "ssl_inv": loss_inv.detach(),
            "ssl_var": loss_var.detach(),
        }
    else:
        stats = {
            "ssl_tot": float(total.item()),
            "ssl_n2n": float(loss_n2n.item()),
            "ssl_inv": float(loss_inv.item()),
            "ssl_var": float(loss_var.item()),
        }
    return total, stats


def peak_finetune_loss(
    out: PeakNetOutput,
    peak_mask: torch.Tensor,
    apex_heatmap: torch.Tensor,
    is_real_peak: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Stage 2 supervised fine-tuning loss for non-Gaussian segmentation, apex detection & quality."""
    # 1. Dense non-Gaussian peak boundary segmentation: BCE + Soft Dice
    l_mask_bce = F.binary_cross_entropy_with_logits(out.peak_mask_logits, peak_mask)
    p_mask = torch.sigmoid(out.peak_mask_logits)
    inter = (p_mask * peak_mask).sum(dim=-1)
    denom = p_mask.sum(dim=-1) + peak_mask.sum(dim=-1) + 1e-4
    # Compute Dice cleanly over all samples (on negatives both are ~0 -> 1 - (0+1e-4)/(0+1e-4) = 0)
    l_mask_dice = (1.0 - (2.0 * inter + 1e-4) / (denom + 1e-4)).mean()
    l_mask = l_mask_bce + 0.5 * l_mask_dice

    # 2. Multi-peak co-eluting apex heatmap (up-weighted positive apex regions so sharp peaks aren't drowned out)
    apex_w = 1.0 + 8.0 * apex_heatmap
    l_apex = (F.binary_cross_entropy_with_logits(out.apex_logits, apex_heatmap, reduction="none") * apex_w).mean()

    # 3. Window-level real peak vs noise/bleed/spike classification (replaces hand-crafted DQS)
    l_qual = F.binary_cross_entropy_with_logits(out.quality_logit, is_real_peak)

    total = 1.0 * l_mask + 1.5 * l_apex + 0.8 * l_qual
    stats = {
        "ft_tot": float(total.item()),
        "ft_mask": float(l_mask.item()),
        "ft_apex": float(l_apex.item()),
        "ft_qual": float(l_qual.item()),
    }
    return total, stats


@_numba_njit(nogil=True, cache=True)
def _compute_window_bg_numba(x_raw: np.ndarray, active: np.ndarray) -> np.ndarray:
    """Compute per-run window background (P25 over inactive bins or P10 overall) using nonzero-only sort."""
    n_runs, l_win = x_raw.shape
    bg_idx = np.empty(l_win, dtype=np.int64)
    n_bg = 0
    for j in range(l_win):
        if not active[j]:
            bg_idx[n_bg] = j
            n_bg += 1

    use_bg = n_bg >= 4
    m = n_bg if use_bg else l_win
    q = 0.25 if use_bg else 0.10
    pos = q * (m - 1)
    p_lo = int(pos)
    p_hi = min(p_lo + 1, m - 1)
    p_frac = pos - p_lo

    win_bg = np.zeros(n_runs, dtype=np.float64)
    buf = np.empty(m, dtype=np.float64)
    for i in range(n_runs):
        nz = 0
        if use_bg:
            for k in range(n_bg):
                v = float(x_raw[i, bg_idx[k]])
                if np.isfinite(v) and v > 0.0:
                    buf[nz] = v
                    nz += 1
        else:
            for j in range(l_win):
                v = float(x_raw[i, j])
                if np.isfinite(v) and v > 0.0:
                    buf[nz] = v
                    nz += 1
        if nz == 0:
            continue
        n_zeros = m - nz
        if p_hi < n_zeros:
            continue
        sub = buf[:nz]
        sub.sort()
        v_lo = 0.0 if p_lo < n_zeros else sub[p_lo - n_zeros]
        v_hi = sub[p_hi - n_zeros]
        win_bg[i] = v_lo + p_frac * (v_hi - v_lo)
    return win_bg


@_numba_njit(nogil=True, cache=True)
def _integrate_peak_slice_numba(
    x_raw: np.ndarray,
    s_i: int,
    e_i: int,
    win_bg: np.ndarray,
    rt_sub: np.ndarray,
    noise_floor_val: float,
    min_snr: float,
    min_runs_present: int,
) -> tuple[bool, float, float, np.ndarray, np.ndarray]:
    """GIL-free baseline-capped physics gate, trapezoidal integration, and P90 profile extraction."""
    n_runs = x_raw.shape[0]
    w_len = e_i - s_i + 1
    run_max = np.zeros(n_runs, dtype=np.float64)
    bg_caps = np.zeros(n_runs, dtype=np.float64)

    # Pass 1: per-run apex & capped baseline (<= 10% of run apex)
    for i in range(n_runs):
        rmax = 0.0
        for k in range(w_len):
            v = float(x_raw[i, s_i + k])
            if np.isfinite(v) and v > rmax:
                rmax = v
        bc = win_bg[i]
        cap = 0.10 * rmax
        if bc > cap:
            bc = cap
        bg_caps[i] = bc
        corr_max = rmax - bc
        run_max[i] = corr_max if corr_max > 0.0 else 0.0

    # Exact P90 of run_max using nonzero-only sort
    buf = np.empty(n_runs, dtype=np.float64)
    nz = 0
    for i in range(n_runs):
        v = run_max[i]
        if v > 0.0:
            buf[nz] = v
            nz += 1
    if n_runs == 1:
        p90_h = run_max[0]
    elif nz == 0:
        p90_h = 0.0
    else:
        sub = buf[:nz]
        sub.sort()
        n_zeros = n_runs - nz
        pos = 0.9 * (n_runs - 1)
        p_lo = int(pos)
        p_hi = min(p_lo + 1, n_runs - 1)
        p_frac = pos - p_lo
        v_lo = 0.0 if p_lo < n_zeros else sub[p_lo - n_zeros]
        v_hi = 0.0 if p_hi < n_zeros else sub[p_hi - n_zeros]
        p90_h = v_lo + p_frac * (v_hi - v_lo)

    if noise_floor_val > 0.0:
        thr2 = 2.0 * noise_floor_val
        n_pres = 0
        for i in range(n_runs):
            if run_max[i] >= thr2:
                n_pres += 1
        if p90_h < min_snr * noise_floor_val or n_pres < min_runs_present:
            return False, 0.0, 0.0, np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)
        snr_val = p90_h / noise_floor_val
        pres_frac = float(n_pres) / float(max(n_runs, 1))
    else:
        snr_val = p90_h
        pres_frac = float(nz) / float(max(n_runs, 1))

    # Pass 2: exact trapezoidal area integration in float64 -> float32
    areas = np.zeros(n_runs, dtype=np.float32)
    for i in range(n_runs):
        if run_max[i] <= 0.0:
            continue
        bc = bg_caps[i]
        v0 = float(x_raw[i, s_i])
        prev = (v0 - bc) if (np.isfinite(v0) and v0 > bc) else 0.0
        acc = 0.0
        for k in range(1, w_len):
            vk = float(x_raw[i, s_i + k])
            cur = (vk - bc) if (np.isfinite(vk) and vk > bc) else 0.0
            acc += 0.5 * (prev + cur) * (rt_sub[k] - rt_sub[k - 1])
            prev = cur
        areas[i] = np.float32(acc)

    # Pass 3: exact P90 normalized consensus profile across runs
    prof_sub = np.zeros(w_len, dtype=np.float64)
    p_mx = 0.0
    pos = 0.9 * (n_runs - 1) if n_runs >= 2 else 0.0
    p_lo = int(pos)
    p_hi = min(p_lo + 1, n_runs - 1)
    p_frac = pos - p_lo
    for k in range(w_len):
        if n_runs == 1:
            vk = float(x_raw[0, s_i + k])
            val = (vk - bg_caps[0]) if (np.isfinite(vk) and vk > bg_caps[0]) else 0.0
        else:
            knz = 0
            for i in range(n_runs):
                if run_max[i] <= 0.0:
                    continue
                vk = float(x_raw[i, s_i + k])
                c = vk - bg_caps[i]
                if np.isfinite(c) and c > 0.0:
                    buf[knz] = c
                    knz += 1
            if knz == 0:
                val = 0.0
            else:
                n_zeros = n_runs - knz
                if p_hi < n_zeros:
                    val = 0.0
                else:
                    sub = buf[:knz]
                    sub.sort()
                    v_lo = 0.0 if p_lo < n_zeros else sub[p_lo - n_zeros]
                    v_hi = sub[p_hi - n_zeros]
                    val = v_lo + p_frac * (v_hi - v_lo)
        prof_sub[k] = val
        if val > p_mx:
            p_mx = val

    prof_norm = np.zeros(w_len, dtype=np.float32)
    if p_mx > 0.0:
        inv_mx = 1.0 / p_mx
        for k in range(w_len):
            prof_norm[k] = np.float32(prof_sub[k] * inv_mx)
    return True, snr_val, pres_frac, areas, prof_norm


def decode_and_integrate_peaks(
    peak_prob: np.ndarray,
    apex_prob: np.ndarray,
    quality_score: float,
    raw_intensities: np.ndarray,
    rt_grid_sec: np.ndarray,
    *,
    quality_thresh: float = 0.50,
    mask_thresh: float = 0.45,
    apex_thresh: float = 0.35,
    min_apex_sep_bins: int = 5,
    min_width_bins: int = 3,
    noise_floor: float | None = None,
    min_snr: float = 3.0,
    min_runs_present: int = 1,
    precomputed_p90: np.ndarray | None = None,
) -> list[DecodedPeak]:
    """Decode dense ChromaFM-Peak probabilities into non-Gaussian consensus peaks & exact physics areas.

    NEVER hallucinates peak intensities: expands outer predicted mask edges down to the true
    chromatographic foot (2% of consensus apex or local valley, never crossing co-eluting split cuts),
    subtracts a capped low-variance local baseline (`<= 10%` of run apex), applies a per-peak physics
    SNR/presence gate, and integrates exact consensus areas via trapezoidal rule across all runs.
    """
    if float(quality_score) < quality_thresh:
        return []

    l_win = peak_prob.size
    active = peak_prob >= mask_thresh
    if int(np.sum(active)) < min_width_bins:
        return []

    # Find contiguous active chromatographic regions
    regions: list[tuple[int, int]] = []
    in_reg = False
    st = 0
    for i in range(l_win):
        if active[i] and not in_reg:
            st = i
            in_reg = True
        elif not active[i] and in_reg:
            if i - st >= min_width_bins:
                regions.append((st, i - 1))
            in_reg = False
    if in_reg and (l_win - st >= min_width_bins):
        regions.append((st, l_win - 1))

    if not regions:
        return []

    n_runs = raw_intensities.shape[0]
    if _HAS_NUMBA:
        x_f32 = np.ascontiguousarray(raw_intensities, dtype=np.float32)
        if precomputed_p90 is not None and precomputed_p90.size == l_win:
            consensus_eic = precomputed_p90
        else:
            x_clean = np.maximum(np.nan_to_num(x_f32, nan=0.0, posinf=0.0, neginf=0.0), 0.0)
            consensus_eic = np.percentile(x_clean, 90, axis=0) if n_runs >= 2 else x_clean[0]
        win_bg = _compute_window_bg_numba(x_f32, active)
    else:
        x_raw = np.maximum(np.nan_to_num(raw_intensities, nan=0.0, posinf=0.0, neginf=0.0), 0.0).astype(np.float64)
        if precomputed_p90 is not None and precomputed_p90.size == l_win:
            consensus_eic = precomputed_p90
        else:
            consensus_eic = np.percentile(x_raw, 90, axis=0) if n_runs >= 2 else x_raw[0]
        bg_mask = ~active
        if int(np.sum(bg_mask)) >= 4:
            win_bg = np.percentile(x_raw[:, bg_mask], 25, axis=1)
        else:
            win_bg = np.percentile(x_raw, 10, axis=1)

    decoded: list[DecodedPeak] = []
    nf_val = float(noise_floor) if (noise_floor is not None and noise_floor > 0.0) else -1.0
    min_pres_i = max(1, int(min_runs_present))

    for reg_st, reg_en in regions:
        # Detect local maxima in apex_prob inside this active region (greedy NMS by confidence)
        cand_apexes: list[tuple[float, int]] = []
        for idx in range(reg_st, reg_en + 1):
            val = float(apex_prob[idx])
            if val < apex_thresh:
                continue
            lo = max(reg_st, idx - 1)
            hi = min(reg_en, idx + 1)
            if val >= float(np.max(apex_prob[lo : hi + 1])):
                cand_apexes.append((val, idx))
        cand_apexes.sort(reverse=True)
        picked_apexes: list[tuple[int, float]] = []
        for val, idx in cand_apexes:
            if all(abs(idx - prev_idx) >= min_apex_sep_bins for prev_idx, _ in picked_apexes):
                picked_apexes.append((idx, val))
        if not picked_apexes:
            # Fallback: single broad/overloaded peak whose apex_prob was slightly below threshold
            best_i = reg_st + int(np.argmax(apex_prob[reg_st : reg_en + 1]))
            if float(apex_prob[best_i]) >= 0.20:
                picked_apexes.append((best_i, float(apex_prob[best_i])))
            else:
                continue
        picked_apexes.sort(key=lambda t: t[0])

        # Split co-eluting multi-apex regions cleanly at the valley (minimum of consensus EIC * peak_prob)
        split_bounds: list[tuple[int, int, int, float, bool, bool]] = []
        cur_st = reg_st
        n_ap = len(picked_apexes)
        for k_i, (ap_i, ap_conf) in enumerate(picked_apexes):
            left_free = k_i == 0
            right_free = k_i == n_ap - 1
            if k_i + 1 < n_ap:
                nxt_ap = picked_apexes[k_i + 1][0]
                if nxt_ap > ap_i + 1:
                    valley_slice = consensus_eic[ap_i + 1 : nxt_ap] * np.maximum(peak_prob[ap_i + 1 : nxt_ap], 0.05)
                    cut = ap_i + 1 + int(np.argmin(valley_slice))
                else:
                    cut = ap_i
                split_bounds.append((cur_st, ap_i, cut, ap_conf, left_free, False))
                cur_st = cut
            else:
                split_bounds.append((cur_st, ap_i, reg_en, ap_conf, left_free, right_free))

        for s_i, ap_i, e_i, ap_conf, left_free, right_free in split_bounds:
            # Gently descend outer (non-valley) boundaries down to the true 2% chromatographic foot
            # so tight sigmoid mask edges never clip tails under minor run-to-run RT jitter.
            c_peak_max = float(np.max(consensus_eic[s_i : e_i + 1]))
            foot_thr = 0.02 * c_peak_max
            if left_free and c_peak_max > 0.0:
                steps_l = 0
                while s_i > 0 and steps_l < 6 and consensus_eic[s_i] > foot_thr:
                    if consensus_eic[s_i - 1] > consensus_eic[s_i] * 1.05:
                        break
                    s_i -= 1
                    steps_l += 1
            if right_free and c_peak_max > 0.0:
                steps_r = 0
                while e_i < l_win - 1 and steps_r < 6 and consensus_eic[e_i] > foot_thr:
                    if consensus_eic[e_i + 1] > consensus_eic[e_i] * 1.05:
                        break
                    e_i += 1
                    steps_r += 1

            if e_i - s_i + 1 < 2:
                continue

            rt_sub = rt_grid_sec[s_i : e_i + 1]
            if _HAS_NUMBA:
                ok, snr_val, pres_frac, areas, prof_norm = _integrate_peak_slice_numba(
                    x_f32,
                    int(s_i),
                    int(e_i),
                    win_bg,
                    rt_sub,
                    nf_val,
                    float(min_snr),
                    min_pres_i,
                )
                if not ok:
                    continue
            else:
                sl_raw = x_raw[:, s_i : e_i + 1]
                raw_max = np.max(sl_raw, axis=1)
                bg_cap = np.minimum(win_bg, 0.10 * raw_max)[:, None]
                sl_corr = np.maximum(sl_raw - bg_cap, 0.0)
                run_max = np.max(sl_corr, axis=1)

                p90_h = float(np.percentile(run_max, 90)) if n_runs >= 2 else float(run_max[0])
                if noise_floor is not None and noise_floor > 0.0:
                    n_pres = int(np.sum(run_max >= 2.0 * noise_floor))
                    if p90_h < min_snr * noise_floor or n_pres < min_pres_i:
                        continue
                    snr_val = float(p90_h / noise_floor)
                    pres_frac = float(n_pres / max(n_runs, 1))
                else:
                    snr_val = float(p90_h)
                    pres_frac = float(np.mean(run_max > 0.0))

                _trapz = getattr(np, "trapezoid", getattr(np, "trapz", None))
                areas = _trapz(sl_corr, rt_sub, axis=1).astype(np.float32)
                prof_sub = np.percentile(sl_corr, 90, axis=0) if n_runs >= 2 else sl_corr[0]
                p_mx = float(np.max(prof_sub))
                prof_norm = (prof_sub / p_mx).astype(np.float32) if p_mx > 0.0 else np.zeros_like(prof_sub, dtype=np.float32)

            decoded.append(
                DecodedPeak(
                    start_idx=int(s_i),
                    apex_idx=int(ap_i),
                    end_idx=int(e_i),
                    apex_rt_sec=float(rt_grid_sec[ap_i]),
                    start_rt_sec=float(rt_grid_sec[s_i]),
                    end_rt_sec=float(rt_grid_sec[e_i]),
                    quality_score=float(quality_score),
                    apex_confidence=float(ap_conf),
                    areas=areas,
                    snr=float(snr_val),
                    presence_frac=float(pres_frac),
                    consensus_profile=prof_norm,
                    profile_rt_sec=rt_sub.astype(np.float64, copy=True),
                )
            )
    return decoded


@dataclass
class ExtractedPeakRecord:
    """One deduplicated cohort feature extracted by ChromaFM-Peak from a full MassGrid track."""

    track_id: int
    mz: float
    apex_rt_sec: float
    start_rt_sec: float
    end_rt_sec: float
    quality_score: float
    apex_confidence: float
    sample_areas: np.ndarray  # (N_runs,) float32
    snr: float = 0.0
    presence_frac: float = 1.0
    mz_stability: float = 1.0
    peak_embed: np.ndarray | None = None  # (peak_embed_dim,) float32 from ChromaFMPeakNet
    consensus_profile: np.ndarray | None = None  # (L_peak,) float32
    profile_rt_sec: np.ndarray | None = None  # (L_peak,) float64
    feature_id: str = ""


@torch.no_grad()
def extract_peaks_from_cohort_tensors(
    model: ChromaFMPeakNet,
    tensors: list,
    metrology,
    *,
    device: torch.device,
    batch_size: int = 512,
    max_windows_per_track: int = 0,
    quality_thresh: float = 0.50,
    mask_thresh: float = 0.45,
    apex_thresh: float = 0.35,
    min_snr: float = 3.0,
    analyzer_id: int = 0,
    chrom_id: int = 0,
    polarity_id: int = 0,
    track_chunk_size: int = 512,
    num_threads: int = 1,
    executor: Any | None = None,
) -> list[ExtractedPeakRecord]:
    """Run compute-once full-RT sliding ChromaFM-Peak inference across an entire cohort's MassGrid tracks.

    Computes the 7-channel track profile ONCE per track, slices 50%-overlapping windows covering
    100% of active RT stretches (no window cap -> full recall even on fast 1.5s FWHM gradients!),
    runs batched GPU inference, integrates exact raw areas inside predicted non-Gaussian boundaries
    in parallel across threads (GIL-free Numba), and deduplicates overlapping windows prioritizing
    interior-centered peaks.
    """
    from concurrent.futures import ThreadPoolExecutor

    from chromafm.peak_ssl.features import EIC_WINDOW_LEN, build_track_sliding_pack

    model.eval()
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    dedup_tol = 0.6 * float(max(metrology.median_fwhm_sec, 0.5))
    noise_val = float(max(metrology.noise_floor_mad, 1.0))
    half_l = 0.5 * float(EIC_WINDOW_LEN)
    results: list[ExtractedPeakRecord] = []
    n_thr = max(1, int(num_threads))
    own_pool = executor is None and n_thr > 1
    pool = ThreadPoolExecutor(max_workers=n_thr) if own_pool else executor

    try:
      for c_start in range(0, len(tensors), max(1, int(track_chunk_size))):
        chunk_tensors = tensors[c_start : c_start + max(1, int(track_chunk_size))]
        packs = []
        pack_win_slices: list[tuple[int, int]] = []  # (global_start, global_end) per pack
        ch_parts: list[np.ndarray] = []
        mv_parts: list[np.ndarray] = []

        if pool is not None and len(chunk_tensors) >= 8:
            # Warm up Numba JIT on first track before multithreaded dispatch
            first_pk = build_track_sliding_pack(chunk_tensors[0], metrology)
            raw_packs = [first_pk] + list(pool.map(lambda t: build_track_sliding_pack(t, metrology), chunk_tensors[1:]))
        else:
            raw_packs = [build_track_sliding_pack(t, metrology) for t in chunk_tensors]

        g_off = 0
        for pk in raw_packs:
            if pk is None:
                continue
            n_w = pk.window_channels.shape[0]
            if max_windows_per_track > 0 and n_w > max_windows_per_track:
                n_w = max_windows_per_track
                pk.window_starts = pk.window_starts[:n_w]
                pk.window_channels = pk.window_channels[:n_w]
            packs.append(pk)
            pack_win_slices.append((g_off, g_off + n_w))
            g_off += n_w
            ch_parts.append(pk.window_channels)
            mv_parts.append(np.repeat(pk.metrology_vec[None, :], n_w, axis=0))

        if not ch_parts:
            continue

        ch_arr = np.concatenate(ch_parts, axis=0)
        mv_arr = np.concatenate(mv_parts, axis=0)
        n_tot = ch_arr.shape[0]

        pm_parts, pa_parts, pq_parts, pe_parts = [], [], [], []
        for s in range(0, n_tot, batch_size):
            ch_t = torch.from_numpy(ch_arr[s : s + batch_size]).to(device, non_blocking=True)
            mv_t = torch.from_numpy(mv_arr[s : s + batch_size]).to(device, non_blocking=True)
            bs = ch_t.shape[0]
            an_t = torch.full((bs,), int(analyzer_id), dtype=torch.long, device=device)
            ch_id_t = torch.full((bs,), int(chrom_id), dtype=torch.long, device=device)
            po_t = torch.full((bs,), int(polarity_id), dtype=torch.long, device=device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                out = model(ch_t, mv_t, analyzer_id=an_t, chrom_id=ch_id_t, polarity_id=po_t)
            pm_parts.append(torch.sigmoid(out.peak_mask_logits).float().cpu().numpy())
            pa_parts.append(torch.sigmoid(out.apex_logits).float().cpu().numpy())
            pq_parts.append(torch.sigmoid(out.quality_logit).float().cpu().numpy())
            pe_parts.append(out.peak_embed.float().cpu().numpy())

        pm_all = np.concatenate(pm_parts, axis=0)
        pa_all = np.concatenate(pa_parts, axis=0)
        pq_all = np.concatenate(pq_parts, axis=0)
        pe_all = np.concatenate(pe_parts, axis=0)

        def _decode_one_pack(p_idx: int) -> list[ExtractedPeakRecord]:
            pk = packs[p_idx]
            g_lo, g_hi = pack_win_slices[p_idx]
            n_runs_pk = pk.raw_intensities.shape[0]
            min_pres = max(2, int(np.ceil(0.10 * n_runs_pk))) if n_runs_pk >= 4 else 1
            p90_full = pk.p90_full
            cands: list[tuple[float, ExtractedPeakRecord]] = []
            for w_i, g_i in enumerate(range(g_lo, g_hi)):
                q_val = float(pq_all[g_i])
                if q_val < quality_thresh:
                    continue
                st_u = pk.window_starts[w_i]
                en_u = st_u + EIC_WINDOW_LEN
                decoded = decode_and_integrate_peaks(
                    pm_all[g_i],
                    pa_all[g_i],
                    q_val,
                    pk.raw_intensities[:, st_u:en_u],
                    pk.rt_grid_sec[st_u:en_u],
                    quality_thresh=quality_thresh,
                    mask_thresh=mask_thresh,
                    apex_thresh=apex_thresh,
                    noise_floor=noise_val,
                    min_snr=min_snr,
                    min_runs_present=min_pres,
                    precomputed_p90=p90_full[st_u:en_u] if p90_full is not None else None,
                )
                if not decoded:
                    continue
                win_ch = pk.window_channels[w_i]
                for dp in decoded:
                    center_weight = 1.0 - 0.5 * abs(float(dp.apex_idx) - half_l) / max(half_l, 1.0)
                    rank_score = dp.quality_score * dp.apex_confidence * center_weight
                    dmz_err = float(np.mean(np.abs(win_ch[5, dp.start_idx : dp.end_idx + 1])))
                    dmz_mad = float(np.mean(win_ch[6, dp.start_idx : dp.end_idx + 1]))
                    mz_stab = float(np.clip(1.0 - 0.5 * (dmz_err + dmz_mad), 0.0, 1.0))
                    cands.append(
                        (
                            rank_score,
                            ExtractedPeakRecord(
                                track_id=pk.track_id,
                                mz=pk.consensus_mz,
                                apex_rt_sec=dp.apex_rt_sec,
                                start_rt_sec=dp.start_rt_sec,
                                end_rt_sec=dp.end_rt_sec,
                                quality_score=dp.quality_score,
                                apex_confidence=dp.apex_confidence,
                                sample_areas=dp.areas,
                                snr=dp.snr,
                                presence_frac=dp.presence_frac,
                                mz_stability=mz_stab,
                                peak_embed=pe_all[g_i].copy(),
                                consensus_profile=dp.consensus_profile,
                                profile_rt_sec=dp.profile_rt_sec,
                            ),
                        )
                    )
            if not cands:
                return []
            cands.sort(key=lambda t: t[0], reverse=True)
            kept: list[ExtractedPeakRecord] = []
            for _, rec in cands:
                w_rec = max(rec.end_rt_sec - rec.start_rt_sec, 1e-6)
                is_dup = False
                for prev in kept:
                    if abs(rec.apex_rt_sec - prev.apex_rt_sec) <= dedup_tol:
                        is_dup = True
                        break
                    ov = min(rec.end_rt_sec, prev.end_rt_sec) - max(rec.start_rt_sec, prev.start_rt_sec)
                    if ov > 0.0:
                        w_prev = max(prev.end_rt_sec - prev.start_rt_sec, 1e-6)
                        if (ov / min(w_rec, w_prev)) >= 0.45:
                            is_dup = True
                            break
                if not is_dup:
                    kept.append(rec)
            kept.sort(key=lambda r: r.apex_rt_sec)
            return kept

        pack_order = sorted(range(len(packs)), key=lambda i: packs[i].track_id)
        if pool is not None and len(pack_order) >= 8:
            # Ensure Numba JIT kernels are compiled before multithreaded dispatch
            first_res = _decode_one_pack(pack_order[0])
            results.extend(first_res)
            for track_kept in pool.map(_decode_one_pack, pack_order[1:]):
                results.extend(track_kept)
        else:
            for p_idx in pack_order:
                results.extend(_decode_one_pack(p_idx))
    finally:
        if own_pool and pool is not None:
            pool.shutdown(wait=True)
    for f_i, rec in enumerate(results):
        rec.feature_id = f"PF{f_i:06d}"
    return results
