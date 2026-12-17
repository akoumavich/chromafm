"""Cohort-MassGAT: Lightweight (~95k param) Residual Gated GAT on top of ChromaFM-Peak.

Combines ChromaFM's cohort-level SSL EIC encoder (`ChromaFM-Peak`) with MassGAT's collective
chemical-graph inference (Pinart et al., 2026) — upgraded to COHORT level:
  - Nodes = cohort consensus peaks (`peak_embed` from ChromaFM-Peak + 10 scalar cohort-physics
    features: log_mz, mz_stability, log_snr, quality_score, apex_conf, presence_frac,
    width_fwhm, log_mean_area, rel_rt, degree_norm).
  - Edges = co-eluting chemical links (isotopes, adducts, in-source losses, dimers) with 12-dim
    edge attributes INCLUDING cohort cross-sample abundance correlation (unavailable to single-file
    MassGAT!).
  - Architecture = pure-PyTorch (zero PyG dependency!) 2x Residual Gated GAT blocks with edge
    gating `g_e = sigmoid(MLP([h_u || h_v || e_uv]))` (Bresson & Laurent, 2017; MassGAT Eq. 1)
    and parallel node, edge, and component heads + semi-supervised masked loss + consistency loss
    (MassGAT Eq. 2).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from chromafm.extractor.grouping import (
    EDGE_ATTR_DIM,
    REL_ADDUCT,
    REL_DIMER,
    REL_ISOTOPE,
    REL_LOSS,
    CohortChemicalGraph,
    PseudospectrumGroup,
    annotate_pseudospectrum_graph,
    build_cohort_chemical_graph,
)
from chromafm.extractor.metrology import StudyMetrology

NODE_META_DIM = 10
PEAK_EMBED_DIM = 32
NODE_FEAT_DIM = PEAK_EMBED_DIM + NODE_META_DIM  # 42


@dataclass
class CohortMassGATConfig:
    """Hyperparameters for Cohort-MassGAT (~95k trainable parameters)."""

    node_in_dim: int = NODE_FEAT_DIM
    edge_in_dim: int = EDGE_ATTR_DIM
    d_hidden: int = 64
    d_edge: int = 32
    n_heads: int = 4
    n_blocks: int = 2
    layers_per_block: int = 2
    dropout: float = 0.05


@dataclass
class CohortGATOutput:
    """Outputs of CohortMassGATNet on a cohort chemical graph."""

    node_logits: torch.Tensor  # (N,) peak validity logits
    edge_logits: torch.Tensor  # (E,) true chemical link logits
    comp_logits: torch.Tensor  # (C,) component validity logits
    node_repr: torch.Tensor  # (N, d_hidden) refined node representations


class _GatedGATLayer(nn.Module):
    """Single pure-PyTorch multi-head GAT layer with learned edge gating (MassGAT Eq. 1)."""

    def __init__(self, d_hidden: int, d_edge: int, n_heads: int = 4, dropout: float = 0.05) -> None:
        super().__init__()
        if d_hidden % n_heads != 0:
            raise ValueError(f"d_hidden ({d_hidden}) must be divisible by n_heads ({n_heads})")
        self.d_hidden = d_hidden
        self.n_heads = n_heads
        self.d_head = d_hidden // n_heads

        self.q_proj = nn.Linear(d_hidden, d_hidden, bias=False)
        self.k_proj = nn.Linear(d_hidden, d_hidden, bias=False)
        self.v_proj = nn.Linear(d_hidden, d_hidden, bias=False)
        self.e_attn = nn.Linear(d_edge, n_heads, bias=False)
        self.e_val = nn.Linear(d_edge, d_hidden, bias=False)
        self.out_proj = nn.Linear(d_hidden, d_hidden)
        self.edge_gate = nn.Sequential(
            nn.Linear(2 * d_hidden + d_edge, d_hidden // 2),
            nn.GELU(),
            nn.Linear(d_hidden // 2, 1),
        )
        self.norm = nn.LayerNorm(d_hidden)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        h: torch.Tensor,  # (N, D)
        edge_index: torch.Tensor,  # (2, E_dir) directed (src, dst)
        edge_emb: torch.Tensor,  # (E_dir, d_edge)
    ) -> torch.Tensor:
        n_nodes = h.shape[0]
        if edge_index.numel() == 0:
            return h

        src = edge_index[0]
        dst = edge_index[1]
        h_src = h[src]
        h_dst = h[dst]

        # Learned edge gate g_e in [0, 1] prevents noisy nodes from corrupting clean components
        gate = torch.sigmoid(self.edge_gate(torch.cat([h_src, h_dst, edge_emb], dim=-1)))  # (E_dir, 1)

        q = self.q_proj(h_dst).view(-1, self.n_heads, self.d_head)
        k = self.k_proj(h_src).view(-1, self.n_heads, self.d_head)
        v = (self.v_proj(h_src) + self.e_val(edge_emb)).view(-1, self.n_heads, self.d_head)

        scores = (q * k).sum(dim=-1) / (float(self.d_head) ** 0.5) + self.e_attn(edge_emb)  # (E_dir, H)
        scores = F.leaky_relu(scores, negative_slope=0.2)

        # Numerically stable segment-softmax over incoming edges per destination node
        max_sc = torch.full((n_nodes, self.n_heads), -1e9, device=h.device, dtype=scores.dtype)
        max_sc.scatter_reduce_(0, dst[:, None].expand_as(scores), scores, reduce="amax", include_self=True)
        exp_sc = torch.exp((scores - max_sc[dst]).clamp(-20.0, 20.0))
        sum_exp = torch.zeros((n_nodes, self.n_heads), device=h.device, dtype=scores.dtype)
        sum_exp.index_add_(0, dst, exp_sc)
        attn = self.drop(exp_sc / sum_exp[dst].clamp_min(1e-8))  # (E_dir, H)

        msg = (v * attn.unsqueeze(-1)).reshape(-1, self.d_hidden) * gate  # (E_dir, D)
        agg = torch.zeros_like(h)
        agg.index_add_(0, dst, msg)
        return self.norm(h + self.drop(self.out_proj(agg)))


class CohortMassGATNet(nn.Module):
    """Lightweight (~95k param) Residual Gated GAT for collective peak validation & componentization.

    Handles both connected components (via gated message passing) and isolated singletons cleanly
    (singletons skip message passing and pass through the shared node encoder + residual FFN).
    """

    def __init__(self, cfg: CohortMassGATConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or CohortMassGATConfig()
        d = self.cfg.d_hidden
        de = self.cfg.d_edge

        self.node_enc = nn.Sequential(
            nn.Linear(self.cfg.node_in_dim, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
            nn.LayerNorm(d),
        )
        self.edge_enc = nn.Sequential(
            nn.Linear(self.cfg.edge_in_dim, de),
            nn.LayerNorm(de),
            nn.GELU(),
            nn.Linear(de, de),
        )

        self.gat_layers = nn.ModuleList(
            [
                _GatedGATLayer(d, de, n_heads=self.cfg.n_heads, dropout=self.cfg.dropout)
                for _ in range(self.cfg.n_blocks * self.cfg.layers_per_block)
            ]
        )
        self.node_ffn = nn.Sequential(
            nn.Linear(d, d * 2),
            nn.GELU(),
            nn.Dropout(self.cfg.dropout),
            nn.Linear(d * 2, d),
            nn.LayerNorm(d),
        )

        # Residual skip from initial ChromaFM-Peak node representation (preserves strong singleton signal!)
        self.shared_proj = nn.Sequential(
            nn.Linear(2 * d, d),
            nn.LayerNorm(d),
            nn.GELU(),
        )
        self.node_head = nn.Linear(d, 1)
        self.edge_head = nn.Sequential(
            nn.Linear(2 * d + de, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 1),
        )
        self.comp_head = nn.Sequential(
            nn.Linear(2 * d, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 1),
        )

    def forward(
        self,
        node_x: torch.Tensor,  # (N, node_in_dim)
        edge_u: torch.Tensor,  # (E,) int64 undirected lighter endpoints
        edge_v: torch.Tensor,  # (E,) int64 undirected heavier endpoints
        edge_attr: torch.Tensor,  # (E, edge_in_dim)
        comp_ids: torch.Tensor,  # (N,) int64 component ID in 0..C-1
        n_comps: int | None = None,
    ) -> CohortGATOutput:
        n_nodes = node_x.shape[0]
        dev = node_x.device
        if n_nodes == 0:
            z = torch.empty(0, device=dev, dtype=node_x.dtype)
            return CohortGATOutput(z, z, z, torch.empty((0, self.cfg.d_hidden), device=dev))

        h0 = self.node_enc(node_x)
        h = h0
        e_emb = self.edge_enc(edge_attr) if edge_u.numel() > 0 else torch.empty((0, self.cfg.d_edge), device=dev)

        if edge_u.numel() > 0:
            # Undirected -> bidirectional edges for symmetric message passing
            src = torch.cat([edge_u, edge_v], dim=0)
            dst = torch.cat([edge_v, edge_u], dim=0)
            e_idx = torch.stack([src, dst], dim=0)
            e_dir = torch.cat([e_emb, e_emb], dim=0)
            for layer in self.gat_layers:
                h = layer(h, e_idx, e_dir)

        h = h + self.node_ffn(h)
        h_fin = self.shared_proj(torch.cat([h0, h], dim=-1))

        node_logits = self.node_head(h_fin).squeeze(-1)

        if edge_u.numel() > 0:
            h_u = h_fin[edge_u]
            h_v = h_fin[edge_v]
            edge_logits = self.edge_head(torch.cat([h_u, h_v, e_emb], dim=-1)).squeeze(-1)
        else:
            edge_logits = torch.empty(0, device=dev, dtype=node_logits.dtype)

        c_cnt = int(n_comps) if n_comps is not None else (int(comp_ids.max().item()) + 1)
        c_sum = torch.zeros((c_cnt, self.cfg.d_hidden), device=dev, dtype=h_fin.dtype)
        c_cnt_t = torch.zeros((c_cnt, 1), device=dev, dtype=h_fin.dtype)
        c_sum.index_add_(0, comp_ids, h_fin)
        c_cnt_t.index_add_(0, comp_ids, torch.ones((n_nodes, 1), device=dev, dtype=h_fin.dtype))
        c_mean = c_sum / c_cnt_t.clamp_min(1.0)
        c_max = torch.full((c_cnt, self.cfg.d_hidden), -1e4, device=dev, dtype=h_fin.dtype)
        c_max.scatter_reduce_(0, comp_ids[:, None].expand_as(h_fin), h_fin, reduce="amax", include_self=True)
        comp_logits = self.comp_head(torch.cat([c_mean, c_max], dim=-1)).squeeze(-1)

        return CohortGATOutput(
            node_logits=node_logits,
            edge_logits=edge_logits,
            comp_logits=comp_logits,
            node_repr=h_fin,
        )


def cohort_gat_loss(
    out: CohortGATOutput,
    node_y: torch.Tensor,  # (N,) float in {0, 1}
    node_labeled_mask: torch.Tensor,  # (N,) bool (semi-supervised: unannotated real nodes excluded!)
    edge_y: torch.Tensor,  # (E,) float in {0, 1}
    edge_labeled_mask: torch.Tensor,  # (E,) bool
    edge_u: torch.Tensor,  # (E,) int64
    edge_v: torch.Tensor,  # (E,) int64
    comp_y: torch.Tensor,  # (C,) float in {0, 1}
    comp_labeled_mask: torch.Tensor,  # (C,) bool
    comp_ids: torch.Tensor,  # (N,) int64
) -> tuple[torch.Tensor, dict[str, float]]:
    """Semi-supervised joint node + edge + component + consistency loss (MassGAT Eq. 2)."""
    zero = out.node_logits.sum() * 0.0

    l_node = (
        F.binary_cross_entropy_with_logits(out.node_logits[node_labeled_mask], node_y[node_labeled_mask])
        if bool(node_labeled_mask.any())
        else zero
    )
    l_edge = (
        F.binary_cross_entropy_with_logits(out.edge_logits[edge_labeled_mask], edge_y[edge_labeled_mask])
        if edge_u.numel() > 0 and bool(edge_labeled_mask.any())
        else zero
    )
    l_comp = (
        F.binary_cross_entropy_with_logits(out.comp_logits[comp_labeled_mask], comp_y[comp_labeled_mask])
        if bool(comp_labeled_mask.any())
        else zero
    )

    # Consistency loss:
    #   (1) An edge probability should not exceed min(p_u, p_v)
    #   (2) A component's probability should match max_{v in C} p_node(v)
    p_node = torch.sigmoid(out.node_logits)
    p_comp = torch.sigmoid(out.comp_logits)
    if edge_u.numel() > 0:
        p_edge = torch.sigmoid(out.edge_logits)
        min_end = torch.minimum(p_node[edge_u], p_node[edge_v])
        l_cons_e = F.relu(p_edge - min_end).pow(2).mean()
    else:
        l_cons_e = zero

    c_cnt = out.comp_logits.shape[0]
    max_node_per_c = torch.zeros(c_cnt, device=p_node.device, dtype=p_node.dtype)
    max_node_per_c.scatter_reduce_(0, comp_ids, p_node, reduce="amax", include_self=True)
    l_cons_c = F.mse_loss(p_comp, max_node_per_c)
    l_cons = l_cons_e + l_cons_c

    total = 1.0 * l_node + 0.8 * l_edge + 0.6 * l_comp + 0.4 * l_cons
    return total, {
        "gat_tot": float(total.item()),
        "gat_node": float(l_node.item()),
        "gat_edge": float(l_edge.item()),
        "gat_comp": float(l_comp.item()),
        "gat_cons": float(l_cons.item()),
    }


def compute_component_ids(n_nodes: int, edge_u: np.ndarray, edge_v: np.ndarray) -> tuple[np.ndarray, int]:
    """Assign dense component IDs `0..C-1` to undirected graph nodes."""
    parent = list(range(n_nodes))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for u, v in zip(edge_u.tolist(), edge_v.tolist(), strict=True):
        ru, rv = find(u), find(v)
        if ru != rv:
            parent[rv] = ru

    root_to_id: dict[int, int] = {}
    comp_ids = np.empty(n_nodes, dtype=np.int64)
    for i in range(n_nodes):
        r = find(i)
        cid = root_to_id.get(r)
        if cid is None:
            cid = len(root_to_id)
            root_to_id[r] = cid
        comp_ids[i] = cid
    return comp_ids, len(root_to_id)


def build_gat_node_features(
    features: Sequence[object],
    graph: CohortChemicalGraph,
    metrology: StudyMetrology,
) -> np.ndarray:
    """Build `(N, 42)` node matrix: 32-dim ChromaFM-Peak `peak_embed` + 10 scalar cohort-physics features."""
    n = len(features)
    out = np.zeros((n, NODE_FEAT_DIM), dtype=np.float32)
    if n == 0:
        return out

    deg = np.zeros(n, dtype=np.float32)
    if graph.edge_u.size > 0:
        np.add.at(deg, graph.edge_u, 1.0)
        np.add.at(deg, graph.edge_v, 1.0)

    fwhm = float(max(metrology.median_fwhm_sec, 0.5))
    rt_min = float(np.min(graph.node_rts))
    rt_span = max(float(np.max(graph.node_rts)) - rt_min, 1.0)
    log_areas = np.log1p(np.maximum(graph.node_mean_areas, 0.0))
    la_med = float(np.median(log_areas)) if n > 0 else 0.0
    la_iqr = max(float(np.percentile(log_areas, 75) - np.percentile(log_areas, 25)), 0.5)

    for i, f in enumerate(features):
        pe = getattr(f, "peak_embed", None)
        if pe is not None:
            pe_arr = np.asarray(pe, dtype=np.float32).reshape(-1)
            k = min(PEAK_EMBED_DIM, pe_arr.size)
            out[i, :k] = pe_arr[:k]

        mz = float(graph.node_mzs[i])
        rt = float(graph.node_rts[i])
        st_rt = float(getattr(f, "start_rt_sec", getattr(f, "rt_start_sec", rt - fwhm)))
        en_rt = float(getattr(f, "end_rt_sec", getattr(f, "rt_end_sec", rt + fwhm)))
        width_fwhm = max(en_rt - st_rt, 0.1) / fwhm
        q_sc = float(getattr(f, "quality_score", getattr(f, "dqs_score", 0.7)))
        ap_c = float(getattr(f, "apex_confidence", q_sc))
        snr = float(getattr(f, "snr", 10.0))
        pres = float(getattr(f, "presence_frac", 0.8))
        mz_stab = float(getattr(f, "mz_stability", 1.0))

        base = PEAK_EMBED_DIM
        out[i, base + 0] = float(np.clip((np.log10(max(mz, 50.0)) - 2.5) / 0.8, -2.0, 2.0))
        out[i, base + 1] = float(np.clip(mz_stab, 0.0, 1.0))
        out[i, base + 2] = float(np.clip(np.log1p(max(snr, 0.0)) / 6.0, 0.0, 2.5))
        out[i, base + 3] = float(np.clip(q_sc, 0.0, 1.0))
        out[i, base + 4] = float(np.clip(ap_c, 0.0, 1.0))
        out[i, base + 5] = float(np.clip(pres, 0.0, 1.0))
        out[i, base + 6] = float(np.clip(np.log1p(width_fwhm) / 2.5, 0.0, 2.5))
        out[i, base + 7] = float(np.clip((log_areas[i] - la_med) / la_iqr, -3.0, 3.0))
        out[i, base + 8] = float(np.clip((rt - rt_min) / rt_span, 0.0, 1.0))
        out[i, base + 9] = float(np.clip(np.log1p(deg[i]) / 3.0, 0.0, 2.0))

    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


@torch.no_grad()
def _run_gat_inference_chunked(
    gat_model: CohortMassGATNet,
    node_x: np.ndarray,
    edge_u: np.ndarray,
    edge_v: np.ndarray,
    edge_attr: np.ndarray,
    comp_ids: np.ndarray,
    *,
    n_comps: int,
    device: torch.device,
    max_nodes_per_chunk: int = 50_000,
    max_edges_per_chunk: int = 150_000,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact connected-component-chunked Cohort-MassGAT inference (bounded VRAM, OOM-safe).

    Because message passing and component pooling never cross connected components, splitting
    large graphs into component batches produces mathematically identical logits while capping
    peak GPU memory to ~250 MB even on 500k-feature / multi-million-edge dense cohorts.
    """
    n_nodes = int(node_x.shape[0])
    n_edges = int(edge_u.shape[0])
    if n_nodes == 0:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)

    cpu_model: CohortMassGATNet | None = None

    def _eval_block(
        bx: np.ndarray,
        bu: np.ndarray,
        bv: np.ndarray,
        ba: np.ndarray,
        bc: np.ndarray,
        bn_comps: int,
        force_cpu: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        nonlocal cpu_model
        use_cpu = force_cpu or device.type != "cuda"
        if not use_cpu:
            try:
                out = gat_model(
                    torch.from_numpy(bx).to(device),
                    torch.from_numpy(bu).to(device),
                    torch.from_numpy(bv).to(device),
                    torch.from_numpy(ba).to(device),
                    torch.from_numpy(bc).to(device),
                    n_comps=bn_comps,
                )
                return (
                    torch.sigmoid(out.node_logits).float().cpu().numpy(),
                    torch.sigmoid(out.edge_logits).float().cpu().numpy(),
                )
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                use_cpu = True

        if cpu_model is None:
            import copy

            cpu_model = copy.deepcopy(gat_model).to("cpu").eval()
        out = cpu_model(
            torch.from_numpy(bx),
            torch.from_numpy(bu),
            torch.from_numpy(bv),
            torch.from_numpy(ba),
            torch.from_numpy(bc),
            n_comps=bn_comps,
        )
        return (
            torch.sigmoid(out.node_logits).float().numpy(),
            torch.sigmoid(out.edge_logits).float().numpy(),
        )

    if n_nodes <= max_nodes_per_chunk and n_edges <= max_edges_per_chunk:
        return _eval_block(node_x, edge_u, edge_v, edge_attr, comp_ids, n_comps)

    # Vectorized grouping of nodes and edges by connected component ID
    node_order = np.argsort(comp_ids, kind="mergesort")
    sorted_node_c = comp_ids[node_order]
    node_counts = np.bincount(sorted_node_c, minlength=n_comps)
    node_offsets = np.zeros(n_comps + 1, dtype=np.int64)
    np.cumsum(node_counts, out=node_offsets[1:])

    if n_edges > 0:
        edge_c = comp_ids[edge_u]
        edge_order = np.argsort(edge_c, kind="mergesort")
        sorted_edge_c = edge_c[edge_order]
        edge_counts = np.bincount(sorted_edge_c, minlength=n_comps)
    else:
        edge_order = np.empty(0, dtype=np.int64)
        edge_counts = np.zeros(n_comps, dtype=np.int64)
    edge_offsets = np.zeros(n_comps + 1, dtype=np.int64)
    np.cumsum(edge_counts, out=edge_offsets[1:])

    node_probs = np.empty(n_nodes, dtype=np.float32)
    edge_probs = np.empty(n_edges, dtype=np.float32)
    local_idx_map = np.empty(n_nodes, dtype=np.int64)

    c_start = 0
    while c_start < n_comps:
        c_end = c_start + 1
        acc_n = int(node_counts[c_start])
        acc_e = int(edge_counts[c_start])
        while c_end < n_comps:
            next_n = acc_n + int(node_counts[c_end])
            next_e = acc_e + int(edge_counts[c_end])
            if next_n > max_nodes_per_chunk or next_e > max_edges_per_chunk:
                break
            acc_n = next_n
            acc_e = next_e
            c_end += 1

        n_lo, n_hi = int(node_offsets[c_start]), int(node_offsets[c_end])
        e_lo, e_hi = int(edge_offsets[c_start]), int(edge_offsets[c_end])
        b_nodes = node_order[n_lo:n_hi]
        b_edges = edge_order[e_lo:e_hi]

        local_idx_map[b_nodes] = np.arange(b_nodes.size, dtype=np.int64)
        bx = node_x[b_nodes]
        bc = comp_ids[b_nodes] - c_start
        if b_edges.size > 0:
            bu = local_idx_map[edge_u[b_edges]]
            bv = local_idx_map[edge_v[b_edges]]
            ba = edge_attr[b_edges]
        else:
            bu = np.empty(0, dtype=np.int64)
            bv = np.empty(0, dtype=np.int64)
            ba = np.empty((0, edge_attr.shape[1]), dtype=np.float32)

        # Single massive component (>2x edge cap) runs safely on CPU without risking shared-GPU OOM
        oversized = acc_e > (2 * max_edges_per_chunk)
        np_blk, ep_blk = _eval_block(bx, bu, bv, ba, bc, c_end - c_start, force_cpu=oversized)
        node_probs[b_nodes] = np_blk
        if b_edges.size > 0:
            edge_probs[b_edges] = ep_blk

        c_start = c_end

    if device.type == "cuda":
        torch.cuda.empty_cache()
    return node_probs, edge_probs


@torch.no_grad()
def refine_and_annotate_cohort_peaks(
    gat_model: CohortMassGATNet,
    features: Sequence[object],
    metrology: StudyMetrology,
    *,
    polarity: str = "positive",
    device: torch.device | None = None,
    node_thresh: float = 0.50,
    edge_thresh: float = 0.50,
    min_shape_corr: float = 0.35,
    min_abund_corr: float = 0.20,
) -> tuple[list[int], np.ndarray, np.ndarray, list[PseudospectrumGroup]]:
    """Run Cohort-MassGAT inference on candidate peaks to jointly validate peaks & build pseudo-spectra.

    Returns:
      - kept_indices: list of node indices passing `node_prob >= node_thresh`
      - node_probs: (N,) calibrated peak validity probabilities
      - edge_probs: (E,) calibrated chemical-link probabilities
      - groups: directed neutral-mass `PseudospectrumGroup` annotations over validated peaks & edges
    """
    n = len(features)
    if n == 0:
        return [], np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32), []

    dev = device or next(gat_model.parameters()).device
    gat_model.eval()
    graph = build_cohort_chemical_graph(
        features,
        metrology,
        polarity=polarity,
        min_shape_corr=min_shape_corr,
        min_abund_corr=min_abund_corr,
        rt_tol_fwhm=0.65,
        mz_n_sigma=4.5,
        include_losses=True,
        include_dimers=True,
    )
    node_x = build_gat_node_features(features, graph, metrology)
    comp_ids, n_comps = compute_component_ids(n, graph.edge_u, graph.edge_v)

    node_probs, edge_probs = _run_gat_inference_chunked(
        gat_model,
        node_x,
        graph.edge_u,
        graph.edge_v,
        graph.edge_attr,
        comp_ids,
        n_comps=n_comps,
        device=dev,
    )

    # Standalone high-confidence safeguard: Cohort-MassGAT should rescue borderline chemical
    # partners and prune noisy/sporadic blips, never discard rock-solid isolated singletons
    # solely because their 13C isotope or adduct fell below the MS1 noise floor.
    eff_node_probs = node_probs.copy()
    for i, f in enumerate(features):
        if float(eff_node_probs[i]) >= node_thresh:
            continue
        q_sc = float(getattr(f, "quality_score", getattr(f, "dqs_score", getattr(f, "dqs", 0.0))))
        pres = float(getattr(f, "presence_frac", getattr(f, "presence_fraction", 0.0)))
        snr = float(getattr(f, "snr", 0.0))
        if q_sc >= 0.85 and pres >= 0.50 and snr >= 6.0:
            eff_node_probs[i] = max(
                float(eff_node_probs[i]),
                min(0.95, max(float(node_thresh) + 0.05, 0.85 * q_sc)),
            )

    kept_indices = [i for i in range(n) if float(eff_node_probs[i]) >= node_thresh]
    groups = annotate_pseudospectrum_graph(
        features,
        graph,
        node_probs=eff_node_probs,
        edge_probs=edge_probs,
        node_thresh=node_thresh,
        edge_thresh=edge_thresh,
    )
    return kept_indices, eff_node_probs, edge_probs, groups


def generate_synthetic_cohort_graphs(
    n_components: int = 8000,
    *,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Generate realistic synthetic cohort chemical graphs (true, noise, and mixed components + singletons).

    Mirrors MassGAT's 4-regime component mix (true-only, noise-only, mixed true+accidental noise,
    and isolated true/noise singletons) while explicitly simulating cohort-level cross-sample
    abundance correlation and weak real isotopes/adducts that benefit from collective context!
    """
    rng = np.random.default_rng(seed)

    nx_list: list[np.ndarray] = []
    ny_list: list[float] = []
    eu_list: list[int] = []
    ev_list: list[int] = []
    ea_list: list[np.ndarray] = []
    ey_list: list[float] = []
    cid_list: list[int] = []
    cy_list: list[float] = []

    node_offset = 0

    def _make_node(
        is_true: bool,
        mz: float,
        rel_rt: float,
        *,
        is_weak_partner: bool = False,
        deg_hint: int = 0,
        embed_base: np.ndarray | None = None,
    ) -> np.ndarray:
        x = np.zeros(NODE_FEAT_DIM, dtype=np.float32)
        if embed_base is not None:
            e = embed_base + rng.normal(0.0, 0.12 if is_true else 0.35, size=PEAK_EMBED_DIM)
        else:
            # Distinct but overlapping latent manifolds (hard enough so node_x alone isn't trivial!)
            center = 0.25 if is_true else -0.20
            e = rng.normal(center, 0.45, size=PEAK_EMBED_DIM)
        e_norm = float(np.linalg.norm(e))
        x[:PEAK_EMBED_DIM] = (e / max(e_norm, 1e-6)).astype(np.float32)

        if is_true:
            if is_weak_partner:
                # Weak real 13C isotope / minor adduct / in-source fragment (borderline standalone!)
                q_sc = float(rng.uniform(0.24, 0.62))
                ap_c = float(rng.uniform(0.28, 0.68))
                snr = float(np.exp(rng.uniform(np.log(2.2), np.log(12.0))))
                pres = float(rng.uniform(0.25, 0.85))
                mz_stab = float(rng.uniform(0.60, 0.96))
                la_z = float(rng.uniform(-1.6, 0.2))
            else:
                q_sc = float(rng.uniform(0.55, 0.99))
                ap_c = float(rng.uniform(0.45, 0.98))
                snr = float(np.exp(rng.uniform(np.log(6.0), np.log(400.0))))
                pres = float(rng.uniform(0.55, 1.0))
                mz_stab = float(rng.uniform(0.75, 1.0))
                la_z = float(rng.uniform(-0.4, 2.4))
            w_fwhm = float(rng.uniform(0.7, 2.8))
        else:
            # Realistic hard negative (noisy wobble / bleed bump / jagged artifact)
            q_sc = float(rng.uniform(0.20, 0.68))
            ap_c = float(rng.uniform(0.22, 0.65))
            snr = float(np.exp(rng.uniform(np.log(2.0), np.log(18.0))))
            pres = float(rng.uniform(0.10, 0.65))
            mz_stab = float(rng.uniform(0.25, 0.88))
            la_z = float(rng.uniform(-2.0, 0.6))
            w_fwhm = float(rng.uniform(0.3, 4.5))

        b = PEAK_EMBED_DIM
        x[b + 0] = float(np.clip((np.log10(max(mz, 50.0)) - 2.5) / 0.8, -2.0, 2.0))
        x[b + 1] = mz_stab
        x[b + 2] = float(np.clip(np.log1p(snr) / 6.0, 0.0, 2.5))
        x[b + 3] = q_sc
        x[b + 4] = ap_c
        x[b + 5] = pres
        x[b + 6] = float(np.clip(np.log1p(w_fwhm) / 2.5, 0.0, 2.5))
        x[b + 7] = la_z
        x[b + 8] = rel_rt
        x[b + 9] = float(np.clip(np.log1p(float(deg_hint)) / 3.0, 0.0, 2.0))
        return x

    def _make_edge_attr(rel_type: int, is_true_edge: bool) -> np.ndarray:
        a = np.zeros(EDGE_ATTR_DIM, dtype=np.float32)
        a[rel_type] = 1.0
        if is_true_edge:
            a[4] = float(rng.uniform(0.72, 0.99))  # shape corr
            a[5] = float(rng.uniform(0.68, 0.99))  # cohort cross-sample abund corr!
            a[6] = float(rng.uniform(0.0, 0.35))  # rt_diff / rt_tol
            a[7] = float(rng.uniform(0.0, 0.45))  # mz_err / exact_tol
            a[8] = float(rng.uniform(-0.45, -0.05) if rel_type == REL_ISOTOPE else rng.uniform(-0.5, 0.35))
            a[9] = float(rng.uniform(0.55, 1.0) if rel_type == REL_ISOTOPE else 0.0)
            a[10] = float(rng.uniform(0.60, 1.0))  # co-detect Jaccard
            a[11] = 1.0 if rel_type in (REL_ISOTOPE, REL_DIMER) else 0.0
        else:
            a[4] = float(rng.uniform(0.35, 0.85))  # accidental co-elution can have decent shape corr!
            a[5] = float(rng.uniform(0.20, 0.62))  # weak/spurious cross-sample abund corr
            a[6] = float(rng.uniform(0.25, 0.98))
            a[7] = float(rng.uniform(0.30, 0.98))
            a[8] = float(rng.uniform(-0.75, 0.75))
            a[9] = float(rng.uniform(0.05, 0.55) if rel_type == REL_ISOTOPE else 0.0)
            a[10] = float(rng.uniform(0.15, 0.65))
            a[11] = 0.0
        return a

    for c_idx in range(n_components):
        u_draw = float(rng.random())
        base_mz = float(rng.uniform(100.0, 950.0))
        rel_rt = float(rng.uniform(0.05, 0.95))
        shared_emb = rng.normal(0.25, 0.40, size=PEAK_EMBED_DIM)

        if u_draw < 0.15:
            # Isolated true singleton (no chemical partners)
            nx_list.append(_make_node(True, base_mz, rel_rt, is_weak_partner=False, deg_hint=0))
            ny_list.append(1.0)
            cid_list.append(c_idx)
            cy_list.append(1.0)
            node_offset += 1
        elif u_draw < 0.30:
            # Isolated noise singleton
            nx_list.append(_make_node(False, base_mz, rel_rt, deg_hint=0))
            ny_list.append(0.0)
            cid_list.append(c_idx)
            cy_list.append(0.0)
            node_offset += 1
        elif u_draw < 0.55:
            # Pure noise component (2-4 accidentally linked noise traces)
            k = int(rng.integers(2, 5))
            for j in range(k):
                nx_list.append(_make_node(False, base_mz + j * 18.0, rel_rt, deg_hint=1))
                ny_list.append(0.0)
                cid_list.append(c_idx)
            for j in range(1, k):
                rt_e = int(rng.choice([REL_ISOTOPE, REL_ADDUCT, REL_LOSS, REL_DIMER]))
                eu_list.append(node_offset)
                ev_list.append(node_offset + j)
                ea_list.append(_make_edge_attr(rt_e, False))
                ey_list.append(0.0)
            cy_list.append(0.0)
            node_offset += k
        else:
            # True metabolite component (2-5 true ions, 50% also contaminated with 1-2 accidental noise nodes!)
            n_true = int(rng.integers(2, 6))
            n_noise = int(rng.integers(1, 3)) if u_draw >= 0.78 else 0
            k = n_true + n_noise
            # Root main ion
            nx_list.append(_make_node(True, base_mz, rel_rt, is_weak_partner=False, deg_hint=n_true - 1, embed_base=shared_emb))
            ny_list.append(1.0)
            cid_list.append(c_idx)
            # True isotopes/adducts/losses/dimers (many are weak borderline ions!)
            for j in range(1, n_true):
                rt_e = REL_ISOTOPE if j == 1 else int(rng.choice([REL_ISOTOPE, REL_ADDUCT, REL_LOSS, REL_DIMER], p=[0.35, 0.35, 0.20, 0.10]))
                weak = bool(rng.random() < 0.65)
                dmz = 1.003 if rt_e == REL_ISOTOPE else (21.98 if rt_e == REL_ADDUCT else (-18.01 if rt_e == REL_LOSS else base_mz))
                nx_list.append(_make_node(True, max(60.0, base_mz + dmz), rel_rt, is_weak_partner=weak, deg_hint=1, embed_base=shared_emb))
                ny_list.append(1.0)
                cid_list.append(c_idx)
                eu_list.append(node_offset)
                ev_list.append(node_offset + j)
                ea_list.append(_make_edge_attr(rt_e, True))
                ey_list.append(1.0)
            # Accidental noise nodes attached to the real component (tests edge gating!)
            for j in range(n_true, k):
                rt_e = int(rng.choice([REL_ADDUCT, REL_LOSS, REL_ISOTOPE]))
                nx_list.append(_make_node(False, base_mz + 22.0 * (j - n_true + 1), rel_rt, deg_hint=1))
                ny_list.append(0.0)
                cid_list.append(c_idx)
                anchor = node_offset + int(rng.integers(0, n_true))
                eu_list.append(anchor)
                ev_list.append(node_offset + j)
                ea_list.append(_make_edge_attr(rt_e, False))
                ey_list.append(0.0)
            cy_list.append(1.0)
            node_offset += k

    return {
        "node_x": np.stack(nx_list, axis=0),
        "node_y": np.asarray(ny_list, dtype=np.float32),
        "node_labeled": np.ones(len(ny_list), dtype=bool),
        "edge_u": np.asarray(eu_list, dtype=np.int64),
        "edge_v": np.asarray(ev_list, dtype=np.int64),
        "edge_attr": np.stack(ea_list, axis=0) if ea_list else np.zeros((0, EDGE_ATTR_DIM), dtype=np.float32),
        "edge_y": np.asarray(ey_list, dtype=np.float32),
        "edge_labeled": np.ones(len(ey_list), dtype=bool),
        "comp_ids": np.asarray(cid_list, dtype=np.int64),
        "comp_y": np.asarray(cy_list, dtype=np.float32),
        "comp_labeled": np.ones(len(cy_list), dtype=bool),
    }
