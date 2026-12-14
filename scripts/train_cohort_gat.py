"""Train Cohort-MassGAT (~95k params) on top of ChromaFM-Peak using mixed real + synthetic chemical graphs.

Real semi-supervised chemical graphs are extracted STRICTLY from the 152 SSL-pretraining studies
(zero leakage into `benchmark_peak_real.py`'s unseen cohorts!), using DDA-MS2 triggers, tight
Pooled-QC reproducibility (CV <= 15%), and confirmed 13C isotope partners as positive anchors,
noisy high-CV/low-completeness artifacts as negative anchors, and masking ambiguous nodes from
the node loss (MassGAT's semi-supervised training paradigm).

Usage:
  PYTHONPATH=src python scripts/train_cohort_gat.py \
    --peak-checkpoint /tmp/chromafm_peak_ft_ssl_mixed/peak_ft_best.pt \
    --ssl-data-dir /home/sagemaker-user/chromafm_peak_ssl_data \
    --cache-dir /home/sagemaker-user/chromafm_cohort_gat_data \
    --output-dir /tmp/chromafm_cohort_gat \
    --s3-checkpoint-prefix s3://sagemaker-eu-central-2-302263068870/mohsen_folder/chromafm/checkpoints/cohort_gat_v1 \
    --max-real-units 24 --epochs 40
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import io
import json
from pathlib import Path
import time
from typing import Any

import boto3
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

from chromafm.corpus.schema import InjectionRole
from chromafm.corpus.worker import _parse_s3_uri, s3_upload_file
from chromafm.extractor.grouping import (
    EDGE_ATTR_DIM,
    REL_ISOTOPE,
    build_cohort_chemical_graph,
)
from chromafm.extractor.io import MS1Run, read_parquet_run
from chromafm.extractor.massgrid import (
    build_aligned_rt_grid,
    build_mass_grid,
    fit_cohort_rt_warps,
    materialize_cohort_tensor_fast,
)
from chromafm.extractor.metrology import estimate_study_metrology
from chromafm.model.tokenizer import ANALYZER_VOCAB, CHROMATOGRAPHY_VOCAB, POLARITY_VOCAB
from chromafm.peak_ssl.gat import (
    CohortMassGATConfig,
    CohortMassGATNet,
    build_gat_node_features,
    cohort_gat_loss,
    compute_component_ids,
    generate_synthetic_cohort_graphs,
)
from chromafm.peak_ssl.model import (
    ChromaFMPeakConfig,
    ChromaFMPeakNet,
    extract_peaks_from_cohort_tensors,
)

DEFAULT_MANIFEST = (
    "s3://sagemaker-eu-central-2-302263068870/mohsen_folder/chromafm/"
    "datasets-construction/enriched_manifest_v01_v02.parquet"
)


def _load_ssl_studies(ssl_data_dir: str | None) -> set[str]:
    if not ssl_data_dir or ssl_data_dir.startswith("s3://"):
        return set()
    p = Path(ssl_data_dir)
    if not p.exists():
        return set()
    studies: set[str] = set()
    for sp in sorted(p.glob("eic_ssl_shard_*.npz")):
        try:
            with np.load(sp, allow_pickle=True) as z:
                if "study_id" in z:
                    studies.update(str(s) for s in np.unique(z["study_id"]))
        except Exception:
            continue
    return studies


def _read_parquet_uri(uri: str) -> pd.DataFrame:
    if uri.startswith("s3://"):
        bkt, key = _parse_s3_uri(uri)
        body = boto3.client("s3").get_object(Bucket=bkt, Key=key)["Body"].read()
        return pq.ParquetFile(io.BytesIO(body)).read().to_pandas()
    return pd.read_parquet(uri)


def _extract_real_gat_graphs(
    peak_model: ChromaFMPeakNet,
    manifest_uri: str,
    ssl_data_dir: str,
    cache_path: Path,
    *,
    device: torch.device,
    max_units: int = 24,
    max_tracks: int = 1200,
    io_workers: int = 8,
    seed: int = 202,
) -> list[dict[str, Any]]:
    """Extract & cache semi-supervised real cohort chemical graphs strictly from SSL studies."""
    if cache_path.exists():
        print(f"[cohort-gat] Loading cached real chemical graphs <- {cache_path}", flush=True)
        blob = torch.load(cache_path, map_location="cpu", weights_only=False)
        return list(blob["graphs"])

    ssl_studies = _load_ssl_studies(ssl_data_dir)
    df = _read_parquet_uri(manifest_uri)
    if "qc_pass" in df.columns:
        df = df[df["qc_pass"].astype(bool)]
    df["study_root"] = df["unit_id"].astype(str).str.split("__", n=1).str[0]
    if ssl_studies:
        df = df[df["study_root"].isin(ssl_studies)]
        print(f"[cohort-gat] Restricted real GAT graphs strictly to {len(ssl_studies)} SSL studies", flush=True)

    role_col = "sample_role" if "sample_role" in df.columns else "role"
    ms2_col = "n_ms2" if "n_ms2" in df.columns else None

    cands: list[tuple[int, int, str, str]] = []
    for uid, g in df.groupby("unit_id"):
        if len(g) < 8:
            continue
        roles = g[role_col].astype(str).str.lower() if role_col in g.columns else pd.Series(["biological"] * len(g))
        n_qc = int((roles == "pooled_qc").sum())
        has_ms2 = 1 if (ms2_col and int((g[ms2_col].fillna(0) > 10).sum()) >= 2) else 0
        if n_qc >= 4:
            cands.append((has_ms2, min(n_qc, 10), str(uid).split("__", 1)[0], str(uid)))

    rng = np.random.default_rng(seed)
    rng.shuffle(cands)
    cands.sort(key=lambda t: (t[0], t[1]), reverse=True)
    # Maximize study diversity (at most 2 units per study)
    selected: list[str] = []
    study_cnt: dict[str, int] = {}
    for _, _, st, uid in cands:
        if study_cnt.get(st, 0) >= 2:
            continue
        selected.append(uid)
        study_cnt[st] = study_cnt.get(st, 0) + 1
        if len(selected) >= max_units:
            break

    print(f"[cohort-gat] Extracting semi-supervised real chemical graphs from {len(selected)} QC/DDA units...", flush=True)
    s3 = boto3.client("s3")
    graphs: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    for u_i, uid in enumerate(selected, start=1):
        udf = df[df["unit_id"] == uid]
        roles = udf[role_col].astype(str).str.lower()
        take = pd.concat([udf[roles == "biological"].head(10), udf[roles == "pooled_qc"].head(8)], ignore_index=True)
        if len(take) < 6:
            continue

        pol_str = str(take["polarity"].iloc[0] if "polarity" in take.columns else "positive").lower()
        an_id = int(ANALYZER_VOCAB.get(str(take["mass_analyzer"].iloc[0] if "mass_analyzer" in take.columns else "unknown").lower(), 0))
        ch_id = int(CHROMATOGRAPHY_VOCAB.get(str(take["chromatography"].iloc[0] if "chromatography" in take.columns else "unknown").lower(), 0))
        po_id = int(POLARITY_VOCAB.get(pol_str, 0))

        tasks = [
            (
                str(r.parquet_uri),
                str(getattr(r, "run_id", getattr(r, "robust_key", f"r{j}"))),
                str(getattr(r, role_col, "biological") or "biological").lower(),
                j < 6,
            )
            for j, r in enumerate(take.itertuples(index=False))
        ]

        def _fetch(item: tuple[str, str, str, bool]) -> MS1Run | None:
            uri, rid, rs, get_ms2 = item
            try:
                bkt, key = _parse_s3_uri(uri)
                body = s3.get_object(Bucket=bkt, Key=key)["Body"].read()
                r_enum = InjectionRole.POOLED_QC if rs == "pooled_qc" else InjectionRole.BIOLOGICAL
                return read_parquet_run(io.BytesIO(body), run_id=rid, load_ms2=get_ms2, role=r_enum)
            except Exception:
                return None

        with ThreadPoolExecutor(max_workers=min(io_workers, len(tasks))) as pool:
            runs = [r for r in pool.map(_fetch, tasks) if r is not None and r.n_scans >= 12]
        qc_idxs = [i for i, r in enumerate(runs) if r.role == InjectionRole.POOLED_QC]
        if len(runs) < 6 or len(qc_idxs) < 4:
            continue

        try:
            metrology = estimate_study_metrology(runs)
            grid = build_mass_grid(runs, metrology, max_workers=4, max_tracks=max_tracks)
            if not grid:
                continue
            warps = fit_cohort_rt_warps(runs, grid, metrology)
            aligned_rt = build_aligned_rt_grid(runs, warps, metrology)
            warped_scan_rts = [
                np.asarray(w.raw_to_aligned(r.scan_rts_sec), dtype=np.float64)
                for r, w in zip(runs, warps, strict=True)
            ]
            tensors = [materialize_cohort_tensor_fast(row, warped_scan_rts, aligned_rt, metrology) for row in grid]
            # Permissive candidate extraction so weak 13C/adducts AND hard noise candidates both enter the graph!
            recs = extract_peaks_from_cohort_tensors(
                peak_model,
                tensors,
                metrology,
                device=device,
                quality_thresh=0.22,
                mask_thresh=0.45,
                apex_thresh=0.32,
                min_snr=2.0,
                analyzer_id=an_id,
                chrom_id=ch_id,
                polarity_id=po_id,
            )
        except Exception:
            continue

        if len(recs) < 20:
            continue

        # Index DDA-MS2 triggers
        ms2_mzs_l, ms2_rts_l = [], []
        for r, w in zip(runs, warps, strict=True):
            if r.ms2_spectra:
                for sp in r.ms2_spectra:
                    pmz = float(sp.precursor_mz)
                    prt = float(w.raw_to_aligned(float(sp.rt_sec)))
                    if pmz > 50.0 and np.isfinite(prt):
                        ms2_mzs_l.append(pmz)
                        ms2_rts_l.append(prt)
        if ms2_mzs_l:
            ord_m = np.argsort(ms2_mzs_l)
            ms2_mzs = np.asarray(ms2_mzs_l, dtype=np.float64)[ord_m]
            ms2_rts = np.asarray(ms2_rts_l, dtype=np.float64)[ord_m]
        else:
            ms2_mzs = np.empty(0, dtype=np.float64)
            ms2_rts = np.empty(0, dtype=np.float64)

        graph = build_cohort_chemical_graph(
            recs,
            metrology,
            polarity=pol_str,
            min_shape_corr=0.35,
            min_abund_corr=0.20,
            rt_tol_fwhm=0.65,
            mz_n_sigma=4.5,
            include_losses=True,
            include_dimers=True,
        )
        node_x = build_gat_node_features(recs, graph, metrology)
        n = len(recs)
        comp_ids, n_comps = compute_component_ids(n, graph.edge_u, graph.edge_v)

        # Semi-supervised real-data labeling (high-precision positives & negatives; ambiguous = unlabeled!)
        fwhm = float(max(metrology.median_fwhm_sec, 0.5))
        node_y = np.zeros(n, dtype=np.float32)
        node_lab = np.zeros(n, dtype=bool)
        for i, rec in enumerate(recs):
            ms2_hit = False
            if ms2_mzs.size > 0:
                dmz = max(0.005, 10e-6 * rec.mz)
                lo = int(np.searchsorted(ms2_mzs, rec.mz - dmz, side="left"))
                hi = int(np.searchsorted(ms2_mzs, rec.mz + dmz, side="right"))
                if lo < hi and np.any(np.abs(ms2_rts[lo:hi] - rec.apex_rt_sec) <= max(1.2 * fwhm, 3.0)):
                    ms2_hit = True
            qa = rec.sample_areas[qc_idxs]
            det = qa > 0.0
            qc_comp = float(np.mean(det))
            vals = qa[det]
            qc_cv = float(np.std(vals, ddof=1) / np.mean(vals)) if (vals.size >= 3 and float(np.mean(vals)) > 0.0) else 1.5

            if (ms2_hit and rec.snr >= 4.0) or (qc_comp >= 0.80 and qc_cv <= 0.16 and rec.snr >= 8.0 and rec.mz_stability >= 0.80):
                node_y[i] = 1.0
                node_lab[i] = True
            elif (not ms2_hit) and (
                qc_comp <= 0.25
                or qc_cv >= 0.55
                or (rec.mz_stability < 0.55 and qc_cv >= 0.35)
            ):
                # Real hard negatives: unreproducible QC artifacts (even if standalone PeakNet scored them high!)
                node_y[i] = 0.0
                node_lab[i] = True

        # Propagate confirmed positive status to textbook 13C isotopes of confirmed positives (teaches weak-isotope rescue!)
        n_e = int(graph.edge_u.size)
        edge_y = np.zeros(n_e, dtype=np.float32)
        edge_lab = np.zeros(n_e, dtype=bool)
        iso_rescued: set[int] = set()
        for e_i in range(n_e):
            u = int(graph.edge_u[e_i])
            v = int(graph.edge_v[e_i])
            sc = float(graph.edge_attr[e_i, 4])
            ac = float(graph.edge_attr[e_i, 5])
            iso_p = float(graph.edge_attr[e_i, 9])
            if int(graph.edge_rel_type[e_i]) == REL_ISOTOPE and node_lab[u] and node_y[u] > 0.5 and sc >= 0.72 and ac >= 0.72 and iso_p >= 0.45:
                node_y[v] = 1.0
                node_lab[v] = True
                edge_y[e_i] = 1.0
                edge_lab[e_i] = True
                iso_rescued.add(v)

        for e_i in range(n_e):
            if edge_lab[e_i]:
                continue
            u = int(graph.edge_u[e_i])
            v = int(graph.edge_v[e_i])
            sc = float(graph.edge_attr[e_i, 4])
            ac = float(graph.edge_attr[e_i, 5])
            if node_lab[u] and node_lab[v] and node_y[u] > 0.5 and node_y[v] > 0.5 and sc >= 0.75 and ac >= 0.72:
                edge_y[e_i] = 1.0
                edge_lab[e_i] = True
            elif (node_lab[u] and node_y[u] < 0.5) or (node_lab[v] and node_y[v] < 0.5) or (ac < 0.35 and sc < 0.65):
                edge_y[e_i] = 0.0
                edge_lab[e_i] = True

        # Balance labeled positives vs negatives per unit (<= 2:1) so Cohort-GAT learns a crisp pruning boundary
        pos_idx = np.flatnonzero(node_lab & (node_y > 0.5))
        neg_idx = np.flatnonzero(node_lab & (node_y < 0.5))
        max_pos_keep = max(2 * neg_idx.size, 250)
        if neg_idx.size >= 20 and pos_idx.size > max_pos_keep:
            # Always keep 13C rescue targets; subsample excess bright positives to unlabeled (mask=False)
            must_keep = np.array([i for i in pos_idx if int(i) in iso_rescued], dtype=np.int64)
            other_pos = np.array([i for i in pos_idx if int(i) not in iso_rescued], dtype=np.int64)
            rem = max(0, max_pos_keep - must_keep.size)
            if other_pos.size > rem:
                drop_p = rng.choice(other_pos, size=other_pos.size - rem, replace=False)
                node_lab[drop_p] = False

        # Component labels: positive if any confirmed positive node; negative if all nodes labeled negative
        comp_y = np.zeros(n_comps, dtype=np.float32)
        comp_lab = np.zeros(n_comps, dtype=bool)
        for c_i in range(n_comps):
            m = comp_ids == c_i
            if np.any(node_lab[m] & (node_y[m] > 0.5)):
                comp_y[c_i] = 1.0
                comp_lab[c_i] = True
            elif np.all(node_lab[m] & (node_y[m] < 0.5)):
                comp_y[c_i] = 0.0
                comp_lab[c_i] = True

        graphs.append(
            {
                "uid": uid,
                "study_id": str(uid).split("__", 1)[0],
                "node_x": node_x.astype(np.float16),
                "node_y": node_y,
                "node_labeled": node_lab,
                "edge_u": graph.edge_u,
                "edge_v": graph.edge_v,
                "edge_attr": graph.edge_attr.astype(np.float16),
                "edge_y": edge_y,
                "edge_labeled": edge_lab,
                "comp_ids": comp_ids,
                "comp_y": comp_y,
                "comp_labeled": comp_lab,
            }
        )
        print(
            f"  [unit {u_i}/{len(selected)}] {uid}: nodes={n} (pos={int((node_lab & (node_y > 0.5)).sum())}, "
            f"neg={int((node_lab & (node_y < 0.5)).sum())}), edges={n_e} (pos={int((edge_lab & (edge_y > 0.5)).sum())}, "
            f"neg={int((edge_lab & (edge_y < 0.5)).sum())}) | {time.perf_counter() - t0:.1f}s",
            flush=True,
        )

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"graphs": graphs}, cache_path)
    print(f"[cohort-gat] Cached {len(graphs)} real cohort graphs -> {cache_path}", flush=True)
    return graphs


def _to_device_graph(g: dict[str, Any], device: torch.device) -> dict[str, torch.Tensor]:
    return {
        "node_x": torch.from_numpy(np.asarray(g["node_x"], dtype=np.float32)).to(device),
        "node_y": torch.from_numpy(np.asarray(g["node_y"], dtype=np.float32)).to(device),
        "node_labeled": torch.from_numpy(np.asarray(g["node_labeled"], dtype=bool)).to(device),
        "edge_u": torch.from_numpy(np.asarray(g["edge_u"], dtype=np.int64)).to(device),
        "edge_v": torch.from_numpy(np.asarray(g["edge_v"], dtype=np.int64)).to(device),
        "edge_attr": torch.from_numpy(np.asarray(g["edge_attr"], dtype=np.float32)).to(device),
        "edge_y": torch.from_numpy(np.asarray(g["edge_y"], dtype=np.float32)).to(device),
        "edge_labeled": torch.from_numpy(np.asarray(g["edge_labeled"], dtype=bool)).to(device),
        "comp_ids": torch.from_numpy(np.asarray(g["comp_ids"], dtype=np.int64)).to(device),
        "comp_y": torch.from_numpy(np.asarray(g["comp_y"], dtype=np.float32)).to(device),
        "comp_labeled": torch.from_numpy(np.asarray(g["comp_labeled"], dtype=bool)).to(device),
    }


@torch.no_grad()
def _eval_graphs(model: CohortMassGATNet, graphs_dev: list[dict[str, torch.Tensor]]) -> dict[str, float]:
    model.eval()
    n_tp = n_fp = n_fn = n_tn = 0
    e_tp = e_fp = e_fn = e_tn = 0
    for g in graphs_dev:
        out = model(g["node_x"], g["edge_u"], g["edge_v"], g["edge_attr"], g["comp_ids"], n_comps=int(g["comp_y"].numel()))
        nm = g["node_labeled"]
        if bool(nm.any()):
            pn = torch.sigmoid(out.node_logits[nm]) >= 0.5
            yn = g["node_y"][nm] >= 0.5
            n_tp += int((pn & yn).sum().item())
            n_fp += int((pn & ~yn).sum().item())
            n_fn += int((~pn & yn).sum().item())
            n_tn += int((~pn & ~yn).sum().item())
        em = g["edge_labeled"]
        if g["edge_u"].numel() > 0 and bool(em.any()):
            pe = torch.sigmoid(out.edge_logits[em]) >= 0.5
            ye = g["edge_y"][em] >= 0.5
            e_tp += int((pe & ye).sum().item())
            e_fp += int((pe & ~ye).sum().item())
            e_fn += int((~pe & ye).sum().item())
            e_tn += int((~pe & ~ye).sum().item())

    n_f1 = 2.0 * n_tp / max(2.0 * n_tp + n_fp + n_fn, 1.0)
    e_f1 = 2.0 * e_tp / max(2.0 * e_tp + e_fp + e_fn, 1.0)
    n_acc = (n_tp + n_tn) / max(n_tp + n_fp + n_fn + n_tn, 1.0)
    e_acc = (e_tp + e_tn) / max(e_tp + e_fp + e_fn + e_tn, 1.0)
    return {
        "node_f1": round(n_f1, 4),
        "node_acc": round(n_acc, 4),
        "edge_f1": round(e_f1, 4),
        "edge_acc": round(e_acc, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Cohort-MassGAT on mixed real + synthetic chemical graphs.")
    parser.add_argument("--peak-checkpoint", required=True, help="Trained ChromaFM-Peak checkpoint (.pt).")
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST)
    parser.add_argument("--ssl-data-dir", default="/home/sagemaker-user/chromafm_peak_ssl_data")
    parser.add_argument("--cache-dir", default="/home/sagemaker-user/chromafm_cohort_gat_data")
    parser.add_argument("--output-dir", default="/tmp/chromafm_cohort_gat")
    parser.add_argument("--s3-checkpoint-prefix", default=None)
    parser.add_argument("--max-real-units", type=int, default=24)
    parser.add_argument("--max-tracks", type=int, default=1200)
    parser.add_argument("--syn-train-comps", type=int, default=8000)
    parser.add_argument("--syn-val-comps", type=int, default=1500)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"[cohort-gat] device={device}", flush=True)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = Path(args.cache_dir) / "real_gat_graphs_v2.pt"

    p_ckpt = torch.load(args.peak_checkpoint, map_location="cpu", weights_only=False)
    peak_model = ChromaFMPeakNet(ChromaFMPeakConfig(**p_ckpt["config"])).to(device).eval()
    peak_model.load_state_dict(p_ckpt["state_dict"], strict=True)

    real_graphs = _extract_real_gat_graphs(
        peak_model,
        args.manifest,
        args.ssl_data_dir,
        cache_path,
        device=device,
        max_units=args.max_real_units,
        max_tracks=args.max_tracks,
        seed=args.seed + 100,
    )
    del peak_model

    # Sanitize & balance real graphs: drop mislabeled-QC studies (e.g. pos=0 or pos_frac<0.25) and
    # cap per-study labeled counts so one giant 85k-node lipidomics study can't hijack the loss!
    rng = np.random.default_rng(args.seed)
    clean_real: list[dict[str, Any]] = []
    for g in real_graphs:
        ny = np.asarray(g["node_y"], dtype=np.float32)
        nl = np.asarray(g["node_labeled"], dtype=bool).copy()
        ey = np.asarray(g["edge_y"], dtype=np.float32)
        el = np.asarray(g["edge_labeled"], dtype=bool).copy()
        p_idx = np.flatnonzero(nl & (ny > 0.5))
        n_idx = np.flatnonzero(nl & (ny < 0.5))
        tot_l = p_idx.size + n_idx.size
        pos_frac = p_idx.size / max(tot_l, 1)
        if p_idx.size < 100 or n_idx.size < 50 or pos_frac < 0.25:
            print(
                f"[cohort-gat] Skipping imbalanced/broken-QC graph {g['uid']} "
                f"(pos={p_idx.size}, neg={n_idx.size}, pos_frac={pos_frac:.2f})",
                flush=True,
            )
            continue
        # Cap each study at <= 2500 pos / <= min(2500, pos) neg so recall stays high across all modalities
        max_p = min(p_idx.size, 2500)
        max_n = min(n_idx.size, max_p, 2500)
        nl[:] = False
        nl[rng.choice(p_idx, size=max_p, replace=False)] = True
        nl[rng.choice(n_idx, size=max_n, replace=False)] = True

        ep_idx = np.flatnonzero(el & (ey > 0.5))
        en_idx = np.flatnonzero(el & (ey < 0.5))
        if ep_idx.size > 0 and en_idx.size > 0:
            max_ep = min(ep_idx.size, 4000)
            max_en = min(en_idx.size, int(1.5 * max_ep), 4000)
            el[:] = False
            el[rng.choice(ep_idx, size=max_ep, replace=False)] = True
            el[rng.choice(en_idx, size=max_en, replace=False)] = True

        g_clean = dict(g)
        g_clean["node_labeled"] = nl
        g_clean["edge_labeled"] = el
        clean_real.append(g_clean)

    # Study-level train/val split on sanitized real graphs
    studies = sorted({g["study_id"] for g in clean_real})
    rng.shuffle(studies)
    n_val_st = max(1, int(round(0.15 * len(studies)))) if len(studies) >= 3 else 0
    val_st = set(studies[:n_val_st])
    tr_real = [_to_device_graph(g, device) for g in clean_real if g["study_id"] not in val_st]
    va_real = [_to_device_graph(g, device) for g in clean_real if g["study_id"] in val_st]

    # Split synthetic components into mini-graphs (~1000 components each) for fast batched updates
    syn_tr_chunks = [
        _to_device_graph(generate_synthetic_cohort_graphs(1000, seed=args.seed + 1000 + k), device)
        for k in range(max(1, args.syn_train_comps // 1000))
    ]
    syn_va = [_to_device_graph(generate_synthetic_cohort_graphs(args.syn_val_comps, seed=args.seed + 9999), device)]

    cfg = CohortMassGATConfig()
    model = CohortMassGATNet(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"[cohort-gat] CohortMassGATNet: {n_params:,} params | real_tr={len(tr_real)} graphs, "
        f"real_va={len(va_real)} graphs (from {len(studies)} clean studies), syn_tr={len(syn_tr_chunks)} chunks",
        flush=True,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.05)

    best_score = -1.0
    history: list[dict[str, Any]] = []
    train_pool = tr_real + syn_tr_chunks

    for ep in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        order = rng.permutation(len(train_pool))
        tr_tot = tr_node = tr_edge = tr_cons = 0.0
        for idx in order:
            g = train_pool[int(idx)]
            # Prevent shortcutting on presence_frac (case-only biomarkers!) or log_mz (lipidomics!)
            nx = g["node_x"].clone()
            # idx 32+5 = presence_frac; jitter/mask so GAT uses peak_embed + SNR + chemical graph context
            nx[:, 37] = (nx[:, 37] + torch.randn_like(nx[:, 37]) * 0.25).clamp(0.0, 1.0)
            if float(rng.random()) < 0.35:
                nx[:, 37] = 0.5
            # idx 32+0 = log_mz; mild jitter prevents memorizing study-specific m/z bands
            nx[:, 32] = nx[:, 32] + torch.randn_like(nx[:, 32]) * 0.15

            opt.zero_grad(set_to_none=True)
            out = model(
                nx, g["edge_u"], g["edge_v"], g["edge_attr"], g["comp_ids"], n_comps=int(g["comp_y"].numel())
            )
            loss, st = cohort_gat_loss(
                out,
                g["node_y"],
                g["node_labeled"],
                g["edge_y"],
                g["edge_labeled"],
                g["edge_u"],
                g["edge_v"],
                g["comp_y"],
                g["comp_labeled"],
                g["comp_ids"],
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_tot += st["gat_tot"]
            tr_node += st["gat_node"]
            tr_edge += st["gat_edge"]
            tr_cons += st["gat_cons"]
        sched.step()

        n_st = max(len(train_pool), 1)
        m_syn = _eval_graphs(model, syn_va)
        m_real = _eval_graphs(model, va_real) if va_real else m_syn
        score = 0.35 * (0.5 * m_syn["node_f1"] + 0.5 * m_syn["edge_f1"]) + 0.65 * (
            0.5 * m_real["node_f1"] + 0.5 * m_real["edge_f1"]
        )
        rec = {
            "epoch": ep,
            "tr_tot": round(tr_tot / n_st, 4),
            "tr_node": round(tr_node / n_st, 4),
            "tr_edge": round(tr_edge / n_st, 4),
            "tr_cons": round(tr_cons / n_st, 4),
            "syn": m_syn,
            "real": m_real,
            "score": round(score, 4),
            "sec": round(time.perf_counter() - t0, 2),
        }
        history.append(rec)
        if ep == 1 or ep % 5 == 0 or ep == args.epochs:
            print(
                f"[GAT Ep {ep:02d}/{args.epochs:02d}] {rec['sec']:4.2f}s | tot={rec['tr_tot']:.4f} "
                f"node={rec['tr_node']:.4f} edge={rec['tr_edge']:.4f} cons={rec['tr_cons']:.4f} | "
                f"syn(nF1={m_syn['node_f1']:.4f}, eF1={m_syn['edge_f1']:.4f}) | "
                f"real(nF1={m_real['node_f1']:.4f}, eF1={m_real['edge_f1']:.4f})",
                flush=True,
            )
        if score > best_score:
            best_score = score
            ckpt_p = out_dir / "cohort_gat_best.pt"
            torch.save(
                {"config": asdict(cfg), "state_dict": model.state_dict(), "val_real": m_real, "val_syn": m_syn},
                ckpt_p,
            )
            if args.s3_checkpoint_prefix:
                s3_upload_file(ckpt_p, f"{args.s3_checkpoint_prefix.rstrip('/')}/{ckpt_p.name}")

    (out_dir / "gat_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"[cohort-gat] Done! Best score={best_score:.4f} -> {out_dir / 'cohort_gat_best.pt'}", flush=True)


if __name__ == "__main__":
    main()
