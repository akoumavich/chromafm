"""End-to-end Phase 1 orchestration: mzML study -> metrology -> MassGrid -> consensus features -> audit."""

from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from chromafm.corpus.schema import InjectionRole, ModalityTag, RunMetadata
from chromafm.extractor.consensus import (
    ConsensusFeature,
    ConsensusResult,
    compute_asymmetry_factor,
    extract_features_from_tensor,
)
from chromafm.extractor.diagnostics import (
    AuditEICOverlay,
    export_feature_outputs,
    export_html_audit,
)
from chromafm.extractor.grouping import (
    PseudospectrumGroup,
    group_degenerate_features,
    link_paired_ms2,
)
from chromafm.extractor.io import MS1Run, MS2Spectrum, load_study
from chromafm.extractor.massgrid import (
    MassGridRow,
    RTWarp,
    RunMassTrack,
    build_aligned_rt_grid,
    build_mass_grid,
    fit_cohort_rt_warps,
    materialize_cohort_tensor_fast,
)
from chromafm.extractor.metrology import StudyMetrology, estimate_study_metrology


@dataclass
class StudyExtraction:
    """Complete output of running the Phase 1 extractor on a cohort of LC-MS1 runs."""

    result: ConsensusResult
    metrology: StudyMetrology
    warps: list[RTWarp]
    groups: list[PseudospectrumGroup]
    paired_ms2: dict[str, MS2Spectrum] = field(default_factory=dict)
    audit_overlays: dict[str, AuditEICOverlay] = field(default_factory=dict)
    timings_sec: dict[str, float] = field(default_factory=dict)


def _dominant_polarity(runs: list[MS1Run]) -> str:
    counts: dict[str, int] = {}
    for r in runs:
        if r.polarity in ("positive", "negative"):
            counts[r.polarity] = counts.get(r.polarity, 0) + 1
    if not counts:
        return "positive"
    return max(counts, key=counts.__getitem__)


def _resolve_checkpoint_path(loc: str | Path, cache_dir: Path | None = None) -> Path:
    """Resolve local checkpoint path or download from s3:// into local cache."""
    s = str(loc)
    if not s.startswith("s3://"):
        p = Path(s)
        if not p.exists():
            raise FileNotFoundError(f"Checkpoint not found: {p}")
        return p
    from chromafm.corpus.worker import s3_download_file

    cdir = cache_dir or Path("/tmp/chromafm_model_cache")
    cdir.mkdir(parents=True, exist_ok=True)
    # Deterministic safe filename from last two path segments
    parts = [x for x in s[5:].split("/") if x]
    fname = "_".join(parts[-2:]) if len(parts) >= 2 else parts[-1]
    dst = cdir / fname
    if not dst.exists():
        s3_download_file(s, dst)
    return dst


def load_phase1_neural_models(
    peak_model_path: str | Path | None = None,
    gat_model_path: str | Path | None = None,
    *,
    device: str = "auto",
) -> tuple[object | None, object | None, object]:
    """Load optional ChromaFM-Peak and Cohort-MassGAT checkpoints (local or s3://)."""
    import torch

    from chromafm.peak_ssl.gat import CohortMassGATConfig, CohortMassGATNet
    from chromafm.peak_ssl.model import ChromaFMPeakConfig, ChromaFMPeakNet

    dev = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device == "auto"
        else torch.device(device)
    )
    peak_m = None
    gat_m = None
    if peak_model_path is not None:
        p = _resolve_checkpoint_path(peak_model_path)
        ckpt = torch.load(p, map_location="cpu", weights_only=False)
        peak_m = ChromaFMPeakNet(ChromaFMPeakConfig(**ckpt["config"])).to(dev).eval()
        peak_m.load_state_dict(ckpt["state_dict"], strict=True)
    if gat_model_path is not None:
        p = _resolve_checkpoint_path(gat_model_path)
        ckpt = torch.load(p, map_location="cpu", weights_only=False)
        gat_m = CohortMassGATNet(CohortMassGATConfig(**ckpt["config"])).to(dev).eval()
        gat_m.load_state_dict(ckpt["state_dict"], strict=True)
    return peak_m, gat_m, dev


def _extract_with_peak_and_gat(
    grid: list[MassGridRow],
    warped_scan_rts: list[np.ndarray],
    aligned_rt: np.ndarray,
    metrology: StudyMetrology,
    *,
    polarity: str,
    peak_model: object,
    gat_model: object | None,
    device: object,
    gat_node_thresh: float = 0.30,
    keep_audit_overlays: bool = True,
    max_overlay_features: int = 80,
    analyzer_id: int = 0,
    chrom_id: int = 0,
    polarity_id: int = 0,
    num_threads: int = 4,
) -> tuple[list[ConsensusFeature], list[PseudospectrumGroup], dict[str, AuditEICOverlay]]:
    """Run ChromaFM-Peak (+ optional Cohort-MassGAT) and convert to full ConsensusFeatures & overlays."""
    from concurrent.futures import ThreadPoolExecutor

    from chromafm.peak_ssl.features import _resample_2d_linear
    from chromafm.peak_ssl.gat import refine_and_annotate_cohort_peaks
    from chromafm.peak_ssl.model import extract_peaks_from_cohort_tensors

    n_runs = len(warped_scan_rts)
    use_gat = gat_model is not None
    all_recs = []
    # Scale MassGrid chunk size inversely with cohort run count so peak RAM stays ~1-2 GB
    # even on 500-5,000 run megastudies (512 tracks for <=62 runs; 36 tracks for 873 runs).
    chunk_sz = max(8, min(512, int(32_000 // max(n_runs, 1))))
    rec_patches: list[np.ndarray] = []
    pad_sec = 1.5 * metrology.median_fwhm_sec
    row_by_tid = {row.track_id: row for row in grid}
    n_thr = max(1, min(int(num_threads), 8))
    mat_pool = ThreadPoolExecutor(max_workers=n_thr) if n_thr > 1 else None

    try:
        for c_start in range(0, len(grid), chunk_sz):
            c_rows = grid[c_start : c_start + chunk_sz]
            if mat_pool is not None and len(c_rows) >= 8:
                tensors = list(
                    mat_pool.map(lambda row: materialize_cohort_tensor_fast(row, warped_scan_rts, aligned_rt, metrology), c_rows)
                )
            else:
                tensors = [materialize_cohort_tensor_fast(row, warped_scan_rts, aligned_rt, metrology) for row in c_rows]
            t_by_id = {t.track_id: t for t in tensors}
            recs = extract_peaks_from_cohort_tensors(
                peak_model,  # type: ignore[arg-type]
                tensors,
                metrology,
                device=device,  # type: ignore[arg-type]
                quality_thresh=0.22 if use_gat else 0.50,
                mask_thresh=0.45,
                apex_thresh=0.32 if use_gat else 0.35,
                min_snr=2.0 if use_gat else 3.0,
                analyzer_id=analyzer_id,
                chrom_id=chrom_id,
                polarity_id=polarity_id,
                track_chunk_size=chunk_sz,
                num_threads=n_thr,
                executor=mat_pool,
            )

            def _build_patch(rec):
                ten = t_by_id.get(rec.track_id)
                if ten is None:
                    return np.zeros((n_runs, 32), dtype=np.float16)
                patch_grid = np.linspace(rec.start_rt_sec, rec.end_rt_sec, 32, dtype=np.float64)
                p = _resample_2d_linear(aligned_rt, ten.intensities, patch_grid, fill_value=0.0, clamp_nonneg=True)
                # Normalize each run's 32-pt patch to [0, 1] in float16 immediately (halves peak RAM on megastudies;
                # exact absolute scale is preserved in sample_areas).
                pmax = np.max(p, axis=-1, keepdims=True)
                nz = pmax > 0.0
                if np.any(nz):
                    p = np.where(nz, p / np.maximum(pmax, 1e-12), 0.0)
                return p.astype(np.float16, copy=False)

            if mat_pool is not None and len(recs) >= 32:
                rec_patches.extend(mat_pool.map(_build_patch, recs))
            else:
                rec_patches.extend(_build_patch(rec) for rec in recs)
            all_recs.extend(recs)
            del tensors, t_by_id, recs
    finally:
        if mat_pool is not None:
            mat_pool.shutdown(wait=True)

    if not all_recs:
        return [], [], {}

    # CRITICAL: extract_peaks_from_cohort_tensors resets local IDs ("PF000000"..) per chunk;
    # assign globally unique IDs across all chunks BEFORE GAT grouping & remapping!
    for i_rec, rec in enumerate(all_recs):
        rec.feature_id = f"PF{i_rec:06d}"

    if use_gat:
        kept_idx, node_probs, _, raw_groups = refine_and_annotate_cohort_peaks(
            gat_model,  # type: ignore[arg-type]
            all_recs,
            metrology,
            polarity=polarity,
            device=device,  # type: ignore[arg-type]
            node_thresh=gat_node_thresh,
        )
        # Map old temporary feature_ids -> kept subset
        old_to_score = {all_recs[i].feature_id: float(node_probs[i]) for i in kept_idx}
        kept_recs = [all_recs[i] for i in kept_idx]
        kept_patches = [rec_patches[i] for i in kept_idx]
        del rec_patches, all_recs
    else:
        kept_recs = all_recs
        kept_patches = rec_patches
        old_to_score = {r.feature_id: float(r.quality_score) for r in kept_recs}
        raw_groups = None

    # Sort deterministically by (mz, apex_rt) and assign clean F00001.. feature IDs
    order = sorted(range(len(kept_recs)), key=lambda i: (kept_recs[i].mz, kept_recs[i].apex_rt_sec))
    old_to_new: dict[str, str] = {}
    features: list[ConsensusFeature] = []
    for new_i, src_i in enumerate(order, start=1):
        rec = kept_recs[src_i]
        new_id = f"F{new_i:05d}"
        old_to_new[rec.feature_id] = new_id
        prof = (
            rec.consensus_profile
            if rec.consensus_profile is not None and rec.consensus_profile.size >= 2
            else np.ones(8, dtype=np.float32)
        )
        prof_rt = (
            rec.profile_rt_sec
            if rec.profile_rt_sec is not None and rec.profile_rt_sec.size == prof.size
            else np.linspace(rec.start_rt_sec, rec.end_rt_sec, prof.size, dtype=np.float64)
        )
        asym = compute_asymmetry_factor(prof_rt, prof.astype(np.float64))
        dqs_val = old_to_score.get(rec.feature_id, float(rec.quality_score))
        features.append(
            ConsensusFeature(
                feature_id=new_id,
                consensus_mz=float(rec.mz),
                apex_rt_sec=float(rec.apex_rt_sec),
                rt_start_sec=float(rec.start_rt_sec),
                rt_end_sec=float(rec.end_rt_sec),
                dqs_score=float(np.clip(dqs_val, 0.0, 1.0)),
                asymmetry_factor=float(asym),
                consensus_profile=prof.astype(np.float32, copy=False),
                sample_areas=rec.sample_areas.astype(np.float64, copy=False),
                sample_micro_shifts_sec=np.zeros(n_runs, dtype=np.float32),
                eic_patches=kept_patches[src_i],
                track_id=int(rec.track_id),
                is_deconvolved=False,
                profile_rt_sec=prof_rt,
                snr=float(rec.snr),
                mz_stability=float(rec.mz_stability),
            )
        )

    # Remap GAT-validated PseudospectrumGroups to new F00001.. IDs (or run upgraded grouping.py if no GAT)
    if raw_groups is not None:
        groups: list[PseudospectrumGroup] = []
        for g in raw_groups:
            new_members = [old_to_new[fid] for fid in g.member_feature_ids if fid in old_to_new]
            if not new_members:
                continue
            new_adducts = {old_to_new[k]: v for k, v in g.inferred_adducts.items() if k in old_to_new}
            new_main = old_to_new.get(g.main_ion_feature_id or "", new_members[0])
            groups.append(
                PseudospectrumGroup(
                    group_id=g.group_id,
                    estimated_neutral_mass=g.estimated_neutral_mass,
                    apex_rt_sec=g.apex_rt_sec,
                    member_feature_ids=new_members,
                    isotope_ratios=g.isotope_ratios,
                    inferred_adducts=new_adducts,
                    charge_state=g.charge_state,
                    main_ion_feature_id=new_main,
                    main_ion_confidence=g.main_ion_confidence,
                )
            )
    else:
        groups = group_degenerate_features(features, metrology, polarity=polarity)

    # Materialize compact raw AuditEICOverlays for top audit features + top multi-ion pseudo-spectra
    audit_overlays: dict[str, AuditEICOverlay] = {}
    if keep_audit_overlays and features:
        f_by_id = {f.feature_id: f for f in features}
        want_ids: list[str] = []
        seen_w: set[str] = set()
        # Prioritize rich multi-ion pseudo-spectra first so MassGAT Fig.3 audit panel has full EICs!
        for grp in sorted(groups, key=lambda g: len(g.member_feature_ids), reverse=True)[:12]:
            if len(grp.member_feature_ids) >= 2:
                for fid in grp.member_feature_ids[:8]:
                    if fid not in seen_w and fid in f_by_id:
                        seen_w.add(fid)
                        want_ids.append(fid)
        # Fill remaining quota with highest-SNR, most-asymmetric, and borderline-DQS features
        by_snr = sorted(features, key=lambda f: f.snr, reverse=True)
        by_asym = sorted(features, key=lambda f: abs(np.log(max(f.asymmetry_factor, 0.1))), reverse=True)
        by_low = sorted(features, key=lambda f: f.dqs_score)
        for pool_f in (by_snr[:max_overlay_features], by_asym[: max_overlay_features // 2], by_low[: max_overlay_features // 3]):
            for f in pool_f:
                if f.feature_id not in seen_w and len(want_ids) < max_overlay_features * 2:
                    seen_w.add(f.feature_id)
                    want_ids.append(f.feature_id)

        # Group wanted features by track_id so each track tensor is materialized at most ONCE!
        by_tid: dict[int, list[ConsensusFeature]] = {}
        for fid in want_ids:
            f = f_by_id[fid]
            by_tid.setdefault(f.track_id, []).append(f)
        for tid, t_feats in by_tid.items():
            row = row_by_tid.get(tid)
            if row is None:
                continue
            ten = materialize_cohort_tensor_fast(row, warped_scan_rts, aligned_rt, metrology)
            for feat in t_feats:
                lo = max(0, int(np.searchsorted(aligned_rt, feat.rt_start_sec - pad_sec, side="left")))
                hi = min(aligned_rt.size, max(lo + 2, int(np.searchsorted(aligned_rt, feat.rt_end_sec + pad_sec, side="right"))))
                audit_overlays[feat.feature_id] = AuditEICOverlay(
                    rt_sec=aligned_rt[lo:hi].copy(),
                    intensities=ten.intensities[:, lo:hi].copy(),
                )

    return features, groups, audit_overlays


def _process_track_chunk(
    args: tuple[
        list[MassGridRow],
        list[np.ndarray],
        np.ndarray,
        StudyMetrology,
        list[InjectionRole],
        float,
        bool,
        int,
    ],
) -> tuple[list[ConsensusFeature], dict[str, AuditEICOverlay]]:
    """Top-level picklable worker executing consensus extraction on a chunk of MassGridRows."""
    rows, warped_scan_rts, aligned_rt, metrology, roles, min_dqs, keep_overlays, max_overlays = args
    chunk_feats: list[ConsensusFeature] = []
    chunk_overlays: dict[str, AuditEICOverlay] = {}
    pad_sec = 1.5 * metrology.median_fwhm_sec

    for row in rows:
        tensor = materialize_cohort_tensor_fast(row, warped_scan_rts, aligned_rt, metrology)
        track_feats = extract_features_from_tensor(
            tensor,
            metrology,
            sample_roles=roles,
            min_dqs=min_dqs,
        )
        if not track_feats:
            continue
        chunk_feats.extend(track_feats)
        if keep_overlays and len(chunk_overlays) < max_overlays:
            for feat in track_feats:
                lo = int(np.searchsorted(aligned_rt, feat.rt_start_sec - pad_sec, side="left"))
                hi = int(np.searchsorted(aligned_rt, feat.rt_end_sec + pad_sec, side="right"))
                lo = max(0, lo)
                hi = min(aligned_rt.size, max(lo + 2, hi))
                chunk_overlays[feat.feature_id] = AuditEICOverlay(
                    rt_sec=aligned_rt[lo:hi].copy(),
                    intensities=tensor.intensities[:, lo:hi].copy(),
                )
    return chunk_feats, chunk_overlays


def extract_study(
    runs: list[MS1Run],
    study_id: str = "study",
    *,
    min_dqs: float = 0.20,
    max_workers: int | None = None,
    keep_audit_overlays: bool = True,
    max_overlay_features: int = 80,
    release_raw_arrays: bool = False,
    metrology: StudyMetrology | None = None,
    precomputed_run_tracks: list[list[RunMassTrack]] | None = None,
    peak_model: object | None = None,
    gat_model: object | None = None,
    peak_model_path: str | Path | None = None,
    gat_model_path: str | Path | None = None,
    peak_device: str = "auto",
    gat_node_thresh: float = 0.30,
) -> StudyExtraction:
    """Run the full parameter-free Phase 1 consensus extraction pipeline on in-memory MS1Runs.

    When `peak_model` or `peak_model_path` is provided, uses `ChromaFM-Peak` (+ optional
    `Cohort-MassGAT` via `gat_model`/`gat_model_path`) for non-Gaussian EIC segmentation,
    collective chemical-graph quality scoring, and directed neutral-mass pseudo-spectra;
    otherwise uses the classic physics consensus & MCR-ALS backend.
    """
    if not runs:
        raise ValueError("extract_study requires at least one MS1Run.")

    n_workers = max_workers if max_workers is not None else min(os.cpu_count() or 1, 8)
    n_workers = max(1, n_workers)

    t_total_start = time.perf_counter()
    timings: dict[str, float] = {}

    # 1. Self-calibrating metrology
    t0 = time.perf_counter()
    if metrology is None:
        metrology = estimate_study_metrology(runs)
    timings["metrology"] = round(time.perf_counter() - t0, 3)

    # 2. m/z-first MassGrid (bounded-RAM multi-process per-run track extraction)
    t0 = time.perf_counter()
    grid = build_mass_grid(
        runs,
        metrology,
        max_workers=n_workers,
        precomputed_run_tracks=precomputed_run_tracks,
    )
    timings["massgrid"] = round(time.perf_counter() - t0, 3)

    # 3. Global monotonic nonlinear RT warping + precompute warped per-run scan RTs once
    t0 = time.perf_counter()
    warps = fit_cohort_rt_warps(runs, grid, metrology)
    aligned_rt = build_aligned_rt_grid(runs, warps, metrology)
    warped_scan_rts = [
        np.asarray(warp.raw_to_aligned(run.scan_rts_sec), dtype=np.float64)
        for run, warp in zip(runs, warps, strict=True)
    ]
    timings["rt_warp"] = round(time.perf_counter() - t0, 3)

    # Guard against runaway profile/noise explosions exhausting RAM on small containers.
    print(
        f"  [extract] {study_id}: {len(runs)} runs | {len(grid)} tracks | "
        f"σ_mz={metrology.mass_error_ppm_median:.2f}ppm, FWHM={metrology.median_fwhm_sec:.2f}s "
        f"(met={timings['metrology']}s, grid={timings['massgrid']}s, warp={timings['rt_warp']}s)",
        flush=True,
    )

    if release_raw_arrays:
        # Free raw MS1 centroid arrays before forking consensus workers (cuts peak RAM by ~50%).
        for r in runs:
            r.mz = np.empty(0, dtype=np.float64)
            r.intensity = np.empty(0, dtype=np.float32)

    roles = [r.role for r in runs]
    polarity = _dominant_polarity(runs)

    # 4. Consensus Peak Extraction: either ChromaFM-Peak (+ Cohort-MassGAT) OR classic Physics Consensus
    t0 = time.perf_counter()
    if peak_model is not None or peak_model_path is not None:
        if peak_model is None:
            peak_model, loaded_gat, dev = load_phase1_neural_models(
                peak_model_path, gat_model_path if gat_model is None else None, device=peak_device
            )
            if gat_model is None:
                gat_model = loaded_gat
        else:
            import torch

            if gat_model is None and gat_model_path is not None:
                _, gat_model, dev = load_phase1_neural_models(None, gat_model_path, device=peak_device)
            else:
                dev = next(peak_model.parameters()).device  # type: ignore[attr-defined]

        all_features, groups, audit_overlays = _extract_with_peak_and_gat(
            grid,
            warped_scan_rts,
            aligned_rt,
            metrology,
            polarity=polarity,
            peak_model=peak_model,
            gat_model=gat_model,
            device=dev,
            gat_node_thresh=gat_node_thresh,
            keep_audit_overlays=keep_audit_overlays,
            max_overlay_features=max_overlay_features,
            num_threads=n_workers,
        )
        timings["consensus"] = round(time.perf_counter() - t0, 3)

        t0 = time.perf_counter()
        paired_ms2 = link_paired_ms2(runs, warps, all_features, metrology)
        timings["grouping_and_ms2"] = round(time.perf_counter() - t0, 3)
    else:
        all_features = []
        temp_overlays: dict[str, AuditEICOverlay] = {}

        # Only pay ProcessPool startup overhead when grid is large enough (>= 250 mass tracks).
        if n_workers > 1 and len(grid) >= 250:
            # Warm up cached Numba JIT kernels once in the parent process before spawning workers.
            _process_track_chunk(
                (
                    grid[:1],
                    warped_scan_rts,
                    aligned_rt,
                    metrology,
                    roles,
                    min_dqs,
                    False,
                    0,
                )
            )
            n_chunks = min(len(grid), n_workers * 4)
            chunk_size = int(np.ceil(len(grid) / n_chunks))
            per_chunk_overlays = max(8, (max_overlay_features * 4) // n_chunks)
            tasks = [
                (
                    grid[i : i + chunk_size],
                    warped_scan_rts,
                    aligned_rt,
                    metrology,
                    roles,
                    min_dqs,
                    keep_audit_overlays,
                    per_chunk_overlays,
                )
                for i in range(0, len(grid), chunk_size)
            ]
            with ProcessPoolExecutor(max_workers=n_workers) as pool:
                futs = [pool.submit(_process_track_chunk, t_item) for t_item in tasks]
                done_chunks = 0
                log_every = max(1, len(futs) // 8)
                for fut in as_completed(futs):
                    c_feats, c_overlays = fut.result()
                    all_features.extend(c_feats)
                    temp_overlays.update(c_overlays)
                    done_chunks += 1
                    if len(grid) >= 1000 and (done_chunks % log_every == 0 or done_chunks == len(futs)):
                        print(
                            f"  [consensus] {study_id}: {done_chunks}/{len(futs)} chunks "
                            f"({len(all_features):,} features, {time.perf_counter() - t0:.1f}s)",
                            flush=True,
                        )
        else:
            c_feats, c_overlays = _process_track_chunk(
                (
                    grid,
                    warped_scan_rts,
                    aligned_rt,
                    metrology,
                    roles,
                    min_dqs,
                    keep_audit_overlays,
                    max_overlay_features * 4,
                )
            )
            all_features.extend(c_feats)
            temp_overlays.update(c_overlays)

        # Assign clean deterministic feature IDs sorted by (m/z, apex_rt).
        all_features.sort(key=lambda f: (f.consensus_mz, f.apex_rt_sec))
        audit_overlays = {}
        for idx, feat in enumerate(all_features, start=1):
            old_id = feat.feature_id
            new_id = f"F{idx:05d}"
            feat.feature_id = new_id
            if old_id in temp_overlays:
                audit_overlays[new_id] = temp_overlays[old_id]

        timings["consensus"] = round(time.perf_counter() - t0, 3)

        # 5. O(N log N) isotope/adduct/loss/dimer grouping & paired DDA MS2 linking
        t0 = time.perf_counter()
        groups = group_degenerate_features(all_features, metrology, polarity=polarity)
        paired_ms2 = link_paired_ms2(runs, warps, all_features, metrology)
        timings["grouping_and_ms2"] = round(time.perf_counter() - t0, 3)

    timings["total"] = round(time.perf_counter() - t_total_start, 3)

    result = ConsensusResult(
        study_id=study_id,
        sample_ids=[r.run_id for r in runs],
        features=all_features,
        sample_roles=roles,
        metrology=metrology,
    )
    return StudyExtraction(
        result=result,
        metrology=metrology,
        warps=warps,
        groups=groups,
        paired_ms2=paired_ms2,
        audit_overlays=audit_overlays,
        timings_sec=timings,
    )


def _build_enriched_run_metadata(
    runs: list[MS1Run],
    study_id: str,
    assay_id: str = "default",
    repository: str = "local",
    catalog_metadata: dict[str, RunMetadata] | None = None,
) -> list[RunMetadata]:
    """Merge Layer 1 mzML PSI-MS headers with Layer 3/4 repository RunMetadata (ISA-Tab/mwTab/Pan-ReDU)."""
    enriched: list[RunMetadata] = []
    for run in runs:
        fname = run.filepath.name if run.filepath is not None else f"{run.run_id}.mzML"
        base = None
        if catalog_metadata:
            base = catalog_metadata.get(fname) or catalog_metadata.get(run.run_id)

        if base is not None:
            meta = base.model_copy(deep=True)
            meta.injection_order = run.injection_order
            meta.was_profile = run.was_profile
            meta.n_ms1_scans = run.n_scans
            meta.n_ms2_scans = len(run.ms2_spectra)
            if run.start_timestamp is not None:
                meta.injection_timestamp = run.start_timestamp
            if run.instrument_model != "unknown":
                meta.modality.instrument_model = run.instrument_model
            if run.mass_analyzer != "unknown":
                meta.modality.mass_analyzer = run.mass_analyzer
            if run.polarity != "unknown":
                meta.modality.polarity = run.polarity
            if len(run.ms2_spectra) > 0:
                meta.modality.has_dda_ms2 = True
            if meta.role == InjectionRole.UNKNOWN:
                meta.role = run.role
            if meta.dilution_factor is None:
                meta.dilution_factor = run.dilution_factor
            enriched.append(meta)
        else:
            enriched.append(
                RunMetadata(
                    run_id=run.run_id,
                    study_id=study_id,
                    assay_id=assay_id,
                    repository=repository,
                    filename=fname,
                    was_profile=run.was_profile,
                    role=run.role,
                    dilution_factor=run.dilution_factor,
                    injection_timestamp=run.start_timestamp,
                    injection_order=run.injection_order,
                    n_ms1_scans=run.n_scans,
                    n_ms2_scans=len(run.ms2_spectra),
                    modality=ModalityTag(
                        instrument_model=run.instrument_model,
                        mass_analyzer=run.mass_analyzer,
                        polarity=run.polarity,
                        has_dda_ms2=len(run.ms2_spectra) > 0,
                    ),
                )
            )
    return enriched


def extract_directory(
    input_dir: Path | str,
    output_dir: Path | str,
    *,
    study_id: str | None = None,
    assay_id: str = "default",
    repository: str = "local",
    catalog_metadata: dict[str, RunMetadata] | None = None,
    min_dqs: float = 0.20,
    max_workers: int = 4,
    audit_max_features: int = 24,
    load_ms2: bool = True,
    force_role: InjectionRole | None = None,
    write_csv: bool = True,
    write_html: bool = True,
    patch_float16: bool = False,
    peak_model_path: str | Path | None = None,
    gat_model_path: str | Path | None = None,
    peak_device: str = "auto",
    gat_node_thresh: float = 0.30,
) -> tuple[StudyExtraction, dict[str, Path]]:
    """Load an mzML study directory, execute Phase 1 extraction, and export tables + metadata + HTML audit."""
    in_path = Path(input_dir)
    out_path = Path(output_dir)
    sid = study_id or in_path.name

    t0 = time.perf_counter()
    runs = load_study(in_path, load_ms2=load_ms2, max_workers=max_workers)
    n_prof = sum(1 for r in runs if r.was_profile)
    total_c = sum(r.n_centroids for r in runs)
    print(
        f"  [io] loaded {len(runs)} runs ({total_c:,} centroids, profile={n_prof}) in {time.perf_counter() - t0:.2f}s",
        flush=True,
    )
    # Apply authoritative roles & dilution factors from repository catalog (ISA-Tab / mwTab / Pan-ReDU) if supplied.
    if catalog_metadata:
        for r in runs:
            fname = r.filepath.name if r.filepath is not None else f"{r.run_id}.mzML"
            cm = catalog_metadata.get(fname) or catalog_metadata.get(r.run_id)
            if cm is not None:
                if cm.role != InjectionRole.UNKNOWN:
                    r.role = cm.role
                if cm.dilution_factor is not None:
                    r.dilution_factor = cm.dilution_factor
    if force_role is not None:
        for r in runs:
            r.role = force_role
    io_sec = round(time.perf_counter() - t0, 3)

    # Capture run metadata BEFORE releasing raw arrays inside extract_study.
    enriched_meta = _build_enriched_run_metadata(
        runs,
        study_id=sid,
        assay_id=assay_id,
        repository=repository,
        catalog_metadata=catalog_metadata,
    )
    dilution_factors = [r.dilution_factor for r in runs]

    extraction = extract_study(
        runs,
        study_id=sid,
        min_dqs=min_dqs,
        max_workers=max_workers,
        keep_audit_overlays=write_html,
        release_raw_arrays=True,
        peak_model_path=peak_model_path,
        gat_model_path=gat_model_path,
        peak_device=peak_device,
        gat_node_thresh=gat_node_thresh,
    )
    extraction.timings_sec["io_read"] = io_sec
    extraction.timings_sec["wall_total"] = round(io_sec + extraction.timings_sec["total"], 3)

    paths = export_feature_outputs(
        extraction.result,
        out_path,
        groups=extraction.groups,
        paired_ms2_ids=set(extraction.paired_ms2.keys()),
        paired_ms2=extraction.paired_ms2,
        run_metadata=enriched_meta,
        timings_sec=extraction.timings_sec,
        dilution_factors=dilution_factors,
        write_csv=write_csv,
        patch_float16=patch_float16,
    )
    if write_html:
        html_path = export_html_audit(
            extraction.result,
            out_path / "audit.html",
            max_features=audit_max_features,
            warps=extraction.warps,
            raw_eic_overlays=extraction.audit_overlays,
            groups=extraction.groups,
            paired_ms2_ids=set(extraction.paired_ms2.keys()),
        )
        paths["audit_html"] = html_path
    return extraction, paths
