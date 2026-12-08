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
) -> StudyExtraction:
    """Run the full parameter-free Phase 1 consensus extraction pipeline on in-memory MS1Runs."""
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

    # 4. Multi-core chunked non-Gaussian consensus segmentation & MCR-ALS
    t0 = time.perf_counter()
    roles = [r.role for r in runs]
    all_features: list[ConsensusFeature] = []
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
    audit_overlays: dict[str, AuditEICOverlay] = {}
    for idx, feat in enumerate(all_features, start=1):
        old_id = feat.feature_id
        new_id = f"F{idx:05d}"
        feat.feature_id = new_id
        if old_id in temp_overlays:
            audit_overlays[new_id] = temp_overlays[old_id]

    timings["consensus"] = round(time.perf_counter() - t0, 3)

    # 5. O(N log N) isotope/adduct degeneracy grouping & paired DDA MS2 linking
    t0 = time.perf_counter()
    polarity = _dominant_polarity(runs)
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
        )
        paths["audit_html"] = html_path
    return extraction, paths
