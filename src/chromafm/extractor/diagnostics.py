"""Interactive HTML EIC visual audit & MZmine/Parquet feature export."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from chromafm.benchmarks.metrics import compute_dilution_linearity, compute_pooled_qc_rsd
from chromafm.corpus.schema import InjectionRole, RunMetadata, runs_to_dataframe
from chromafm.extractor.consensus import ConsensusFeature, ConsensusResult
from chromafm.extractor.grouping import PseudospectrumGroup
from chromafm.extractor.io import MS2Spectrum
from chromafm.extractor.massgrid import RTWarp


@dataclass
class AuditEICOverlay:
    """Compact raw aligned EIC window cached for visual HTML inspection of one feature."""

    rt_sec: np.ndarray  # shape (L,)
    intensities: np.ndarray  # shape (N, L)


_ROLE_COLORS: dict[InjectionRole, str] = {
    InjectionRole.POOLED_QC: "#2563eb",
    InjectionRole.BIOLOGICAL: "#64748b",
    InjectionRole.DILUTION_QC: "#16a34a",
    InjectionRole.BLANK: "#dc2626",
    InjectionRole.REFERENCE_STANDARD: "#9333ea",
    InjectionRole.TECHNICAL_REPLICATE: "#0891b2",
    InjectionRole.UNKNOWN: "#94a3b8",
}


def build_feature_dataframe(
    result: ConsensusResult,
    groups: list[PseudospectrumGroup] | None = None,
    paired_ms2_ids: set[str] | None = None,
) -> pd.DataFrame:
    """Convert ConsensusResult into an MZmine-compatible tabular DataFrame."""
    feat_to_group: dict[str, str] = {}
    feat_to_adduct: dict[str, str] = {}
    feat_to_neutral: dict[str, float | None] = {}
    if groups:
        for grp in groups:
            for fid in grp.member_feature_ids:
                feat_to_group[fid] = grp.group_id
                feat_to_adduct[fid] = grp.inferred_adducts.get(fid, "")
                feat_to_neutral[fid] = grp.estimated_neutral_mass

    feats = result.features
    n_f = len(feats)
    cols: dict[str, object] = {
        "id": np.arange(1, n_f + 1, dtype=np.int64),
        "feature_id": [f.feature_id for f in feats],
        "mz": np.round(np.fromiter((f.consensus_mz for f in feats), dtype=np.float64, count=n_f), 6),
        "rt": np.round(np.fromiter((f.apex_rt_sec / 60.0 for f in feats), dtype=np.float64, count=n_f), 4),
        "rt_sec": np.round(np.fromiter((f.apex_rt_sec for f in feats), dtype=np.float64, count=n_f), 3),
        "rt_start_sec": np.round(np.fromiter((f.rt_start_sec for f in feats), dtype=np.float64, count=n_f), 3),
        "rt_end_sec": np.round(np.fromiter((f.rt_end_sec for f in feats), dtype=np.float64, count=n_f), 3),
        "dqs": np.round(np.fromiter((f.dqs_score for f in feats), dtype=np.float32, count=n_f), 4),
        "asymmetry": np.round(np.fromiter((f.asymmetry_factor for f in feats), dtype=np.float32, count=n_f), 3),
        "snr": np.round(np.fromiter((f.snr for f in feats), dtype=np.float32, count=n_f), 2),
        "mz_stability": np.round(np.fromiter((f.mz_stability for f in feats), dtype=np.float32, count=n_f), 4),
        "is_deconvolved": np.fromiter((bool(f.is_deconvolved) for f in feats), dtype=bool, count=n_f),
        "max_abs_shift_sec": np.round(
            np.fromiter(
                (float(np.max(np.abs(f.sample_micro_shifts_sec))) if f.sample_micro_shifts_sec.size > 0 else 0.0 for f in feats),
                dtype=np.float32,
                count=n_f,
            ),
            3,
        ),
        "group_id": [feat_to_group.get(f.feature_id, "") for f in feats],
        "adduct": [feat_to_adduct.get(f.feature_id, "") for f in feats],
        "neutral_mass": [feat_to_neutral.get(f.feature_id) for f in feats],
        "has_paired_ms2": np.fromiter(
            ((f.feature_id in paired_ms2_ids) if paired_ms2_ids else False for f in feats),
            dtype=bool,
            count=n_f,
        ),
    }
    if n_f > 0 and result.sample_ids:
        area_mat = np.vstack([f.sample_areas.astype(np.float32, copy=False) for f in feats])
        for s_idx, sid in enumerate(result.sample_ids):
            cols[f"datafile:{sid}:area"] = area_mat[:, s_idx]
    else:
        for sid in result.sample_ids:
            cols[f"datafile:{sid}:area"] = np.empty(0, dtype=np.float32)

    return pd.DataFrame(cols)


def export_paired_ms2(
    features: list[ConsensusFeature],
    paired_ms2: dict[str, MS2Spectrum],
    output_path: Path,
) -> Path:
    """Write linked representative DDA MS2 spectra to Parquet for downstream GPU DreaMS encoding."""
    feat_map = {f.feature_id: f for f in features}
    rows: list[dict[str, object]] = []
    for fid, spec in sorted(paired_ms2.items()):
        feat = feat_map.get(fid)
        rows.append(
            {
                "feature_id": fid,
                "consensus_mz": float(feat.consensus_mz) if feat else float(spec.precursor_mz),
                "apex_rt_sec": float(feat.apex_rt_sec) if feat else float(spec.rt_sec),
                "precursor_mz": float(spec.precursor_mz),
                "ms2_rt_sec": float(spec.rt_sec),
                "collision_energy": float(spec.collision_energy) if spec.collision_energy is not None else None,
                "n_fragments": int(spec.mz.size),
                "fragment_mzs": spec.mz.astype(np.float64).tolist(),
                "fragment_intensities": spec.intensity.astype(np.float32).tolist(),
            }
        )
    if rows:
        df = pd.DataFrame(rows)
    else:
        df = pd.DataFrame(
            {
                "feature_id": pd.Series(dtype="string"),
                "consensus_mz": pd.Series(dtype="float64"),
                "apex_rt_sec": pd.Series(dtype="float64"),
                "precursor_mz": pd.Series(dtype="float64"),
                "ms2_rt_sec": pd.Series(dtype="float64"),
                "collision_energy": pd.Series(dtype="float64"),
                "n_fragments": pd.Series(dtype="int64"),
                "fragment_mzs": pd.Series(dtype="object"),
                "fragment_intensities": pd.Series(dtype="object"),
            }
        )
    df.to_parquet(output_path, index=False)
    return output_path


def export_feature_outputs(
    result: ConsensusResult,
    output_dir: Path | str,
    *,
    groups: list[PseudospectrumGroup] | None = None,
    paired_ms2_ids: set[str] | None = None,
    paired_ms2: dict[str, MS2Spectrum] | None = None,
    run_metadata: list[RunMetadata] | None = None,
    timings_sec: dict[str, float] | None = None,
    dilution_factors: list[float | None] | None = None,
    write_csv: bool = True,
    patch_float16: bool = False,
) -> dict[str, Path]:
    """Write Parquet feature table, optional MZmine CSV, 32-pt EIC patches, and JSON summary."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    df = build_feature_dataframe(result, groups=groups, paired_ms2_ids=paired_ms2_ids)
    parquet_path = out / "features.parquet"
    df.to_parquet(parquet_path, index=False)
    csv_path: Path | None = None
    if write_csv:
        csv_path = out / "features_mzmine.csv"
        df.to_csv(csv_path, index=False)

    # Save compact 32-pt EIC patches for Phase 2 tokenization (streaming float16 avoids 3x RAM spikes on megastudies).
    patches_path = out / "eic_patches.npz"
    n_f = len(result.features)
    n_s = len(result.sample_ids)
    has_patches = n_f > 0 and result.features[0].eic_patches is not None
    if patch_float16:
        patches_save = np.zeros((n_f, n_s, 32), dtype=np.float16)
        if has_patches:
            for f_i, feat in enumerate(result.features):
                p = feat.eic_patches
                if p is None:
                    continue
                if p.dtype == np.float16:
                    patches_save[f_i] = p
                else:
                    pmax = np.max(p, axis=-1, keepdims=True)
                    patches_save[f_i] = np.where(pmax > 0.0, p / np.maximum(pmax, 1e-12), 0.0).astype(np.float16)
    else:
        if has_patches:
            patches_save = np.stack([f.eic_patches.astype(np.float32, copy=False) for f in result.features], axis=0)
        else:
            patches_save = np.zeros((n_f, n_s, 32), dtype=np.float32)

    np.savez_compressed(
        patches_path,
        eic_patches=patches_save,
        feature_ids=np.array([f.feature_id for f in result.features]),
        sample_ids=np.array(result.sample_ids),
        consensus_mz=np.array([f.consensus_mz for f in result.features], dtype=np.float64),
        apex_rt_sec=np.array([f.apex_rt_sec for f in result.features], dtype=np.float64),
        dqs_score=np.array([f.dqs_score for f in result.features], dtype=np.float32),
        sample_areas=np.stack([f.sample_areas for f in result.features], axis=0)
        if result.features
        else np.zeros((0, len(result.sample_ids)), dtype=np.float64),
    )

    # Compute automated QC & dilution benchmark summary if applicable.
    qc_summary: dict[str, float | int | None] = {}
    if result.features and result.sample_roles:
        area_mat = np.stack([f.sample_areas for f in result.features], axis=1)  # (N, F)
        qc_idx = [i for i, r in enumerate(result.sample_roles) if r == InjectionRole.POOLED_QC]
        if len(qc_idx) >= 2:
            qc_mat = area_mat[qc_idx]
            rsd = compute_pooled_qc_rsd(qc_mat)
            fin_rsd = rsd[np.isfinite(rsd)]
            qc_summary["n_pooled_qcs"] = len(qc_idx)
            qc_summary["pooled_qc_median_rsd"] = float(np.median(fin_rsd)) if fin_rsd.size > 0 else None
            qc_summary["pooled_qc_frac_rsd_lt_20pct"] = (
                float(np.mean(fin_rsd < 0.20)) if fin_rsd.size > 0 else None
            )
            # Standard metabolomics reporting: features detected in >= 80% of pooled QCs.
            pres_frac = np.mean(qc_mat > 0.0, axis=0)
            pres_mask = (pres_frac >= 0.80) & np.isfinite(rsd)
            dqs_arr = np.array([f.dqs_score for f in result.features], dtype=np.float64)
            hq_mask = pres_mask & (dqs_arr >= 0.70)
            qc_summary["pooled_qc_n_present_80pct"] = int(np.sum(pres_mask))
            qc_summary["pooled_qc_median_rsd_present"] = (
                float(np.median(rsd[pres_mask])) if np.any(pres_mask) else None
            )
            qc_summary["pooled_qc_frac_rsd_lt_20pct_present"] = (
                float(np.mean(rsd[pres_mask] < 0.20)) if np.any(pres_mask) else None
            )
            qc_summary["pooled_qc_n_hq_present"] = int(np.sum(hq_mask))
            qc_summary["pooled_qc_median_rsd_hq"] = (
                float(np.median(rsd[hq_mask])) if np.any(hq_mask) else None
            )
        if dilution_factors is not None:
            dil_pairs = [(i, d) for i, d in enumerate(dilution_factors) if d is not None and d > 0]
            if len(dil_pairs) >= 3:
                d_idx = [p[0] for p in dil_pairs]
                d_fac = np.array([p[1] for p in dil_pairs], dtype=np.float64)
                if np.std(d_fac) > 0:
                    r2 = compute_dilution_linearity(area_mat[d_idx], d_fac)
                    fin_r2 = r2[np.isfinite(r2)]
                    qc_summary["n_dilution_runs"] = len(dil_pairs)
                    qc_summary["dilution_median_r2"] = float(np.median(fin_r2)) if fin_r2.size > 0 else None
                    qc_summary["dilution_frac_r2_gt_095"] = (
                        float(np.mean(fin_r2 > 0.95)) if fin_r2.size > 0 else None
                    )

    summary = {
        "study_id": result.study_id,
        "n_samples": len(result.sample_ids),
        "n_features": len(result.features),
        "n_deconvolved_features": sum(1 for f in result.features if f.is_deconvolved),
        "n_groups": len(groups) if groups else 0,
        "n_paired_ms2": len(paired_ms2_ids) if paired_ms2_ids else 0,
        "median_dqs": float(np.median([f.dqs_score for f in result.features])) if result.features else 0.0,
        "median_asymmetry": float(np.median([f.asymmetry_factor for f in result.features]))
        if result.features
        else 1.0,
        "metrology": (
            {
                "mass_error_ppm_median": result.metrology.mass_error_ppm_median,
                "mass_error_ppm_p95": result.metrology.mass_error_ppm_p95,
                "noise_floor_mad": result.metrology.noise_floor_mad,
                "median_fwhm_sec": result.metrology.median_fwhm_sec,
                "scan_rate_hz": result.metrology.scan_rate_hz,
                "analyzer_scaling_exponent": result.metrology.analyzer_scaling_exponent,
            }
            if result.metrology
            else None
        ),
        "qc_metrics": qc_summary,
        "timings_sec": timings_sec or {},
    }
    summary_path = out / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    outputs: dict[str, Path] = {
        "parquet": parquet_path,
        "patches": patches_path,
        "summary": summary_path,
    }
    if csv_path is not None:
        outputs["csv"] = csv_path
    if paired_ms2 is not None:
        outputs["paired_ms2"] = export_paired_ms2(result.features, paired_ms2, out / "paired_ms2.parquet")
    if run_metadata is not None:
        meta_path = out / "runs_metadata.parquet"
        runs_to_dataframe(run_metadata).to_parquet(meta_path, index=False)
        outputs["runs_metadata"] = meta_path
    return outputs


def _select_audit_features(features: list[ConsensusFeature], max_features: int) -> list[ConsensusFeature]:
    """Pick a balanced diagnostic panel: intense, severely asymmetric, deconvolved, and borderline DQS."""
    if len(features) <= max_features:
        return list(features)

    chosen_ids: set[str] = set()
    panel: list[ConsensusFeature] = []

    def _add_sorted(cands: list[ConsensusFeature], quota: int) -> None:
        added = 0
        for f in cands:
            if f.feature_id not in chosen_ids and len(panel) < max_features:
                chosen_ids.add(f.feature_id)
                panel.append(f)
                added += 1
                if added >= quota:
                    break

    q_deconv = max(2, max_features // 4)
    q_asym = max(2, max_features // 4)
    q_top = max(2, max_features // 3)
    q_low = max(1, max_features - q_deconv - q_asym - q_top)

    _add_sorted(
        sorted([f for f in features if f.is_deconvolved], key=lambda f: f.snr, reverse=True),
        q_deconv,
    )
    _add_sorted(
        sorted(features, key=lambda f: abs(np.log(max(f.asymmetry_factor, 0.1))), reverse=True),
        q_asym,
    )
    _add_sorted(sorted(features, key=lambda f: float(np.max(f.sample_areas)), reverse=True), q_top)
    _add_sorted(sorted(features, key=lambda f: f.dqs_score), q_low)
    # Top up with highest SNR if quotas didn't fill max_features.
    _add_sorted(sorted(features, key=lambda f: f.snr, reverse=True), max_features - len(panel))
    return panel


def _compute_feature_qc_cvs(result: ConsensusResult) -> np.ndarray:
    """Compute per-feature Pooled-QC CV (NaN if <3 Pooled QCs detected)."""
    n_f = len(result.features)
    cvs = np.full(n_f, np.nan, dtype=np.float64)
    if n_f == 0 or not result.sample_roles:
        return cvs
    qc_idx = [i for i, r in enumerate(result.sample_roles) if r == InjectionRole.POOLED_QC]
    if len(qc_idx) < 3:
        return cvs
    for i, feat in enumerate(result.features):
        qa = np.asarray(feat.sample_areas, dtype=np.float64)[qc_idx]
        vals = qa[qa > 0.0]
        if vals.size >= max(3, len(qc_idx) // 2):
            mu = float(np.mean(vals))
            if mu > 0.0:
                cvs[i] = float(np.std(vals, ddof=1) / mu)
    return cvs


def _adduct_badge_color(adduct: str) -> str:
    low = adduct.lower()
    if "m+1" in low or "m+2" in low or "13c" in low or "34s" in low:
        return "#16a34a"  # green: isotope
    if "2m" in low:
        return "#ea580c"  # orange: dimer
    if "-h2o" in low or "-nh3" in low or "-co" in low or "-c2h2o" in low or "-hcooh" in low:
        return "#9333ea"  # purple: in-source loss
    if low in ("[m+h]+", "[m-h]-"):
        return "#111827"  # dark: main ion
    return "#2563eb"  # blue: adduct


def export_html_audit(
    result: ConsensusResult,
    output_html: Path | str,
    max_features: int = 24,
    *,
    warps: list[RTWarp] | None = None,
    raw_eic_overlays: dict[str, AuditEICOverlay] | None = None,
    groups: list[PseudospectrumGroup] | None = None,
    paired_ms2_ids: set[str] | None = None,
    include_plotlyjs: str | bool = "cdn",
) -> Path:
    """Render an MZmine + MassGAT-style interactive HTML visual audit workbench.

    Includes:
      1. Metrology & Pooled-QC KPI summary cards.
      2. Interactive MZmine-style searchable/filterable feature table with click-to-inspect
         multi-sample aligned EIC overlay, shaded consensus bounds, and per-sample area profile.
      3. Interactive MassGAT Fig. 3-style Pseudo-Spectrum Inspector (stick m/z spectrum +
         co-eluting EIC profiles + weighted neutral mass & directed adduct/isotope/loss links).
      4. Global RT warping curves, m/z vs RT feature map, and QC CV / USP asymmetry distributions.
    """
    out = Path(output_html)
    out.parent.mkdir(parents=True, exist_ok=True)

    feat_to_group: dict[str, PseudospectrumGroup] = {}
    if groups:
        for grp in groups:
            for fid in grp.member_feature_ids:
                feat_to_group[fid] = grp

    qc_cvs = _compute_feature_qc_cvs(result)
    feat_idx_map = {f.feature_id: i for i, f in enumerate(result.features)}
    roles = (
        result.sample_roles
        if len(result.sample_roles) == len(result.sample_ids)
        else [InjectionRole.BIOLOGICAL] * len(result.sample_ids)
    )
    max_traces = min(len(result.sample_ids), 18)
    trace_indices = (
        np.linspace(0, len(result.sample_ids) - 1, max_traces, dtype=int).tolist()
        if len(result.sample_ids) > 0
        else []
    )
    sample_names_sub = [result.sample_ids[i] for i in trace_indices]
    sample_roles_sub = [roles[i].value for i in trace_indices]
    sample_colors_sub = [_ROLE_COLORS.get(roles[i], "#64748b") for i in trace_indices]

    # Build compact JSON payload for MZmine click-to-inspect feature table (up to 120 diverse features)
    browser_feats: list[ConsensusFeature] = []
    seen_bf: set[str] = set()
    if raw_eic_overlays:
        # Include all features with cached raw overlays first (sorted by DQS * log1p(SNR))
        ov_feats = [f for f in result.features if f.feature_id in raw_eic_overlays]
        ov_feats.sort(key=lambda f: f.dqs_score * np.log1p(max(f.snr, 0.0)), reverse=True)
        for f in ov_feats[:120]:
            seen_bf.add(f.feature_id)
            browser_feats.append(f)
    for f in _select_audit_features(result.features, max_features=max(max_features, 60)):
        if f.feature_id not in seen_bf and len(browser_feats) < 120:
            seen_bf.add(f.feature_id)
            browser_feats.append(f)

    browser_payload: list[dict[str, object]] = []
    for feat in browser_feats:
        f_i = feat_idx_map.get(feat.feature_id, -1)
        cv_val = float(qc_cvs[f_i]) if (f_i >= 0 and np.isfinite(qc_cvs[f_i])) else None
        grp = feat_to_group.get(feat.feature_id)
        adduct_lbl = grp.inferred_adducts.get(feat.feature_id, "") if grp else ""
        ov = raw_eic_overlays.get(feat.feature_id) if raw_eic_overlays else None

        if ov is not None and ov.rt_sec.size >= 2:
            rt_arr = np.round(ov.rt_sec, 2).tolist()
            traces_y = [np.round(ov.intensities[s_i], 1).tolist() for s_i in trace_indices]
            max_y = max((float(np.max(ov.intensities[s_i])) for s_i in trace_indices), default=1.0)
        elif feat.eic_patches is not None and feat.eic_patches.size > 0:
            rt_arr = np.round(np.linspace(feat.rt_start_sec, feat.rt_end_sec, feat.eic_patches.shape[1]), 2).tolist()
            traces_y = [np.round(feat.eic_patches[s_i], 1).tolist() for s_i in trace_indices]
            max_y = max((float(np.max(feat.eic_patches[s_i])) for s_i in trace_indices), default=1.0)
        else:
            rt_arr = [round(feat.rt_start_sec, 2), round(feat.apex_rt_sec, 2), round(feat.rt_end_sec, 2)]
            traces_y = [[0.0, 0.0, 0.0] for _ in trace_indices]
            max_y = 1.0

        prof_rt: list[float] = []
        prof_y: list[float] = []
        if feat.consensus_profile is not None and feat.consensus_profile.size > 1:
            prt = (
                feat.profile_rt_sec
                if feat.profile_rt_sec is not None and feat.profile_rt_sec.size == feat.consensus_profile.size
                else np.linspace(feat.rt_start_sec, feat.rt_end_sec, feat.consensus_profile.size)
            )
            pmax = float(np.max(feat.consensus_profile))
            prof_rt = np.round(prt, 2).tolist()
            prof_y = np.round(feat.consensus_profile * (max(max_y, 1.0) / max(pmax, 1e-12)), 1).tolist()

        areas_sub = [round(float(feat.sample_areas[s_i]), 1) for s_i in trace_indices] if feat.sample_areas.size else []
        browser_payload.append(
            {
                "id": feat.feature_id,
                "mz": round(float(feat.consensus_mz), 5),
                "rt": round(float(feat.apex_rt_sec), 2),
                "rt_start": round(float(feat.rt_start_sec), 2),
                "rt_end": round(float(feat.rt_end_sec), 2),
                "dqs": round(float(feat.dqs_score), 3),
                "snr": round(float(feat.snr), 1),
                "asym": round(float(feat.asymmetry_factor), 2),
                "qc_cv": round(cv_val * 100.0, 1) if cv_val is not None else None,
                "group": grp.group_id if grp else "",
                "group_size": len(grp.member_feature_ids) if grp else 1,
                "adduct": adduct_lbl,
                "neutral_mass": round(float(grp.estimated_neutral_mass), 4)
                if (grp and grp.estimated_neutral_mass is not None)
                else None,
                "ms2": bool(paired_ms2_ids and feat.feature_id in paired_ms2_ids),
                "rt_grid": rt_arr,
                "traces_y": traces_y,
                "prof_rt": prof_rt,
                "prof_y": prof_y,
                "areas": areas_sub,
            }
        )

    # Build MassGAT Fig. 3-style Pseudo-Spectrum Inspector payload (top 16 multi-ion components)
    pseudo_payload: list[dict[str, object]] = []
    if groups:
        feat_by_id = {f.feature_id: f for f in result.features}
        rich_groups = [g for g in groups if len(g.member_feature_ids) >= 2]
        rich_groups.sort(
            key=lambda g: (
                len(g.member_feature_ids),
                sum(float(np.mean(feat_by_id[fid].sample_areas)) for fid in g.member_feature_ids if fid in feat_by_id),
            ),
            reverse=True,
        )
        for grp in rich_groups[:16]:
            ions = []
            for fid in grp.member_feature_ids[:12]:
                f = feat_by_id.get(fid)
                if f is None:
                    continue
                add_lbl = grp.inferred_adducts.get(fid, "")
                prt = (
                    f.profile_rt_sec
                    if f.profile_rt_sec is not None and f.profile_rt_sec.size == f.consensus_profile.size
                    else np.linspace(f.rt_start_sec, f.rt_end_sec, max(f.consensus_profile.size, 2))
                )
                py = f.consensus_profile if f.consensus_profile.size > 1 else np.array([0.0, 1.0])
                pmax = float(np.max(py))
                py_norm = (py / max(pmax, 1e-12)) if pmax > 0 else py
                ions.append(
                    {
                        "id": fid,
                        "mz": round(float(f.consensus_mz), 5),
                        "area": round(float(np.mean(np.maximum(f.sample_areas, 0.0))), 1),
                        "dqs": round(float(f.dqs_score), 3),
                        "adduct": add_lbl or "ion",
                        "is_main": fid == grp.main_ion_feature_id,
                        "color": _adduct_badge_color(add_lbl),
                        "prof_rt": np.round(prt, 2).tolist(),
                        "prof_y": np.round(py_norm, 3).tolist(),
                    }
                )
            if len(ions) >= 2:
                pseudo_payload.append(
                    {
                        "group_id": grp.group_id,
                        "neutral_mass": round(float(grp.estimated_neutral_mass), 4)
                        if grp.estimated_neutral_mass is not None
                        else None,
                        "rt": round(float(grp.apex_rt_sec), 2),
                        "n_ions": len(grp.member_feature_ids),
                        "confidence": round(float(grp.main_ion_confidence), 3),
                        "iso_ratios": {k: round(float(v), 3) for k, v in grp.isotope_ratios.items()},
                        "ions": ions,
                    }
                )

    sections_html: list[str] = []
    plotly_loaded = False

    def _plotly_tag() -> str | bool:
        nonlocal plotly_loaded
        if not plotly_loaded:
            plotly_loaded = True
            return include_plotlyjs
        return False

    # 1. Global Feature Map + QC CV & Asymmetry Distribution
    if result.features:
        fin_cvs = qc_cvs[np.isfinite(qc_cvs)] * 100.0
        has_qc_hist = fin_cvs.size >= 5
        fig_land = make_subplots(
            rows=1,
            cols=2,
            subplot_titles=(
                "Feature Map (Aligned RT vs m/z, colored by GAT/DQS)",
                "Pooled-QC CV% Distribution" if has_qc_hist else "USP Peak Asymmetry Factor Distribution",
            ),
            column_widths=[0.62, 0.38],
        )
        feats_plot = result.features
        if len(feats_plot) > 5000:
            order = np.argsort([f.snr for f in feats_plot])[::-1][:5000]
            feats_plot = [feats_plot[int(i)] for i in order]
        mzs = [round(f.consensus_mz, 4) for f in feats_plot]
        rts = [round(f.apex_rt_sec, 1) for f in feats_plot]
        dqss = [round(f.dqs_score, 3) for f in feats_plot]
        hover = [
            f"{f.feature_id}<br>m/z={f.consensus_mz:.4f}<br>RT={f.apex_rt_sec:.1f}s"
            f"<br>DQS={f.dqs_score:.2f} | As={f.asymmetry_factor:.2f} | SNR={f.snr:.1f}"
            for f in feats_plot
        ]
        fig_land.add_trace(
            go.Scattergl(
                x=rts,
                y=mzs,
                mode="markers",
                marker=dict(size=6, color=dqss, colorscale="Viridis", cmin=0, cmax=1, showscale=True),
                text=hover,
                hoverinfo="text",
                showlegend=False,
            ),
            row=1,
            col=1,
        )
        if has_qc_hist:
            fig_land.add_trace(
                go.Histogram(x=np.clip(fin_cvs, 0.0, 100.0), nbinsx=35, marker_color="#2563eb", showlegend=False),
                row=1,
                col=2,
            )
            fig_land.add_vline(x=20.0, line_dash="dash", line_color="#16a34a", row=1, col=2)
            fig_land.update_xaxes(title_text="Pooled-QC CV (%) — dashed = 20% FDA threshold", row=1, col=2)
        else:
            asyms = [round(f.asymmetry_factor, 2) for f in feats_plot]
            fig_land.add_trace(
                go.Histogram(x=asyms, nbinsx=30, marker_color="#2563eb", showlegend=False),
                row=1,
                col=2,
            )
            fig_land.update_xaxes(title_text="Asymmetry Factor A_s (1.0 = symmetric, >1 = tailing)", row=1, col=2)
        fig_land.update_xaxes(title_text="Aligned RT (s)", row=1, col=1)
        fig_land.update_yaxes(title_text="Consensus m/z", row=1, col=1)
        fig_land.update_yaxes(title_text="Count", row=1, col=2)
        fig_land.update_layout(height=360, template="plotly_white", margin=dict(l=55, r=25, t=45, b=45))
        sections_html.append(fig_land.to_html(full_html=False, include_plotlyjs=_plotly_tag()))

    # 2. RT Warp plot (if available).
    if warps:
        fig_warp = go.Figure()
        for w in warps[:40]:
            shifts = w.knots_aligned - w.knots_raw
            fig_warp.add_trace(
                go.Scatter(
                    x=w.knots_raw,
                    y=shifts,
                    mode="lines",
                    name=f"{w.run_id} (MAD={w.residual_mad_sec:.2f}s)",
                    opacity=0.8,
                )
            )
        fig_warp.update_layout(
            title="Global Nonlinear Monotonic RT Warping Curves (Aligned - Raw RT)",
            xaxis_title="Raw Retention Time (s)",
            yaxis_title="RT Shift ΔRT (s)",
            height=320,
            template="plotly_white",
            margin=dict(l=55, r=25, t=45, b=45),
        )
        sections_html.append(fig_warp.to_html(full_html=False, include_plotlyjs=_plotly_tag()))

    # Build interactive MZmine Feature Workbench + MassGAT Pseudo-Spectrum HTML sections
    workbench_html = ""
    if browser_payload:
        plotly_script_head = ""
        if not plotly_loaded and include_plotlyjs == "cdn":
            plotly_script_head = '<script src="https://cdn.plot.ly/plotly-2.32.0.min.js"></script>'
            plotly_loaded = True
        pseudo_block = ""
        if pseudo_payload:
            pseudo_block = """
  <div class="panel">
    <div class="panel-hdr">
      <div>
        <h2 style="margin:0;font-size:17px;">MassGAT Pseudo-Spectrum &amp; Neutral-Mass Inspector</h2>
        <div class="sub" style="margin:2px 0 0 0;">Directed chemical componentization (isotopes, adducts, in-source losses, dimers) with aligned co-eluting EIC profiles.</div>
      </div>
      <select id="pseudoSelect" class="ctrl" style="min-width:340px;"></select>
    </div>
    <div id="pseudoMeta" class="meta-bar"></div>
    <div class="grid2">
      <div id="pseudoSpecPlot" style="height:340px;"></div>
      <div id="pseudoEicPlot" style="height:340px;"></div>
    </div>
  </div>"""

        workbench_html = f"""{plotly_script_head}
  <div class="panel">
    <div class="panel-hdr">
      <div>
        <h2 style="margin:0;font-size:17px;">MZmine-Style Interactive Feature &amp; EIC Workbench</h2>
        <div class="sub" style="margin:2px 0 0 0;">Filter or click any feature row to inspect raw multi-sample EIC overlays, consensus boundaries, and per-run area reproducibility.</div>
      </div>
      <div class="controls">
        <input id="featSearch" class="ctrl" type="text" placeholder="Search ID, m/z, adduct, group..." />
        <label class="ctrl-lbl">Min DQS <input id="minDqs" type="range" min="0" max="1" step="0.05" value="0" /> <span id="minDqsVal">0.00</span></label>
        <label class="ctrl-lbl"><input id="ms2Only" type="checkbox" /> MS2 only</label>
        <label class="ctrl-lbl"><input id="multiIonOnly" type="checkbox" /> Multi-ion groups</label>
      </div>
    </div>
    <div class="workbench">
      <div class="tbl-wrap">
        <table id="featTable">
          <thead>
            <tr>
              <th>ID</th><th>m/z</th><th>RT(s)</th><th>DQS</th><th>QC CV%</th><th>SNR</th><th>Adduct</th><th>M_neut</th><th>MS2</th>
            </tr>
          </thead>
          <tbody id="featTbody"></tbody>
        </table>
      </div>
      <div class="inspector">
        <div id="eicTitle" class="meta-bar">Click a feature row to inspect its aligned EICs.</div>
        <div id="eicPlot" style="height:300px;"></div>
        <div id="areaPlot" style="height:170px;"></div>
      </div>
    </div>
  </div>
  {pseudo_block}
  <script>
    const SAMPLES = {json.dumps({"names": sample_names_sub, "roles": sample_roles_sub, "colors": sample_colors_sub})};
    const FEATURES = {json.dumps(browser_payload)};
    const PSEUDOS = {json.dumps(pseudo_payload)};
    let activeId = FEATURES.length ? FEATURES[0].id : null;

    function renderFeature(f) {{
      activeId = f.id;
      document.querySelectorAll('#featTbody tr').forEach(tr => tr.classList.toggle('active', tr.dataset.id === f.id));
      const cvTxt = f.qc_cv !== null ? f.qc_cv.toFixed(1) + '%' : 'N/A';
      const nmTxt = f.neutral_mass !== null ? f.neutral_mass.toFixed(4) + ' Da' : '—';
      document.getElementById('eicTitle').innerHTML =
        `<b>${{f.id}}</b> | m/z <b>${{f.mz.toFixed(5)}}</b> | RT <b>${{f.rt.toFixed(2)}}s</b> [${{f.rt_start}}–${{f.rt_end}}s] | ` +
        `DQS=<b>${{f.dqs.toFixed(3)}}</b> | QC CV=<b>${{cvTxt}}</b> | As=${{f.asym}} | ` +
        `Group=<b>${{f.group || '—'}}</b> (${{f.adduct || 'ion'}}, M=${{nmTxt}})` + (f.ms2 ? ' | <span class="badge">DDA MS2</span>' : '');
      const traces = f.traces_y.map((ys, idx) => ({{
        x: f.rt_grid, y: ys, mode: 'lines', name: `${{SAMPLES.names[idx]}} (${{SAMPLES.roles[idx]}})`,
        line: {{ width: SAMPLES.roles[idx] === 'pooled_qc' ? 2.0 : 1.2, color: SAMPLES.colors[idx] }},
        opacity: SAMPLES.roles[idx] === 'pooled_qc' ? 0.9 : 0.55
      }}));
      if (f.prof_rt.length > 1) {{
        traces.push({{
          x: f.prof_rt, y: f.prof_y, mode: 'lines', name: 'Consensus h(t)',
          line: {{ width: 2.6, color: '#111827', dash: 'dash' }}
        }});
      }}
      Plotly.newPlot('eicPlot', traces, {{
        margin: {{ l: 55, r: 15, t: 18, b: 38 }},
        xaxis: {{ title: 'Aligned RT (s)' }},
        yaxis: {{ title: 'Intensity' }},
        showlegend: false,
        template: 'plotly_white',
        shapes: [{{
          type: 'rect', xref: 'x', yref: 'paper', x0: f.rt_start, x1: f.rt_end, y0: 0, y1: 1,
          fillcolor: 'rgba(37,99,235,0.09)', line: {{ color: '#2563eb', width: 1, dash: 'dot' }}
        }}]
      }}, {{ responsive: true }});

      Plotly.newPlot('areaPlot', [{{
        x: SAMPLES.names, y: f.areas, type: 'bar',
        marker: {{ color: SAMPLES.colors }},
        text: SAMPLES.roles, hovertemplate: '%{{x}} (%{{text}})<br>Area: %{{y:.1f}}<extra></extra>'
      }}], {{
        margin: {{ l: 55, r: 15, t: 16, b: 42 }},
        yaxis: {{ title: 'Peak Area' }},
        xaxis: {{ showticklabels: false, title: 'Sample Runs (Blue = Pooled QC, Gray = Bio, Red = Blank)' }},
        template: 'plotly_white'
      }}, {{ responsive: true }});
    }}

    function refreshTable() {{
      const q = (document.getElementById('featSearch').value || '').toLowerCase();
      const minD = parseFloat(document.getElementById('minDqs').value || '0');
      const ms2Only = document.getElementById('ms2Only').checked;
      const multiOnly = document.getElementById('multiIonOnly').checked;
      document.getElementById('minDqsVal').textContent = minD.toFixed(2);
      const tbody = document.getElementById('featTbody');
      tbody.innerHTML = '';
      const filtered = FEATURES.filter(f => {{
        if (f.dqs < minD) return false;
        if (ms2Only && !f.ms2) return false;
        if (multiOnly && f.group_size < 2) return false;
        if (q) {{
          const hay = `${{f.id}} ${{f.mz}} ${{f.adduct}} ${{f.group}} ${{f.neutral_mass || ''}}`.toLowerCase();
          if (!hay.includes(q)) return false;
        }}
        return true;
      }});
      filtered.forEach(f => {{
        const tr = document.createElement('tr');
        tr.dataset.id = f.id;
        if (f.id === activeId) tr.classList.add('active');
        tr.innerHTML = `<td>${{f.id}}</td><td>${{f.mz.toFixed(4)}}</td><td>${{f.rt.toFixed(1)}}</td>` +
          `<td>${{f.dqs.toFixed(2)}}</td><td>${{f.qc_cv !== null ? f.qc_cv.toFixed(1) : '—'}}</td>` +
          `<td>${{f.snr.toFixed(0)}}</td><td>${{f.adduct || '—'}}</td>` +
          `<td>${{f.neutral_mass !== null ? f.neutral_mass.toFixed(3) : '—'}}</td><td>${{f.ms2 ? '✓' : ''}}</td>`;
        tr.onclick = () => renderFeature(f);
        tbody.appendChild(tr);
      }});
    }}

    function renderPseudo(idx) {{
      const g = PSEUDOS[idx];
      if (!g) return;
      const isoStr = Object.entries(g.iso_ratios || {{}}).map(([k,v]) => `${{k}}=${{v}}`).join(', ') || 'none';
      document.getElementById('pseudoMeta').innerHTML =
        `<b>${{g.group_id}}</b> | Neutral Mass <b>${{g.neutral_mass !== null ? g.neutral_mass.toFixed(4) + ' Da' : '—'}}</b> | ` +
        `Apex RT=<b>${{g.rt.toFixed(2)}}s</b> | Ions=<b>${{g.n_ions}}</b> | Root Conf=<b>${{(g.confidence*100).toFixed(1)}}%</b> | Isotopes: ${{isoStr}}`;
      const specTraces = g.ions.map(ion => ({{
        x: [ion.mz, ion.mz], y: [1.0, Math.max(ion.area, 1.0)], mode: 'lines+markers+text',
        name: `${{ion.adduct}} (${{ion.mz.toFixed(4)}})`,
        line: {{ width: ion.is_main ? 3.2 : 2.0, color: ion.color }},
        marker: {{ size: [0, ion.is_main ? 10 : 7], symbol: ion.is_main ? 'star' : 'circle', color: ion.color }},
        text: ['', `${{ion.adduct}}<br>${{ion.mz.toFixed(4)}}`],
        textposition: 'top center', textfont: {{ size: 10, color: ion.color }},
        hovertemplate: `${{ion.id}} ${{ion.adduct}}<br>m/z=${{ion.mz.toFixed(5)}}<br>Area=${{ion.area}}<br>DQS=${{ion.dqs}}<extra></extra>`
      }}));
      Plotly.newPlot('pseudoSpecPlot', specTraces, {{
        title: 'Annotated Pseudo-Spectrum (Star = Main Ion)',
        margin: {{ l: 55, r: 15, t: 38, b: 40 }},
        xaxis: {{ title: 'm/z' }},
        yaxis: {{ title: 'Mean Peak Area (log)', type: 'log' }},
        showlegend: false,
        template: 'plotly_white'
      }}, {{ responsive: true }});

      const eicTraces = g.ions.map(ion => ({{
        x: ion.prof_rt, y: ion.prof_y, mode: 'lines',
        name: `${{ion.adduct}} (${{ion.mz.toFixed(4)}})`,
        line: {{ width: ion.is_main ? 2.8 : 1.8, color: ion.color }}
      }}));
      Plotly.newPlot('pseudoEicPlot', eicTraces, {{
        title: 'Co-Eluting Normalized EIC Profiles',
        margin: {{ l: 50, r: 15, t: 38, b: 40 }},
        xaxis: {{ title: 'Aligned RT (s)' }},
        yaxis: {{ title: 'Normalized Intensity' }},
        legend: {{ font: {{ size: 10 }} }},
        template: 'plotly_white'
      }}, {{ responsive: true }});
    }}

    document.getElementById('featSearch').addEventListener('input', refreshTable);
    document.getElementById('minDqs').addEventListener('input', refreshTable);
    document.getElementById('ms2Only').addEventListener('change', refreshTable);
    document.getElementById('multiIonOnly').addEventListener('change', refreshTable);
    refreshTable();
    if (FEATURES.length) renderFeature(FEATURES[0]);

    const pSel = document.getElementById('pseudoSelect');
    if (pSel && PSEUDOS.length) {{
      PSEUDOS.forEach((g, idx) => {{
        const opt = document.createElement('option');
        opt.value = idx;
        opt.textContent = `${{g.group_id}} | M=${{g.neutral_mass !== null ? g.neutral_mass.toFixed(4) : '?'}} Da | RT=${{g.rt}}s | ${{g.n_ions}} ions`;
        pSel.appendChild(opt);
      }});
      pSel.addEventListener('change', e => renderPseudo(parseInt(e.target.value, 10)));
      renderPseudo(0);
    }}
  </script>
"""

    # Build clean standalone HTML document with metrology & QC KPI cards.
    met = result.metrology
    fin_cvs_all = qc_cvs[np.isfinite(qc_cvs)]
    qc_card = ""
    if fin_cvs_all.size > 0:
        med_cv = float(np.median(fin_cvs_all)) * 100.0
        pct_20 = float(np.mean(fin_cvs_all <= 0.20)) * 100.0
        qc_card = f'<div class="card"><div class="label">Pooled-QC CV (med / ≤20%)</div><div class="val">{med_cv:.1f}% / {pct_20:.1f}%</div></div>'
    grp_card = (
        f'<div class="card"><div class="label">Neutral-Mass Compounds</div><div class="val">{len(groups):,}</div></div>'
        if groups
        else ""
    )
    ms2_card = (
        f'<div class="card"><div class="label">Paired DDA MS2</div><div class="val">{len(paired_ms2_ids):,}</div></div>'
        if paired_ms2_ids is not None
        else ""
    )
    met_cards = ""
    if met is not None:
        met_cards = f"""
        <div class="cards">
          <div class="card"><div class="label">Study</div><div class="val">{result.study_id}</div></div>
          <div class="card"><div class="label">Runs / Features</div><div class="val">{len(result.sample_ids)} / {len(result.features):,}</div></div>
          {grp_card}
          {qc_card}
          {ms2_card}
          <div class="card"><div class="label">σ_m/z (med / p95)</div><div class="val">{met.mass_error_ppm_median:.2f} / {met.mass_error_ppm_p95:.2f} ppm</div></div>
          <div class="card"><div class="label">Median FWHM₀ / Noise</div><div class="val">{met.median_fwhm_sec:.2f}s / {met.noise_floor_mad:.1f}</div></div>
        </div>
        """

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <title>ChromaFM Visual Audit — {result.study_id}</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 20px; background: #f8fafc; color: #0f172a; }}
    h1 {{ margin-bottom: 6px; font-size: 22px; }}
    .sub {{ color: #475569; margin-bottom: 14px; font-size: 13px; }}
    .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 10px; margin-bottom: 16px; }}
    .card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 10px 12px; }}
    .label {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; color: #64748b; }}
    .val {{ font-size: 17px; font-weight: 600; margin-top: 4px; }}
    .panel {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 14px; margin-bottom: 16px; }}
    .panel-hdr {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 10px; margin-bottom: 10px; }}
    .controls {{ display: flex; flex-wrap: wrap; align-items: center; gap: 10px; }}
    .ctrl {{ padding: 6px 9px; border: 1px solid #cbd5e1; border-radius: 6px; font-size: 13px; }}
    .ctrl-lbl {{ font-size: 12px; color: #334155; display: flex; align-items: center; gap: 4px; }}
    .workbench {{ display: grid; grid-template-columns: minmax(420px, 1.05fr) minmax(420px, 1.25fr); gap: 14px; }}
    .tbl-wrap {{ max-height: 500px; overflow-y: auto; border: 1px solid #e2e8f0; border-radius: 6px; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
    th {{ position: sticky; top: 0; background: #f1f5f9; text-align: left; padding: 7px 6px; border-bottom: 1px solid #cbd5e1; font-weight: 600; }}
    td {{ padding: 6px; border-bottom: 1px solid #f1f5f9; cursor: pointer; }}
    tr:hover {{ background: #eff6ff; }}
    tr.active {{ background: #dbeafe; font-weight: 600; }}
    .meta-bar {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 6px; padding: 8px 10px; font-size: 12.5px; margin-bottom: 8px; }}
    .badge {{ background: #16a34a; color: #fff; border-radius: 4px; padding: 1px 6px; font-size: 11px; font-weight: 600; }}
    .grid2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }}
    .legend {{ font-size: 12px; color: #475569; margin-bottom: 12px; }}
    .dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 4px; vertical-align: middle; }}
    @media (max-width: 1000px) {{ .workbench, .grid2 {{ grid-template-columns: 1fr; }} }}
  </style>
</head>
<body>
  <h1>ChromaFM Phase 1 — Consensus EIC Visual Audit &amp; Pseudo-Spectrum Workbench</h1>
  <div class="sub">Parameter-free, non-Gaussian cohort consensus extraction (ChromaFM-Peak + Cohort-MassGAT) with interactive MZmine-style EIC &amp; pseudo-spectrum inspection.</div>
  {met_cards}
  <div class="legend">
    Run roles:
    <span class="dot" style="background:#2563eb"></span>Pooled QC &nbsp;
    <span class="dot" style="background:#64748b"></span>Biological &nbsp;
    <span class="dot" style="background:#16a34a"></span>Dilution QC &nbsp;
    <span class="dot" style="background:#dc2626"></span>Blank &nbsp;
    <span class="dot" style="background:#9333ea"></span>Reference Std
    &nbsp;|&nbsp; Pseudo-spectrum links:
    <span class="dot" style="background:#111827"></span>Main Ion &nbsp;
    <span class="dot" style="background:#16a34a"></span>Isotope &nbsp;
    <span class="dot" style="background:#2563eb"></span>Adduct &nbsp;
    <span class="dot" style="background:#9333ea"></span>In-source Loss &nbsp;
    <span class="dot" style="background:#ea580c"></span>Dimer
  </div>
  {workbench_html}
  {"".join(f'<div class="panel">{s}</div>' for s in sections_html)}
</body>
</html>
"""
    out.write_text(html_doc, encoding="utf-8")
    return out
