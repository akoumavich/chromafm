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

    # Save compact 32-pt EIC patches for Phase 2 tokenization (optionally float16 for S3 corpus scale).
    patches_path = out / "eic_patches.npz"
    if result.features and result.features[0].eic_patches is not None:
        patches = np.stack([f.eic_patches for f in result.features], axis=0)  # (F, N, 32)
    else:
        patches = np.zeros((len(result.features), len(result.sample_ids), 32), dtype=np.float32)

    if patch_float16 and patches.size > 0:
        # Normalize each (feature, sample) patch to [0, 1] in float16; exact scale is in sample_areas.
        pmax = np.max(patches, axis=-1, keepdims=True)
        patches_save = np.where(pmax > 0.0, patches / np.maximum(pmax, 1e-12), 0.0).astype(np.float16)
    else:
        patches_save = patches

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


def export_html_audit(
    result: ConsensusResult,
    output_html: Path | str,
    max_features: int = 24,
    *,
    warps: list[RTWarp] | None = None,
    raw_eic_overlays: dict[str, AuditEICOverlay] | None = None,
    include_plotlyjs: str | bool = "cdn",
) -> Path:
    """Render an interactive HTML diagnostic report with RT warps and consensus EIC overlays."""
    out = Path(output_html)
    out.parent.mkdir(parents=True, exist_ok=True)

    sections_html: list[str] = []

    # 1. RT Warp plot (if available).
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
            height=360,
            template="plotly_white",
            margin=dict(l=55, r=25, t=45, b=45),
        )
        sections_html.append(fig_warp.to_html(full_html=False, include_plotlyjs=include_plotlyjs))
        include_plotlyjs = False

    # 2. Feature landscape (m/z vs RT colored by DQS, downsampled to <= 5000 pts so audit.html stays <1 MB).
    if result.features:
        fig_land = make_subplots(
            rows=1,
            cols=2,
            subplot_titles=("Feature Map (RT vs m/z, colored by DQS)", "USP Peak Asymmetry Factor Distribution"),
            column_widths=[0.62, 0.38],
        )
        feats_plot = result.features
        if len(feats_plot) > 5000:
            # Keep top 5000 by SNR/area for crisp, lightweight interactive scatter plots.
            order = np.argsort([f.snr for f in feats_plot])[::-1][:5000]
            feats_plot = [feats_plot[int(i)] for i in order]
        mzs = [round(f.consensus_mz, 4) for f in feats_plot]
        rts = [round(f.apex_rt_sec, 1) for f in feats_plot]
        dqss = [round(f.dqs_score, 3) for f in feats_plot]
        asyms = [round(f.asymmetry_factor, 2) for f in feats_plot]
        hover = [
            f"{f.feature_id}<br>m/z={f.consensus_mz:.4f}<br>RT={f.apex_rt_sec:.1f}s"
            f"<br>DQS={f.dqs_score:.2f} | As={f.asymmetry_factor:.2f}"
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
        fig_land.add_trace(
            go.Histogram(x=asyms, nbinsx=30, marker_color="#2563eb", showlegend=False),
            row=1,
            col=2,
        )
        fig_land.update_xaxes(title_text="Aligned RT (s)", row=1, col=1)
        fig_land.update_yaxes(title_text="Consensus m/z", row=1, col=1)
        fig_land.update_xaxes(title_text="Asymmetry Factor A_s (1.0 = symmetric, >1 = tailing)", row=1, col=2)
        fig_land.update_yaxes(title_text="Count", row=1, col=2)
        fig_land.update_layout(height=380, template="plotly_white", margin=dict(l=55, r=25, t=45, b=45))
        sections_html.append(fig_land.to_html(full_html=False, include_plotlyjs=include_plotlyjs))
        include_plotlyjs = False

    # 3. Side-by-side Consensus EIC Overlay Grid.
    panel = _select_audit_features(result.features, max_features=max_features)
    if panel:
        n_cols = 3
        n_rows = int(np.ceil(len(panel) / n_cols))
        titles = [
            f"{f.feature_id} | m/z {f.consensus_mz:.4f} | RT {f.apex_rt_sec:.1f}s<br>"
            f"DQS={f.dqs_score:.2f}, As={f.asymmetry_factor:.2f}"
            + (" [MCR-ALS]" if f.is_deconvolved else "")
            for f in panel
        ]
        fig_eics = make_subplots(
            rows=n_rows,
            cols=n_cols,
            subplot_titles=titles,
            vertical_spacing=min(0.08, 0.45 / max(n_rows, 1)),
            horizontal_spacing=0.06,
        )

        roles = (
            result.sample_roles
            if len(result.sample_roles) == len(result.sample_ids)
            else [InjectionRole.BIOLOGICAL] * len(result.sample_ids)
        )
        max_traces_per_plot = min(len(result.sample_ids), 16)
        trace_indices = np.linspace(0, len(result.sample_ids) - 1, max_traces_per_plot, dtype=int)

        for idx, feat in enumerate(panel):
            r = idx // n_cols + 1
            c = idx % n_cols + 1
            overlay = raw_eic_overlays.get(feat.feature_id) if raw_eic_overlays else None

            max_y = 1.0
            if overlay is not None:
                for s_i in trace_indices:
                    y_s = overlay.intensities[s_i]
                    max_y = max(max_y, float(np.max(y_s)))
                    fig_eics.add_trace(
                        go.Scatter(
                            x=overlay.rt_sec,
                            y=y_s,
                            mode="lines",
                            line=dict(width=1.2, color=_ROLE_COLORS.get(roles[s_i], "#64748b")),
                            opacity=0.65,
                            name=result.sample_ids[s_i],
                            showlegend=False,
                        ),
                        row=r,
                        col=c,
                    )
            elif feat.eic_patches is not None:
                patch_rt = np.linspace(feat.rt_start_sec, feat.rt_end_sec, feat.eic_patches.shape[1])
                for s_i in trace_indices:
                    y_s = feat.eic_patches[s_i]
                    max_y = max(max_y, float(np.max(y_s)))
                    fig_eics.add_trace(
                        go.Scatter(
                            x=patch_rt,
                            y=y_s,
                            mode="lines",
                            line=dict(width=1.2, color=_ROLE_COLORS.get(roles[s_i], "#64748b")),
                            opacity=0.65,
                            name=result.sample_ids[s_i],
                            showlegend=False,
                        ),
                        row=r,
                        col=c,
                    )

            # Overlay scaled non-parametric consensus profile h_k(t).
            if feat.consensus_profile.size > 1:
                prof_rt = (
                    feat.profile_rt_sec
                    if feat.profile_rt_sec is not None and feat.profile_rt_sec.size == feat.consensus_profile.size
                    else np.linspace(feat.rt_start_sec, feat.rt_end_sec, feat.consensus_profile.size)
                )
                p_max = float(np.max(feat.consensus_profile))
                scaled_h = feat.consensus_profile * (max_y / max(p_max, 1e-12))
                fig_eics.add_trace(
                    go.Scatter(
                        x=prof_rt,
                        y=scaled_h,
                        mode="lines",
                        line=dict(width=2.3, color="#111827", dash="dash"),
                        name="Consensus h(t)",
                        showlegend=False,
                    ),
                    row=r,
                    col=c,
                )

            # Shaded consensus integration boundaries [rt_start, rt_end].
            fig_eics.add_vrect(
                x0=feat.rt_start_sec,
                x1=feat.rt_end_sec,
                fillcolor="rgba(37, 99, 235, 0.08)",
                line_width=1,
                line_dash="dot",
                line_color="#2563eb",
                row=r,
                col=c,
            )

        fig_eics.update_layout(
            title="Consensus EIC Visual Audit (Dashed = Non-Gaussian h_k(t), Shaded = Consensus Bounds)",
            height=max(360, 270 * n_rows),
            template="plotly_white",
            margin=dict(l=45, r=20, t=65, b=40),
        )
        sections_html.append(fig_eics.to_html(full_html=False, include_plotlyjs=include_plotlyjs))

    # Build clean standalone HTML document with metrology cards.
    met = result.metrology
    met_cards = ""
    if met is not None:
        met_cards = f"""
        <div class="cards">
          <div class="card"><div class="label">Study</div><div class="val">{result.study_id}</div></div>
          <div class="card"><div class="label">Runs / Features</div><div class="val">{len(result.sample_ids)} / {len(result.features)}</div></div>
          <div class="card"><div class="label">σ_m/z (med / p95)</div><div class="val">{met.mass_error_ppm_median:.2f} / {met.mass_error_ppm_p95:.2f} ppm</div></div>
          <div class="card"><div class="label">Analyzer Scaling α</div><div class="val">{met.analyzer_scaling_exponent:.2f}</div></div>
          <div class="card"><div class="label">Median FWHM₀</div><div class="val">{met.median_fwhm_sec:.2f} s</div></div>
          <div class="card"><div class="label">Scan Rate / Noise</div><div class="val">{met.scan_rate_hz:.2f} Hz / {met.noise_floor_mad:.1f}</div></div>
        </div>
        """

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <title>ChromaFM Visual Audit — {result.study_id}</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 24px; background: #f8fafc; color: #0f172a; }}
    h1 {{ margin-bottom: 8px; }}
    .sub {{ color: #475569; margin-bottom: 18px; font-size: 14px; }}
    .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; margin-bottom: 20px; }}
    .card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 12px 14px; }}
    .label {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.05em; color: #64748b; }}
    .val {{ font-size: 18px; font-weight: 600; margin-top: 4px; }}
    .panel {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 12px; margin-bottom: 18px; }}
    .legend {{ font-size: 12px; color: #475569; margin-bottom: 12px; }}
    .dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 4px; vertical-align: middle; }}
  </style>
</head>
<body>
  <h1>ChromaFM Phase 1 — Consensus EIC Visual Audit</h1>
  <div class="sub">Parameter-free, non-Gaussian cohort consensus extraction with micro-shift alignment and MCR-ALS deconvolution.</div>
  {met_cards}
  <div class="legend">
    Role colors:
    <span class="dot" style="background:#2563eb"></span>Pooled QC &nbsp;
    <span class="dot" style="background:#64748b"></span>Biological &nbsp;
    <span class="dot" style="background:#16a34a"></span>Dilution QC &nbsp;
    <span class="dot" style="background:#dc2626"></span>Blank &nbsp;
    <span class="dot" style="background:#9333ea"></span>Reference Std
  </div>
  {"".join(f'<div class="panel">{s}</div>' for s in sections_html)}
</body>
</html>
"""
    out.write_text(html_doc, encoding="utf-8")
    return out
