"""Continuous-physics feature tokenization for alignment-free LC-MS1 foundation modeling.

Each sample is represented as an unordered set of M consensus feature tokens carrying:
  - Exact m/z + CH2 Kendrick Mass Defect (multi-scale Fourier encoding)
  - Within-run rank-normalized RT in [0, 1]
  - Isotope & adduct micro-signature (monoisotopic / M+1 / M+2 / adduct / deconvolved / shape quality)
  - Compact 32-pt local EIC shape patch + DQS
  - Within-study normalized log-abundance (standardized against Pooled QCs when available)
  - Optional training-only frozen DreaMS MS2 embeddings (inference stays 100% MS1-only)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ANALYZER_VOCAB: dict[str, int] = {
    "unknown": 0,
    "orbitrap": 1,
    "qtof": 2,
    "timstof": 3,
    "fticr": 4,
}
POLARITY_VOCAB: dict[str, int] = {
    "unknown": 0,
    "positive": 1,
    "negative": 2,
}
CHROMATOGRAPHY_VOCAB: dict[str, int] = {
    "unknown": 0,
    "rp_c18": 1,
    "hilic": 2,
    "rp_c8": 3,
    "rp_biphenyl": 4,
    "normal_phase": 5,
    "lipidomics_rp": 6,
}
ROLE_VOCAB: dict[str, int] = {
    "unknown": 0,
    "biological": 1,
    "pooled_qc": 2,
    "dilution_qc": 3,
    "blank": 4,
    "reference_standard": 5,
    "technical_replicate": 6,
}

# Exact CH2 Kendrick mass scaling factor (14.00000 / 14.01565)
_CH2_KENDRICK_FACTOR = 14.0 / 14.01565


def compute_kendrick_mass_defect(mz: np.ndarray) -> np.ndarray:
    """Compute CH2 Kendrick Mass Defect (KMD) in [-0.5, 0.5] for continuous homologous series encoding."""
    km = mz.astype(np.float64) * _CH2_KENDRICK_FACTOR
    return (np.rint(km) - km).astype(np.float32)


@dataclass
class SampleFeatureTokens:
    """Continuous-physics token representation of one LC-MS1 run."""

    run_id: str
    study_id: str
    mz: np.ndarray  # shape: (M,), float32
    relative_rt: np.ndarray  # shape: (M,) in [0, 1], float32
    normalized_abundance: np.ndarray  # shape: (M,), float32
    dqs_score: np.ndarray  # shape: (M,), float32
    eic_patches: np.ndarray | None = None  # shape: (M, 32), float32
    isotope_features: np.ndarray | None = None  # shape: (M, 8), float32
    paired_ms2_embeddings: np.ndarray | None = None  # shape: (M, D_ms2), float32, training-only
    paired_ms2_mask: np.ndarray | None = None  # shape: (M,), bool, training-only
    modality_ids: dict[str, int] | None = None
    assay_id: str = "assay1"
    unit_id: str = ""
    feature_ids: list[str] | None = None
    biospecimen_id: str | None = None
    role: str = "biological"
    phenotype_label: str | None = None
    kmd: np.ndarray | None = None  # shape: (M,), float32


def _encode_isotope_adduct_features(feat_df: pd.DataFrame) -> np.ndarray:
    """Build an 8-dim isotope/adduct/peak-quality micro-signature per consensus feature."""
    n = len(feat_df)
    out = np.zeros((n, 8), dtype=np.float32)
    if n == 0:
        return out

    adducts = feat_df["adduct"].fillna("").astype(str).tolist() if "adduct" in feat_df.columns else [""] * n
    group_ids = feat_df["group_id"].fillna("").astype(str).tolist() if "group_id" in feat_df.columns else [""] * n
    grp_counts: dict[str, int] = {}
    for g in group_ids:
        if g:
            grp_counts[g] = grp_counts.get(g, 0) + 1

    for i, (ad, g) in enumerate(zip(adducts, group_ids, strict=True)):
        low = ad.lower()
        is_m1 = "13c" in low or "m+1" in low or "[m+1]" in low
        is_m2 = "m+2" in low or "[m+2]" in low or "34s" in low or "37cl" in low
        is_adduct = bool(low) and not (is_m1 or is_m2) and low not in ("[m+h]+", "[m-h]-", "m+h", "m-h")
        is_mono = not (is_m1 or is_m2)
        out[i, 0] = 1.0 if is_mono else 0.0
        out[i, 1] = 1.0 if is_m1 else 0.0
        out[i, 2] = 1.0 if is_m2 else 0.0
        out[i, 3] = 1.0 if is_adduct else 0.0
        out[i, 4] = np.log1p(float(grp_counts.get(g, 1))) / 3.0

    if "is_deconvolved" in feat_df.columns:
        out[:, 5] = feat_df["is_deconvolved"].fillna(False).astype(np.float32).to_numpy()
    if "asymmetry" in feat_df.columns:
        asym = np.clip(feat_df["asymmetry"].fillna(1.0).to_numpy(dtype=np.float32), 0.2, 5.0)
        out[:, 6] = np.log(asym)
    if "mz_stability" in feat_df.columns:
        out[:, 7] = np.clip(feat_df["mz_stability"].fillna(1.0).to_numpy(dtype=np.float32), 0.0, 1.0)
    return out


def tokenize_extracted_assay(
    assay_dir: Path | str,
    *,
    max_tokens: int = 1024,
    min_dqs: float = 0.35,
    include_blanks: bool = False,
) -> list[SampleFeatureTokens]:
    """Convert one Phase 1 extracted study-assay directory into SampleFeatureTokens per run.

    Performs strictly within-study abundance standardization (anchored to Pooled QCs when >= 2
    QCs exist, otherwise robust median/IQR across the assay) to prevent study-scale leakage.
    """
    adir = Path(assay_dir)
    feat_path = adir / "features.parquet"
    if not feat_path.exists():
        return []

    feat_df = pd.read_parquet(feat_path)
    if feat_df.empty:
        return []

    area_cols = [c for c in feat_df.columns if c.startswith("datafile:") and c.endswith(":area")]
    if not area_cols:
        return []
    sample_ids = [c[len("datafile:") : -len(":area")] for c in area_cols]

    # Filter out low-DQS Orbitrap/TOF baseline grass up front.
    if "dqs" in feat_df.columns:
        keep_mask = feat_df["dqs"].to_numpy(dtype=np.float64) >= min_dqs
        if not np.any(keep_mask):
            keep_mask = np.ones(len(feat_df), dtype=bool)
    else:
        keep_mask = np.ones(len(feat_df), dtype=bool)
    keep_idx = np.flatnonzero(keep_mask)
    feat_sub = feat_df.iloc[keep_idx].reset_index(drop=True)

    # Load 32-pt EIC patches if available.
    patches_all: np.ndarray | None = None
    patches_path = adir / "eic_patches.npz"
    if patches_path.exists():
        npz = np.load(patches_path, allow_pickle=False)
        if "eic_patches" in npz:
            raw_p = np.asarray(npz["eic_patches"], dtype=np.float32)
            if raw_p.shape[0] == len(feat_df) and raw_p.shape[1] == len(sample_ids):
                patches_all = raw_p[keep_idx]

    # Load enriched 4-layer run metadata if available.
    run_meta_map: dict[str, dict[str, object]] = {}
    meta_path = adir / "runs_metadata.parquet"
    unit_id = adir.name
    study_id = unit_id.split("__", 1)[0]
    assay_id = unit_id.split("__", 1)[1] if "__" in unit_id else "assay1"
    if meta_path.exists():
        mdf = pd.read_parquet(meta_path)
        for rec in mdf.to_dict(orient="records"):
            rid = str(rec.get("run_id") or "")
            if rid:
                run_meta_map[rid] = rec
                if rec.get("study_id"):
                    study_id = str(rec["study_id"])
                if rec.get("assay_id"):
                    assay_id = str(rec["assay_id"])

    # Load optional frozen DreaMS / MS2 embeddings (training-only).
    ms2_map: dict[str, np.ndarray] = {}
    ms2_dim = 0
    ms2_path = adir / "ms2_embeddings.parquet"
    if ms2_path.exists():
        edf = pd.read_parquet(ms2_path)
        if not edf.empty and "embedding" in edf.columns:
            for row in edf.itertuples(index=False):
                vec = np.asarray(row.embedding, dtype=np.float32)
                ms2_map[str(row.feature_id)] = vec
                ms2_dim = int(vec.shape[0])

    # Build study-level log1p abundance matrix (F, N) and standardize per feature strictly within study.
    areas = feat_sub[area_cols].to_numpy(dtype=np.float64)  # (F, N)
    log_areas = np.log1p(np.maximum(areas, 0.0))

    qc_cols = [
        i
        for i, sid in enumerate(sample_ids)
        if str(run_meta_map.get(sid, {}).get("role", "")).lower() == "pooled_qc"
    ]
    ref_mat = log_areas[:, qc_cols] if len(qc_cols) >= 2 else log_areas
    ref_med = np.median(ref_mat, axis=1, keepdims=True)
    ref_iqr = np.percentile(ref_mat, 75, axis=1, keepdims=True) - np.percentile(ref_mat, 25, axis=1, keepdims=True)
    ref_scale = np.maximum(ref_iqr / 1.349, 0.25)
    norm_abund = np.clip((log_areas - ref_med) / ref_scale, -6.0, 6.0).astype(np.float32)

    mz_all = feat_sub["mz"].to_numpy(dtype=np.float32)
    kmd_all = compute_kendrick_mass_defect(mz_all)
    rt_all = (
        feat_sub["rt_sec"].to_numpy(dtype=np.float64)
        if "rt_sec" in feat_sub.columns
        else feat_sub["rt"].to_numpy(dtype=np.float64) * 60.0
    )
    dqs_all = (
        feat_sub["dqs"].to_numpy(dtype=np.float32)
        if "dqs" in feat_sub.columns
        else np.ones(len(feat_sub), dtype=np.float32)
    )
    iso_all = _encode_isotope_adduct_features(feat_sub)
    fids_all = feat_sub["feature_id"].astype(str).tolist() if "feature_id" in feat_sub.columns else [f"F{i}" for i in range(len(feat_sub))]

    # Pre-build aligned MS2 embedding matrix (F, ms2_dim) + mask (F,)
    ms2_mat: np.ndarray | None = None
    ms2_mask_all: np.ndarray | None = None
    if ms2_dim > 0:
        ms2_mat = np.zeros((len(feat_sub), ms2_dim), dtype=np.float32)
        ms2_mask_all = np.zeros(len(feat_sub), dtype=bool)
        for i, fid in enumerate(fids_all):
            v = ms2_map.get(fid)
            if v is not None and v.shape[0] == ms2_dim:
                ms2_mat[i] = v
                ms2_mask_all[i] = True

    tokens_list: list[SampleFeatureTokens] = []
    for s_idx, sid in enumerate(sample_ids):
        rm = run_meta_map.get(sid, {})
        role = str(rm.get("role") or "biological").lower()
        if not include_blanks and role == "blank":
            continue

        sample_areas = areas[:, s_idx]
        detected = np.flatnonzero(sample_areas > 0.0)
        if detected.size == 0:
            continue

        # Select top-M detected features ranked by quality-weighted log-intensity.
        if detected.size > max_tokens:
            score = dqs_all[detected] * np.log1p(sample_areas[detected])
            top_local = np.argpartition(score, -max_tokens)[-max_tokens:]
            sel = np.sort(detected[top_local])
        else:
            sel = detected

        # Within-run rank-normalized RT in [0, 1] (invariant to column length / gradient stretch).
        sel_rts = rt_all[sel]
        if sel.size > 1:
            ranks = np.argsort(np.argsort(sel_rts)).astype(np.float32)
            rel_rt = ranks / float(sel.size - 1)
        else:
            rel_rt = np.zeros(sel.size, dtype=np.float32)

        # Normalize 32-pt EIC patches per token to [0, 1]
        if patches_all is not None:
            p = patches_all[sel, s_idx, :].astype(np.float32, copy=True)
            pmax = np.max(p, axis=-1, keepdims=True)
            p = np.where(pmax > 0.0, p / np.maximum(pmax, 1e-12), 0.0)
        else:
            p = np.zeros((sel.size, 32), dtype=np.float32)

        analyzer = str(rm.get("mass_analyzer") or "unknown").lower()
        polarity = str(rm.get("polarity") or "unknown").lower()
        chrom = str(rm.get("chromatography") or "unknown").lower()
        mod_ids = {
            "analyzer": ANALYZER_VOCAB.get(analyzer, 0),
            "polarity": POLARITY_VOCAB.get(polarity, 0),
            "chromatography": CHROMATOGRAPHY_VOCAB.get(chrom, 0),
            "role": ROLE_VOCAB.get(role, 0),
        }

        bio_id = rm.get("biospecimen_id")
        pheno = rm.get("phenotype_label") or rm.get("doid_disease")
        bio_str = str(bio_id).strip() if (bio_id is not None and pd.notna(bio_id) and str(bio_id).strip()) else None
        raw_pheno = str(pheno).strip() if (pheno is not None and pd.notna(pheno)) else ""
        pheno_str = (
            raw_pheno
            if raw_pheno
            and raw_pheno.lower()
            not in {
                "missing",
                "missing value",
                "not applicable",
                "not collected",
                "not specified",
                "not available",
                "unknown",
                "none",
                "null",
                "na",
                "n/a",
                "-",
            }
            else None
        )

        tokens_list.append(
            SampleFeatureTokens(
                run_id=sid,
                study_id=study_id,
                assay_id=assay_id,
                unit_id=unit_id,
                feature_ids=[fids_all[i] for i in sel],
                mz=mz_all[sel],
                kmd=kmd_all[sel],
                relative_rt=rel_rt,
                normalized_abundance=norm_abund[sel, s_idx],
                dqs_score=dqs_all[sel],
                eic_patches=p,
                isotope_features=iso_all[sel],
                paired_ms2_embeddings=ms2_mat[sel] if ms2_mat is not None else None,
                paired_ms2_mask=ms2_mask_all[sel] if ms2_mask_all is not None else None,
                modality_ids=mod_ids,
                biospecimen_id=bio_str,
                role=role,
                phenotype_label=pheno_str,
            )
        )

    return tokens_list
