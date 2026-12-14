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
import warnings

import numpy as np
import pandas as pd

from chromafm.corpus.schema import InjectionRole
from chromafm.extractor.io import infer_injection_role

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
ISO_FEATURE_DIM = 12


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
    ms2_sparse_idx: np.ndarray | None = None  # optional compact (K,) int32 indices with paired MS2
    ms2_sparse_vals: np.ndarray | None = None  # optional compact (K, D_ms2) float16 MS2 embeddings
    modality_ids: dict[str, int] | None = None
    assay_id: str = "assay1"
    unit_id: str = ""
    feature_ids: list[str] | None = None
    biospecimen_id: str | None = None
    role: str = "biological"
    phenotype_label: str | None = None
    kmd: np.ndarray | None = None  # shape: (M,), float32
    intensity_rank: np.ndarray | None = None  # shape: (M,) in [0, 1], study-independent within-run rank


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


def _is_m1_adduct(low: str) -> bool:
    return "13c" in low or "m+1" in low or "[m+1]" in low


def _is_m2_adduct(low: str) -> bool:
    return "m+2" in low or "[m+2]" in low or "34s" in low or "37cl" in low


def _is_primary_adduct(low: str) -> bool:
    return low in ("[m+h]+", "[m-h]-", "m+h", "m-h")


def _collapse_compound_groups(
    feat_df: pd.DataFrame,
    keep_idx: np.ndarray,
    area_cols: list[str],
    dqs_raw: np.ndarray,
    ms2_map: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Collapse co-eluting isotope/adduct groups (`group_id`) to 1 compound token each.

    Picks one canonical monoisotopic anchor per `group_id` (preferring paired MS2 -> primary
    [M+H]+/[M-H]- -> highest DQS*log(mean_area)) and folds all collapsed siblings into a 12-dim
    elemental/adduct micro-signature:
      [0] M+1/M empirical intensity ratio (carbon count proxy)
      [1] M+2/M empirical intensity ratio (S/Cl/Br proxy)
      [2] has_m1 flag
      [3] has_m2 flag
      [4] has_na_or_k adduct flag
      [5] has_nh4_or_acn adduct flag
      [6] has_h2o_loss in-source fragment flag
      [7] has_fa_or_cl negative adduct flag
      [8] log1p(group_size) / 3.0
      [9] is_deconvolved flag
      [10] log(clip(asymmetry, 0.2, 5.0))
      [11] mz_stability in [0, 1]
    """
    n_keep = int(keep_idx.size)
    if n_keep == 0:
        return np.empty(0, dtype=np.int64), np.zeros((0, ISO_FEATURE_DIM), dtype=np.float32)

    sub_df = feat_df.iloc[keep_idx]
    fids = sub_df["feature_id"].astype(str).tolist() if "feature_id" in sub_df.columns else [f"F{i}" for i in keep_idx]
    adducts = sub_df["adduct"].fillna("").astype(str).tolist() if "adduct" in sub_df.columns else [""] * n_keep
    gids = sub_df["group_id"].fillna("").astype(str).tolist() if "group_id" in sub_df.columns else [""] * n_keep
    deconv = (
        sub_df["is_deconvolved"].fillna(False).astype(np.float32).to_numpy()
        if "is_deconvolved" in sub_df.columns
        else np.zeros(n_keep, dtype=np.float32)
    )
    asym = (
        np.log(np.clip(sub_df["asymmetry"].fillna(1.0).to_numpy(dtype=np.float32), 0.2, 5.0))
        if "asymmetry" in sub_df.columns
        else np.zeros(n_keep, dtype=np.float32)
    )
    mz_stab = (
        np.clip(sub_df["mz_stability"].fillna(1.0).to_numpy(dtype=np.float32), 0.0, 1.0)
        if "mz_stability" in sub_df.columns
        else np.ones(n_keep, dtype=np.float32)
    )
    areas_sub = sub_df[area_cols].to_numpy(dtype=np.float32)
    mean_areas = np.nanmean(np.maximum(areas_sub, 0.0), axis=1)
    dqs_sub = dqs_raw[keep_idx]
    scores = dqs_sub * np.log1p(mean_areas)

    # Partition local indices 0..n_keep-1 by non-empty group_id; singletons keep unique keys.
    groups: dict[str, list[int]] = {}
    singleton_indices: list[int] = []
    for loc_i, g in enumerate(gids):
        if g:
            groups.setdefault(g, []).append(loc_i)
        else:
            singleton_indices.append(loc_i)

    anchor_orig_indices: list[int] = []
    iso_rows: list[np.ndarray] = []

    # Fast path for ungrouped singletons
    for loc_i in singleton_indices:
        row_vec = np.zeros(ISO_FEATURE_DIM, dtype=np.float32)
        low = adducts[loc_i].lower()
        row_vec[2] = 1.0 if _is_m1_adduct(low) else 0.0
        row_vec[3] = 1.0 if _is_m2_adduct(low) else 0.0
        row_vec[8] = np.log1p(1.0) / 3.0
        row_vec[9] = float(deconv[loc_i])
        row_vec[10] = float(asym[loc_i])
        row_vec[11] = float(mz_stab[loc_i])
        anchor_orig_indices.append(int(keep_idx[loc_i]))
        iso_rows.append(row_vec)

    # Collapse each multi-feature pseudospectrum group into 1 compound token
    for members in groups.values():
        best_loc = members[0]
        best_key = (-1, -1, -1, -1.0)
        for loc_i in members:
            low = adducts[loc_i].lower()
            is_mono = 0 if (_is_m1_adduct(low) or _is_m2_adduct(low)) else 1
            has_ms2 = 1 if fids[loc_i] in ms2_map else 0
            is_prim = 1 if _is_primary_adduct(low) else 0
            key = (is_mono, has_ms2, is_prim, float(scores[loc_i]))
            if key > best_key:
                best_key = key
                best_loc = loc_i

        base_area = max(float(mean_areas[best_loc]), 1e-6)
        m1_ratio = 0.0
        m2_ratio = 0.0
        has_m1 = 0.0
        has_m2 = 0.0
        has_na_k = 0.0
        has_nh4_acn = 0.0
        has_h2o = 0.0
        has_fa_cl = 0.0

        for loc_i in members:
            low = adducts[loc_i].lower()
            if _is_m1_adduct(low):
                has_m1 = 1.0
                r = float(mean_areas[loc_i]) / base_area
                if np.isfinite(r):
                    m1_ratio = max(m1_ratio, min(r, 1.5))
            elif _is_m2_adduct(low):
                has_m2 = 1.0
                r = float(mean_areas[loc_i]) / base_area
                if np.isfinite(r):
                    m2_ratio = max(m2_ratio, min(r, 1.5))
            else:
                if "+na" in low or "+k" in low:
                    has_na_k = 1.0
                if "+nh4" in low or "+acn" in low:
                    has_nh4_acn = 1.0
                if "-h2o" in low:
                    has_h2o = 1.0
                if "+hcoo" in low or "+ch3coo" in low or "+cl" in low:
                    has_fa_cl = 1.0

        row_vec = np.array(
            [
                m1_ratio,
                m2_ratio,
                has_m1,
                has_m2,
                has_na_k,
                has_nh4_acn,
                has_h2o,
                has_fa_cl,
                float(np.log1p(float(len(members))) / 3.0),
                float(deconv[best_loc]),
                float(asym[best_loc]),
                float(mz_stab[best_loc]),
            ],
            dtype=np.float32,
        )
        anchor_orig_indices.append(int(keep_idx[best_loc]))
        iso_rows.append(row_vec)

    order = np.argsort(anchor_orig_indices)
    out_idx = np.asarray(anchor_orig_indices, dtype=np.int64)[order]
    out_iso = np.stack(iso_rows, axis=0)[order]
    return out_idx, out_iso


def _effective_run_role(sid: str, raw_role: object) -> str:
    """Resolve effective injection role, guarding mislabeled dilution/standard QCs."""
    role = str(raw_role or "biological").lower()
    if role == "pooled_qc":
        low_rid = sid.lower()
        is_explicit_pooled = ("pooledqc" in low_rid or "pooled_qc" in low_rid) and ("dilut" not in low_rid)
        if not is_explicit_pooled:
            inferred_role, _ = infer_injection_role(sid)
            if inferred_role in (
                InjectionRole.REFERENCE_STANDARD,
                InjectionRole.DILUTION_QC,
                InjectionRole.BLANK,
            ):
                return inferred_role.value
    return role


def _pqn_normalize_areas(
    areas: np.ndarray,
    ref_cols: list[int],
    *,
    min_shared_features: int = 5,
    factor_clip: tuple[float, float] = (1e-3, 1e3),
) -> np.ndarray:
    """Probabilistic Quotient Normalization (Dieterle et al., 2006) per run.

    Removes global per-run multiplicative sensitivity, injection-volume, and
    batch-gain shifts without distorting relative within-sample metabolite ratios.
    """
    a = np.maximum(np.nan_to_num(areas, nan=0.0, posinf=0.0, neginf=0.0), 0.0).astype(np.float32, copy=False)
    n_feats, n_runs = a.shape
    if n_feats == 0 or n_runs <= 1:
        return a

    ref_mat = a[:, ref_cols] if ref_cols else a
    # Dieterle et al. (2006) Step 1: pre-scale each reference run by its own positive median
    # before computing the consensus reference spectrum so multi-batch sensitivity jumps
    # across Pooled-QCs cannot distort the reference profile.
    ref_pos_only = np.where(ref_mat > 0.0, ref_mat, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        run_meds = np.nanmedian(ref_pos_only, axis=0)
    valid_run_meds = run_meds[np.isfinite(run_meds) & (run_meds > 0.0)]
    if valid_run_meds.size == 0:
        return a
    global_scale = float(np.median(valid_run_meds))
    safe_run_meds = np.where(np.isfinite(run_meds) & (run_meds > 0.0), run_meds, global_scale)
    ref_prescaled = (ref_mat / safe_run_meds[None, :]) * global_scale

    ref_spec = np.median(ref_prescaled, axis=1)
    if int(np.count_nonzero(ref_spec > 0.0)) < min_shared_features:
        ref_pos = np.where(ref_prescaled > 0.0, ref_prescaled, np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            ref_spec = np.nan_to_num(np.nanmedian(ref_pos, axis=1), nan=0.0)

    pos_ref = ref_spec > 0.0
    if int(np.count_nonzero(pos_ref)) < min_shared_features:
        return a

    log_ref = np.zeros(n_feats, dtype=np.float64)
    log_ref[pos_ref] = np.log(ref_spec[pos_ref].astype(np.float64))

    factors = np.ones(n_runs, dtype=np.float64)
    lo_c, hi_c = float(factor_clip[0]), float(factor_clip[1])
    for j in range(n_runs):
        col = a[:, j]
        shared = pos_ref & (col > 0.0)
        if int(np.count_nonzero(shared)) >= min_shared_features:
            log_q = float(np.median(np.log(col[shared].astype(np.float64)) - log_ref[shared]))
            if np.isfinite(log_q):
                factors[j] = float(np.clip(np.exp(log_q), lo_c, hi_c))

    return (a / factors[None, :].astype(np.float32)).astype(np.float32)


def _compute_bio_dispersion(
    log_pqn: np.ndarray,
    bio_cols: list[int],
    qc_cols: list[int],
    nonblank_cols: list[int],
) -> np.ndarray:
    """Unsupervised biological P90-P10 dispersion with technical Pooled-QC drift subtracted."""
    n_feats = log_pqn.shape[0]
    disp_cols = (
        bio_cols
        if len(bio_cols) >= 4
        else (nonblank_cols if len(nonblank_cols) >= 4 else list(range(log_pqn.shape[1])))
    )
    if len(disp_cols) < 4:
        return np.zeros(n_feats, dtype=np.float32)

    bio_mat = log_pqn[:, disp_cols]
    bio_disp = (np.percentile(bio_mat, 90, axis=1) - np.percentile(bio_mat, 10, axis=1)).astype(np.float32)
    if len(qc_cols) >= 2:
        qc_mat = log_pqn[:, qc_cols]
        qc_disp = (np.percentile(qc_mat, 90, axis=1) - np.percentile(qc_mat, 10, axis=1)).astype(np.float32)
        return np.maximum(bio_disp - qc_disp, 0.0).astype(np.float32)
    return bio_disp


def tokenize_extracted_assay(
    assay_dir: Path | str,
    *,
    max_tokens: int = 1024,
    min_dqs: float = 0.35,
    include_blanks: bool = False,
    deduplicate_compounds: bool = True,
    variance_token_frac: float = 0.25,
) -> list[SampleFeatureTokens]:
    """Convert one Phase 1 extracted study-assay directory into SampleFeatureTokens per run.

    When `deduplicate_compounds=True` (default), collapses co-eluting isotopes and adducts sharing
    a Phase 1 `group_id` into one representative compound token carrying empirical M+1/M, M+2/M
    ratios and co-eluting adduct fingerprints. Applies per-run Probabilistic Quotient Normalization
    (PQN) before within-study abundance scaling and subtracts technical Pooled-QC dispersion when
    selecting unsupervised biological variance tokens.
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

    # Load enriched 4-layer run metadata up front so PQN & QC-subtracted dispersion apply everywhere.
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

    run_roles = [_effective_run_role(sid, run_meta_map.get(sid, {}).get("role")) for sid in sample_ids]
    qc_cols = [i for i, r in enumerate(run_roles) if r == "pooled_qc"]
    nonblank_cols = [i for i, r in enumerate(run_roles) if r != "blank"]
    bio_cols = [
        i
        for i, r in enumerate(run_roles)
        if r not in {"blank", "pooled_qc", "dilution_qc", "reference_standard"}
    ]
    ref_cols = qc_cols if len(qc_cols) >= 2 else (nonblank_cols if nonblank_cols else list(range(len(sample_ids))))

    # Load optional frozen DreaMS / MS2 embeddings (training-only) BEFORE grouping/pruning so
    # every feature with paired MS2 supervision is prioritized as group anchor & retained.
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

    # Filter out low-DQS Orbitrap/TOF baseline grass up front.
    if "dqs" in feat_df.columns:
        dqs_raw = feat_df["dqs"].to_numpy(dtype=np.float32)
        keep_mask = dqs_raw >= min_dqs
        if not np.any(keep_mask):
            keep_mask = np.ones(len(feat_df), dtype=bool)
    else:
        dqs_raw = np.ones(len(feat_df), dtype=np.float32)
        keep_mask = np.ones(len(feat_df), dtype=bool)
    keep_idx = np.flatnonzero(keep_mask)

    iso_precomputed: np.ndarray | None = None
    if deduplicate_compounds:
        keep_idx, iso_precomputed = _collapse_compound_groups(feat_df, keep_idx, area_cols, dqs_raw, ms2_map)

    max_cand = max(max_tokens * 12, 16_000)
    if keep_idx.size > max_cand:
        raw_areas_sub = feat_df.iloc[keep_idx][area_cols].to_numpy(dtype=np.float32)
        pqn_areas_sub = _pqn_normalize_areas(raw_areas_sub, ref_cols)
        raw_log_sub = np.log1p(pqn_areas_sub)
        peak_mat = raw_log_sub[:, nonblank_cols] if nonblank_cols else raw_log_sub
        row_peak = np.max(peak_mat, axis=1)
        cand_score = dqs_raw[keep_idx] * row_peak
        n_var_cand = (
            int(round(max_cand * max(0.0, min(0.5, variance_token_frac))))
            if max(len(bio_cols), len(nonblank_cols)) >= 4
            else 0
        )
        n_ab_cand = max_cand - n_var_cand
        top_ab = np.argpartition(cand_score, -n_ab_cand)[-n_ab_cand:]
        chosen_pos = set(top_ab.tolist())
        if n_var_cand > 0:
            disp_cand = dqs_raw[keep_idx] * _compute_bio_dispersion(raw_log_sub, bio_cols, qc_cols, nonblank_cols)
            top_disp = np.argpartition(disp_cand, -n_var_cand)[-n_var_cand:]
            chosen_pos.update(top_disp.tolist())
        if ms2_map and "feature_id" in feat_df.columns:
            raw_fids = feat_df["feature_id"].astype(str).tolist()
            for loc_p, r_i in enumerate(keep_idx.tolist()):
                if raw_fids[r_i] in ms2_map:
                    chosen_pos.add(loc_p)
        sel_pos = np.array(sorted(chosen_pos), dtype=np.int64)
        keep_idx = keep_idx[sel_pos]
        if iso_precomputed is not None:
            iso_precomputed = iso_precomputed[sel_pos]
        del raw_areas_sub, pqn_areas_sub, raw_log_sub

    feat_sub = feat_df.iloc[keep_idx].reset_index(drop=True)
    n_total_feats = len(feat_df)
    del feat_df

    # Load 32-pt EIC patches and normalize to [0, 1] in float32 BEFORE storing as float16
    # (prevents float16 overflow -> inf -> NaN on raw unnormalized float32 intensity patches).
    patches_all: np.ndarray | None = None
    patches_path = adir / "eic_patches.npz"
    if patches_path.exists():
        with np.load(patches_path, allow_pickle=False) as npz:
            if "eic_patches" in npz:
                raw_p = npz["eic_patches"]
                if raw_p.shape[0] == n_total_feats and raw_p.shape[1] == len(sample_ids):
                    sub_p = np.asarray(raw_p[keep_idx], dtype=np.float32)
                    sub_p = np.nan_to_num(sub_p, nan=0.0, posinf=0.0, neginf=0.0)
                    pmax = np.max(sub_p, axis=-1, keepdims=True)
                    sub_p = np.where(pmax > 0.0, sub_p / np.maximum(pmax, 1e-12), 0.0)
                    patches_all = np.clip(sub_p, 0.0, 1.0).astype(np.float16)
                    del sub_p
                del raw_p

    # Per-run PQN removes global injection/sensitivity drift before within-study standardization.
    areas = np.maximum(np.nan_to_num(feat_sub[area_cols].to_numpy(dtype=np.float32), nan=0.0), 0.0)  # (F, N)
    pqn_areas = _pqn_normalize_areas(areas, ref_cols)
    log_areas = np.log1p(pqn_areas)

    # Center on Pooled-QC median (when available) so technical baseline sits at 0,
    # but ALWAYS scale by biological/non-blank cohort IQR (floor 0.50) so tight PQN-normalized
    # Pooled-QCs (IQR ~ 0.1) never 4x-amplify or clip biological fold-changes to +/-6.0!
    ref_mat = log_areas[:, ref_cols]
    ref_med = np.median(ref_mat, axis=1, keepdims=True)
    if len(qc_cols) >= 2:
        fallback_cols = bio_cols if len(bio_cols) >= 2 else nonblank_cols
        if len(fallback_cols) >= 2:
            zero_qc = ref_med[:, 0] <= 0.0
            if np.any(zero_qc):
                fb_mat = log_areas[zero_qc][:, fallback_cols]
                ref_med[zero_qc, 0] = np.median(fb_mat, axis=1)

    scale_cols = bio_cols if len(bio_cols) >= 4 else (nonblank_cols if len(nonblank_cols) >= 2 else ref_cols)
    scale_mat = log_areas[:, scale_cols]
    scale_iqr = np.percentile(scale_mat, 75, axis=1, keepdims=True) - np.percentile(scale_mat, 25, axis=1, keepdims=True)
    ref_scale = np.maximum(scale_iqr / 1.349, 0.50)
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
    iso_all = iso_precomputed if iso_precomputed is not None else _encode_isotope_adduct_features(feat_sub)
    fids_all = feat_sub["feature_id"].astype(str).tolist() if "feature_id" in feat_sub.columns else [f"F{i}" for i in range(len(feat_sub))]

    # Unsupervised biological dispersion (P90-P10 minus technical QC P90-P10 when Pooled-QCs exist).
    cohort_disp = _compute_bio_dispersion(log_areas, bio_cols, qc_cols, nonblank_cols)
    has_disp = bool(np.any(cohort_disp > 0.0))
    var_frac = float(max(0.0, min(0.5, variance_token_frac)))

    tokens_list: list[SampleFeatureTokens] = []
    for s_idx, sid in enumerate(sample_ids):
        rm = run_meta_map.get(sid, {})
        role = run_roles[s_idx]
        if not include_blanks and role == "blank":
            continue

        sample_areas = areas[:, s_idx]
        detected = np.flatnonzero(sample_areas > 0.0)
        if detected.size == 0:
            continue

        # Variance-stratified selection: reserve (1 - var_frac) for top abundance backbone compounds
        # and var_frac for highest QC-corrected biological dispersion (P90-P10) biomarkers.
        if detected.size > max_tokens:
            abund_score = dqs_all[detected] * log_areas[detected, s_idx]
            n_var = int(round(max_tokens * var_frac)) if has_disp else 0
            n_abund = max_tokens - n_var
            if n_var <= 0 or n_abund >= detected.size:
                top_local = np.argpartition(abund_score, -max_tokens)[-max_tokens:]
                sel = np.sort(detected[top_local])
            else:
                ab_order = np.argpartition(abund_score, -n_abund)
                ab_idx = ab_order[-n_abund:]
                rem_idx = ab_order[:-n_abund]
                disp_rem = dqs_all[detected[rem_idx]] * cohort_disp[detected[rem_idx]]
                if rem_idx.size > n_var:
                    var_local = rem_idx[np.argpartition(disp_rem, -n_var)[-n_var:]]
                else:
                    var_local = rem_idx
                sel = np.sort(detected[np.concatenate([ab_idx, var_local])])
        else:
            sel = detected

        # Within-run rank-normalized RT in [0, 1] (invariant to column length / gradient stretch).
        sel_rts = rt_all[sel]
        if sel.size > 1:
            ranks = np.argsort(np.argsort(sel_rts)).astype(np.float32)
            rel_rt = ranks / float(sel.size - 1)
        else:
            rel_rt = np.zeros(sel.size, dtype=np.float32)

        # Within-run intensity percentile rank in [0, 1] (study-independent abundance hierarchy: major vs trace peaks).
        sel_areas = sample_areas[sel]
        if sel.size > 1:
            iranks = np.argsort(np.argsort(sel_areas)).astype(np.float32)
            int_rank = iranks / float(sel.size - 1)
        else:
            int_rank = np.full(sel.size, 0.5, dtype=np.float32)

        # 32-pt EIC patches are already normalized to [0, 1] in float16; guard finite values.
        if patches_all is not None:
            p = np.nan_to_num(
                patches_all[sel, s_idx, :].astype(np.float32, copy=True),
                nan=0.0,
                posinf=1.0,
                neginf=0.0,
            )
            p = np.clip(p, 0.0, 1.0)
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

        # Build per-run MS2 matrix ONLY for the selected <=max_tokens features (avoids multi-GB F x 1024 arrays).
        sel_fids = [fids_all[i] for i in sel]
        sel_ms2: np.ndarray | None = None
        sel_ms2_mask: np.ndarray | None = None
        if ms2_dim > 0:
            sel_ms2 = np.zeros((sel.size, ms2_dim), dtype=np.float32)
            sel_ms2_mask = np.zeros(sel.size, dtype=bool)
            for pos_j, fid in enumerate(sel_fids):
                v = ms2_map.get(fid)
                if v is not None and v.shape[0] == ms2_dim:
                    sel_ms2[pos_j] = v
                    sel_ms2_mask[pos_j] = True

        tokens_list.append(
            SampleFeatureTokens(
                run_id=sid,
                study_id=study_id,
                assay_id=assay_id,
                unit_id=unit_id,
                feature_ids=sel_fids,
                mz=mz_all[sel],
                kmd=kmd_all[sel],
                relative_rt=rel_rt,
                normalized_abundance=norm_abund[sel, s_idx],
                intensity_rank=int_rank,
                dqs_score=dqs_all[sel],
                eic_patches=p,
                isotope_features=iso_all[sel],
                paired_ms2_embeddings=sel_ms2,
                paired_ms2_mask=sel_ms2_mask,
                modality_ids=mod_ids,
                biospecimen_id=bio_str,
                role=role,
                phenotype_label=pheno_str,
            )
        )

    return tokens_list
