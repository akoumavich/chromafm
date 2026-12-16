"""Publication-grade unified scoring engine for Phase 1 LC-MS1 feature-detection benchmarks.

Computes identical apples-to-apples analytical-chemistry metrics across all competitors:
  - Pillar 1 (MTBLS733): Standard recall / split rate, log2FC accuracy, differential marker F1,
    within-group replicate RSD (supports both explicit ground-truth CSV and multi-tool consensus reference).
  - Pillar 2 (Real Cohorts — MT02, MSV000102295 7-pt dilution, Unseen Multi-Platform S3):
    Pooled-QC CV (median, P75, %<=20%, %<=15%, clean yield), completeness, blank FPR,
    serial-dilution R^2 & slope, real DDA-MS2 precursor recall, 13C isotopologue pairs,
    and all-pairs Matched-Peak CV & feature-overlap matrices.
  - Pillar 3 (Synthetic Ground Truth — Orbitrap & Q-TOF):
    Overall + Asymmetric-only + Co-eluting-doublet-only Precision/Recall/F1, area Pearson r,
    relative area error, QC CV, dilution R^2 & slope, blank FPR.
  - Pillar 4 (Compute): Wall-clock runtime, runs/min, peak RSS RAM, manual parameter count.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats

from chromafm.benchmarks.competitors import CompetitorOutput
from chromafm.benchmarks.metrics import (
    compute_dilution_linearity,
    compute_dilution_slope_accuracy,
    compute_pooled_qc_rsd,
    evaluate_feature_recovery,
)
from chromafm.benchmarks.synthetic import SyntheticCohort
from chromafm.corpus.schema import InjectionRole
from chromafm.extractor.grouping import C13_MASS_DIFF


def _safe_float(v: float | None, digits: int = 4) -> float | None:
    if v is None or not np.isfinite(v):
        return None
    return round(float(v), digits)


def _count_c13_pairs(
    mzs: np.ndarray,
    rts: np.ndarray,
    areas: np.ndarray,  # (N_samples, F)
    fwhm_sec: float,
) -> int:
    """Count physically valid 13C isotopologue pairs (+1.003355 Da, <=10 ppm, co-eluting, 0.02..0.85 ratio)."""
    n_f = int(mzs.size)
    if n_f < 2:
        return 0
    order = np.argsort(mzs)
    mzs_s = mzs[order]
    rts_s = rts[order]
    mean_a_s = np.mean(np.maximum(areas[:, order], 0.0), axis=0)
    rt_tol = max(0.65 * fwhm_sec, 2.5)
    n_pairs = 0
    for i in range(n_f):
        a0 = float(mean_a_s[i])
        if a0 <= 0.0:
            continue
        tgt = float(mzs_s[i]) + C13_MASS_DIFF
        dmz = max(0.004, 10e-6 * tgt)
        lo = int(np.searchsorted(mzs_s, tgt - dmz, side="left"))
        hi = int(np.searchsorted(mzs_s, tgt + dmz, side="right"))
        for j in range(lo, hi):
            if abs(float(rts_s[j]) - float(rts_s[i])) <= rt_tol:
                r = float(mean_a_s[j]) / a0
                if 0.02 <= r <= 0.85:
                    n_pairs += 1
                    break
    return n_pairs


def _ms2_precursor_recall(
    mzs: np.ndarray,
    rts: np.ndarray,
    ms2_triggers: list[tuple[float, float]],
    fwhm_sec: float,
) -> float | None:
    """Fraction of real unique DDA-MS2 precursor (m/z, RT) ions recovered within 10 ppm & max(1.5*FWHM, 6s)."""
    if not ms2_triggers:
        return None
    if mzs.size == 0:
        return 0.0
    order = np.argsort(mzs)
    mzs_s = mzs[order]
    rts_s = rts[order]
    rt_tol = max(1.5 * fwhm_sec, 6.0)
    matched = 0
    for pmz, prt in ms2_triggers:
        dmz = max(0.005, 10e-6 * pmz)
        lo = int(np.searchsorted(mzs_s, pmz - dmz, side="left"))
        hi = int(np.searchsorted(mzs_s, pmz + dmz, side="right"))
        if lo < hi and np.any(np.abs(rts_s[lo:hi] - prt) <= rt_tol):
            matched += 1
    return float(matched) / float(len(ms2_triggers))


def _ecdf_summary(values: np.ndarray) -> dict[str, list[float]]:
    """Compact ECDF summary on a fixed CV grid [0.02..1.0] for publication plotting."""
    grid = [0.02, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.75, 1.00]
    fin = values[np.isfinite(values)]
    if fin.size == 0:
        return {"cv_grid": grid, "cdf": [0.0] * len(grid)}
    return {
        "cv_grid": grid,
        "cdf": [round(float(np.mean(fin <= g)), 4) for g in grid],
    }


# ---------------------------------------------------------------------------
# Pillar 2: Real-world cohort scoring (MT02, MSV000102295 dilution, Unseen S3)
# ---------------------------------------------------------------------------


def score_real_cohort(
    out: CompetitorOutput,
    *,
    qc_idxs: list[int],
    blank_idxs: list[int] | None = None,
    dilution_pairs: list[tuple[int, float]] | None = None,
    ms2_triggers: list[tuple[float, float]] | None = None,
    fwhm_sec: float = 4.0,
) -> dict[str, Any]:
    """Compute unified analytical-chemistry metrics for one competitor on a real LC-HRMS cohort."""
    n_runs = max(len(out.sample_ids), 1)
    base: dict[str, Any] = {
        "tool": out.tool,
        "status": out.status,
        "version": out.version,
        "wall_sec": round(float(out.wall_sec), 2),
        "runs_per_min": round(float(n_runs / max(out.wall_sec, 1e-3) * 60.0), 2) if out.wall_sec > 0 else None,
        "peak_rss_mb": round(float(out.peak_rss_mb), 1),
        "n_manual_params": int(out.n_manual_params),
        "n_features": int(out.n_features),
        "n_compounds": out.n_compounds,
        "error": out.error,
    }
    if out.status != "ok" or out.n_features == 0:
        return base

    mzs = out.mzs
    rts = out.rts_sec
    areas = out.areas  # (N_samples, F)
    n_f = out.n_features

    # 13C isotopologue pairs & real DDA MS2 precursor recall
    base["n_c13_pairs"] = _count_c13_pairs(mzs, rts, areas, fwhm_sec)
    if ms2_triggers:
        base["ms2_n_triggers"] = len(ms2_triggers)
        base["ms2_precursor_recall"] = _safe_float(_ms2_precursor_recall(mzs, rts, ms2_triggers, fwhm_sec))

    # Blank filter (>3x mean blank) when blanks are present
    bio_mask = np.ones(n_f, dtype=bool)
    if blank_idxs and len(blank_idxs) >= 1:
        mean_blk = np.mean(areas[blank_idxs], axis=0)
        ref_idxs = qc_idxs if len(qc_idxs) >= 1 else [i for i in range(areas.shape[0]) if i not in set(blank_idxs)]
        mean_ref = np.mean(areas[ref_idxs], axis=0) if ref_idxs else np.mean(areas, axis=0)
        bio_mask = mean_ref > (3.0 * mean_blk + 1e-12)
        base["n_bio_gt_3x_blank"] = int(np.sum(bio_mask))
        base["blank_fpr"] = _safe_float(float(np.mean(~bio_mask)))

    # Pooled-QC reproducibility (no post-hoc batch correction)
    if len(qc_idxs) >= 3:
        qa = areas[qc_idxs]  # (N_qc, F)
        det = qa > 0.0
        comp = np.mean(det, axis=0)
        base["qc_completeness"] = _safe_float(float(np.mean(comp)))

        min_det = max(3, len(qc_idxs) // 2)
        cvs = np.full(n_f, np.nan, dtype=np.float64)
        for j in range(n_f):
            vals = qa[det[:, j], j]
            if vals.size >= min_det:
                mu = float(np.mean(vals))
                if mu > 0.0:
                    cvs[j] = float(np.std(vals, ddof=1) / mu)

        fin = cvs[np.isfinite(cvs)]
        base["qc_n_eval"] = int(fin.size)
        base["qc_median_cv"] = _safe_float(float(np.median(fin))) if fin.size else None
        base["qc_p75_cv"] = _safe_float(float(np.percentile(fin, 75))) if fin.size else None
        base["qc_pct_under_20"] = _safe_float(float(np.mean(fin <= 0.20))) if fin.size else 0.0
        base["qc_pct_under_15"] = _safe_float(float(np.mean(fin <= 0.15))) if fin.size else 0.0
        base["qc_n_under_20"] = int(np.sum(fin <= 0.20))
        base["qc_n_under_15"] = int(np.sum(fin <= 0.15))
        base["qc_cv_ecdf"] = _ecdf_summary(fin)

        # 100%-complete QC subset (classic MT02 / asari table metric)
        full_mask = np.all(det, axis=0) & bio_mask
        full_cvs = cvs[full_mask & np.isfinite(cvs)]
        base["qc_n_100pct_complete"] = int(np.sum(full_mask))
        base["qc_100pct_median_cv"] = _safe_float(float(np.median(full_cvs))) if full_cvs.size else None
        base["qc_100pct_n_under_20"] = int(np.sum(full_cvs <= 0.20))
        base["qc_100pct_pct_under_20"] = _safe_float(float(np.mean(full_cvs <= 0.20))) if full_cvs.size else 0.0

    # Serial dilution linearity (e.g. MSV000102295 7-point ladder)
    if dilution_pairs and len(dilution_pairs) >= 3:
        d_idx = [p[0] for p in dilution_pairs]
        d_fac = np.asarray([p[1] for p in dilution_pairs], dtype=np.float64)
        if float(np.std(d_fac)) > 0.0:
            # Evaluate on biological (blank-filtered) features detected in highest-concentration point
            hi_idx = d_idx[int(np.argmax(d_fac))]
            eval_mask = bio_mask & (areas[hi_idx] > 0.0)
            if len(qc_idxs) >= 3:
                eval_mask = eval_mask & (np.mean(areas[qc_idxs] > 0.0, axis=0) >= 0.5)
            sub_areas = areas[np.ix_(d_idx, eval_mask)]
            if sub_areas.shape[1] > 0:
                r2 = compute_dilution_linearity(sub_areas, d_fac)
                sl = compute_dilution_slope_accuracy(sub_areas, d_fac)
                fin_r2 = r2[np.isfinite(r2)]
                fin_sl = sl[np.isfinite(sl)]
                base["dil_n_eval"] = int(fin_r2.size)
                base["dil_median_r2"] = _safe_float(float(np.median(fin_r2))) if fin_r2.size else None
                base["dil_pct_r2_ge_090"] = _safe_float(float(np.mean(fin_r2 >= 0.90))) if fin_r2.size else 0.0
                base["dil_n_r2_ge_090"] = int(np.sum(fin_r2 >= 0.90))
                base["dil_median_slope"] = _safe_float(float(np.median(fin_sl))) if fin_sl.size else None
                base["dil_median_slope_err"] = _safe_float(float(np.median(np.abs(fin_sl - 1.0)))) if fin_sl.size else None
    return base


def compute_pairwise_matched_cv_matrix(
    outputs: dict[str, CompetitorOutput],
    qc_idxs: list[int],
    *,
    fwhm_sec: float = 4.0,
    mz_tol_ppm: float = 10.0,
    rt_tol_sec: float | None = None,
) -> dict[str, dict[str, dict[str, Any]]]:
    """All-pairs apples-to-apples Matched-Peak CV & feature-overlap matrix across every tool pair."""
    valid_tools = [t for t, o in outputs.items() if o.status == "ok" and o.n_features > 0]
    rt_tol = float(rt_tol_sec) if rt_tol_sec is not None else max(1.5 * fwhm_sec, 6.0)
    min_det = max(3, len(qc_idxs) // 2) if len(qc_idxs) >= 3 else 0

    matrix: dict[str, dict[str, dict[str, Any]]] = {t: {} for t in valid_tools}
    for ta in valid_tools:
        oa = outputs[ta]
        for tb in valid_tools:
            if ta == tb:
                continue
            ob = outputs[tb]
            order_b = np.argsort(ob.mzs)
            bm_s = ob.mzs[order_b]
            br_s = ob.rts_sec[order_b]

            matched_a_cv: list[float] = []
            matched_b_cv: list[float] = []
            n_overlap = 0
            used_b: set[int] = set()

            for i in range(oa.n_features):
                mz_i = float(oa.mzs[i])
                rt_i = float(oa.rts_sec[i])
                dmz = max(0.004, mz_tol_ppm * 1e-6 * mz_i)
                lo = int(np.searchsorted(bm_s, mz_i - dmz, side="left"))
                hi = int(np.searchsorted(bm_s, mz_i + dmz, side="right"))
                if lo >= hi:
                    continue
                best_j = -1
                best_dt = rt_tol + 1.0
                for pos in range(lo, hi):
                    j = int(order_b[pos])
                    if j in used_b:
                        continue
                    dt = abs(float(br_s[pos]) - rt_i)
                    if dt <= rt_tol and dt < best_dt:
                        best_dt = dt
                        best_j = j
                if best_j < 0:
                    continue
                used_b.add(best_j)
                n_overlap += 1

                if min_det >= 3:
                    va = oa.areas[qc_idxs, i]
                    vb = ob.areas[qc_idxs, best_j]
                    va = va[va > 0.0]
                    vb = vb[vb > 0.0]
                    if va.size >= min_det and vb.size >= min_det:
                        mu_a, mu_b = float(np.mean(va)), float(np.mean(vb))
                        if mu_a > 0.0 and mu_b > 0.0:
                            matched_a_cv.append(float(np.std(va, ddof=1) / mu_a))
                            matched_b_cv.append(float(np.std(vb, ddof=1) / mu_b))

            union_n = max(oa.n_features + ob.n_features - n_overlap, 1)
            entry: dict[str, Any] = {
                "overlap_n": int(n_overlap),
                "jaccard": _safe_float(n_overlap / union_n),
                "recall_of_other": _safe_float(n_overlap / max(ob.n_features, 1)),
                "matched_cv_n": int(len(matched_a_cv)),
            }
            if matched_a_cv:
                arr_a = np.asarray(matched_a_cv, dtype=np.float64)
                arr_b = np.asarray(matched_b_cv, dtype=np.float64)
                entry["median_cv_self"] = _safe_float(float(np.median(arr_a)))
                entry["median_cv_other"] = _safe_float(float(np.median(arr_b)))
                entry["win_rate_self"] = _safe_float(float(np.mean(arr_a < arr_b)))
            matrix[ta][tb] = entry
    return matrix


# ---------------------------------------------------------------------------
# Pillar 1: MTBLS733 Standard Mixture & Differential Quantification
# ---------------------------------------------------------------------------


def _bh_fdr(pvals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR q-values."""
    n = pvals.size
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    p = np.where(np.isfinite(pvals), pvals, 1.0)
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / np.arange(1, n + 1, dtype=np.float64)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n, dtype=np.float64)
    out[order] = np.clip(q, 0.0, 1.0)
    return out


def _group_differential_stats(
    areas: np.ndarray,  # (N_samples, F)
    sa_idxs: list[int],
    sb_idxs: list[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-feature SA CV, SB CV, log2FC(SA/SB), Welch p-value, and BH-FDR q-value."""
    n_f = areas.shape[1]
    sa = areas[sa_idxs]
    sb = areas[sb_idxs]

    sa_cv = compute_pooled_qc_rsd(sa) if sa.shape[0] >= 2 else np.full(n_f, np.nan)
    sb_cv = compute_pooled_qc_rsd(sb) if sb.shape[0] >= 2 else np.full(n_f, np.nan)

    # Pseudo-count floor to avoid log2(0) blowup while preserving true ratios
    pos_vals = areas[areas > 0.0]
    floor = float(np.percentile(pos_vals, 5) * 0.1) if pos_vals.size > 0 else 1.0
    floor = max(floor, 1e-6)

    mu_a = np.mean(sa, axis=0)
    mu_b = np.mean(sb, axis=0)
    log2fc = np.log2((mu_a + floor) / (mu_b + floor))

    la = np.log2(sa + floor)
    lb = np.log2(sb + floor)
    pvals = np.ones(n_f, dtype=np.float64)
    for j in range(n_f):
        if np.std(la[:, j]) > 1e-12 or np.std(lb[:, j]) > 1e-12:
            res = stats.ttest_ind(la[:, j], lb[:, j], equal_var=False)
            if np.isfinite(res.pvalue):
                pvals[j] = float(res.pvalue)
    qvals = _bh_fdr(pvals)
    return sa_cv, sb_cv, log2fc, pvals, qvals


def score_mtbls733_benchmark(
    outputs: dict[str, CompetitorOutput],
    sa_idxs: list[int],
    sb_idxs: list[int],
    *,
    truth_table: list[dict[str, float]] | None = None,
    mz_tol_ppm: float = 10.0,
    rt_tol_sec: float = 15.0,
) -> dict[str, Any]:
    """Score Pillar 1 (MTBLS733 SA vs SB) across all tools + multi-tool consensus reference."""
    per_tool_stats: dict[str, dict[str, Any]] = {}
    tool_diff_arrays: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

    for tool, out in outputs.items():
        n_runs = max(len(out.sample_ids), 1)
        row: dict[str, Any] = {
            "tool": tool,
            "status": out.status,
            "version": out.version,
            "wall_sec": round(float(out.wall_sec), 2),
            "runs_per_min": round(float(n_runs / max(out.wall_sec, 1e-3) * 60.0), 2) if out.wall_sec > 0 else None,
            "peak_rss_mb": round(float(out.peak_rss_mb), 1),
            "n_manual_params": int(out.n_manual_params),
            "n_features": int(out.n_features),
            "n_compounds": out.n_compounds,
            "error": out.error,
        }
        if out.status != "ok" or out.n_features == 0:
            per_tool_stats[tool] = row
            continue

        sa_cv, sb_cv, log2fc, pvals, qvals = _group_differential_stats(out.areas, sa_idxs, sb_idxs)
        comb_cv = np.nanmean(np.vstack([sa_cv, sb_cv]), axis=0)
        fin_sa = sa_cv[np.isfinite(sa_cv)]
        fin_sb = sb_cv[np.isfinite(sb_cv)]
        fin_comb = comb_cv[np.isfinite(comb_cv)]

        det_all = np.all(out.areas[sa_idxs + sb_idxs] > 0.0, axis=0)
        sig_mask = (pvals < 0.05) & (np.abs(log2fc) > 1.0)
        fdr_mask = (qvals < 0.05) & (np.abs(log2fc) > 1.0)

        row.update(
            {
                "sa_median_cv": _safe_float(float(np.median(fin_sa))) if fin_sa.size else None,
                "sb_median_cv": _safe_float(float(np.median(fin_sb))) if fin_sb.size else None,
                "replicate_median_cv": _safe_float(float(np.median(fin_comb))) if fin_comb.size else None,
                "replicate_pct_under_20": _safe_float(float(np.mean(fin_comb <= 0.20))) if fin_comb.size else 0.0,
                "replicate_n_under_20": int(np.sum(fin_comb <= 0.20)),
                "completeness_all_runs": _safe_float(float(np.mean(det_all))),
                "n_100pct_complete": int(np.sum(det_all)),
                "n_sig_markers_p05_fc2": int(np.sum(sig_mask)),
                "n_fdr_markers_q05_fc2": int(np.sum(fdr_mask)),
                "n_c13_pairs": _count_c13_pairs(out.mzs, out.rts_sec, out.areas, fwhm_sec=5.0),
                "replicate_cv_ecdf": _ecdf_summary(fin_comb),
            }
        )
        per_tool_stats[tool] = row
        tool_diff_arrays[tool] = (comb_cv, log2fc, pvals, qvals)

    # Build reference ion table: explicit Li et al. ground-truth CSV if supplied,
    # AND always compute multi-tool high-confidence consensus reference across distinct tool families!
    def _family(t: str) -> str:
        return "chromafm" if t.startswith("chromafm") else t

    ok_tools = [t for t, o in outputs.items() if o.status == "ok" and o.n_features > 0]
    families_present = sorted({_family(t) for t in ok_tools})
    consensus_refs: list[dict[str, float]] = []

    if len(families_present) >= 2:
        # Collect clean (replicate CV <= 0.25) ions from one representative per family to avoid voting bias
        fam_rep: dict[str, str] = {}
        for fam in families_present:
            cands = [t for t in ok_tools if _family(t) == fam]
            # Pick best/primary tool per family
            if "chromafm_peak_gat" in cands:
                fam_rep[fam] = "chromafm_peak_gat"
            else:
                fam_rep[fam] = cands[0]

        clusters: list[dict[str, Any]] = []
        for fam, tname in fam_rep.items():
            o = outputs[tname]
            comb_cv, log2fc, pvals, _ = tool_diff_arrays[tname]
            for i in range(o.n_features):
                if not np.isfinite(comb_cv[i]) or comb_cv[i] > 0.25:
                    continue
                mz_i, rt_i = float(o.mzs[i]), float(o.rts_sec[i])
                placed = False
                for cl in clusters:
                    if fam in cl["fams"]:
                        continue
                    ppm = abs(mz_i - cl["mz"]) / max(cl["mz"], 1.0) * 1e6
                    if ppm <= mz_tol_ppm and abs(rt_i - cl["rt"]) <= rt_tol_sec:
                        cl["fams"].add(fam)
                        cl["mzs"].append(mz_i)
                        cl["rts"].append(rt_i)
                        cl["fcs"].append(float(log2fc[i]))
                        cl["sigs"].append(bool(pvals[i] < 0.05 and abs(log2fc[i]) > 1.0))
                        cl["mz"] = float(np.mean(cl["mzs"]))
                        cl["rt"] = float(np.mean(cl["rts"]))
                        placed = True
                        break
                if not placed:
                    clusters.append(
                        {
                            "mz": mz_i,
                            "rt": rt_i,
                            "fams": {fam},
                            "mzs": [mz_i],
                            "rts": [rt_i],
                            "fcs": [float(log2fc[i])],
                            "sigs": [bool(pvals[i] < 0.05 and abs(log2fc[i]) > 1.0)],
                        }
                    )

        min_votes = max(2, int(np.ceil(len(families_present) * 0.5)))
        for cl in clusters:
            if len(cl["fams"]) >= min_votes:
                med_fc = float(np.median(cl["fcs"]))
                is_diff = 1.0 if (sum(cl["sigs"]) >= min_votes and abs(med_fc) > 1.0) else 0.0
                consensus_refs.append({"mz": cl["mz"], "rt_sec": cl["rt"], "true_log2fc": med_fc, "is_diff": is_diff})

    def _eval_against_ref(ref_list: list[dict[str, float]], prefix: str) -> None:
        if not ref_list:
            return
        ref_mz = np.array([r["mz"] for r in ref_list], dtype=np.float64)
        ref_rt = np.array([r["rt_sec"] for r in ref_list], dtype=np.float64)
        ref_fc = np.array([r.get("true_log2fc", np.nan) for r in ref_list], dtype=np.float64)
        ref_diff = np.array([bool(r.get("is_diff", 0.0) > 0.5) for r in ref_list], dtype=bool)

        for tool in ok_tools:
            o = outputs[tool]
            _, log2fc, pvals, _ = tool_diff_arrays[tool]
            order = np.argsort(o.mzs)
            tm_s = o.mzs[order]
            tr_s = o.rts_sec[order]

            matched_ref = 0
            total_hits = 0
            pred_fcs: list[float] = []
            true_fcs: list[float] = []
            tp_diff = fp_diff = fn_diff = 0

            for ri in range(ref_mz.size):
                dmz = max(0.004, mz_tol_ppm * 1e-6 * float(ref_mz[ri]))
                lo = int(np.searchsorted(tm_s, float(ref_mz[ri]) - dmz, side="left"))
                hi = int(np.searchsorted(tm_s, float(ref_mz[ri]) + dmz, side="right"))
                hits: list[tuple[float, int]] = []
                for pos in range(lo, hi):
                    dt = abs(float(tr_s[pos]) - float(ref_rt[ri]))
                    if dt <= rt_tol_sec:
                        ppm = abs(float(tm_s[pos]) - float(ref_mz[ri])) / max(float(ref_mz[ri]), 1.0) * 1e6
                        hits.append((float(np.hypot(ppm / mz_tol_ppm, dt / rt_tol_sec)), int(order[pos])))
                if not hits:
                    if ref_diff[ri]:
                        fn_diff += 1
                    continue
                matched_ref += 1
                total_hits += len(hits)
                hits.sort(key=lambda x: x[0])
                best_j = hits[0][1]
                p_fc = float(log2fc[best_j])
                p_diff = bool(pvals[best_j] < 0.05 and abs(p_fc) > 1.0)
                if np.isfinite(ref_fc[ri]):
                    true_fcs.append(float(ref_fc[ri]))
                    pred_fcs.append(p_fc)
                if ref_diff[ri] and p_diff:
                    tp_diff += 1
                elif ref_diff[ri] and not p_diff:
                    fn_diff += 1
                elif (not ref_diff[ri]) and p_diff:
                    fp_diff += 1

            recall = matched_ref / max(ref_mz.size, 1)
            split_rate = (total_hits - matched_ref) / max(matched_ref, 1) if matched_ref > 0 else 0.0
            d_prec = tp_diff / max(tp_diff + fp_diff, 1)
            d_rec = tp_diff / max(tp_diff + fn_diff, 1)
            d_f1 = (2 * d_prec * d_rec / (d_prec + d_rec)) if (d_prec + d_rec) > 0 else 0.0

            fc_r = fc_mae = fc_within_20 = None
            if len(true_fcs) >= 3:
                t_arr = np.asarray(true_fcs, dtype=np.float64)
                p_arr = np.asarray(pred_fcs, dtype=np.float64)
                if np.std(t_arr) > 1e-9 and np.std(p_arr) > 1e-9:
                    fc_r = float(np.corrcoef(t_arr, p_arr)[0, 1])
                fc_mae = float(np.mean(np.abs(p_arr - t_arr)))
                # Ratio within +-20%: |2^p / 2^t - 1| <= 0.20  <=> |p - t| <= log2(1.2) ~ 0.263
                fc_within_20 = float(np.mean(np.abs(p_arr - t_arr) <= np.log2(1.2)))

            per_tool_stats[tool].update(
                {
                    f"{prefix}_n_ref": int(ref_mz.size),
                    f"{prefix}_recall": _safe_float(recall),
                    f"{prefix}_split_rate": _safe_float(split_rate),
                    f"{prefix}_log2fc_r": _safe_float(fc_r),
                    f"{prefix}_log2fc_mae": _safe_float(fc_mae),
                    f"{prefix}_fc_within_20pct": _safe_float(fc_within_20),
                    f"{prefix}_diff_precision": _safe_float(d_prec),
                    f"{prefix}_diff_recall": _safe_float(d_rec),
                    f"{prefix}_diff_f1": _safe_float(d_f1),
                    f"{prefix}_fc_scatter": {
                        "true": [round(x, 3) for x in true_fcs[:400]],
                        "pred": [round(x, 3) for x in pred_fcs[:400]],
                    },
                }
            )

    if truth_table:
        _eval_against_ref(truth_table, "gt")
    if consensus_refs:
        _eval_against_ref(consensus_refs, "consensus")

    # Pairwise matched-peak CV matrix on SA replicates
    matched_sa = compute_pairwise_matched_cv_matrix(outputs, sa_idxs, fwhm_sec=5.0, mz_tol_ppm=mz_tol_ppm, rt_tol_sec=rt_tol_sec)
    return {
        "n_sa": len(sa_idxs),
        "n_sb": len(sb_idxs),
        "n_consensus_refs": len(consensus_refs),
        "families_in_consensus": families_present,
        "tools": per_tool_stats,
        "pairwise_matched_sa": matched_sa,
    }


# ---------------------------------------------------------------------------
# Pillar 3: Synthetic Non-Gaussian & Co-Eluting Isomer Ground-Truth Scoring
# ---------------------------------------------------------------------------


def score_synthetic_cohort(
    out: CompetitorOutput,
    cohort: SyntheticCohort,
    *,
    mz_tol_ppm: float = 15.0,
    rt_tol_sec: float = 8.0,
) -> dict[str, Any]:
    """Score Pillar 3 synthetic ground truth with explicit asymmetric & co-eluting breakdowns."""
    n_runs = max(len(cohort.runs), 1)
    row: dict[str, Any] = {
        "tool": out.tool,
        "status": out.status,
        "version": out.version,
        "wall_sec": round(float(out.wall_sec), 2),
        "runs_per_min": round(float(n_runs / max(out.wall_sec, 1e-3) * 60.0), 2) if out.wall_sec > 0 else None,
        "peak_rss_mb": round(float(out.peak_rss_mb), 1),
        "n_manual_params": int(out.n_manual_params),
        "n_truth": len(cohort.truths),
        "n_features": int(out.n_features),
        "n_compounds": out.n_compounds,
        "error": out.error,
    }
    if out.status != "ok" or out.n_features == 0:
        return row

    truth_mz = np.array([t.mz for t in cohort.truths], dtype=np.float64)
    truth_rt = np.array([t.apex_rt_sec for t in cohort.truths], dtype=np.float64)
    truth_areas = np.stack([t.true_areas for t in cohort.truths], axis=1)

    rec = evaluate_feature_recovery(
        truth_mz, truth_rt, truth_areas, out.mzs, out.rts_sec, out.areas,
        mz_tol_ppm=mz_tol_ppm, rt_tol_sec=rt_tol_sec,
    )
    row.update(
        {
            "n_matched": int(rec.n_matched),
            "precision": _safe_float(rec.precision),
            "recall": _safe_float(rec.recall),
            "f1": _safe_float(rec.f1),
            "median_area_corr": _safe_float(rec.median_area_corr),
            "median_rel_area_err": _safe_float(rec.median_relative_area_error),
        }
    )

    # Physics-stratified sub-scores: Asymmetric (HILIC tailing + fronting) vs Co-eluting isomers
    for label, mask in [
        ("asymmetric", np.array([t.shape_kind in ("hilic_tailing", "fronting_overload") for t in cohort.truths])),
        ("coeluting", np.array([bool(t.is_coeluting) for t in cohort.truths])),
        ("gaussian", np.array([t.shape_kind == "gaussian" for t in cohort.truths])),
    ]:
        if int(np.sum(mask)) == 0:
            continue
        sub_rec = evaluate_feature_recovery(
            truth_mz[mask], truth_rt[mask], truth_areas[:, mask],
            out.mzs, out.rts_sec, out.areas,
            mz_tol_ppm=mz_tol_ppm, rt_tol_sec=rt_tol_sec,
        )
        row[f"{label}_n_truth"] = int(np.sum(mask))
        row[f"{label}_recall"] = _safe_float(sub_rec.recall)
        row[f"{label}_area_corr"] = _safe_float(sub_rec.median_area_corr)
        row[f"{label}_rel_area_err"] = _safe_float(sub_rec.median_relative_area_error)

    # Pooled-QC RSD, Dilution linearity & Blank FPR
    qc_idxs = [i for i, r in enumerate(cohort.runs) if r.role == InjectionRole.POOLED_QC]
    blk_idxs = [i for i, r in enumerate(cohort.runs) if r.role == InjectionRole.BLANK]
    dil_pairs = [
        (i, float(r.dilution_factor))
        for i, r in enumerate(cohort.runs)
        if r.role == InjectionRole.DILUTION_QC and r.dilution_factor is not None and r.dilution_factor > 0
    ]
    if len(qc_idxs) >= 2:
        rsd = compute_pooled_qc_rsd(out.areas[qc_idxs])
        fin = rsd[np.isfinite(rsd)]
        row["qc_median_cv"] = _safe_float(float(np.median(fin))) if fin.size else None
        row["qc_pct_under_20"] = _safe_float(float(np.mean(fin <= 0.20))) if fin.size else 0.0
    if len(dil_pairs) >= 3:
        d_i = [p[0] for p in dil_pairs]
        d_f = np.array([p[1] for p in dil_pairs], dtype=np.float64)
        r2 = compute_dilution_linearity(out.areas[d_i], d_f)
        sl = compute_dilution_slope_accuracy(out.areas[d_i], d_f)
        fin_r2 = r2[np.isfinite(r2)]
        fin_sl = sl[np.isfinite(sl)]
        row["dil_median_r2"] = _safe_float(float(np.median(fin_r2))) if fin_r2.size else None
        row["dil_median_slope"] = _safe_float(float(np.median(fin_sl))) if fin_sl.size else None
    if blk_idxs and qc_idxs:
        mean_blk = np.mean(out.areas[blk_idxs], axis=0)
        mean_qc = np.mean(out.areas[qc_idxs], axis=0)
        row["blank_fpr"] = _safe_float(float(np.mean(mean_blk > 0.2 * np.maximum(mean_qc, 1e-12))))
    return row
