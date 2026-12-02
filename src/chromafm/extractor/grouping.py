"""Isotope/adduct degeneracy grouping (khipu-style) & paired DDA MS2 extraction hook."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from chromafm.extractor.consensus import ConsensusFeature
from chromafm.extractor.io import MS1Run, MS2Spectrum
from chromafm.extractor.massgrid import RTWarp
from chromafm.extractor.metrology import StudyMetrology

C13_MASS_DIFF = 1.003354835

POSITIVE_ADDUCT_OFFSETS: dict[str, float] = {
    "[M+H]+": 1.007276467,
    "[M+NH4]+": 18.03382555,
    "[M+Na]+": 22.989218,
    "[M+K]+": 38.963158,
    "[M+H-H2O]+": -17.003288,
    "[M+ACN+H]+": 42.033825,
}

NEGATIVE_ADDUCT_OFFSETS: dict[str, float] = {
    "[M-H]-": -1.007276467,
    "[M-H-H2O]-": -19.017841,
    "[M+Cl]-": 34.969402,
    "[M+HCOO]-": 44.998201,
    "[M+CH3COO]-": 59.013851,
    "[M+Na-2H]-": 20.974666,
}


@dataclass
class PseudospectrumGroup:
    """Group of co-eluting MS1 features originating from the same neutral molecule."""

    group_id: str
    estimated_neutral_mass: float | None
    apex_rt_sec: float
    member_feature_ids: list[str] = field(default_factory=list)
    isotope_ratios: dict[str, float] = field(default_factory=dict)  # e.g., {"M+1/M": 0.14}
    inferred_adducts: dict[str, str] = field(default_factory=dict)  # feature_id -> "[M+H]+"
    charge_state: int = 1


def _safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    """Compute Pearson correlation safely, returning 0.0 for constant vectors."""
    if a.size < 3 or b.size < 3:
        return 0.0
    ac = a - np.mean(a)
    bc = b - np.mean(b)
    denom = float(np.linalg.norm(ac) * np.linalg.norm(bc))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(ac, bc) / denom)


def _profile_correlation(fa: ConsensusFeature, fb: ConsensusFeature) -> float:
    """Compute elution profile correlation between two co-eluting consensus features."""
    if fa.profile_rt_sec is None or fb.profile_rt_sec is None:
        return 1.0
    t0 = max(float(fa.profile_rt_sec[0]), float(fb.profile_rt_sec[0]))
    t1 = min(float(fa.profile_rt_sec[-1]), float(fb.profile_rt_sec[-1]))
    if t1 <= t0:
        return 0.0
    grid = np.linspace(t0, t1, 24, dtype=np.float64)
    pa = np.interp(grid, fa.profile_rt_sec, fa.consensus_profile.astype(np.float64), left=0.0, right=0.0)
    pb = np.interp(grid, fb.profile_rt_sec, fb.consensus_profile.astype(np.float64), left=0.0, right=0.0)
    return _safe_pearson(pa, pb)


def group_degenerate_features(
    features: list[ConsensusFeature],
    metrology: StudyMetrology,
    *,
    polarity: str = "positive",
    min_shape_corr: float = 0.75,
    min_abund_corr: float = 0.70,
) -> list[PseudospectrumGroup]:
    """Group co-eluting 13C isotopes and ESI adducts via O(N log N) vectorized m/z lookup."""
    n = len(features)
    if n == 0:
        return []

    adduct_table = NEGATIVE_ADDUCT_OFFSETS if polarity == "negative" else POSITIVE_ADDUCT_OFFSETS
    primary_adduct = "[M-H]-" if polarity == "negative" else "[M+H]+"
    adduct_items = list(adduct_table.items())

    # Build exact mass-difference lookup targets (delta, kind, payload).
    # Isotope targets first so exact 13C steps take priority over coincident adduct differences.
    iso_targets: list[tuple[float, int, int]] = [
        (C13_MASS_DIFF, 1, 1),
        (2.0 * C13_MASS_DIFF, 2, 1),
        (C13_MASS_DIFF / 2.0, 1, 2),
    ]
    adduct_targets: list[tuple[float, str, str]] = []
    for i in range(len(adduct_items)):
        name_a, off_a = adduct_items[i]
        for j in range(len(adduct_items)):
            if i == j:
                continue
            name_b, off_b = adduct_items[j]
            if off_b > off_a:
                adduct_targets.append((off_b - off_a, name_a, name_b))

    # Sort feature indices by ascending consensus_mz for O(N log N) searchsorted queries.
    mz_order = np.argsort([f.consensus_mz for f in features])
    sorted_mzs = np.array([features[i].consensus_mz for i in mz_order], dtype=np.float64)
    sorted_rts = np.array([features[i].apex_rt_sec for i in mz_order], dtype=np.float64)
    sorted_tols = np.asarray(metrology.mz_tolerance_da(sorted_mzs, n_sigma=4.0), dtype=np.float64)
    sorted_means = np.array([float(np.mean(features[i].sample_areas)) for i in mz_order], dtype=np.float64)

    # Precompute normalized abundance vectors across samples for instant dot-product Pearson correlation.
    n_samples = features[0].sample_areas.size
    use_abund_corr = n_samples >= 4
    abund_unit = np.zeros((n, n_samples), dtype=np.float64)
    abund_varies = np.zeros(n, dtype=bool)
    if use_abund_corr:
        area_mat = np.stack([features[i].sample_areas for i in mz_order], axis=0).astype(np.float64)
        centered = area_mat - np.mean(area_mat, axis=1, keepdims=True)
        norms = np.linalg.norm(centered, axis=1)
        abund_varies = norms > 1e-6 * np.sqrt(n_samples)
        abund_unit[abund_varies] = centered[abund_varies] / norms[abund_varies, None]

    rt_tol = max(0.55 * metrology.median_fwhm_sec, 1.5)

    # Disjoint-set union over original feature indices.
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: int, y: int) -> None:
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[ry] = rx

    iso_edges: list[tuple[int, int, int, int]] = []  # (mono_idx, iso_idx, step, charge)
    adduct_votes: dict[int, dict[str, int]] = {i: {} for i in range(n)}
    # Track matched sorted-index pairs so an isotope pair isn't double-counted as an adduct.
    matched_iso_pairs: set[tuple[int, int]] = set()

    def _query_delta(delta: float) -> tuple[np.ndarray, np.ndarray]:
        """Return vectorized candidate sorted index pairs (lo_pos, hi_pos) matching m/z + delta AND RT."""
        # Conservative pair tolerance sqrt(2) * tol(mz + delta)
        pair_tols = 1.45 * np.asarray(metrology.mz_tolerance_da(sorted_mzs + delta, n_sigma=4.0), dtype=np.float64)
        lo_bounds = np.searchsorted(sorted_mzs, sorted_mzs + delta - pair_tols, side="left")
        hi_bounds = np.searchsorted(sorted_mzs, sorted_mzs + delta + pair_tols, side="right")
        has_hit = np.flatnonzero(hi_bounds > lo_bounds)
        if has_hit.size == 0:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)

        lo_list: list[int] = []
        hi_list: list[int] = []
        for p_lo in has_hit:
            rt_lo = sorted_rts[p_lo]
            mz_lo = sorted_mzs[p_lo]
            t_lo = sorted_tols[p_lo]
            for p_hi in range(int(lo_bounds[p_lo]), int(hi_bounds[p_lo])):
                if p_hi <= p_lo:
                    continue
                if abs(sorted_rts[p_hi] - rt_lo) > rt_tol:
                    continue
                exact_tol = np.hypot(t_lo, sorted_tols[p_hi])
                if abs((sorted_mzs[p_hi] - mz_lo) - delta) <= exact_tol:
                    lo_list.append(int(p_lo))
                    hi_list.append(int(p_hi))
        return np.asarray(lo_list, dtype=np.int64), np.asarray(hi_list, dtype=np.int64)

    def _verify_pair(p_lo: int, p_hi: int) -> bool:
        if use_abund_corr and abund_varies[p_lo] and abund_varies[p_hi]:
            if float(np.dot(abund_unit[p_lo], abund_unit[p_hi])) < min_abund_corr:
                return False
        fa = features[int(mz_order[p_lo])]
        fb = features[int(mz_order[p_hi])]
        return _profile_correlation(fa, fb) >= min_shape_corr

    # 1. Vectorized isotope queries.
    for delta, step, z in iso_targets:
        los, his = _query_delta(delta)
        for p_lo, p_hi in zip(los, his, strict=True):
            if sorted_means[p_lo] <= 0.0 or sorted_means[p_hi] > 1.25 * sorted_means[p_lo]:
                continue
            if not _verify_pair(int(p_lo), int(p_hi)):
                continue
            idx_lo = int(mz_order[p_lo])
            idx_hi = int(mz_order[p_hi])
            union(idx_lo, idx_hi)
            iso_edges.append((idx_lo, idx_hi, step, z))
            matched_iso_pairs.add((int(p_lo), int(p_hi)))

    # 2. Vectorized adduct queries.
    for delta, name_lo, name_hi in adduct_targets:
        los, his = _query_delta(delta)
        for p_lo, p_hi in zip(los, his, strict=True):
            if (int(p_lo), int(p_hi)) in matched_iso_pairs:
                continue
            if not _verify_pair(int(p_lo), int(p_hi)):
                continue
            idx_lo = int(mz_order[p_lo])
            idx_hi = int(mz_order[p_hi])
            union(idx_lo, idx_hi)
            adduct_votes[idx_lo][name_lo] = adduct_votes[idx_lo].get(name_lo, 0) + 1
            adduct_votes[idx_hi][name_hi] = adduct_votes[idx_hi].get(name_hi, 0) + 1

    # Assemble connected components into PseudospectrumGroups.
    mean_areas = np.array([float(np.mean(f.sample_areas)) for f in features], dtype=np.float64)
    components: dict[int, list[int]] = {}
    for i in range(n):
        components.setdefault(find(i), []).append(i)

    iso_by_root: dict[int, list[tuple[int, int, int, int]]] = {}
    for edge in iso_edges:
        iso_by_root.setdefault(find(edge[0]), []).append(edge)

    groups: list[PseudospectrumGroup] = []
    for g_idx, (root, members) in enumerate(
        sorted(components.items(), key=lambda kv: features[kv[0]].apex_rt_sec)
    ):
        members.sort(key=lambda idx: features[idx].consensus_mz)
        inferred_adducts: dict[str, str] = {}
        isotope_ratios: dict[str, float] = {}
        charge = 1

        neutral_masses: list[tuple[float, float]] = []
        for m_idx in members:
            votes = adduct_votes[m_idx]
            if votes:
                best_adduct = max(votes, key=votes.__getitem__)
                inferred_adducts[features[m_idx].feature_id] = best_adduct
                mass_est = features[m_idx].consensus_mz - adduct_table[best_adduct]
                neutral_masses.append((max(mean_areas[m_idx], 1.0), mass_est))

        for mono_i, iso_i, step, z in iso_by_root.get(root, []):
            charge = max(charge, z)
            mono_id = features[mono_i].feature_id
            iso_id = features[iso_i].feature_id
            base_label = inferred_adducts.get(mono_id, primary_adduct)
            if mono_id not in inferred_adducts:
                inferred_adducts[mono_id] = base_label
            inferred_adducts[iso_id] = f"{base_label} [M+{step}]"
            if mean_areas[mono_i] > 1e-12:
                ratio = float(mean_areas[iso_i] / mean_areas[mono_i])
                key = f"M+{step}/M"
                if key not in isotope_ratios:
                    isotope_ratios[key] = ratio

        if neutral_masses:
            w_sum = sum(w for w, _ in neutral_masses)
            est_mass: float | None = float(sum(w * m for w, m in neutral_masses) / max(w_sum, 1e-12))
        elif len(members) > 1:
            dom = max(members, key=lambda idx: mean_areas[idx])
            inferred_adducts.setdefault(features[dom].feature_id, primary_adduct)
            est_mass = float(features[dom].consensus_mz - adduct_table[primary_adduct])
        else:
            est_mass = float(features[members[0]].consensus_mz - adduct_table[primary_adduct])
            inferred_adducts[features[members[0]].feature_id] = primary_adduct

        weights = np.array([max(mean_areas[m], 1.0) for m in members], dtype=np.float64)
        apex_rt = float(
            np.sum(weights * np.array([features[m].apex_rt_sec for m in members])) / np.sum(weights)
        )
        groups.append(
            PseudospectrumGroup(
                group_id=f"G{g_idx:05d}",
                estimated_neutral_mass=est_mass,
                apex_rt_sec=apex_rt,
                member_feature_ids=[features[m].feature_id for m in members],
                isotope_ratios=isotope_ratios,
                inferred_adducts=inferred_adducts,
                charge_state=charge,
            )
        )
    return groups


def link_paired_ms2(
    runs: list[MS1Run],
    warps: list[RTWarp],
    features: list[ConsensusFeature],
    metrology: StudyMetrology,
    *,
    min_precursor_tol_da: float = 0.015,
) -> dict[str, MS2Spectrum]:
    """Attach the best representative embedded DDA MS2 spectrum to each matching ConsensusFeature."""
    if not features:
        return {}

    warped_ms2: list[tuple[float, float, float, MS2Spectrum]] = []
    for run, warp in zip(runs, warps, strict=True):
        for spec in run.ms2_spectra:
            al_rt = float(warp.raw_to_aligned(spec.rt_sec))
            tic = float(np.sum(spec.intensity))
            warped_ms2.append((spec.precursor_mz, al_rt, tic, spec))

    if not warped_ms2:
        return {}

    warped_ms2.sort(key=lambda x: x[0])
    prec_mzs = np.array([x[0] for x in warped_ms2], dtype=np.float64)

    linked: dict[str, MS2Spectrum] = {}
    for feat in features:
        tol_da = max(float(metrology.mz_tolerance_da(feat.consensus_mz, n_sigma=5.0)), min_precursor_tol_da)
        lo = int(np.searchsorted(prec_mzs, feat.consensus_mz - tol_da, side="left"))
        hi = int(np.searchsorted(prec_mzs, feat.consensus_mz + tol_da, side="right"))
        if hi <= lo:
            continue

        rt_pad = 0.25 * metrology.median_fwhm_sec
        best_spec: MS2Spectrum | None = None
        best_score = -1.0
        for idx in range(lo, hi):
            _, al_rt, tic, spec = warped_ms2[idx]
            if (feat.rt_start_sec - rt_pad) <= al_rt <= (feat.rt_end_sec + rt_pad):
                rt_prox = 1.0 / (1.0 + abs(al_rt - feat.apex_rt_sec) / max(metrology.median_fwhm_sec, 1.0))
                score = tic * rt_prox
                if score > best_score:
                    best_score = score
                    best_spec = spec

        if best_spec is not None:
            linked[feat.feature_id] = best_spec

    return linked
