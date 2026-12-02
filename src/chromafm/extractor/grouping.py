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
        return 1.0  # fallback when profiles lack RT grids
    t0 = max(float(fa.profile_rt_sec[0]), float(fb.profile_rt_sec[0]))
    t1 = min(float(fa.profile_rt_sec[-1]), float(fb.profile_rt_sec[-1]))
    if t1 <= t0:
        return 0.0
    grid = np.linspace(t0, t1, 32, dtype=np.float64)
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
    """Group co-eluting 13C isotopes and ESI adducts into khipu-style PseudospectrumGroups."""
    n = len(features)
    if n == 0:
        return []

    adduct_table = NEGATIVE_ADDUCT_OFFSETS if polarity == "negative" else POSITIVE_ADDUCT_OFFSETS
    primary_adduct = "[M-H]-" if polarity == "negative" else "[M+H]+"
    adduct_items = list(adduct_table.items())

    # Precompute pairwise adduct mass differences (delta_mz -> (adduct_low, adduct_high)).
    adduct_deltas: list[tuple[float, str, str]] = []
    for i in range(len(adduct_items)):
        name_a, off_a = adduct_items[i]
        for j in range(len(adduct_items)):
            if i == j:
                continue
            name_b, off_b = adduct_items[j]
            if off_b > off_a:
                adduct_deltas.append((off_b - off_a, name_a, name_b))

    rt_order = np.argsort([f.apex_rt_sec for f in features])
    sorted_rts = np.array([features[i].apex_rt_sec for i in rt_order], dtype=np.float64)
    rt_tol = max(0.55 * metrology.median_fwhm_sec, 1.5)
    mean_areas = np.array([float(np.mean(f.sample_areas)) for f in features], dtype=np.float64)

    # Disjoint-set union for connected component grouping.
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

    # Track annotations discovered on edges.
    iso_edges: list[tuple[int, int, int, int]] = []  # (mono_idx, iso_idx, step, charge)
    adduct_votes: dict[int, dict[str, int]] = {i: {} for i in range(n)}

    for pos_a in range(n):
        idx_a = int(rt_order[pos_a])
        fa = features[idx_a]
        rt_a = sorted_rts[pos_a]

        pos_b = pos_a + 1
        while pos_b < n and (sorted_rts[pos_b] - rt_a) <= rt_tol:
            idx_b = int(rt_order[pos_b])
            fb = features[idx_b]
            pos_b += 1

            # Order pair by ascending m/z.
            if fa.consensus_mz <= fb.consensus_mz:
                lo_i, hi_i, f_lo, f_hi = idx_a, idx_b, fa, fb
            else:
                lo_i, hi_i, f_lo, f_hi = idx_b, idx_a, fb, fa

            dmz = f_hi.consensus_mz - f_lo.consensus_mz
            if dmz <= 0.1 or dmz > 100.0:
                continue

            tol_lo = float(metrology.mz_tolerance_da(f_lo.consensus_mz, n_sigma=4.5))
            tol_hi = float(metrology.mz_tolerance_da(f_hi.consensus_mz, n_sigma=4.5))
            pair_tol = float(np.hypot(tol_lo, tol_hi))

            # Quick m/z match check before expensive profile correlation.
            matched_iso: tuple[int, int] | None = None
            for z in (1, 2):
                for step in (1, 2):
                    expected = step * C13_MASS_DIFF / z
                    if abs(dmz - expected) <= pair_tol:
                        # Heavier isotopologue should generally have lower mean abundance than monoisotopic parent.
                        if mean_areas[lo_i] > 0 and mean_areas[hi_i] <= 1.25 * mean_areas[lo_i]:
                            matched_iso = (step, z)
                            break
                if matched_iso is not None:
                    break

            matched_adduct: tuple[str, str] | None = None
            if matched_iso is None:
                for expected_delta, name_lo, name_hi in adduct_deltas:
                    if abs(dmz - expected_delta) <= pair_tol:
                        matched_adduct = (name_lo, name_hi)
                        break

            if matched_iso is None and matched_adduct is None:
                continue

            # Verify chromatographic co-elution via shape & cross-sample abundance correlation.
            shape_r = _profile_correlation(f_lo, f_hi)
            if shape_r < min_shape_corr:
                continue

            if f_lo.sample_areas.size >= 4:
                abund_r = _safe_pearson(f_lo.sample_areas, f_hi.sample_areas)
                # Require abundance correlation when both features vary across samples.
                if (
                    float(np.std(f_lo.sample_areas)) > 1e-6
                    and float(np.std(f_hi.sample_areas)) > 1e-6
                    and abund_r < min_abund_corr
                ):
                    continue

            union(lo_i, hi_i)
            if matched_iso is not None:
                iso_edges.append((lo_i, hi_i, matched_iso[0], matched_iso[1]))
            elif matched_adduct is not None:
                adduct_votes[lo_i][matched_adduct[0]] = adduct_votes[lo_i].get(matched_adduct[0], 0) + 1
                adduct_votes[hi_i][matched_adduct[1]] = adduct_votes[hi_i].get(matched_adduct[1], 0) + 1

    # Assemble connected components into PseudospectrumGroups.
    components: dict[int, list[int]] = {}
    for i in range(n):
        root = find(i)
        components.setdefault(root, []).append(i)

    # Index isotope links by component root.
    iso_by_root: dict[int, list[tuple[int, int, int, int]]] = {}
    for edge in iso_edges:
        iso_by_root.setdefault(find(edge[0]), []).append(edge)

    groups: list[PseudospectrumGroup] = []
    for g_idx, (root, members) in enumerate(sorted(components.items(), key=lambda kv: features[kv[0]].apex_rt_sec)):
        members.sort(key=lambda idx: features[idx].consensus_mz)
        inferred_adducts: dict[str, str] = {}
        isotope_ratios: dict[str, float] = {}
        charge = 1

        # Assign adduct labels from majority edge votes.
        neutral_masses: list[tuple[float, float]] = []  # (weight, mass)
        for m_idx in members:
            votes = adduct_votes[m_idx]
            if votes:
                best_adduct = max(votes, key=votes.__getitem__)
                inferred_adducts[features[m_idx].feature_id] = best_adduct
                mass_est = features[m_idx].consensus_mz - adduct_table[best_adduct]
                neutral_masses.append((max(mean_areas[m_idx], 1.0), mass_est))

        # Annotate isotope labels and M+1/M, M+2/M ratios.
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

        # Fallback neutral mass from primary adduct of dominant monoisotopic member.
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
    """Attach the best representative embedded DDA MS2 spectrum to each matching ConsensusFeature.

    Returns a mapping feature_id -> MS2Spectrum (ready for Phase 2 frozen DreaMS encoding).
    """
    if not features:
        return {}

    # Pool all MS2 spectra with warped consensus RTs.
    warped_ms2: list[tuple[float, float, float, MS2Spectrum]] = []  # (prec_mz, aligned_rt, tic, spec)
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
                # Prefer spectra closer to apex with higher fragment TIC.
                rt_prox = 1.0 / (1.0 + abs(al_rt - feat.apex_rt_sec) / max(metrology.median_fwhm_sec, 1.0))
                score = tic * rt_prox
                if score > best_score:
                    best_score = score
                    best_spec = spec

        if best_spec is not None:
            linked[feat.feature_id] = best_spec

    return linked
