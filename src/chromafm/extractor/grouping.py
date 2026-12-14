"""Isotope/adduct/loss/dimer chemical graph & MassGAT-inspired directed neutral-mass annotation.

Upgrades classic khipu/CAMERA grouping with:
  1. Expanded ESI chemical link catalog: 13C/34S isotopes, adducts, multi-step chains (e.g. 2x(Na-H)),
     in-source neutral losses (-H2O, -NH3, -CO, -CO2, -C2H2O, -HCOOH), and homodimers (2M+H / 2M-H).
  2. Rich `CohortChemicalGraph` with 12-dim physics edge attributes INCLUDING cross-sample abundance
     correlation across N runs (unavailable to single-file tools like MassGAT/CliqueMS) ready for
     `CohortMassGATNet` message passing.
  3. Directed root-scoring & weighted neutral-mass regression across all non-dimer ions in each
     validated pseudo-spectrum component.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from chromafm.extractor.consensus import ConsensusFeature
from chromafm.extractor.io import MS1Run, MS2Spectrum
from chromafm.extractor.massgrid import RTWarp
from chromafm.extractor.metrology import StudyMetrology

PROTON_MASS = 1.007276467
C13_MASS_DIFF = 1.003354835
S34_MASS_DIFF = 1.9957959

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

# Chemical edge type IDs (matches 4-dim one-hot in CohortChemicalGraph.edge_attr)
REL_ISOTOPE = 0
REL_ADDUCT = 1
REL_LOSS = 2
REL_DIMER = 3
EDGE_ATTR_DIM = 12


@dataclass(frozen=True)
class ChemicalDeltaRule:
    """One directed mass-difference rule between a lighter ion (u) and heavier ion (v)."""

    name: str
    delta_da: float
    rel_type: int  # 0=isotope, 1=adduct, 2=loss, 3=dimer
    charge: int = 1
    iso_step: int = 0


ISOTOPE_RULES: tuple[ChemicalDeltaRule, ...] = (
    ChemicalDeltaRule("13C", C13_MASS_DIFF, REL_ISOTOPE, charge=1, iso_step=1),
    ChemicalDeltaRule("2x13C", 2.0 * C13_MASS_DIFF, REL_ISOTOPE, charge=1, iso_step=2),
    ChemicalDeltaRule("13C(2+)", 0.5 * C13_MASS_DIFF, REL_ISOTOPE, charge=2, iso_step=1),
    ChemicalDeltaRule("34S/37Cl", S34_MASS_DIFF, REL_ISOTOPE, charge=1, iso_step=2),
)

ADDUCT_DELTA_RULES_POS: tuple[ChemicalDeltaRule, ...] = (
    ChemicalDeltaRule("Na-H", 21.981942, REL_ADDUCT),
    ChemicalDeltaRule("K-H", 37.955882, REL_ADDUCT),
    ChemicalDeltaRule("NH3", 17.026549, REL_ADDUCT),
    ChemicalDeltaRule("ACN", 41.026549, REL_ADDUCT),
    ChemicalDeltaRule("MeOH", 32.026215, REL_ADDUCT),
    ChemicalDeltaRule("NaCl", 57.958622, REL_ADDUCT),
    ChemicalDeltaRule("HCOONa", 67.987424, REL_ADDUCT),
    ChemicalDeltaRule("K-Na", 15.973940, REL_ADDUCT),
)

ADDUCT_DELTA_RULES_NEG: tuple[ChemicalDeltaRule, ...] = (
    ChemicalDeltaRule("Na-H", 21.981942, REL_ADDUCT),
    ChemicalDeltaRule("K-H", 37.955882, REL_ADDUCT),
    ChemicalDeltaRule("Cl-H", 35.976678, REL_ADDUCT),
    ChemicalDeltaRule("HCOOH", 46.005479, REL_ADDUCT),
    ChemicalDeltaRule("CH3COOH", 60.021129, REL_ADDUCT),
    ChemicalDeltaRule("NaCl", 57.958622, REL_ADDUCT),
    ChemicalDeltaRule("HCOONa", 67.987424, REL_ADDUCT),
)

# For in-source neutral losses, the fragment ion is LIGHTER than the parent ion by `delta_da`.
LOSS_DELTA_RULES: tuple[ChemicalDeltaRule, ...] = (
    ChemicalDeltaRule("-H2O", 18.010565, REL_LOSS),
    ChemicalDeltaRule("-NH3", 17.026549, REL_LOSS),
    ChemicalDeltaRule("-CO", 27.994915, REL_LOSS),
    ChemicalDeltaRule("-C2H2O", 42.010565, REL_LOSS),
    ChemicalDeltaRule("-CO2", 43.989829, REL_LOSS),
    ChemicalDeltaRule("-HCOOH", 46.005479, REL_LOSS),
    ChemicalDeltaRule("-2H2O", 36.021129, REL_LOSS),
)


@dataclass
class CohortChemicalGraph:
    """Cohort-level undirected candidate chemical graph over extracted MS1 peaks.

    Node ordering matches the input feature list `0..N-1`.
    Each undirected candidate chemical edge `(u, v)` is stored with `mz[u] < mz[v]`,
    chemical rule metadata, and a 12-dim physics attribute vector (including cohort-wide
    cross-sample abundance correlation, which single-file GNNs like MassGAT lack).
    """

    n_nodes: int
    polarity: str
    node_mzs: np.ndarray  # (N,) float64
    node_rts: np.ndarray  # (N,) float64
    node_mean_areas: np.ndarray  # (N,) float64
    edge_u: np.ndarray  # (E,) int64 (lighter ion index)
    edge_v: np.ndarray  # (E,) int64 (heavier ion index)
    edge_rel_type: np.ndarray  # (E,) int64 (0=iso, 1=adduct, 2=loss, 3=dimer)
    edge_rule_names: list[str]
    edge_deltas: np.ndarray  # (E,) float64 (exact mass shift Da; for dimer = mz_v - 2*mz_u)
    edge_iso_step: np.ndarray  # (E,) int64
    edge_charge: np.ndarray  # (E,) int64
    edge_attr: np.ndarray  # (E, 12) float32
    rt_tol_sec: float = 0.0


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
    main_ion_feature_id: str | None = None
    main_ion_confidence: float = 1.0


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


def _profile_correlation(fa: object, fb: object) -> float:
    """Compute elution profile correlation between two co-eluting features (duck-typed)."""
    pa_rt = getattr(fa, "profile_rt_sec", None)
    pb_rt = getattr(fb, "profile_rt_sec", None)
    pa_y = getattr(fa, "consensus_profile", None)
    pb_y = getattr(fb, "consensus_profile", None)
    if pa_rt is None or pb_rt is None or pa_y is None or pb_y is None:
        return 1.0
    t0 = max(float(pa_rt[0]), float(pb_rt[0]))
    t1 = min(float(pa_rt[-1]), float(pb_rt[-1]))
    if t1 <= t0:
        return 0.0
    grid = np.linspace(t0, t1, 24, dtype=np.float64)
    pa = np.interp(grid, pa_rt, np.asarray(pa_y, dtype=np.float64), left=0.0, right=0.0)
    pb = np.interp(grid, pb_rt, np.asarray(pb_y, dtype=np.float64), left=0.0, right=0.0)
    return _safe_pearson(pa, pb)


def _expected_c13_ratio(mz: float, step: int) -> float:
    """Approximate expected natural 13C/12C intensity ratio for a typical metabolite of mass `mz`."""
    # Empirical small-molecule carbon count proxy: ~1 carbon per 18 Da (C_est ~ mz / 18)
    n_c = max(1.0, min(80.0, mz / 18.0))
    r1 = 0.0108 * n_c
    if step <= 1:
        return r1
    return 0.5 * r1 * r1


def _get_feat_mz(f: object) -> float:
    return float(getattr(f, "consensus_mz", getattr(f, "mz", 0.0)))


def _get_feat_id(f: object, idx: int) -> str:
    return str(getattr(f, "feature_id", f"F{idx:06d}"))


def build_cohort_chemical_graph(
    features: Sequence[object],
    metrology: StudyMetrology,
    *,
    polarity: str = "positive",
    min_shape_corr: float = 0.35,
    min_abund_corr: float = 0.20,
    rt_tol_fwhm: float = 0.65,
    mz_n_sigma: float = 4.5,
    include_losses: bool = True,
    include_dimers: bool = True,
) -> CohortChemicalGraph:
    """Build an O(N log N) cohort chemical graph with 12-dim physics & cross-sample edge features.

    Supports both `ConsensusFeature` and `ExtractedPeakRecord` objects cleanly.
    """
    n = len(features)
    pol = "negative" if str(polarity).lower().startswith("neg") else "positive"
    if n == 0:
        return CohortChemicalGraph(
            n_nodes=0,
            polarity=pol,
            node_mzs=np.empty(0, dtype=np.float64),
            node_rts=np.empty(0, dtype=np.float64),
            node_mean_areas=np.empty(0, dtype=np.float64),
            edge_u=np.empty(0, dtype=np.int64),
            edge_v=np.empty(0, dtype=np.int64),
            edge_rel_type=np.empty(0, dtype=np.int64),
            edge_rule_names=[],
            edge_deltas=np.empty(0, dtype=np.float64),
            edge_iso_step=np.empty(0, dtype=np.int64),
            edge_charge=np.empty(0, dtype=np.int64),
            edge_attr=np.zeros((0, EDGE_ATTR_DIM), dtype=np.float32),
        )

    mzs = np.array([_get_feat_mz(f) for f in features], dtype=np.float64)
    rts = np.array([float(getattr(f, "apex_rt_sec", 0.0)) for f in features], dtype=np.float64)
    area_mat = np.stack([np.asarray(getattr(f, "sample_areas"), dtype=np.float64) for f in features], axis=0)
    mean_areas = np.mean(np.maximum(area_mat, 0.0), axis=1)
    det_mat = area_mat > 0.0
    n_samples = area_mat.shape[1]

    mz_order = np.argsort(mzs)
    sorted_mzs = mzs[mz_order]
    sorted_rts = rts[mz_order]
    sorted_tols = np.asarray(metrology.mz_tolerance_da(sorted_mzs, n_sigma=mz_n_sigma), dtype=np.float64)

    use_abund_corr = n_samples >= 4
    abund_unit = np.zeros((n, n_samples), dtype=np.float64)
    abund_varies = np.zeros(n, dtype=bool)
    if use_abund_corr:
        area_s = area_mat[mz_order]
        centered = area_s - np.mean(area_s, axis=1, keepdims=True)
        norms = np.linalg.norm(centered, axis=1)
        abund_varies = norms > 1e-6 * np.sqrt(n_samples)
        abund_unit[abund_varies] = centered[abund_varies] / norms[abund_varies, None]

    fwhm = float(max(metrology.median_fwhm_sec, 0.5))
    rt_tol = max(rt_tol_fwhm * fwhm, 1.5)

    adduct_rules = ADDUCT_DELTA_RULES_NEG if pol == "negative" else ADDUCT_DELTA_RULES_POS
    rules: list[ChemicalDeltaRule] = list(ISOTOPE_RULES) + list(adduct_rules)
    if include_losses:
        rules.extend(LOSS_DELTA_RULES)

    # Deduplicate (u_orig, v_orig) keeping highest-priority chemical link (isotope > adduct > loss > dimer)
    seen_pairs: dict[tuple[int, int], int] = {}
    eu_list: list[int] = []
    ev_list: list[int] = []
    erel_list: list[int] = []
    ename_list: list[str] = []
    edelta_list: list[float] = []
    eiso_list: list[int] = []
    ez_list: list[int] = []
    eattr_list: list[np.ndarray] = []

    def _add_candidate(
        p_lo: int,
        p_hi: int,
        rel_type: int,
        rule_name: str,
        delta_da: float,
        err_da: float,
        exact_tol: float,
        iso_step: int = 0,
        charge: int = 1,
    ) -> None:
        idx_lo = int(mz_order[p_lo])
        idx_hi = int(mz_order[p_hi])
        pair_key = (idx_lo, idx_hi)
        if pair_key in seen_pairs:
            return

        # Compute cross-sample abundance correlation (key Cohort advantage over single-file MassGAT!)
        if use_abund_corr and abund_varies[p_lo] and abund_varies[p_hi]:
            abund_corr = float(np.dot(abund_unit[p_lo], abund_unit[p_hi]))
            if abund_corr < min_abund_corr:
                return
        else:
            abund_corr = 0.5

        shape_corr = _profile_correlation(features[idx_lo], features[idx_hi])
        if shape_corr < min_shape_corr:
            return

        m_lo = max(float(mean_areas[idx_lo]), 1e-6)
        m_hi = max(float(mean_areas[idx_hi]), 1e-6)
        if rel_type == REL_ISOTOPE and m_hi > 1.30 * m_lo:
            return

        # Co-detection Jaccard across runs
        d_lo = det_mat[idx_lo]
        d_hi = det_mat[idx_hi]
        union_d = int(np.count_nonzero(d_lo | d_hi))
        co_jacc = float(np.count_nonzero(d_lo & d_hi) / max(union_d, 1))

        # Theoretical 13C ratio plausibility in [0, 1] (1.0 = exact match to carbon-count expectation)
        log_ratio = float(np.clip(np.log10(m_hi / m_lo), -4.0, 4.0))
        if rel_type == REL_ISOTOPE and iso_step > 0:
            exp_r = _expected_c13_ratio(float(mzs[idx_lo]), iso_step)
            obs_r = m_hi / m_lo
            iso_plaus = float(np.exp(-0.5 * ((np.log(max(obs_r, 1e-4)) - np.log(max(exp_r, 1e-4))) / 0.85) ** 2))
        else:
            iso_plaus = 0.0

        # 12-dim physics-grounded edge vector
        attr = np.zeros(EDGE_ATTR_DIM, dtype=np.float32)
        attr[rel_type] = 1.0  # [0..3] relationship one-hot
        attr[4] = float(np.clip(shape_corr, -1.0, 1.0))
        attr[5] = float(np.clip(abund_corr, -1.0, 1.0))
        attr[6] = float(min(abs(sorted_rts[p_hi] - sorted_rts[p_lo]) / max(rt_tol, 1e-6), 2.0))
        attr[7] = float(min(abs(err_da) / max(exact_tol, 1e-9), 2.0))
        attr[8] = log_ratio / 4.0
        attr[9] = iso_plaus
        attr[10] = co_jacc
        attr[11] = 1.0 if (rel_type == REL_ISOTOPE or (rel_type == REL_DIMER and m_hi <= m_lo)) else 0.0

        seen_pairs[pair_key] = len(eu_list)
        eu_list.append(idx_lo)
        ev_list.append(idx_hi)
        erel_list.append(rel_type)
        ename_list.append(rule_name)
        edelta_list.append(delta_da)
        eiso_list.append(iso_step)
        ez_list.append(charge)
        eattr_list.append(attr)

    # 1. Vectorized constant-delta queries (isotopes -> adducts -> in-source losses)
    for rule in rules:
        delta = rule.delta_da
        pair_tols = 1.45 * np.asarray(metrology.mz_tolerance_da(sorted_mzs + delta, n_sigma=mz_n_sigma), dtype=np.float64)
        lo_bounds = np.searchsorted(sorted_mzs, sorted_mzs + delta - pair_tols, side="left")
        hi_bounds = np.searchsorted(sorted_mzs, sorted_mzs + delta + pair_tols, side="right")
        for p_lo in np.flatnonzero(hi_bounds > lo_bounds):
            rt_lo = sorted_rts[p_lo]
            mz_lo = sorted_mzs[p_lo]
            t_lo = sorted_tols[p_lo]
            for p_hi in range(int(lo_bounds[p_lo]), int(hi_bounds[p_lo])):
                if p_hi <= p_lo or abs(sorted_rts[p_hi] - rt_lo) > rt_tol:
                    continue
                exact_tol = float(np.hypot(t_lo, sorted_tols[p_hi]))
                err_da = (sorted_mzs[p_hi] - mz_lo) - delta
                if abs(err_da) <= exact_tol:
                    _add_candidate(
                        int(p_lo),
                        int(p_hi),
                        rule.rel_type,
                        rule.name,
                        delta,
                        err_da,
                        exact_tol,
                        iso_step=rule.iso_step,
                        charge=rule.charge,
                    )

    # 2. Vectorized homodimer queries: [2M+H]+ (2*mz - H), [2M+Na]+ (2*mz - H + Na-H), [2M-H]- (2*mz + H)
    if include_dimers:
        dimer_offsets = (
            [("2M-H", PROTON_MASS), ("2M+Na-2H", PROTON_MASS + 21.981942)]
            if pol == "negative"
            else [("2M+H", -PROTON_MASS), ("2M+Na", -PROTON_MASS + 21.981942)]
        )
        for d_name, d_off in dimer_offsets:
            target_mzs = 2.0 * sorted_mzs + d_off
            pair_tols = 2.25 * np.asarray(metrology.mz_tolerance_da(target_mzs, n_sigma=mz_n_sigma), dtype=np.float64)
            lo_bounds = np.searchsorted(sorted_mzs, target_mzs - pair_tols, side="left")
            hi_bounds = np.searchsorted(sorted_mzs, target_mzs + pair_tols, side="right")
            for p_lo in np.flatnonzero(hi_bounds > lo_bounds):
                rt_lo = sorted_rts[p_lo]
                t_mz = target_mzs[p_lo]
                t_lo = sorted_tols[p_lo]
                for p_hi in range(int(lo_bounds[p_lo]), int(hi_bounds[p_lo])):
                    if p_hi <= p_lo or abs(sorted_rts[p_hi] - rt_lo) > rt_tol:
                        continue
                    exact_tol = float(np.hypot(2.0 * t_lo, sorted_tols[p_hi]))
                    err_da = sorted_mzs[p_hi] - t_mz
                    if abs(err_da) <= exact_tol:
                        _add_candidate(
                            int(p_lo),
                            int(p_hi),
                            REL_DIMER,
                            d_name,
                            d_off,
                            err_da,
                            exact_tol,
                        )

    return CohortChemicalGraph(
        n_nodes=n,
        polarity=pol,
        node_mzs=mzs,
        node_rts=rts,
        node_mean_areas=mean_areas,
        edge_u=np.asarray(eu_list, dtype=np.int64),
        edge_v=np.asarray(ev_list, dtype=np.int64),
        edge_rel_type=np.asarray(erel_list, dtype=np.int64),
        edge_rule_names=ename_list,
        edge_deltas=np.asarray(edelta_list, dtype=np.float64),
        edge_iso_step=np.asarray(eiso_list, dtype=np.int64),
        edge_charge=np.asarray(ez_list, dtype=np.int64),
        edge_attr=np.stack(eattr_list, axis=0) if eattr_list else np.zeros((0, EDGE_ATTR_DIM), dtype=np.float32),
        rt_tol_sec=float(rt_tol),
    )


def annotate_pseudospectrum_graph(
    features: Sequence[object],
    graph: CohortChemicalGraph,
    *,
    node_probs: np.ndarray | None = None,
    edge_probs: np.ndarray | None = None,
    node_thresh: float = 0.50,
    edge_thresh: float = 0.50,
) -> list[PseudospectrumGroup]:
    """MassGAT-inspired directed root scoring & weighted neutral-mass regression over a chemical graph.

    For each validated connected component:
      1. Scores every non-isotope, non-dimer-child candidate root (`[M+H]+` or `[M-H]-`) by BFS
         propagating directed chemical links (adducts/isotopes -> heavier, losses -> lighter, dimers -> 2M).
      2. Computes softmax root confidence and estimates compound neutral mass via weighted regression
         over all non-dimer ions reached from the winning root (supporting multi-step chains like 2x(Na-H)).
    """
    n = graph.n_nodes
    if n == 0:
        return []

    pol = graph.polarity
    primary_adduct = "[M-H]-" if pol == "negative" else "[M+H]+"
    primary_offset = -PROTON_MASS if pol == "negative" else PROTON_MASS

    n_probs = np.ones(n, dtype=np.float64) if node_probs is None else np.asarray(node_probs, dtype=np.float64)
    n_edges = int(graph.edge_u.size)
    e_probs = np.ones(n_edges, dtype=np.float64) if edge_probs is None else np.asarray(edge_probs, dtype=np.float64)

    valid_nodes = n_probs >= node_thresh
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

    adj: list[list[tuple[int, int]]] = [[] for _ in range(n)]  # node -> list of (nbr, edge_idx)
    is_iso_child = np.zeros(n, dtype=bool)
    is_dimer_child = np.zeros(n, dtype=bool)

    for e_i in range(n_edges):
        if e_probs[e_i] < edge_thresh:
            continue
        u = int(graph.edge_u[e_i])
        v = int(graph.edge_v[e_i])
        if not (valid_nodes[u] and valid_nodes[v]):
            continue
        union(u, v)
        adj[u].append((v, e_i))
        adj[v].append((u, e_i))
        rt = int(graph.edge_rel_type[e_i])
        if rt == REL_ISOTOPE:
            is_iso_child[v] = True
        elif rt == REL_DIMER:
            is_dimer_child[v] = True

    components: dict[int, list[int]] = {}
    for i in range(n):
        if valid_nodes[i]:
            components.setdefault(find(i), []).append(i)

    rt_span_cap = max(1.6 * float(graph.rt_tol_sec), 2.5) if graph.rt_tol_sec > 0.0 else 4.0

    def _directed_propagate(root_i: int, comp_set: set[int]) -> tuple[dict[int, float], dict[int, str], int, int]:
        """BFS propagate directed chemical relationships (max 2 hops, bounded RT diameter) from `root_i`."""
        # mass_shift[node] = cumulative mass offset relative to root_i (non-dimer ions)
        mass_shift: dict[int, float] = {root_i: 0.0}
        labels: dict[int, str] = {root_i: primary_adduct}
        hops: dict[int, int] = {root_i: 0}
        root_rt = float(graph.node_rts[root_i])
        n_iso_hits = 0
        n_chem_hits = 0
        q: deque[int] = deque([root_i])
        while q:
            cur = q.popleft()
            cur_hop = hops[cur]
            if cur_hop >= 2:
                continue
            cur_shift = mass_shift[cur]
            cur_lbl = labels[cur]
            for nbr, e_i in adj[cur]:
                if nbr not in comp_set or nbr in labels:
                    continue
                if abs(float(graph.node_rts[nbr]) - root_rt) > rt_span_cap:
                    continue
                u = int(graph.edge_u[e_i])
                v = int(graph.edge_v[e_i])
                rt = int(graph.edge_rel_type[e_i])
                rname = graph.edge_rule_names[e_i]
                delta = float(graph.edge_deltas[e_i])
                if rt == REL_ISOTOPE and cur == u:
                    step = int(graph.edge_iso_step[e_i])
                    mass_shift[nbr] = cur_shift + delta
                    labels[nbr] = f"{cur_lbl} [M+{step}]"
                    hops[nbr] = cur_hop + 1
                    n_iso_hits += 1
                    n_chem_hits += 1
                    q.append(nbr)
                elif rt == REL_ADDUCT and cur == u and (not is_iso_child[cur]):
                    mass_shift[nbr] = cur_shift + delta
                    labels[nbr] = (
                        _format_adduct_label(pol, rname)
                        if cur == root_i
                        else _append_chain_tag(cur_lbl, f"+{rname}")
                    )
                    hops[nbr] = cur_hop + 1
                    n_chem_hits += 1
                    q.append(nbr)
                elif rt == REL_LOSS and cur == v and (not is_iso_child[cur]):
                    mass_shift[nbr] = cur_shift - delta
                    labels[nbr] = (
                        _format_loss_label(pol, rname)
                        if cur == root_i
                        else _append_chain_tag(cur_lbl, rname)
                    )
                    hops[nbr] = cur_hop + 1
                    n_chem_hits += 1
                    q.append(nbr)
                elif rt == REL_DIMER and cur == root_i and cur == u:
                    labels[nbr] = f"[{rname}]+" if pol == "positive" else f"[{rname}]-"
                    hops[nbr] = cur_hop + 1
                    n_chem_hits += 1
        return mass_shift, labels, n_chem_hits, n_iso_hits

    groups: list[PseudospectrumGroup] = []
    for g_idx, (_, members) in enumerate(
        sorted(components.items(), key=lambda kv: graph.node_rts[kv[0]])
    ):
        members.sort(key=lambda idx: graph.node_mzs[idx])
        if len(members) == 1:
            m0 = members[0]
            fid0 = _get_feat_id(features[m0], m0)
            groups.append(
                PseudospectrumGroup(
                    group_id=f"G{g_idx:05d}",
                    estimated_neutral_mass=float(graph.node_mzs[m0] - primary_offset),
                    apex_rt_sec=float(graph.node_rts[m0]),
                    member_feature_ids=[fid0],
                    isotope_ratios={},
                    inferred_adducts={fid0: primary_adduct},
                    charge_state=1,
                    main_ion_feature_id=fid0,
                    main_ion_confidence=float(n_probs[m0]),
                )
            )
            continue

        comp_set = set(members)
        max_log_a = max(float(np.log1p(graph.node_mean_areas[m])) for m in members)
        cands = [m for m in members if not (is_iso_child[m] or is_dimer_child[m])]
        if not cands:
            cands = list(members)

        cand_scores: list[float] = []
        cand_props: list[tuple[dict[int, float], dict[int, str]]] = []
        denom_c = float(max(len(members) - 1, 1))
        for m in cands:
            m_shift, lbls, n_chem, n_iso = _directed_propagate(m, comp_set)
            int_norm = float(np.log1p(graph.node_mean_areas[m])) / max(max_log_a, 1e-6)
            sc = (
                2.0 * (float(n_chem) / denom_c)
                + 1.2 * min(float(n_iso), 2.0) / 2.0
                + 1.0 * int_norm
                + 0.8 * float(n_probs[m])
            )
            cand_scores.append(sc)
            cand_props.append((m_shift, lbls))

        sc_arr = np.asarray(cand_scores, dtype=np.float64)
        sc_exp = np.exp(sc_arr - float(np.max(sc_arr)))
        softmax_p = sc_exp / max(float(np.sum(sc_exp)), 1e-12)
        best_pos = int(np.argmax(sc_arr))
        best_root = cands[best_pos]
        best_conf = float(softmax_p[best_pos])
        best_shifts, best_labels = cand_props[best_pos]

        # Enforce strict co-elution diameter: split any transitive RT-drift stragglers into clean singletons
        root_rt = float(graph.node_rts[best_root])
        core_members = [m for m in members if m in best_labels or abs(float(graph.node_rts[m]) - root_rt) <= rt_span_cap]
        stragglers = [m for m in members if m not in set(core_members)]
        members = core_members
        core_set = set(members)

        # Weighted regression estimate of neutral mass across all non-dimer reached ions
        num_m = 0.0
        den_m = 0.0
        for node_i, shift_da in best_shifts.items():
            w_i = float(n_probs[node_i]) * max(float(np.log1p(graph.node_mean_areas[node_i])), 0.5)
            # Each reached ion satisfies: mz_i = (M_neutral + primary_offset) + shift_da
            est_m_i = float(graph.node_mzs[node_i]) - shift_da - primary_offset
            num_m += w_i * est_m_i
            den_m += w_i
        est_mass = float(num_m / max(den_m, 1e-12)) if den_m > 0.0 else float(graph.node_mzs[best_root] - primary_offset)

        # Collect isotope ratios & charge state from validated isotope edges inside component
        inferred_adducts: dict[str, str] = {}
        isotope_ratios: dict[str, float] = {}
        charge = 1
        for m in members:
            fid = _get_feat_id(features[m], m)
            inferred_adducts[fid] = best_labels.get(m, primary_adduct if m == best_root else f"{primary_adduct}_rel")
            for nbr, e_i in adj[m]:
                if nbr not in core_set:
                    continue
                if int(graph.edge_rel_type[e_i]) == REL_ISOTOPE and int(graph.edge_u[e_i]) == m:
                    charge = max(charge, int(graph.edge_charge[e_i]))
                    step = int(graph.edge_iso_step[e_i])
                    if graph.node_mean_areas[m] > 1e-12:
                        key = f"M+{step}/M"
                        if key not in isotope_ratios:
                            isotope_ratios[key] = float(graph.node_mean_areas[nbr] / graph.node_mean_areas[m])

        weights = np.array([max(graph.node_mean_areas[m], 1.0) for m in members], dtype=np.float64)
        apex_rt = float(np.sum(weights * graph.node_rts[members]) / np.sum(weights))
        groups.append(
            PseudospectrumGroup(
                group_id=f"G{len(groups):05d}",
                estimated_neutral_mass=est_mass,
                apex_rt_sec=apex_rt,
                member_feature_ids=[_get_feat_id(features[m], m) for m in members],
                isotope_ratios=isotope_ratios,
                inferred_adducts=inferred_adducts,
                charge_state=charge,
                main_ion_feature_id=_get_feat_id(features[best_root], best_root),
                main_ion_confidence=round(best_conf, 4),
            )
        )
        for s_m in stragglers:
            s_fid = _get_feat_id(features[s_m], s_m)
            groups.append(
                PseudospectrumGroup(
                    group_id=f"G{len(groups):05d}",
                    estimated_neutral_mass=float(graph.node_mzs[s_m] - primary_offset),
                    apex_rt_sec=float(graph.node_rts[s_m]),
                    member_feature_ids=[s_fid],
                    isotope_ratios={},
                    inferred_adducts={s_fid: primary_adduct},
                    charge_state=1,
                    main_ion_feature_id=s_fid,
                    main_ion_confidence=float(n_probs[s_m]),
                )
            )
    # Re-sort and re-number deterministically by apex RT
    groups.sort(key=lambda g: g.apex_rt_sec)
    for idx_g, grp in enumerate(groups):
        grp.group_id = f"G{idx_g:05d}"
    return groups


def _format_adduct_label(polarity: str, rule_name: str) -> str:
    if polarity == "negative":
        mapping = {
            "Na-H": "[M+Na-2H]-",
            "K-H": "[M+K-2H]-",
            "Cl-H": "[M+Cl]-",
            "HCOOH": "[M+HCOO]-",
            "CH3COOH": "[M+CH3COO]-",
        }
        return mapping.get(rule_name, f"[M-H+{rule_name}]-")
    mapping = {
        "Na-H": "[M+Na]+",
        "K-H": "[M+K]+",
        "NH3": "[M+NH4]+",
        "ACN": "[M+ACN+H]+",
        "MeOH": "[M+MeOH+H]+",
    }
    return mapping.get(rule_name, f"[M+H+{rule_name}]+")


def _append_chain_tag(base_lbl: str, suffix: str) -> str:
    """Insert a second-hop adduct/loss tag cleanly inside ion brackets (e.g., [M+Na]+ + Na-H -> [M+Na+Na-H]+)."""
    if len(base_lbl) >= 3 and base_lbl[-2:] in ("]+", "]-"):
        return f"{base_lbl[:-2]}{suffix}{base_lbl[-2:]}"
    return f"{base_lbl}{suffix}"


def _format_loss_label(polarity: str, rule_name: str) -> str:
    return f"[M-H{rule_name}]-" if polarity == "negative" else f"[M+H{rule_name}]+"


def group_degenerate_features(
    features: list[ConsensusFeature],
    metrology: StudyMetrology,
    *,
    polarity: str = "positive",
    min_shape_corr: float = 0.75,
    min_abund_corr: float = 0.70,
) -> list[PseudospectrumGroup]:
    """Group co-eluting isotopes, adducts, in-source losses & dimers via directed neutral-mass graph."""
    if not features:
        return []
    graph = build_cohort_chemical_graph(
        features,
        metrology,
        polarity=polarity,
        min_shape_corr=min_shape_corr,
        min_abund_corr=min_abund_corr,
        rt_tol_fwhm=0.55,
        mz_n_sigma=4.0,
        include_losses=True,
        include_dimers=True,
    )
    return annotate_pseudospectrum_graph(features, graph)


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
