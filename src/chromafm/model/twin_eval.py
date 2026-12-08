"""Same-Matrix vs Cross-Tissue Multi-Method Twin Evaluation utilities.

Separates genuine same-vial/same-biofluid cross-method twins (e.g. CSF_NEG <-> CSF_POS,
Plasma_NEG <-> Plasma_POS, RP <-> HILIC of the same matrix) from cross-tissue/different-organ
pairs that share a biospecimen/subject ID (e.g. CSF <-> Plasma in MTBLS413, Serum <-> Cecal
contents in MTBLS138).
"""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

_MISSING_META = {
    "",
    "none",
    "null",
    "nan",
    "na",
    "n/a",
    "-",
    "missing",
    "missing value",
    "not applicable",
    "not collected",
    "not specified",
    "not available",
    "unknown",
}

_GENERIC_TISSUES = {
    "tissue",
    "biofluid",
    "body fluid",
    "organism part",
    "sample",
    "biological sample",
    "whole organism",
    "extract",
    "metabolite",
    "metabolites",
}

# Ordered from most specific to most general; matched with non-alphanumeric word boundaries
# so e.g. "bal" won't match "global" and "fat" won't match "sulfate".
_TISSUE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("csf", re.compile(r"(?<![a-z0-9])(cerebrospinal(?:\s+fluid)?|csf)(?![a-z0-9])")),
    ("plasma", re.compile(r"(?<![a-z0-9])(blood[\s_-]*plasma|plasma)(?![a-z0-9])")),
    ("serum", re.compile(r"(?<![a-z0-9])(blood[\s_-]*serum|serum)(?![a-z0-9])")),
    (
        "blood",
        re.compile(
            r"(?<![a-z0-9])(whole[\s_-]*blood|dried[\s_-]*blood|dbs|erythrocyte|erythrocytes|"
            r"leukocyte|leukocytes|pbmc|pbmcs|blood)(?![a-z0-9])"
        ),
    ),
    ("urine", re.compile(r"(?<![a-z0-9])(urine|urinary)(?![a-z0-9])")),
    ("cecal", re.compile(r"(?<![a-z0-9])(cecal|cecum|caecal|caecum|cecal[\s_-]*content|cecal[\s_-]*contents)(?![a-z0-9])")),
    ("feces", re.compile(r"(?<![a-z0-9])(feces|fecal|faeces|faecal|stool)(?![a-z0-9])")),
    ("saliva", re.compile(r"(?<![a-z0-9])(saliva|oral[\s_-]*fluid)(?![a-z0-9])")),
    ("bile", re.compile(r"(?<![a-z0-9])(bile)(?![a-z0-9])")),
    ("milk", re.compile(r"(?<![a-z0-9])(breast[\s_-]*milk|milk)(?![a-z0-9])")),
    ("liver", re.compile(r"(?<![a-z0-9])(liver|hepatic|hepatocyte|hepatocytes)(?![a-z0-9])")),
    ("kidney", re.compile(r"(?<![a-z0-9])(kidney|kidneys|renal)(?![a-z0-9])")),
    (
        "brain",
        re.compile(
            r"(?<![a-z0-9])(brain|hippocampus|cerebellum|striatum|hypothalamus|"
            r"prefrontal[\s_-]*cortex|cerebral[\s_-]*cortex|cortex|olfactory)(?![a-z0-9])"
        ),
    ),
    ("heart", re.compile(r"(?<![a-z0-9])(heart|myocardium|myocardial|cardiac)(?![a-z0-9])")),
    ("lung", re.compile(r"(?<![a-z0-9])(lung|lungs|pulmonary|bronchoalveolar|bal|balf)(?![a-z0-9])")),
    ("muscle", re.compile(r"(?<![a-z0-9])(skeletal[\s_-]*muscle|muscle|quadriceps|gastrocnemius)(?![a-z0-9])")),
    ("adipose", re.compile(r"(?<![a-z0-9])(adipose|wat|bat|brown[\s_-]*fat|white[\s_-]*fat)(?![a-z0-9])")),
    ("spleen", re.compile(r"(?<![a-z0-9])(spleen|splenic)(?![a-z0-9])")),
    ("pancreas", re.compile(r"(?<![a-z0-9])(pancreas|pancreatic|islet|islets)(?![a-z0-9])")),
    ("intestine", re.compile(r"(?<![a-z0-9])(intestine|intestinal|colon|colonic|ileum|jejunum|duodenum|gut)(?![a-z0-9])")),
    ("stomach", re.compile(r"(?<![a-z0-9])(stomach|gastric)(?![a-z0-9])")),
    ("skin", re.compile(r"(?<![a-z0-9])(skin|dermal|epidermis|sebum)(?![a-z0-9])")),
    ("bone", re.compile(r"(?<![a-z0-9])(bone[\s_-]*marrow|bone)(?![a-z0-9])")),
    ("placenta", re.compile(r"(?<![a-z0-9])(placenta|placental)(?![a-z0-9])")),
    ("testis", re.compile(r"(?<![a-z0-9])(testis|testes|testicular)(?![a-z0-9])")),
    ("ovary", re.compile(r"(?<![a-z0-9])(ovary|ovaries|ovarian)(?![a-z0-9])")),
    ("tumor", re.compile(r"(?<![a-z0-9])(tumor|tumour|carcinoma)(?![a-z0-9])")),
    ("leaf", re.compile(r"(?<![a-z0-9])(leaf|leaves|foliar)(?![a-z0-9])")),
    ("root", re.compile(r"(?<![a-z0-9])(root|roots|rhizosphere)(?![a-z0-9])")),
    ("seed", re.compile(r"(?<![a-z0-9])(seed|seeds|grain|kernel)(?![a-z0-9])")),
    ("stem", re.compile(r"(?<![a-z0-9])(stem|stems|shoot)(?![a-z0-9])")),
    ("fruit", re.compile(r"(?<![a-z0-9])(fruit|berry|pulp)(?![a-z0-9])")),
    ("flower", re.compile(r"(?<![a-z0-9])(flower|floral|petal|pollen)(?![a-z0-9])")),
    ("media", re.compile(r"(?<![a-z0-9])(supernatant|exometabolome|media|medium|spent[\s_-]*media)(?![a-z0-9])")),
    ("cell_pellet", re.compile(r"(?<![a-z0-9])(pellet|endometabolome|intracellular|cell[\s_-]*lysate|cells)(?![a-z0-9])")),
)


def _clean_str(val: object) -> str:
    if val is None:
        return ""
    if isinstance(val, float) and np.isnan(val):
        return ""
    s = str(val).strip()
    return "" if s.lower() in _MISSING_META else s


def _match_tissue_keyword(text: str) -> str:
    low = text.lower().strip()
    if not low:
        return ""
    for canon, pat in _TISSUE_PATTERNS:
        if pat.search(low):
            return canon
    return ""


def canonicalize_tissue_matrix(uberon_tissue: str | None, assay_id: str | None = None) -> str:
    """Resolve a canonical biological tissue/matrix tag from ontology metadata and assay ID.

    Priority:
      1. Specific tissue/biofluid match in `uberon_tissue` (canonicalized across synonyms).
      2. Specific tissue/biofluid match in `assay_id` (e.g. `CSF_NEG` -> `csf`, `PLASMA_POS` -> `plasma`,
         `NEG_1_Cecal` -> `cecal`, `NEG_1_Serum` -> `serum`).
      3. Non-generic normalized `uberon_tissue` string verbatim (e.g. `adrenal gland`).
      4. Empty string `""` when no tissue/matrix distinction is annotated.
    """
    u_raw = _clean_str(uberon_tissue)
    a_raw = _clean_str(assay_id)

    u_kw = _match_tissue_keyword(u_raw)
    a_kw = _match_tissue_keyword(a_raw)

    # If assay_id explicitly distinguishes plasma vs serum while uberon_tissue only says generic "blood",
    # trust the more specific assay_id tag.
    if u_kw == "blood" and a_kw in ("plasma", "serum"):
        return a_kw
    if u_kw:
        return u_kw
    if a_kw:
        return a_kw

    u_low = re.sub(r"\s+", " ", u_raw.lower()).strip()
    if u_low and u_low not in _GENERIC_TISSUES:
        return u_low
    return ""


def is_cross_tissue_pair(mat_a: str, mat_b: str) -> bool:
    """Return True iff BOTH runs have explicit, distinct biological tissue/matrix tags."""
    return bool(mat_a and mat_b and mat_a != mat_b)


def is_same_matrix_pair(mat_a: str, mat_b: str) -> bool:
    """Return True when two runs share a matrix or lack conflicting matrix annotations."""
    return not is_cross_tissue_pair(mat_a, mat_b)


def load_run_tissue_map(assay_dirs: list[Path]) -> dict[tuple[str, str], str]:
    """Read lightweight tissue/matrix metadata per `(unit_id, run_id)` from `runs_metadata.parquet`."""
    out: dict[tuple[str, str], str] = {}
    cand_cols = ("uberon_tissue", "tissue", "sample_matrix", "organism_part")
    for adir in assay_dirs:
        mpath = adir / "runs_metadata.parquet"
        if not mpath.exists():
            continue
        try:
            # Read schema only first if pyarrow available; fallback to full read
            mdf = pd.read_parquet(mpath)
        except Exception:
            continue
        if "run_id" not in mdf.columns:
            continue
        present = [c for c in cand_cols if c in mdf.columns]
        if not present:
            continue
        uid = adir.name
        cols_read = ["run_id"] + present
        for rec in mdf[cols_read].to_dict(orient="records"):
            rid = _clean_str(rec.get("run_id"))
            if not rid:
                continue
            raw_t = ""
            for c in present:
                v = _clean_str(rec.get(c))
                if v:
                    raw_t = v
                    break
            if raw_t:
                out[(uid, rid)] = raw_t
    return out


def _best_partner_rank(sims: np.ndarray, cand_loc: list[int], partner_set: set[int]) -> int:
    """Return 1-based best rank of any true partner with deterministic tie-breaking.

    Prevents exact-tie inflation (e.g., collapsed or strictly orthogonal embeddings would
    otherwise get rank 1 from `sum(sims > best) + 1`).
    """
    order = np.argsort(-sims, kind="stable")
    for rank_0, pos in enumerate(order):
        if cand_loc[int(pos)] in partner_set:
            return rank_0 + 1
    return len(cand_loc)


def evaluate_multi_method_twins(
    embs: np.ndarray,
    studies: list[str],
    assays: list[str],
    bios: list[str | None],
    sample_pols: list[int],
    matrices: list[str],
    *,
    top_k_studies: int = 10,
) -> dict[str, object]:
    """Compute Multi-Method Twin retrieval metrics split cleanly into:
      - All Multi-Method Twins (backwards-compatible overall total)
      - Same-Matrix Twins (same biofluid/tissue across POS<->NEG / RP<->HILIC assays)
      - Same-Matrix Cross-Polarity Twins (gold-standard same-vial POS<->NEG alignment)
      - Cross-Tissue Twins (different organs/biofluids of the same subject, e.g. CSF<->Plasma)
    """
    by_study_runs: dict[str, list[int]] = defaultdict(list)
    for idx_i, sid in enumerate(studies):
        by_study_runs[sid].append(idx_i)

    # All twins (legacy total)
    twin_r1 = twin_r5 = twin_n = 0
    twin_mrr = twin_rand_r1 = 0.0
    xpol_r1 = xpol_r5 = xpol_n = 0
    xpol_mrr = xpol_rand_r1 = 0.0
    spol_r1 = spol_n = 0

    # Same-matrix twins (same biofluid/tissue across methods)
    sm_r1 = sm_r5 = sm_n = 0
    sm_mrr = sm_rand_r1 = 0.0
    sm_xpol_r1 = sm_xpol_r5 = sm_xpol_n = 0
    sm_xpol_mrr = sm_xpol_rand_r1 = 0.0
    sm_spol_r1 = sm_spol_n = 0

    # Cross-tissue twins (different organs/biofluids of same subject)
    ct_r1 = ct_r5 = ct_n = 0
    ct_mrr = ct_rand_r1 = 0.0

    twin_study_stats: dict[str, dict[str, float]] = defaultdict(
        lambda: {
            "r1": 0.0,
            "rand_r1": 0.0,
            "n": 0.0,
            "xpol_r1": 0.0,
            "xpol_n": 0.0,
            "sm_r1": 0.0,
            "sm_rand_r1": 0.0,
            "sm_n": 0.0,
            "sm_xpol_r1": 0.0,
            "sm_xpol_rand_r1": 0.0,
            "sm_xpol_n": 0.0,
            "ct_r1": 0.0,
            "ct_rand_r1": 0.0,
            "ct_n": 0.0,
        }
    )
    study_matrices: dict[str, set[str]] = defaultdict(set)

    for sid, s_runs in by_study_runs.items():
        if len(s_runs) < 2:
            continue
        by_bio_s: dict[str, list[int]] = defaultdict(list)
        by_assay_s: dict[str, list[int]] = defaultdict(list)
        for idx_i in s_runs:
            by_assay_s[assays[idx_i]].append(idx_i)
            if bios[idx_i]:
                by_bio_s[str(bios[idx_i])].append(idx_i)
            if matrices[idx_i]:
                study_matrices[sid].add(matrices[idx_i])
        if len(by_assay_s) < 2 or not by_bio_s:
            continue

        s_pos = {idx_i: p for p, idx_i in enumerate(s_runs)}
        s_embs = embs[s_runs]
        s_sim = s_embs @ s_embs.T
        s_assays = [assays[idx_i] for idx_i in s_runs]
        s_pols = [sample_pols[idx_i] for idx_i in s_runs]
        s_mats = [matrices[idx_i] for idx_i in s_runs]

        for _b_id, b_runs in by_bio_s.items():
            if len(b_runs) < 2:
                continue
            for i in b_runs:
                pi = s_pos[i]
                ai = assays[i]
                mi = s_mats[pi]
                pol_i = s_pols[pi]

                partners = [s_pos[j] for j in b_runs if j != i and assays[j] != ai]
                if not partners:
                    continue
                cand_loc = [p for p in range(len(s_runs)) if s_assays[p] != ai]
                # Require at least 1 negative candidate (skips trivial 1-biospecimen studies where random_r1 == 1.0)
                if len(cand_loc) < 2 or len(partners) >= len(cand_loc):
                    continue

                st = twin_study_stats[sid]

                # 1. All Multi-Method Twins (legacy overall)
                sims_all = s_sim[pi, cand_loc]
                best_rank = _best_partner_rank(sims_all, cand_loc, set(partners))
                rand_p = min(1.0, len(partners) / float(len(cand_loc)))
                twin_n += 1
                twin_rand_r1 += rand_p
                st["n"] += 1.0
                st["rand_r1"] += rand_p
                if best_rank == 1:
                    twin_r1 += 1
                    st["r1"] += 1.0
                if best_rank <= 5:
                    twin_r5 += 1
                twin_mrr += 1.0 / float(best_rank)

                if pol_i > 0:
                    xpol_partners = [p for p in partners if s_pols[p] > 0 and s_pols[p] != pol_i]
                    xpol_cand = [p for p in cand_loc if s_pols[p] > 0 and s_pols[p] != pol_i]
                    if xpol_partners and len(xpol_cand) >= 2 and len(xpol_partners) < len(xpol_cand):
                        x_sims = s_sim[pi, xpol_cand]
                        x_rank = _best_partner_rank(x_sims, xpol_cand, set(xpol_partners))
                        xpol_n += 1
                        xpol_rand_r1 += min(1.0, len(xpol_partners) / float(len(xpol_cand)))
                        st["xpol_n"] += 1.0
                        if x_rank == 1:
                            xpol_r1 += 1
                            st["xpol_r1"] += 1.0
                        if x_rank <= 5:
                            xpol_r5 += 1
                        xpol_mrr += 1.0 / float(x_rank)

                    spol_partners = [p for p in partners if s_pols[p] == pol_i]
                    spol_cand = [p for p in cand_loc if s_pols[p] == pol_i]
                    if spol_partners and len(spol_cand) >= 2 and len(spol_partners) < len(spol_cand):
                        sp_sims = s_sim[pi, spol_cand]
                        s_rank = _best_partner_rank(sp_sims, spol_cand, set(spol_partners))
                        spol_n += 1
                        if s_rank == 1:
                            spol_r1 += 1

                # 2. Same-Matrix Twins (same biofluid/tissue, different assay/method)
                sm_partners = [p for p in partners if is_same_matrix_pair(mi, s_mats[p])]
                sm_cand = [p for p in cand_loc if is_same_matrix_pair(mi, s_mats[p])]
                if sm_partners and len(sm_cand) >= 2 and len(sm_partners) < len(sm_cand):
                    sm_sims = s_sim[pi, sm_cand]
                    sm_rank = _best_partner_rank(sm_sims, sm_cand, set(sm_partners))
                    sm_rp = min(1.0, len(sm_partners) / float(len(sm_cand)))
                    sm_n += 1
                    sm_rand_r1 += sm_rp
                    st["sm_n"] += 1.0
                    st["sm_rand_r1"] += sm_rp
                    if sm_rank == 1:
                        sm_r1 += 1
                        st["sm_r1"] += 1.0
                    if sm_rank <= 5:
                        sm_r5 += 1
                    sm_mrr += 1.0 / float(sm_rank)

                    if pol_i > 0:
                        sm_xp_partners = [p for p in sm_partners if s_pols[p] > 0 and s_pols[p] != pol_i]
                        sm_xp_cand = [p for p in sm_cand if s_pols[p] > 0 and s_pols[p] != pol_i]
                        if sm_xp_partners and len(sm_xp_cand) >= 2 and len(sm_xp_partners) < len(sm_xp_cand):
                            smx_sims = s_sim[pi, sm_xp_cand]
                            smx_rank = _best_partner_rank(smx_sims, sm_xp_cand, set(sm_xp_partners))
                            smx_rp = min(1.0, len(sm_xp_partners) / float(len(sm_xp_cand)))
                            sm_xpol_n += 1
                            sm_xpol_rand_r1 += smx_rp
                            st["sm_xpol_n"] += 1.0
                            st["sm_xpol_rand_r1"] += smx_rp
                            if smx_rank == 1:
                                sm_xpol_r1 += 1
                                st["sm_xpol_r1"] += 1.0
                            if smx_rank <= 5:
                                sm_xpol_r5 += 1
                            sm_xpol_mrr += 1.0 / float(smx_rank)

                        sm_sp_partners = [p for p in sm_partners if s_pols[p] == pol_i]
                        sm_sp_cand = [p for p in sm_cand if s_pols[p] == pol_i]
                        if sm_sp_partners and len(sm_sp_cand) >= 2 and len(sm_sp_partners) < len(sm_sp_cand):
                            sms_sims = s_sim[pi, sm_sp_cand]
                            sms_rank = _best_partner_rank(sms_sims, sm_sp_cand, set(sm_sp_partners))
                            sm_spol_n += 1
                            if sms_rank == 1:
                                sm_spol_r1 += 1

                # 3. Cross-Tissue Twins (distinct annotated organs/biofluids of the same subject)
                ct_partners = [p for p in partners if is_cross_tissue_pair(mi, s_mats[p])]
                ct_cand = [p for p in cand_loc if is_cross_tissue_pair(mi, s_mats[p])]
                if ct_partners and len(ct_cand) >= 2 and len(ct_partners) < len(ct_cand):
                    ct_sims = s_sim[pi, ct_cand]
                    ct_rank = _best_partner_rank(ct_sims, ct_cand, set(ct_partners))
                    ct_rp = min(1.0, len(ct_partners) / float(len(ct_cand)))
                    ct_n += 1
                    ct_rand_r1 += ct_rp
                    st["ct_n"] += 1.0
                    st["ct_rand_r1"] += ct_rp
                    if ct_rank == 1:
                        ct_r1 += 1
                        st["ct_r1"] += 1.0
                    if ct_rank <= 5:
                        ct_r5 += 1
                    ct_mrr += 1.0 / float(ct_rank)

    twin_by_study: dict[str, dict[str, object]] = {}
    for sid, st in sorted(twin_study_stats.items(), key=lambda kv: kv[1]["n"], reverse=True)[:top_k_studies]:
        n_s = int(st["n"])
        if n_s < 10:
            continue
        nx_s = int(st["xpol_n"])
        nsm_s = int(st["sm_n"])
        nsmx_s = int(st["sm_xpol_n"])
        nct_s = int(st["ct_n"])
        entry: dict[str, object] = {
            "n": n_s,
            "r1": round(st["r1"] / float(n_s), 4),
            "random_r1": round(st["rand_r1"] / float(n_s), 4),
            "cross_polarity_r1": round(st["xpol_r1"] / float(nx_s), 4) if nx_s > 0 else None,
            "cross_polarity_n": nx_s,
            "same_matrix_r1": round(st["sm_r1"] / float(nsm_s), 4) if nsm_s > 0 else None,
            "same_matrix_random_r1": round(st["sm_rand_r1"] / float(nsm_s), 4) if nsm_s > 0 else None,
            "same_matrix_n": nsm_s,
            "same_matrix_xpol_r1": round(st["sm_xpol_r1"] / float(nsmx_s), 4) if nsmx_s > 0 else None,
            "same_matrix_xpol_n": nsmx_s,
            "cross_tissue_r1": round(st["ct_r1"] / float(nct_s), 4) if nct_s > 0 else None,
            "cross_tissue_n": nct_s,
        }
        mats_s = sorted(study_matrices.get(sid, set()))
        if mats_s:
            entry["matrices"] = mats_s
        twin_by_study[sid] = entry

    return {
        "multi_method_twin_r1": round(twin_r1 / float(twin_n), 4) if twin_n > 0 else None,
        "multi_method_twin_random_r1": round(twin_rand_r1 / float(twin_n), 4) if twin_n > 0 else None,
        "multi_method_twin_r5": round(twin_r5 / float(twin_n), 4) if twin_n > 0 else None,
        "multi_method_twin_mrr": round(twin_mrr / float(twin_n), 4) if twin_n > 0 else None,
        "multi_method_twin_n": twin_n,
        "cross_polarity_twin_r1": round(xpol_r1 / float(xpol_n), 4) if xpol_n > 0 else None,
        "cross_polarity_twin_random_r1": round(xpol_rand_r1 / float(xpol_n), 4) if xpol_n > 0 else None,
        "cross_polarity_twin_r5": round(xpol_r5 / float(xpol_n), 4) if xpol_n > 0 else None,
        "cross_polarity_twin_mrr": round(xpol_mrr / float(xpol_n), 4) if xpol_n > 0 else None,
        "cross_polarity_twin_n": xpol_n,
        "same_polarity_twin_r1": round(spol_r1 / float(spol_n), 4) if spol_n > 0 else None,
        "same_polarity_twin_n": spol_n,
        "same_matrix_twin_r1": round(sm_r1 / float(sm_n), 4) if sm_n > 0 else None,
        "same_matrix_twin_random_r1": round(sm_rand_r1 / float(sm_n), 4) if sm_n > 0 else None,
        "same_matrix_twin_r5": round(sm_r5 / float(sm_n), 4) if sm_n > 0 else None,
        "same_matrix_twin_mrr": round(sm_mrr / float(sm_n), 4) if sm_n > 0 else None,
        "same_matrix_twin_n": sm_n,
        "same_matrix_cross_polarity_twin_r1": round(sm_xpol_r1 / float(sm_xpol_n), 4) if sm_xpol_n > 0 else None,
        "same_matrix_cross_polarity_twin_random_r1": (
            round(sm_xpol_rand_r1 / float(sm_xpol_n), 4) if sm_xpol_n > 0 else None
        ),
        "same_matrix_cross_polarity_twin_r5": round(sm_xpol_r5 / float(sm_xpol_n), 4) if sm_xpol_n > 0 else None,
        "same_matrix_cross_polarity_twin_mrr": round(sm_xpol_mrr / float(sm_xpol_n), 4) if sm_xpol_n > 0 else None,
        "same_matrix_cross_polarity_twin_n": sm_xpol_n,
        "same_matrix_same_polarity_twin_r1": round(sm_spol_r1 / float(sm_spol_n), 4) if sm_spol_n > 0 else None,
        "same_matrix_same_polarity_twin_n": sm_spol_n,
        "cross_tissue_twin_r1": round(ct_r1 / float(ct_n), 4) if ct_n > 0 else None,
        "cross_tissue_twin_random_r1": round(ct_rand_r1 / float(ct_n), 4) if ct_n > 0 else None,
        "cross_tissue_twin_r5": round(ct_r5 / float(ct_n), 4) if ct_n > 0 else None,
        "cross_tissue_twin_mrr": round(ct_mrr / float(ct_n), 4) if ct_n > 0 else None,
        "cross_tissue_twin_n": ct_n,
        "twin_by_study": twin_by_study,
    }
