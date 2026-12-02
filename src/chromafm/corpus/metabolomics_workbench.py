"""Metabolomics Workbench (NMDR) mwTab metadata harvester and study-analysis parser."""

from __future__ import annotations

import json
import re
import time
import urllib.request
from pathlib import Path

from chromafm.corpus.schema import (
    InjectionRole,
    ModalityTag,
    RunMetadata,
    StudyCatalog,
    infer_chromatography,
    infer_polarity,
)
from chromafm.extractor.io import infer_injection_role, infer_mass_analyzer

MW_REST_BASE = "https://www.metabolomicsworkbench.org/rest/study"
_USER_AGENT = "ChromaFM/0.1 (+https://github.com/akoumavich/chromafm)"
_SKIP_MODALITY_RE = re.compile(r"(?:gc-?ms|nmr|triple\s*quad|qqq|mrm|maldi)", re.IGNORECASE)


def _http_get_text(url: str, *, retries: int = 3, timeout: int = 30) -> str | None:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read().decode("utf-8", errors="ignore")
        except Exception:
            if attempt + 1 < retries:
                time.sleep(1.5 * (2**attempt))
    return None


def _parse_factor_string(raw: str) -> dict[str, str]:
    """Parse mwTab `key1:val1 | key2:val2` factor string into a clean dict."""
    out: dict[str, str] = {}
    for part in raw.split("|"):
        p = part.strip()
        if not p:
            continue
        if ":" in p:
            k, v = p.split(":", 1)
            out[k.strip()] = v.strip()
        elif "=" in p:
            k, v = p.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def parse_mwtab_text(study_id: str, mwtab_text: str, assay_id: str = "AN000001") -> StudyCatalog:
    """Parse an mwTab formatted text block into a typed StudyCatalog with full sample/factor metadata."""
    meta: dict[str, str] = {}
    sample_rows: list[tuple[str, str, dict[str, str], dict[str, str]]] = []

    for line in mwtab_text.splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        key = parts[0].strip()
        if key == "SUBJECT_SAMPLE_FACTORS" and len(parts) >= 4:
            subj_id = parts[1].strip()
            samp_id = parts[2].strip()
            factors = _parse_factor_string(parts[3].strip())
            extra = _parse_factor_string(parts[4].strip()) if len(parts) >= 5 else {}
            sample_rows.append((subj_id, samp_id, factors, extra))
        elif len(parts) >= 2:
            val = parts[1].strip()
            if key not in meta or not meta[key]:
                meta[key] = val

    title = meta.get("ST:STUDY_TITLE") or meta.get("STUDY_TITLE")
    taxon = meta.get("SU:SUBJECT_SPECIES") or meta.get("SUBJECT_SPECIES")
    tissue = meta.get("CO:SAMPLE_SOURCE") or meta.get("SAMPLE_SOURCE")
    inst_name = meta.get("MS:INSTRUMENT_NAME") or meta.get("INSTRUMENT_NAME") or ""
    inst_type = meta.get("MS:INSTRUMENT_TYPE") or meta.get("INSTRUMENT_TYPE") or ""
    chrom_type = meta.get("CH:CHROMATOGRAPHY_TYPE") or meta.get("CHROMATOGRAPHY_TYPE") or ""
    col_name = meta.get("CH:COLUMN_NAME") or meta.get("COLUMN_NAME") or ""
    ion_mode = meta.get("MS:ION_MODE") or meta.get("ION_MODE") or ""
    analysis_id = meta.get("AN:ANALYSIS_ID") or meta.get("ANALYSIS_ID") or assay_id

    combined_inst = f"{inst_name} {inst_type} {chrom_type}".strip()
    if _SKIP_MODALITY_RE.search(combined_inst):
        return StudyCatalog(study_id=study_id, repository="metabolomics_workbench", title=title, runs=[])

    analyzer = infer_mass_analyzer(combined_inst)
    polarity = infer_polarity(ion_mode)
    chromatography = infer_chromatography(f"{chrom_type} {col_name}")

    runs: list[RunMetadata] = []
    for idx, (subj_id, samp_id, factors, extra) in enumerate(sample_rows):
        merged_factors = {**factors, **extra}
        raw_fname = extra.get("RAW_FILE_NAME") or f"{samp_id}.mzML"
        if not raw_fname.lower().endswith((".mzml", ".mzml.gz")):
            raw_fname = Path(raw_fname).stem + ".mzML"

        role, dil = infer_injection_role(f"{samp_id}_{raw_fname}")
        if role == InjectionRole.BIOLOGICAL:
            fac_text = " ".join(merged_factors.values())
            h_role, h_dil = infer_injection_role(fac_text)
            if h_role != InjectionRole.BIOLOGICAL:
                role = h_role
                if dil is None:
                    dil = h_dil

        sex = None
        age = None
        disease = None
        phenotype = None
        for k, v in merged_factors.items():
            kl = k.lower()
            if kl in ("sex", "gender") and not sex:
                sex = v
            elif "age" in kl and not age:
                age = v
            elif any(w in kl for w in ("disease", "diagnosis", "cancer", "diabetes", "covid")) and not disease:
                disease = v
            if any(w in kl for w in ("disease", "group", "treatment", "condition", "status", "phenotype", "class")):
                if not phenotype:
                    phenotype = v

        runs.append(
            RunMetadata(
                run_id=samp_id,
                study_id=study_id,
                assay_id=analysis_id,
                repository="metabolomics_workbench",
                filename=raw_fname,
                biospecimen_id=subj_id if subj_id and subj_id != "-" else samp_id,
                role=role,
                dilution_factor=dil,
                injection_order=idx,
                modality=ModalityTag(
                    instrument_model=inst_name or inst_type or "unknown",
                    mass_analyzer=analyzer,
                    polarity=polarity,
                    chromatography=chromatography,
                ),
                ncbi_taxon=taxon,
                uberon_tissue=tissue,
                doid_disease=disease,
                biological_sex=sex,
                life_stage=age,
                phenotype_label=phenotype or disease,
                factors=merged_factors,
            )
        )

    return StudyCatalog(
        study_id=study_id,
        repository="metabolomics_workbench",
        title=title,
        runs=runs,
    )


def harvest_mw_study(study_id: str) -> StudyCatalog:
    """Fetch all LC-HRMS analyses for one Metabolomics Workbench study via REST API."""
    # First discover all analysis IDs (ANxxxxxx) under this ST study.
    an_txt = _http_get_text(f"{MW_REST_BASE}/study_id/{study_id}/analysis")
    analysis_ids: list[str] = []
    if an_txt:
        try:
            payload = json.loads(an_txt)
            if isinstance(payload, dict):
                if "analysis_id" in payload:
                    analysis_ids.append(str(payload["analysis_id"]))
                else:
                    for v in payload.values():
                        if isinstance(v, dict) and "analysis_id" in v:
                            analysis_ids.append(str(v["analysis_id"]))
        except Exception:
            pass

    if not analysis_ids:
        mw_txt = _http_get_text(f"{MW_REST_BASE}/study_id/{study_id}/mwtab/txt")
        if not mw_txt:
            return StudyCatalog(study_id=study_id, repository="metabolomics_workbench", runs=[])
        return parse_mwtab_text(study_id, mw_txt)

    all_runs: list[RunMetadata] = []
    title: str | None = None
    for an_id in sorted(set(analysis_ids)):
        mw_txt = _http_get_text(f"{MW_REST_BASE}/analysis_id/{an_id}/mwtab/txt")
        if not mw_txt:
            continue
        cat = parse_mwtab_text(study_id, mw_txt, assay_id=an_id)
        if cat.title and not title:
            title = cat.title
        all_runs.extend(cat.runs)

    return StudyCatalog(
        study_id=study_id,
        repository="metabolomics_workbench",
        title=title,
        runs=all_runs,
    )
