"""Metabolomics Workbench (NMDR) mwTab metadata harvester and study-analysis parser."""

from __future__ import annotations

import ftplib
import json
import re
from pathlib import Path

from chromafm.corpus.metabolights import _http_get_text, _http_head_size_mb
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
MW_RAW_ZIP_BASE = "https://www.metabolomicsworkbench.org/studydownload"
_MW_USER_AGENT = "Mozilla/5.0"
_SKIP_MODALITY_RE = re.compile(r"(?:gc-?ms|ce-?ms|nmr|triple\s*quad|qqq|mrm|maldi|fia|icp-?ms)", re.IGNORECASE)
_LCMS_HINT_RE = re.compile(r"(?:lc-?ms|uhplc|uplc|hplc|orbitrap|q-?tof|tof|hilic|reverse|c18|fticr|timstof)", re.IGNORECASE)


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
        if not raw_fname.lower().endswith((".mzml", ".mzml.gz", ".mzxml", ".mzxml.gz")):
            raw_fname = Path(raw_fname).stem + ".mzML"

        role, dil = infer_injection_role(f"{samp_id}_{raw_fname}")
        if role == InjectionRole.BIOLOGICAL:
            role_hints = [
                v for k, v in merged_factors.items() if any(w in k.lower() for w in ("sample_type", "sample type", "role", "qc"))
            ]
            if role_hints:
                h_role, h_dil = infer_injection_role(" ".join(role_hints))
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


def _st_num_key(study_id: str) -> int:
    m = re.search(r"(\d+)$", study_id)
    return int(m.group(1)) if m else 0


def list_public_mw_studies(
    limit: int | None = None,
    *,
    order: str = "stratified",
) -> list[str]:
    """Query Metabolomics Workbench REST available/summary index and return LC-HRMS study IDs."""
    body: str | None = None
    for endpoint in (
        f"{MW_REST_BASE}/study_id/ST/available",
        f"{MW_REST_BASE}/study_id/ST/available/json",
        f"{MW_REST_BASE}/study_id/ST/summary/json",
    ):
        body = _http_get_text(endpoint, retries=2, timeout=45, user_agent=_MW_USER_AGENT)
        if body and body.strip().startswith(("{", "[")):
            break
        body = None
    if not body:
        return []
    try:
        payload = json.loads(body)
    except Exception:
        return []

    records = list(payload.values()) if isinstance(payload, dict) else (payload if isinstance(payload, list) else [])
    lcms_ids: list[str] = []
    for rec in records:
        if not isinstance(rec, dict):
            continue
        sid = str(rec.get("study_id") or "").strip()
        if not sid.startswith("ST"):
            continue
        analysis_type = str(rec.get("analysis_type") or "")
        summary_txt = " ".join(
            str(rec.get(k) or "") for k in ("analysis_type", "analysis_summary", "study_type", "study_title")
        ).strip()
        if summary_txt:
            # Skip pure NMR / GC-MS / CE-MS / triple-quad studies when modality metadata is present.
            if _SKIP_MODALITY_RE.search(analysis_type) and not _LCMS_HINT_RE.search(analysis_type):
                continue
            if _SKIP_MODALITY_RE.search(summary_txt) and not _LCMS_HINT_RE.search(summary_txt):
                continue
            if not (_LCMS_HINT_RE.search(summary_txt) or "ms" in analysis_type.lower()):
                continue
        lcms_ids.append(sid)

    ids = sorted(set(lcms_ids), key=_st_num_key)
    if limit is None or limit >= len(ids):
        return list(reversed(ids)) if order == "newest" else ids
    if order == "oldest":
        return ids[:limit]
    if order == "newest":
        return list(reversed(ids))[:limit]
    step = len(ids) / float(limit)
    return [ids[int(i * step)] for i in range(limit)]


_MW_ARCHIVE_RE = re.compile(r"^(ST\d+)(?:[_\-\.].+)?\.(?:zip|tar\.gz|tgz|tar)$", re.IGNORECASE)
_MW_SKIP_ARCHIVE_RE = re.compile(r"(?:results|metadata|mwtab|protocol|readme|summary)", re.IGNORECASE)


def _mw_archive_priority(filename: str) -> int:
    low = filename.lower()
    if low.endswith("_rawfiles.zip"):
        return 0
    if "rawfile" in low or "rawdata" in low or "_raw" in low:
        return 1
    if "mzml" in low or "mzxml" in low:
        return 2
    if low.endswith(".zip"):
        return 3
    return 4


def parse_mw_ftp_entries(entries: list[str]) -> dict[str, str]:
    """Map MW study_id -> direct HTTPS studydownload URL from an FTP `/Studies` listing."""
    best: dict[str, tuple[int, str]] = {}
    for raw in entries:
        fname = Path(raw).name
        m = _MW_ARCHIVE_RE.match(fname)
        if not m:
            continue
        if _MW_SKIP_ARCHIVE_RE.search(fname):
            continue
        sid = m.group(1).upper()
        prio = _mw_archive_priority(fname)
        prev = best.get(sid)
        if prev is None or prio < prev[0]:
            best[sid] = (prio, f"{MW_RAW_ZIP_BASE}/{fname}")
    return {sid: url for sid, (_, url) in best.items()}


def fetch_mw_ftp_archive_index(
    host: str = "www.metabolomicsworkbench.org",
    timeout: int = 30,
) -> dict[str, str]:
    """Fetch all public raw archive filenames from anonymous MW FTP `/Studies` in a single call."""
    ftp: ftplib.FTP | None = None
    try:
        ftp = ftplib.FTP(host, timeout=timeout)
        ftp.login()
        entries = ftp.nlst("/Studies")
        return parse_mw_ftp_entries(entries)
    except Exception:
        return {}
    finally:
        if ftp is not None:
            try:
                ftp.quit()
            except Exception:
                try:
                    ftp.close()
                except Exception:
                    pass


def harvest_mw_study(
    study_id: str,
    *,
    probe_raw_zip: bool = True,
    ftp_archive_index: dict[str, str] | None = None,
) -> StudyCatalog:
    """Fetch all LC-HRMS analyses for one Metabolomics Workbench study via REST API."""
    an_txt = _http_get_text(f"{MW_REST_BASE}/study_id/{study_id}/analysis", user_agent=_MW_USER_AGENT)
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

    all_runs: list[RunMetadata] = []
    title: str | None = None
    if not analysis_ids:
        mw_txt = _http_get_text(f"{MW_REST_BASE}/study_id/{study_id}/mwtab/txt", user_agent=_MW_USER_AGENT)
        if not mw_txt:
            return StudyCatalog(study_id=study_id, repository="metabolomics_workbench", runs=[])
        cat = parse_mwtab_text(study_id, mw_txt)
        title = cat.title
        all_runs.extend(cat.runs)
    else:
        for an_id in sorted(set(analysis_ids)):
            mw_txt = _http_get_text(f"{MW_REST_BASE}/analysis_id/{an_id}/mwtab/txt", user_agent=_MW_USER_AGENT)
            if not mw_txt:
                continue
            cat = parse_mwtab_text(study_id, mw_txt, assay_id=an_id)
            if cat.title and not title:
                title = cat.title
            all_runs.extend(cat.runs)

    # Resolve downloadable raw-files archive URL (prefer single-shot FTP index, fallback to HTTP HEAD probe).
    if all_runs:
        resolved_url: str | None = None
        if ftp_archive_index is not None:
            resolved_url = ftp_archive_index.get(study_id.upper())
        if resolved_url:
            for r in all_runs:
                r.download_url = resolved_url
        elif probe_raw_zip:
            zip_url = f"{MW_RAW_ZIP_BASE}/{study_id}_Rawfiles.zip"
            zip_mb = _http_head_size_mb(zip_url, user_agent=_MW_USER_AGENT)
            if zip_mb is not None and zip_mb > 0:
                per_run_mb = round(zip_mb / max(1, len(all_runs)), 2)
                for r in all_runs:
                    r.download_url = zip_url
                    r.file_size_mb = per_run_mb

    return StudyCatalog(
        study_id=study_id,
        repository="metabolomics_workbench",
        title=title,
        runs=all_runs,
    )
