"""Direct MassIVE / GNPS2 public metabolomics dataset harvester (beyond ReDU)."""

from __future__ import annotations

import json
import re
import urllib.parse
from pathlib import Path
from typing import Any

from chromafm.corpus.metabolights import _http_get_text
from chromafm.corpus.panredu import MASSIVE_HTTPS_BASE
from chromafm.corpus.schema import (
    ModalityTag,
    RunMetadata,
    StudyCatalog,
    infer_chromatography,
    infer_polarity,
)
from chromafm.corpus.worker import _index_massive_ftp_peak_files
from chromafm.extractor.io import infer_injection_role, infer_mass_analyzer

MASSIVE_DATASETS_JSON_URL = "https://massive.ucsd.edu/ProteoSAFe/datasets_json.jsp"

_METAB_INCLUDE_RE = re.compile(
    r"(?:gnps|metabolom|lipidom|natural\s+product|small\s+molecule|exposom|untargeted\s+lc|datasettype:metabolomics)",
    re.IGNORECASE,
)
_HARD_SKIP_RE = re.compile(
    r"(?:gc-?ms|gcms|gas\s+chromatography|nmr|maldi|imaging\s+ms|desorption\s+electrospray|triple\s*quad|qqq|\bmrm\b|\bsrm\b)",
    re.IGNORECASE,
)
_PROTEOMICS_RE = re.compile(
    r"(?:proteom|peptid|phosphoproteom|bottom-?up|top-?down|\btmt\b|itraq|silac|maxquant|diann|dia-nn|glycoproteom|immunopeptid)",
    re.IGNORECASE,
)
_MSV_NUM_RE = re.compile(r"(\d+)$")


def _msv_num_key(study_id: str) -> int:
    m = _MSV_NUM_RE.search(study_id)
    return int(m.group(1)) if m else 0


def _strip_ms_ext_keep_case(filename: str) -> str:
    stem = filename
    for suf in (".gz", ".mzML", ".mzml", ".mzXML", ".mzxml"):
        if stem.endswith(suf):
            stem = stem[: -len(suf)]
    return stem


def filter_massive_metabolomics_datasets(
    records: list[dict[str, Any]],
    *,
    exclude_studies: set[str] | None = None,
    limit: int | None = None,
    order: str = "newest",
) -> list[dict[str, Any]]:
    """Filter raw MassIVE `datasets_json.jsp` records to public untargeted LC-HRMS metabolomics MSV* studies."""
    excl = {s.upper() for s in (exclude_studies or set())}
    kept: list[dict[str, Any]] = []
    seen: set[str] = set()

    for rec in records:
        if not isinstance(rec, dict):
            continue
        sid = str(rec.get("dataset") or rec.get("accession") or rec.get("id") or "").strip().upper()
        if not sid.startswith("MSV") or sid in excl or sid in seen:
            continue
        if rec.get("private") is True or str(rec.get("private", "")).lower() == "true":
            continue

        title = str(rec.get("title") or "")
        desc = str(rec.get("description") or "")
        keywords = str(rec.get("keywords") or "")
        instrument = str(rec.get("instrument") or "")
        species = str(rec.get("species") or "")
        combined = f"{title} {keywords} {desc}"

        if not _METAB_INCLUDE_RE.search(combined):
            continue
        if _HARD_SKIP_RE.search(f"{title} {keywords} {instrument}"):
            continue
        # Drop proteomics-dominated datasets unless explicitly tagged GNPS/metabolomics in title/keywords
        if _PROTEOMICS_RE.search(f"{title} {keywords}") and not re.search(
            r"(?:gnps|metabolom|lipidom)", f"{title} {keywords}", re.IGNORECASE
        ):
            continue

        analyzer = infer_mass_analyzer(instrument)
        if analyzer == "unknown" and re.search(r"(?:ion\s*trap|ltq|triple\s*quad)", instrument, re.IGNORECASE):
            continue

        seen.add(sid)
        kept.append(
            {
                "study_id": sid,
                "title": title.strip()[:240],
                "description": desc.strip()[:600],
                "keywords": keywords.strip(),
                "instrument": instrument.strip(),
                "species": species.strip(),
                "analyzer": analyzer,
            }
        )

    kept.sort(key=lambda r: _msv_num_key(r["study_id"]))
    if limit is None or limit >= len(kept):
        return list(reversed(kept)) if order == "newest" else kept
    if order == "oldest":
        return kept[:limit]
    if order == "newest":
        return list(reversed(kept))[:limit]
    step = len(kept) / float(limit)
    return [kept[int(i * step)] for i in range(limit)]


def list_public_massive_metabolomics_datasets(
    *,
    exclude_studies: set[str] | None = None,
    limit: int | None = None,
    order: str = "newest",
) -> list[dict[str, Any]]:
    """Query MassIVE public dataset JSON index and return filtered untargeted metabolomics MSV* records."""
    body = _http_get_text(MASSIVE_DATASETS_JSON_URL, retries=2, timeout=90)
    if not body:
        return []
    try:
        payload = json.loads(body)
    except Exception:
        return []
    if isinstance(payload, dict):
        records = payload.get("datasets") or payload.get("row_data") or []
    elif isinstance(payload, list):
        records = payload
    else:
        return []
    return filter_massive_metabolomics_datasets(
        records,
        exclude_studies=exclude_studies,
        limit=limit,
        order=order,
    )


def harvest_massive_study(
    meta: dict[str, Any],
    *,
    min_runs_per_study: int = 5,
    max_runs_per_study: int = 1000,
) -> StudyCatalog:
    """Index open-format `.mzML`/`.mzXML` files on `massive-ftp.ucsd.edu` for one MassIVE study."""
    sid = str(meta["study_id"]).upper()
    title = str(meta.get("title") or "") or None
    inst = str(meta.get("instrument") or "")
    species = str(meta.get("species") or "") or None
    analyzer = str(meta.get("analyzer") or infer_mass_analyzer(inst))
    study_text = f"{title or ''} {meta.get('keywords', '')} {meta.get('description', '')}"
    study_pol_hint = infer_polarity(study_text)
    study_chrom_hint = infer_chromatography(study_text)

    peak_idx = _index_massive_ftp_peak_files(sid)
    if len(peak_idx) < min_runs_per_study:
        return StudyCatalog(study_id=sid, repository="massive_gnps", title=title, runs=[])

    # Sort deterministically by FTP path and cap huge multi-thousand-file studies cleanly.
    items = sorted(peak_idx.values(), key=lambda pair: pair[0])[:max_runs_per_study]
    raw_runs: list[RunMetadata] = []
    marker = f"/{sid}/"

    for idx, (ftp_path, size_bytes) in enumerate(items):
        fname = Path(ftp_path).name
        # Convert `/v04/MSV000088888/peak/foo.mzML` -> `f.MSV000088888/peak/foo.mzML`
        up_pos = ftp_path.upper().find(marker)
        if up_pos >= 0:
            rel = ftp_path[up_pos + len(marker) :].lstrip("/")
        else:
            rel = f"peak/{fname}"
        dl_url = MASSIVE_HTTPS_BASE + urllib.parse.quote(f"f.{sid}/{rel}", safe="/.")

        pol = infer_polarity(fname)
        if pol == "unknown":
            pol = infer_polarity(rel)
        if pol == "unknown":
            pol = study_pol_hint

        chrom = infer_chromatography(fname)
        if chrom == "unknown":
            chrom = infer_chromatography(rel)
        if chrom == "unknown":
            chrom = study_chrom_hint

        role, dil = infer_injection_role(fname)
        assay_id = f"{chrom}_{pol[:3] if pol != 'unknown' else 'unk'}"
        size_mb = round(size_bytes / (1024.0 * 1024.0), 2) if size_bytes is not None and size_bytes > 0 else None

        raw_runs.append(
            RunMetadata(
                run_id=_strip_ms_ext_keep_case(fname),
                study_id=sid,
                assay_id=assay_id,
                repository="massive_gnps",
                filename=fname,
                download_url=dl_url,
                file_size_mb=size_mb,
                role=role,
                dilution_factor=dil,
                injection_order=idx,
                modality=ModalityTag(
                    instrument_model=inst[:120] if inst else "unknown",
                    mass_analyzer=analyzer,
                    polarity=pol,
                    chromatography=chrom,
                ),
                ncbi_taxon=species[:120] if species else None,
            )
        )

    counts: dict[str, int] = {}
    for r in raw_runs:
        counts[r.assay_id] = counts.get(r.assay_id, 0) + 1
    kept_runs = [r for r in raw_runs if counts[r.assay_id] >= min_runs_per_study]
    return StudyCatalog(study_id=sid, repository="massive_gnps", title=title, runs=kept_runs)
