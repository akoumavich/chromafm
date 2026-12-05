"""Pan-ReDU / ReDU global metadata table ingestion & LC-HRMS attrition filtering."""

from __future__ import annotations

import re
import urllib.parse
from pathlib import Path

import pandas as pd

from chromafm.corpus.metabolights import _SSL_CTX, _IPv4HTTPSConnection
from chromafm.corpus.schema import (
    InjectionRole,
    ModalityTag,
    RunMetadata,
    infer_chromatography,
    infer_polarity,
)
from chromafm.extractor.io import infer_injection_role, infer_mass_analyzer

REDU_DUMP_URL = "https://redu.gnps2.org/dump"
MASSIVE_HTTPS_BASE = "https://massive.ucsd.edu/ProteoSAFe/DownloadResultFile?forceDownload=true&file="
_VALID_ANALYZERS = {"orbitrap", "qtof", "timstof", "fticr"}
_ACCESSION_RE = re.compile(r"(MTBLS\d+|ST\d{6}|MSV\d{9})", re.IGNORECASE)
_NOT_SPECIFIED = {
    "not applicable",
    "not collected",
    "not specified",
    "missing",
    "missing value",
    "unknown",
    "none",
    "null",
    "na",
    "n/a",
    "-",
    "",
}


def download_redu_dump(dest_path: Path | str, *, url: str = REDU_DUMP_URL) -> Path:
    """Stream the global ReDU harmonized metadata dump TSV (`redu.gnps2.org/dump`) to disk."""
    out = Path(dest_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_suffix(out.suffix + ".part")
    parsed = urllib.parse.urlsplit(url)
    host = parsed.hostname or "redu.gnps2.org"
    port = parsed.port or 443
    path = parsed.path or "/dump"
    if parsed.query:
        path = f"{path}?{parsed.query}"

    conn = _IPv4HTTPSConnection(host, port, timeout=120, context=_SSL_CTX)
    try:
        conn.request("GET", path, headers={"Host": host, "User-Agent": "Mozilla/5.0", "Accept": "*/*"})
        resp = conn.getresponse()
        if resp.status in (301, 302, 303, 307, 308) and resp.getheader("Location"):
            loc = urllib.parse.urljoin(url, resp.getheader("Location") or "")
            conn.close()
            return download_redu_dump(dest_path, url=loc)
        if resp.status != 200:
            raise OSError(f"Failed to download ReDU dump from {url}: HTTP {resp.status}")
        with open(part, "wb") as fh:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                fh.write(chunk)
    finally:
        conn.close()
    part.replace(out)
    return out


_VALID_MS_EXTS = (".mzml", ".mzml.gz", ".mzxml", ".mzxml.gz")


def _build_massive_download_url(raw_path: str, accession: str) -> str | None:
    """Build direct MassIVE ProteoSAFe HTTPS download URL from a ReDU `filename` path."""
    cleaned = raw_path.strip().lstrip("/")
    if not cleaned.lower().endswith(_VALID_MS_EXTS):
        return None
    if cleaned.startswith("f.") and cleaned[2:].upper().startswith("MSV"):
        return MASSIVE_HTTPS_BASE + urllib.parse.quote(cleaned, safe="/.")
    if cleaned.upper().startswith("MSV"):
        return MASSIVE_HTTPS_BASE + urllib.parse.quote(f"f.{cleaned}", safe="/.")
    if accession.upper().startswith("MSV") and "/" in cleaned:
        return MASSIVE_HTTPS_BASE + urllib.parse.quote(f"f.{accession.upper()}/{cleaned}", safe="/.")
    return None


def _clean_cv(val: object) -> str | None:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    s = str(val).strip()
    return None if s.lower() in _NOT_SPECIFIED else s


def _infer_repo_from_accession(acc: str) -> str:
    u = acc.upper()
    if u.startswith("MTBLS"):
        return "metabolights"
    if u.startswith("ST"):
        return "metabolomics_workbench"
    if u.startswith("MSV"):
        return "massive_gnps"
    return "panredu"


def _infer_redu_role(sample_type: str | None, filename: str) -> tuple[InjectionRole, float | None]:
    role, dil = infer_injection_role(filename)
    if role != InjectionRole.BIOLOGICAL:
        return role, dil
    if not sample_type:
        return InjectionRole.BIOLOGICAL, None
    low = sample_type.lower()
    if "blank" in low:
        return InjectionRole.BLANK, None
    if "qc" in low or "pool" in low:
        return InjectionRole.POOLED_QC, None
    if "standard" in low or "srm" in low or "nist" in low:
        return InjectionRole.REFERENCE_STANDARD, None
    return InjectionRole.BIOLOGICAL, None


def ingest_panredu_tsv(
    tsv_path: Path | str,
    *,
    min_runs_per_study: int = 5,
    max_rows: int | None = None,
    mzml_only: bool = False,
    massive_only: bool = False,
) -> list[RunMetadata]:
    """Ingest a Pan-ReDU / ReDU sample-information TSV and apply Phase 0 LC-HRMS attrition filters.

    Filters strictly to untargeted LC-HRMS (`orbitrap`, `qtof`, `timstof`, `fticr`), drops GC-MS,
    NMR, MALDI, triple-quad, and `.mgf` files, and partitions runs into single-method
    `(study_id, assay_id)` extraction units with >= `min_runs_per_study` runs.
    """
    p = Path(tsv_path)
    df = pd.read_csv(p, sep="\t", low_memory=False, nrows=max_rows)
    if df.empty:
        return []

    # Normalize column lookup case-insensitively to handle ReDU vs Pan-ReDU schema variants.
    col_lookup = {c.lower().strip(): c for c in df.columns}

    def _get_col(*candidates: str) -> str | None:
        for c in candidates:
            if c.lower() in col_lookup:
                return col_lookup[c.lower()]
        return None

    c_file = _get_col("filename", "filepath", "usi")
    c_acc = _get_col("attribute_datasetaccession", "datasetaccession", "study_id", "accession")
    c_ms = _get_col("massspectrometer", "instrument", "attribute_massspectrometer")
    c_chrom = _get_col("chromatographyandphase", "chromatography", "attribute_chromatographyandphase")
    c_pol = _get_col("ionizationsourceandpolarity", "polarity", "attribute_ionizationsourceandpolarity")
    c_stype = _get_col("sampletypesub1", "sampletype", "attribute_sampletypesub1")
    c_taxon = _get_col("ncbitaxonomy", "organism", "attribute_ncbitaxonomy")
    c_tissue = _get_col("uberonbodypartname", "uberonontologyindex", "tissue")
    c_disease = _get_col("doidcommonname", "doidontologyindex", "disease")
    c_sex = _get_col("biologicalsex", "sex")
    c_age = _get_col("lifestage", "age")
    c_bio = _get_col("subjectidentifierasrecorded", "sample_name", "biospecimen_id")

    if c_file is None:
        raise ValueError(f"Pan-ReDU TSV missing filename column; found columns: {list(df.columns[:12])}")

    raw_runs: list[RunMetadata] = []
    for idx, row in enumerate(df.to_dict(orient="records")):
        raw_path = _clean_cv(row.get(c_file))
        if not raw_path:
            continue
        fname = Path(raw_path).name
        low_f = fname.lower()
        # Drop MS2-only .mgf or non-LC-MS formats.
        if low_f.endswith((".mgf", ".msp", ".cdf", ".nmr", ".imzml")):
            continue
        if mzml_only and not low_f.endswith(_VALID_MS_EXTS):
            continue

        ms_str = _clean_cv(row.get(c_ms)) if c_ms else None
        chrom_str = _clean_cv(row.get(c_chrom)) if c_chrom else None
        if chrom_str and any(k in chrom_str.lower() for k in ("gas chromatography", "gc-ms", "gc ", "direct infusion", "maldi")):
            continue

        analyzer = infer_mass_analyzer(ms_str or "")
        if analyzer not in _VALID_ANALYZERS:
            continue

        acc = _clean_cv(row.get(c_acc)) if c_acc else None
        if not acc:
            m = _ACCESSION_RE.search(raw_path)
            acc = m.group(1).upper() if m else "UNKNOWN_STUDY"
        if massive_only and not acc.upper().startswith("MSV"):
            continue

        dl_url = _build_massive_download_url(raw_path, acc)
        if massive_only and not dl_url:
            continue

        pol_str = _clean_cv(row.get(c_pol)) if c_pol else None
        polarity = infer_polarity(pol_str or "")
        if polarity == "unknown":
            polarity = infer_polarity(fname)
        chromatography = infer_chromatography(chrom_str or fname)

        stype = _clean_cv(row.get(c_stype)) if c_stype else None
        role, dil = _infer_redu_role(stype, fname)
        disease = _clean_cv(row.get(c_disease)) if c_disease else None

        assay_id = f"{chromatography}_{polarity[:3] if polarity != 'unknown' else 'unk'}"
        run_stem = fname
        for suf in (".gz", ".mzML", ".mzml", ".mzXML", ".mzxml"):
            if run_stem.endswith(suf):
                run_stem = run_stem[: -len(suf)]
        raw_runs.append(
            RunMetadata(
                run_id=run_stem,
                study_id=acc,
                assay_id=assay_id,
                repository=_infer_repo_from_accession(acc),
                filename=fname,
                download_url=dl_url,
                biospecimen_id=_clean_cv(row.get(c_bio)) if c_bio else None,
                role=role,
                dilution_factor=dil,
                injection_order=idx,
                modality=ModalityTag(
                    instrument_model=ms_str or "unknown",
                    mass_analyzer=analyzer,
                    polarity=polarity,
                    chromatography=chromatography,
                ),
                ncbi_taxon=_clean_cv(row.get(c_taxon)) if c_taxon else None,
                uberon_tissue=_clean_cv(row.get(c_tissue)) if c_tissue else None,
                doid_disease=disease,
                biological_sex=_clean_cv(row.get(c_sex)) if c_sex else None,
                life_stage=_clean_cv(row.get(c_age)) if c_age else None,
                phenotype_label=disease,
            )
        )

    # Apply minimum cohort size filter per (study_id, assay_id) extraction unit.
    counts: dict[tuple[str, str], int] = {}
    for r in raw_runs:
        key = (r.study_id, r.assay_id)
        counts[key] = counts.get(key, 0) + 1

    return [r for r in raw_runs if counts[(r.study_id, r.assay_id)] >= min_runs_per_study]
