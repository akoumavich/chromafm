"""MetaboLights ISA-Tab metadata harvester, multi-method twin linker, and assay splitter."""

from __future__ import annotations

import csv
import html.parser
import io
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

MTBLS_FTP_BASE = "https://ftp.ebi.ac.uk/pub/databases/metabolights/studies/public"
MTBLS_REST_STUDIES = "https://www.ebi.ac.uk/metabolights/ws/studies"
_USER_AGENT = "ChromaFM/0.1 (+https://github.com/akoumavich/chromafm)"

_SKIP_ASSAY_RE = re.compile(r"(?:^|[_\-\s])(nmr|gc-?ms|maldi|fia|dims|icp-?ms)(?:$|[_\-\s.])", re.IGNORECASE)
_TRIPLE_QUAD_RE = re.compile(r"(?:triple\s*quad|qqq|tsq|qtrap|xevo\s*tq|6495|6470|mrm|srm)", re.IGNORECASE)


class _HrefParser(html.parser.HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.hrefs: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "a":
            for k, v in attrs:
                if k == "href" and v:
                    self.hrefs.append(v)


def _http_get_text(url: str, *, retries: int = 4, timeout: int = 30) -> str | None:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read().decode("utf-8", errors="ignore")
        except Exception:
            if attempt + 1 < retries:
                time.sleep(1.5 * (2**attempt))
    return None


def _http_head_size_mb(url: str) -> float | None:
    for attempt in range(2):
        try:
            req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": _USER_AGENT})
            with urllib.request.urlopen(req, timeout=12) as resp:
                cl = resp.headers.get("Content-Length")
                return round(int(cl) / (1024 * 1024), 2) if cl else None
        except Exception:
            if attempt == 0:
                time.sleep(0.8)
    return None


def _list_directory_hrefs(url: str) -> list[str]:
    body = _http_get_text(url)
    if not body:
        return []
    parser = _HrefParser()
    parser.feed(body)
    return [h for h in parser.hrefs if not h.startswith(("?", "/")) and h not in ("../", "./")]


def _discover_study_mzml_index(study_url: str, max_depth: int = 2) -> dict[str, str]:
    """Build a filename (basename, lowercase & exact) -> download URL index for a MetaboLights study."""
    index: dict[str, str] = {}

    def _walk(url: str, depth: int) -> None:
        hrefs = _list_directory_hrefs(url)
        subdirs: list[str] = []
        for h in hrefs:
            low = h.lower()
            full = url.rstrip("/") + "/" + h
            if low.endswith((".mzml", ".mzml.gz")):
                bname = Path(h).name
                index[bname] = full
                index[bname.lower()] = full
            elif h.endswith("/") and depth < max_depth:
                if any(k in low for k in ("files", "raw", "derived", "mzml", "pos", "neg", "hilic", "rp", "lc")):
                    subdirs.append(full)
        for sd in subdirs:
            _walk(sd, depth + 1)

    _walk(study_url, 0)
    return index


def _parse_tsv_rows(tsv_text: str) -> tuple[list[str], list[list[str]]]:
    """Parse an ISA-Tab TSV preserving duplicate column headers by positional index."""
    reader = csv.reader(io.StringIO(tsv_text), delimiter="\t")
    rows = [r for r in reader if any(cell.strip() for cell in r)]
    if not rows:
        return [], []
    header = [h.strip() for h in rows[0]]
    return header, rows[1:]


def _extract_bracket_key(col_name: str) -> str:
    m = re.search(r"\[([^\]]+)\]", col_name)
    return m.group(1).strip() if m else col_name.strip()


def parse_isa_sample_table(tsv_text: str) -> dict[str, dict[str, object]]:
    """Parse an ISA-Tab `s_*.txt` sample table into a mapping Sample Name -> biological metadata."""
    header, data_rows = _parse_tsv_rows(tsv_text)
    if not header:
        return {}

    sample_col = next((i for i, h in enumerate(header) if h.lower() == "sample name"), None)
    if sample_col is None:
        return {}

    # Map characteristic / factor column indices and optional trailing Term Accession Number column.
    char_cols: list[tuple[int, str, int | None]] = []
    factor_cols: list[tuple[int, str]] = []
    for i, h in enumerate(header):
        h_low = h.lower()
        if h_low.startswith("characteristics["):
            acc_col = None
            if i + 2 < len(header) and header[i + 2].lower() == "term accession number":
                acc_col = i + 2
            elif i + 1 < len(header) and header[i + 1].lower() == "term accession number":
                acc_col = i + 1
            char_cols.append((i, _extract_bracket_key(h).lower(), acc_col))
        elif h_low.startswith("factor value["):
            factor_cols.append((i, _extract_bracket_key(h)))

    samples: dict[str, dict[str, object]] = {}
    for row in data_rows:
        if sample_col >= len(row):
            continue
        sname = row[sample_col].strip()
        if not sname:
            continue

        info: dict[str, object] = {
            "ncbi_taxon": None,
            "uberon_tissue": None,
            "doid_disease": None,
            "biological_sex": None,
            "life_stage": None,
            "phenotype_label": None,
            "factors": {},
            "sample_type_text": "",
        }
        factors: dict[str, str] = {}
        type_hints: list[str] = [sname]

        for col_i, key, acc_i in char_cols:
            val = row[col_i].strip() if col_i < len(row) else ""
            if not val:
                continue
            acc_val = row[acc_i].strip() if (acc_i is not None and acc_i < len(row)) else ""
            # Prefer canonical term value (or keep ontology accession when informative).
            clean_val = val
            if "organism part" in key or "tissue" in key or "biofluid" in key or "body" in key:
                info["uberon_tissue"] = clean_val
            elif key in ("organism", "species", "taxon"):
                info["ncbi_taxon"] = clean_val
            elif any(k in key for k in ("disease", "diagnosis", "condition", "clinical", "cancer", "phenotype")):
                info["doid_disease"] = clean_val
                if not info["phenotype_label"]:
                    info["phenotype_label"] = clean_val
            elif key in ("sex", "gender", "biological sex"):
                info["biological_sex"] = clean_val
            elif any(k in key for k in ("age", "life stage", "developmental stage")):
                info["life_stage"] = clean_val
            elif any(k in key for k in ("sample type", "variant", "type", "group")):
                type_hints.append(clean_val)
            if acc_val and key not in factors:
                factors[f"char:{key}:acc"] = acc_val

        for col_i, key in factor_cols:
            val = row[col_i].strip() if col_i < len(row) else ""
            if not val:
                continue
            factors[key] = val
            type_hints.append(val)
            key_low = key.lower()
            if any(k in key_low for k in ("disease", "group", "condition", "treatment", "status", "phenotype", "class")):
                if not info["phenotype_label"]:
                    info["phenotype_label"] = val
            elif key_low in ("sex", "gender") and not info["biological_sex"]:
                info["biological_sex"] = val
            elif "age" in key_low and not info["life_stage"]:
                info["life_stage"] = val

        info["factors"] = factors
        info["sample_type_text"] = " ".join(type_hints)
        samples[sname] = info
    return samples


def parse_isa_assay_table(
    study_id: str,
    assay_filename: str,
    tsv_text: str,
    sample_map: dict[str, dict[str, object]],
    mzml_url_index: dict[str, str],
) -> list[RunMetadata]:
    """Parse one ISA-Tab `a_*.txt` LC-MS assay table into harmonized RunMetadata records.

    Automatically skips non-LC-MS assays (NMR, GC-MS, triple-quad) and splits mixed-polarity
    assays into clean single-polarity `assay_id` partitions.
    """
    if _SKIP_ASSAY_RE.search(assay_filename):
        return []

    header, data_rows = _parse_tsv_rows(tsv_text)
    if not header:
        return []

    sample_col = next((i for i, h in enumerate(header) if h.lower() == "sample name"), None)
    file_cols = [
        i
        for i, h in enumerate(header)
        if any(k in h.lower() for k in ("derived spectral data file", "raw spectral data file", "metabolite assignment"))
        and "assignment" not in h.lower()
    ]
    if not file_cols:
        return []

    pol_cols = [i for i, h in enumerate(header) if "polarity" in h.lower() or "ion mode" in h.lower()]
    col_cols = [i for i, h in enumerate(header) if "column" in h.lower() or "chromatography" in h.lower()]
    inst_cols = [
        i
        for i, h in enumerate(header)
        if "instrument" in h.lower() or "mass analyzer" in h.lower() or "spectrometer" in h.lower()
    ]
    batch_cols = [i for i, h in enumerate(header) if "batch" in h.lower()]

    assay_stem = Path(assay_filename).stem
    # Clean assay stem into compact slug (strip leading a_MTBLSxxx_)
    slug = re.sub(rf"^a_{re.escape(study_id)}_?", "", assay_stem, flags=re.IGNORECASE).strip("_")
    slug = re.sub(r"[^A-Za-z0-9_\-]+", "_", slug)[:48] or "assay1"
    assay_pol_hint = infer_polarity(assay_filename)
    assay_chrom_hint = infer_chromatography(assay_filename)

    runs: list[RunMetadata] = []
    seen_files: set[str] = set()

    for row_idx, row in enumerate(data_rows):
        # Find the .mzML / .mzML.gz file referenced by this row (checking derived first, then raw).
        fname: str | None = None
        dl_url: str | None = None
        for fc in file_cols:
            if fc >= len(row):
                continue
            raw_cell = row[fc].strip()
            if not raw_cell:
                continue
            bname = Path(raw_cell).name
            if bname.lower().endswith((".mzml", ".mzml.gz")):
                fname = bname
                dl_url = mzml_url_index.get(bname) or mzml_url_index.get(bname.lower())
                break
            # Some assays list the vendor .raw name while FILES/ holds the converted .mzML with same stem.
            stem_mzml = Path(bname).stem + ".mzML"
            if stem_mzml.lower() in mzml_url_index:
                fname = Path(mzml_url_index[stem_mzml.lower()]).name
                dl_url = mzml_url_index[stem_mzml.lower()]
                break
            stem_gz = Path(bname).stem + ".mzML.gz"
            if stem_gz.lower() in mzml_url_index:
                fname = Path(mzml_url_index[stem_gz.lower()]).name
                dl_url = mzml_url_index[stem_gz.lower()]
                break

        if not fname or fname.lower() in seen_files:
            continue
        seen_files.add(fname.lower())

        inst_text = " ".join(row[i].strip() for i in inst_cols if i < len(row) and row[i].strip())
        if _TRIPLE_QUAD_RE.search(inst_text):
            continue
        analyzer = infer_mass_analyzer(inst_text) if inst_text else "unknown"

        pol_text = " ".join(row[i].strip() for i in pol_cols if i < len(row) and row[i].strip())
        polarity = infer_polarity(pol_text) if pol_text else "unknown"
        if polarity == "unknown":
            polarity = infer_polarity(fname)
        if polarity == "unknown":
            polarity = assay_pol_hint

        chrom_text = " ".join(row[i].strip() for i in col_cols if i < len(row) and row[i].strip())
        chromatography = infer_chromatography(chrom_text) if chrom_text else "unknown"
        if chromatography == "unknown":
            chromatography = assay_chrom_hint

        sname = row[sample_col].strip() if (sample_col is not None and sample_col < len(row)) else ""
        s_info = sample_map.get(sname, {})
        batch_val = next((row[i].strip() for i in batch_cols if i < len(row) and row[i].strip()), None)

        # Infer injection role from BOTH filename AND ISA-Tab Sample Name / Factor Value hints.
        role, dil = infer_injection_role(fname)
        if role == InjectionRole.BIOLOGICAL and s_info:
            hint_role, hint_dil = infer_injection_role(str(s_info.get("sample_type_text", "")))
            if hint_role != InjectionRole.BIOLOGICAL:
                role = hint_role
                if dil is None:
                    dil = hint_dil

        # Ensure mixed-polarity assay tables never mix POS and NEG runs in the same assay_id!
        pol_suffix = f"_{polarity[:3]}" if polarity in ("positive", "negative") and polarity[:3] not in slug.lower() else ""
        assay_id = f"{slug}{pol_suffix}"

        run_stem = fname
        for suf in (".gz", ".mzml", ".mzML"):
            if run_stem.endswith(suf):
                run_stem = run_stem[: -len(suf)]

        factors = dict(s_info.get("factors", {})) if isinstance(s_info.get("factors"), dict) else {}
        runs.append(
            RunMetadata(
                run_id=run_stem,
                study_id=study_id,
                assay_id=assay_id,
                repository="metabolights",
                filename=fname,
                download_url=dl_url,
                biospecimen_id=sname or None,
                batch_id=batch_val,
                role=role,
                dilution_factor=dil,
                injection_order=row_idx,
                modality=ModalityTag(
                    instrument_model=inst_text[:120] if inst_text else "unknown",
                    mass_analyzer=analyzer,
                    polarity=polarity,
                    chromatography=chromatography,
                ),
                ncbi_taxon=s_info.get("ncbi_taxon") if isinstance(s_info.get("ncbi_taxon"), str) else None,
                uberon_tissue=s_info.get("uberon_tissue") if isinstance(s_info.get("uberon_tissue"), str) else None,
                doid_disease=s_info.get("doid_disease") if isinstance(s_info.get("doid_disease"), str) else None,
                biological_sex=s_info.get("biological_sex") if isinstance(s_info.get("biological_sex"), str) else None,
                life_stage=s_info.get("life_stage") if isinstance(s_info.get("life_stage"), str) else None,
                phenotype_label=s_info.get("phenotype_label") if isinstance(s_info.get("phenotype_label"), str) else None,
                factors=factors,
            )
        )

    return runs


def harvest_metabolights_study(
    study_id: str,
    *,
    probe_file_size: bool = True,
) -> StudyCatalog:
    """Harvest complete ISA-Tab metadata + verified mzML URLs for one public MetaboLights study."""
    study_url = f"{MTBLS_FTP_BASE}/{study_id}/"
    root_hrefs = _list_directory_hrefs(study_url)
    if not root_hrefs:
        return StudyCatalog(study_id=study_id, repository="metabolights", runs=[])

    # Parse optional study title from i_Investigation.txt
    title: str | None = None
    inv_files = [h for h in root_hrefs if h.startswith("i_") and h.endswith(".txt")]
    if inv_files:
        inv_txt = _http_get_text(study_url + inv_files[0])
        if inv_txt:
            for ln in inv_txt.splitlines():
                if ln.startswith("Study Title"):
                    parts = ln.split("\t", 1)
                    if len(parts) == 2:
                        title = parts[1].strip().strip('"')
                    break

    # Parse s_*.txt sample metadata
    sample_map: dict[str, dict[str, object]] = {}
    s_files = [h for h in root_hrefs if h.startswith("s_") and h.endswith(".txt")]
    for sf in s_files:
        s_txt = _http_get_text(study_url + sf)
        if s_txt:
            sample_map.update(parse_isa_sample_table(s_txt))

    # Build verified .mzML URL index
    mzml_index = _discover_study_mzml_index(study_url, max_depth=2)
    if not mzml_index:
        return StudyCatalog(study_id=study_id, repository="metabolights", title=title, runs=[])

    # Parse all LC-MS a_*.txt assay tables
    a_files = [h for h in root_hrefs if h.startswith("a_") and h.endswith(".txt")]
    all_runs: list[RunMetadata] = []
    for af in a_files:
        a_txt = _http_get_text(study_url + af)
        if not a_txt:
            continue
        all_runs.extend(parse_isa_assay_table(study_id, af, a_txt, sample_map, mzml_index))

    # Fallback: if ISA-Tab didn't reference .mzML filenames directly, index discovered mzMLs cleanly.
    if not all_runs:
        unique_files = sorted({(Path(u).name, u) for u in mzml_index.values()})
        for idx, (fname, url) in enumerate(unique_files):
            role, dil = infer_injection_role(fname)
            pol = infer_polarity(fname)
            assay_id = f"auto_{pol[:3]}" if pol != "unknown" else "auto"
            run_stem = fname.removesuffix(".gz").removesuffix(".mzML").removesuffix(".mzml")
            all_runs.append(
                RunMetadata(
                    run_id=run_stem,
                    study_id=study_id,
                    assay_id=assay_id,
                    repository="metabolights",
                    filename=fname,
                    download_url=url,
                    role=role,
                    dilution_factor=dil,
                    injection_order=idx,
                    modality=ModalityTag(polarity=pol),
                )
            )

    # Probe one representative file size per assay via HTTP HEAD so workers can prioritize centroided studies.
    if probe_file_size and all_runs:
        assay_size_cache: dict[str, float | None] = {}
        for r in all_runs:
            if r.assay_id not in assay_size_cache and r.download_url:
                assay_size_cache[r.assay_id] = _http_head_size_mb(r.download_url)
            r.file_size_mb = assay_size_cache.get(r.assay_id)

    return StudyCatalog(study_id=study_id, repository="metabolights", title=title, runs=all_runs)


def list_public_metabolights_studies(limit: int | None = None) -> list[str]:
    """Fetch the list of all public MetaboLights study accessions from the EBI REST API."""
    body = _http_get_text(MTBLS_REST_STUDIES, retries=3, timeout=30)
    if not body:
        return []
    try:
        payload = json.loads(body)
        studies = payload.get("content", []) if isinstance(payload, dict) else payload
        ids = [str(s) for s in studies if str(s).startswith("MTBLS")]
        return ids[:limit] if limit is not None else ids
    except Exception:
        return []
