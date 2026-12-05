"""MetaboLights ISA-Tab metadata harvester, multi-method twin linker, and assay splitter."""

from __future__ import annotations

import csv
import html.parser
import http.client
import io
import json
import os
import re
import socket
import ssl
import threading
import time
import urllib.error
import urllib.parse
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
_VENDOR_DIR_SUFFIXES = (
    ".raw/",
    ".d/",
    ".wiff/",
    ".wiff2/",
    ".baf/",
    ".yep/",
    ".fid/",
    ".ser/",
    ".lcd/",
    ".qgd/",
    ".cdf/",
    ".mzxml/",
    ".zip/",
    ".tar/",
)


class _HrefParser(html.parser.HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.hrefs: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "a":
            for k, v in attrs:
                if k == "href" and v:
                    self.hrefs.append(v)


_TLS_LOCAL = threading.local()
_SSL_CTX = ssl.create_default_context()


class _IPv4HTTPSConnection(http.client.HTTPSConnection):
    """HTTPSConnection preferring IPv4 (avoids stalled IPv6 routes in cloud VPCs) with full TLS SNI."""

    def connect(self) -> None:
        infos = socket.getaddrinfo(self.host, self.port, socket.AF_INET, socket.SOCK_STREAM)
        if not infos:
            super().connect()
            return
        last_err: OSError | None = None
        sock: socket.socket | None = None
        for af, socktype, proto, _, sa in infos:
            s = socket.socket(af, socktype, proto)
            try:
                if self.timeout is not None:
                    s.settimeout(self.timeout)
                s.connect(sa)
                sock = s
                break
            except OSError as exc:
                last_err = exc
                s.close()
        if sock is None:
            if last_err is not None:
                raise last_err
            super().connect()
            return
        self.sock = self._context.wrap_socket(sock, server_hostname=self.host)


def _get_keepalive_conn(host: str, port: int, timeout: int) -> _IPv4HTTPSConnection:
    conns: dict[tuple[str, int], _IPv4HTTPSConnection] = getattr(_TLS_LOCAL, "conns", None)
    if conns is None:
        conns = {}
        _TLS_LOCAL.conns = conns
    key = (host, port)
    conn = conns.get(key)
    if conn is None:
        conn = _IPv4HTTPSConnection(host, port, timeout=timeout, context=_SSL_CTX)
        conns[key] = conn
    else:
        conn.timeout = timeout
        if conn.sock is not None:
            conn.sock.settimeout(timeout)
    return conn


def _drop_keepalive_conn(host: str, port: int) -> None:
    conns: dict[tuple[str, int], _IPv4HTTPSConnection] | None = getattr(_TLS_LOCAL, "conns", None)
    if conns is None:
        return
    conn = conns.pop((host, port), None)
    if conn is not None:
        try:
            conn.close()
        except Exception:
            pass


def _http_request(
    url: str,
    *,
    method: str = "GET",
    retries: int = 3,
    timeout: int = 20,
    user_agent: str | None = None,
) -> tuple[int, dict[str, str], bytes] | None:
    """Perform an IPv4 Keep-Alive HTTPS request (falling back to urllib if proxy/non-HTTPS)."""
    ua = user_agent or _USER_AGENT
    use_proxy = bool(os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy"))
    parsed = urllib.parse.urlsplit(url)
    if use_proxy or parsed.scheme != "https":
        for attempt in range(retries):
            try:
                req = urllib.request.Request(url, method=method, headers={"User-Agent": ua, "Accept": "*/*"})
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    headers = {k.lower(): v for k, v in resp.headers.items()}
                    body = b"" if method == "HEAD" else resp.read()
                    return int(resp.status), headers, body
            except urllib.error.HTTPError as exc:
                if exc.code in (400, 401, 403, 404, 406, 410):
                    return None
                if attempt + 1 < retries:
                    time.sleep(1.5 * (2**attempt))
            except Exception:
                if attempt + 1 < retries:
                    time.sleep(1.5 * (2**attempt))
        return None

    host = parsed.hostname or ""
    port = parsed.port or 443
    path = parsed.path or "/"
    if parsed.query:
        path = f"{path}?{parsed.query}"

    for attempt in range(retries):
        try:
            conn = _get_keepalive_conn(host, port, timeout)
            conn.request(
                method,
                path,
                headers={
                    "Host": host,
                    "User-Agent": ua,
                    "Connection": "keep-alive",
                    "Accept": "*/*",
                },
            )
            resp = conn.getresponse()
            body = resp.read()
            status = int(resp.status)
            headers = {k.lower(): v for k, v in resp.getheaders()}
            if headers.get("connection", "").lower() == "close":
                _drop_keepalive_conn(host, port)
            if status in (301, 302, 303, 307, 308) and headers.get("location"):
                loc = urllib.parse.urljoin(url, headers["location"])
                return _http_request(loc, method=method, retries=max(1, retries - 1), timeout=timeout, user_agent=ua)
            if status in (400, 401, 403, 404, 406, 410):
                return None
            if status == 429 or status >= 500:
                _drop_keepalive_conn(host, port)
                if attempt + 1 < retries:
                    time.sleep(1.5 * (2**attempt))
                continue
            return status, headers, body
        except Exception:
            _drop_keepalive_conn(host, port)
            if attempt + 1 < retries:
                time.sleep(1.0 * (2**attempt))
    return None


def _http_get_text(url: str, *, retries: int = 3, timeout: int = 20, user_agent: str | None = None) -> str | None:
    res = _http_request(url, method="GET", retries=retries, timeout=timeout, user_agent=user_agent)
    if res is None:
        return None
    _, _, body = res
    return body.decode("utf-8", errors="ignore")


def _http_head_size_mb(url: str, *, user_agent: str | None = None) -> float | None:
    res = _http_request(url, method="HEAD", retries=2, timeout=10, user_agent=user_agent)
    if res is None:
        return None
    _, headers, _ = res
    cl = headers.get("content-length")
    return round(int(cl) / (1024 * 1024), 2) if cl and cl.isdigit() else None


def _list_directory_hrefs(url: str) -> list[str]:
    body = _http_get_text(url)
    if not body:
        return []
    parser = _HrefParser()
    parser.feed(body)
    return [h for h in parser.hrefs if not h.startswith(("?", "/")) and h not in ("../", "./")]


def _is_candidate_mzml_subdir(href: str) -> bool:
    """Return True only for organizing subfolders (never vendor .raw/.d sample folders)."""
    if not href.endswith("/"):
        return False
    low = href.lower()
    if low.endswith(_VENDOR_DIR_SUFFIXES):
        return False
    stem = low.rstrip("/")
    # Exact/organizing subfolder names commonly used by MetaboLights studies.
    return any(
        k in stem
        for k in ("files", "derived", "mzml", "pos", "neg", "hilic", "rp", "lc-ms", "lcms", "ms_data", "spectra")
    )


def _discover_study_mzml_index(
    study_url: str,
    *,
    root_hrefs: list[str] | None = None,
    max_depth: int = 2,
    max_subdirs_per_dir: int = 12,
    max_total_dirs: int = 16,
) -> dict[str, str]:
    """Build a filename (basename, lowercase & exact) -> download URL index for a MetaboLights study."""
    index: dict[str, str] = {}
    dirs_visited = 0

    def _walk(url: str, depth: int, preloaded_hrefs: list[str] | None = None) -> None:
        nonlocal dirs_visited
        if dirs_visited >= max_total_dirs:
            return
        hrefs = preloaded_hrefs if preloaded_hrefs is not None else _list_directory_hrefs(url)
        dirs_visited += 1
        subdirs: list[str] = []
        for h in hrefs:
            low = h.lower()
            full = url.rstrip("/") + "/" + h
            if low.endswith((".mzml", ".mzml.gz", ".mzxml", ".mzxml.gz")):
                bname = Path(h).name
                index[bname] = full
                index[bname.lower()] = full
            elif depth < max_depth and _is_candidate_mzml_subdir(h):
                subdirs.append(full)
        # If a directory contains dozens of subfolders (e.g. per-sample vendor folders), skip descending into them.
        if len(subdirs) > max_subdirs_per_dir:
            return
        for sd in subdirs:
            if dirs_visited >= max_total_dirs:
                break
            _walk(sd, depth + 1)

    _walk(study_url, 0, preloaded_hrefs=root_hrefs)
    return index


def _parse_tsv_rows(tsv_text: str) -> tuple[list[str], list[list[str]]]:
    """Parse an ISA-Tab TSV preserving duplicate column headers by positional index."""
    reader = csv.reader(io.StringIO(tsv_text), delimiter="\t")
    rows = [r for r in reader if any(cell.strip() for cell in r)]
    if not rows:
        return [], []
    header = [h.strip() for h in rows[0]]
    return header, rows[1:]


_PLACEHOLDER_VALUES = {
    "",
    "-",
    "na",
    "n/a",
    "none",
    "null",
    "unknown",
    "missing",
    "missing value",
    "not applicable",
    "not collected",
    "not specified",
    "not available",
}
_TECH_FACTOR_KEYS = ("sample type", "role", "qc", "batch", "replicate", "injection", "plate", "run order", "file", "box")


def _clean_isa_val(val: str) -> str:
    s = val.strip()
    return "" if s.lower() in _PLACEHOLDER_VALUES else s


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
            val = _clean_isa_val(row[col_i]) if col_i < len(row) else ""
            if not val:
                continue
            acc_val = row[acc_i].strip() if (acc_i is not None and acc_i < len(row)) else ""
            # Prefer canonical term value (or keep ontology accession when informative).
            clean_val = val
            if "organism part" in key or "tissue" in key or "biofluid" in key or "body" in key:
                info["uberon_tissue"] = clean_val
            elif key in ("organism", "species", "taxon"):
                info["ncbi_taxon"] = clean_val
            elif any(k in key for k in ("disease", "diagnosis", "condition", "clinical", "cancer", "phenotype", "pathology")):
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

        fallback_factor_val: str | None = None
        for col_i, key in factor_cols:
            val = _clean_isa_val(row[col_i]) if col_i < len(row) else ""
            if not val:
                continue
            factors[key] = val
            key_low = key.lower()
            if any(k in key_low for k in ("sample type", "role", "qc")):
                type_hints.append(val)
            if any(
                k in key_low
                for k in (
                    "disease",
                    "diagnosis",
                    "group",
                    "condition",
                    "treatment",
                    "status",
                    "phenotype",
                    "class",
                    "cohort",
                    "diet",
                    "genotype",
                    "infection",
                    "drug",
                    "intervention",
                    "exposure",
                    "outcome",
                    "response",
                    "stage",
                    "pathology",
                )
            ):
                if not info["phenotype_label"]:
                    info["phenotype_label"] = val
            elif key_low in ("sex", "gender") and not info["biological_sex"]:
                info["biological_sex"] = val
            elif "age" in key_low and not info["life_stage"]:
                info["life_stage"] = val
            elif fallback_factor_val is None and not any(t in key_low for t in _TECH_FACTOR_KEYS):
                fallback_factor_val = val

        if not info["phenotype_label"] and fallback_factor_val:
            info["phenotype_label"] = fallback_factor_val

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
        # Find the .mzML / .mzXML file referenced by this row (checking derived first, then raw).
        fname: str | None = None
        dl_url: str | None = None
        for fc in file_cols:
            if fc >= len(row):
                continue
            raw_cell = row[fc].strip()
            if not raw_cell:
                continue
            bname = Path(raw_cell).name
            if bname.lower().endswith((".mzml", ".mzml.gz", ".mzxml", ".mzxml.gz")):
                fname = bname
                dl_url = mzml_url_index.get(bname) or mzml_url_index.get(bname.lower())
                break
            # Some assays list the vendor .raw name while FILES/ holds the converted .mzML/.mzXML with same stem.
            stem = Path(bname).stem
            for cand_ext in (".mzml", ".mzml.gz", ".mzxml", ".mzxml.gz"):
                key = (stem + cand_ext).lower()
                if key in mzml_url_index:
                    fname = Path(mzml_url_index[key]).name
                    dl_url = mzml_url_index[key]
                    break
            if fname:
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
        for suf in (".gz", ".mzml", ".mzML", ".mzxml", ".mzXML"):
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

    # Early-exit pure NMR / GC-MS / MALDI / ICP-MS studies before inspecting FILES/ or ISA-Tab tables.
    a_files = [h for h in root_hrefs if h.startswith("a_") and h.endswith(".txt")]
    lcms_a_files = [h for h in a_files if not _SKIP_ASSAY_RE.search(h)]
    if a_files and not lcms_a_files:
        return StudyCatalog(study_id=study_id, repository="metabolights", runs=[])

    # Build verified .mzML URL index reusing root_hrefs (skip studies with no .mzML files before downloading ISA-Tab).
    mzml_index = _discover_study_mzml_index(study_url, root_hrefs=root_hrefs, max_depth=2)
    if not mzml_index:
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

    # Parse all candidate LC-MS a_*.txt assay tables
    all_runs: list[RunMetadata] = []
    for af in lcms_a_files:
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
            run_stem = fname
            for suf in (".gz", ".mzML", ".mzml", ".mzXML", ".mzxml"):
                if run_stem.endswith(suf):
                    run_stem = run_stem[: -len(suf)]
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


def _mtbls_num_key(study_id: str) -> int:
    m = re.search(r"(\d+)$", study_id)
    return int(m.group(1)) if m else 0


def list_public_metabolights_studies(
    limit: int | None = None,
    *,
    order: str = "stratified",
) -> list[str]:
    """Fetch public MetaboLights study accessions from the EBI REST API.

    Args:
        limit: Optional maximum number of study IDs to return.
        order: Selection order when `limit` is set:
            - "stratified" (default): evenly strided across the full archive (spans legacy + modern Orbitrap/Q-TOF/timsTOF).
            - "newest": highest MTBLS numbers first.
            - "oldest": lowest MTBLS numbers first.
    """
    body = _http_get_text(MTBLS_REST_STUDIES, retries=3, timeout=30)
    if not body:
        return []
    try:
        payload = json.loads(body)
        studies = payload.get("content", []) if isinstance(payload, dict) else payload
        ids = sorted({str(s) for s in studies if str(s).startswith("MTBLS")}, key=_mtbls_num_key)
        if limit is None or limit >= len(ids):
            return list(reversed(ids)) if order == "newest" else ids
        if order == "oldest":
            return ids[:limit]
        if order == "newest":
            return list(reversed(ids))[:limit]
        # Stratified stride across the archive, skipping the oldest ~5% (mostly 2012 NMR/NetCDF).
        pool = ids[max(0, len(ids) // 20) :]
        if limit >= len(pool):
            return pool
        step = len(pool) / float(limit)
        return [pool[int(i * step)] for i in range(limit)]
    except Exception:
        return []
