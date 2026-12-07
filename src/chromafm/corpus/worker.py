"""Idempotent streaming study extraction worker: download -> Phase 1 -> S3 -> cleanup."""

from __future__ import annotations

import ftplib
import gc
import json
import multiprocessing as mp
import os
import random
import re
import shutil
import subprocess
import threading
import time
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from lxml import etree

from chromafm.corpus.metabolights import _SSL_CTX, _IPv4HTTPSConnection
from chromafm.corpus.schema import InjectionRole, RunMetadata, dataframe_to_runs

_USER_AGENT = "ChromaFM/0.1 (+https://github.com/akoumavich/chromafm)"
_MASSIVE_FTP_HOST = "massive-ftp.ucsd.edu"
_MASSIVE_FTP_LOCK = threading.Lock()
_MASSIVE_FTP_VOLUMES: list[str] | None = None
_MASSIVE_STUDY_DIR_CACHE: dict[str, str | None] = {}
_MASSIVE_PEAK_INDEX_CACHE: dict[str, dict[str, tuple[str, int | None]]] = {}
_MASSIVE_FTP_SEM = threading.Semaphore(4)
_MASSIVE_HTTP_SEM = threading.Semaphore(2)
_MASSIVE_VOL_RE = re.compile(r"^[vxzmb]\d{2}$", re.IGNORECASE)
_MS_EXT_PRIORITY = (".mzml", ".mzml.gz", ".mzxml", ".mzxml.gz")
_NON_DIR_EXTS = (
    ".mzml",
    ".mzxml",
    ".raw",
    ".wiff",
    ".mgf",
    ".msp",
    ".txt",
    ".tsv",
    ".csv",
    ".json",
    ".xml",
    ".zip",
    ".gz",
    ".tar",
    ".pdf",
    ".xlsx",
    ".png",
    ".jpg",
    ".d",
)


def _strip_ms_ext(filename: str) -> str:
    low = Path(filename).name.lower()
    for ext in (".mzml.gz", ".mzxml.gz", ".mzml", ".mzxml"):
        if low.endswith(ext):
            return low[: -len(ext)]
    return Path(low).stem


def _ms_ext_rank(filename: str) -> int:
    low = filename.lower()
    for idx, ext in enumerate(_MS_EXT_PRIORITY):
        if low.endswith(ext):
            return idx
    return 99


class _DownloadSizeExceeded(Exception):
    """Internal sentinel raised when a streamed download exceeds max_file_mb."""


class _ReuseFTP_TLS(ftplib.FTP_TLS):
    """Explicit FTPS client with TLS session reuse on passive data sockets (required by SFTPGo)."""

    def ntransfercmd(self, cmd: str, rest: int | None = None):  # type: ignore[override]
        conn, size = ftplib.FTP.ntransfercmd(self, cmd, rest)
        if self._prot_p:
            session = getattr(self.sock, "session", None)
            conn = self.context.wrap_socket(conn, server_hostname=self.host, session=session)
        return conn, size


def _open_massive_ftps(timeout: int = 60) -> _ReuseFTP_TLS:
    """Open an authenticated anonymous explicit-FTPS connection to `massive-ftp.ucsd.edu`."""
    ftp = _ReuseFTP_TLS(context=_SSL_CTX)
    ftp.connect(_MASSIVE_FTP_HOST, 21, timeout=timeout)
    ftp.login()
    ftp.prot_p()
    ftp.set_pasv(True)
    return ftp


def _parse_massive_file_spec(url: str) -> tuple[str, str] | None:
    """Extract `(study_id, rel_path)` from a MassIVE ProteoSAFe HTTPS download URL."""
    parsed = urllib.parse.urlsplit(url)
    host = (parsed.hostname or "").lower()
    if "massive.ucsd.edu" not in host:
        return None
    qs = urllib.parse.parse_qs(parsed.query)
    raw_file = (qs.get("file") or [""])[0]
    if not raw_file:
        return None
    unquoted = urllib.parse.unquote(raw_file).strip().lstrip("/")
    if unquoted.startswith("f."):
        unquoted = unquoted[2:]
    study_id, sep, rel_path = unquoted.partition("/")
    if not sep or not study_id.upper().startswith("MSV") or not rel_path:
        return None
    return study_id.upper(), rel_path


def _resolve_massive_ftp_study_dir(study_id: str) -> str | None:
    """Resolve and cache `/vXX/MSV0000XXXXX` on `massive-ftp.ucsd.edu` via explicit FTPS."""
    global _MASSIVE_FTP_VOLUMES
    sid = study_id.upper()
    with _MASSIVE_FTP_LOCK:
        if sid in _MASSIVE_STUDY_DIR_CACHE:
            return _MASSIVE_STUDY_DIR_CACHE[sid]

    found: str | None = None
    ftp: _ReuseFTP_TLS | None = None
    try:
        ftp = _open_massive_ftps(timeout=30)
        with _MASSIVE_FTP_LOCK:
            volumes = list(_MASSIVE_FTP_VOLUMES) if _MASSIVE_FTP_VOLUMES is not None else None
        if volumes is None:
            try:
                entries = [e.strip().lstrip("/") for e in ftp.nlst("/")]
                vols = sorted(
                    {e for e in entries if _MASSIVE_VOL_RE.match(e)},
                    key=lambda v: (0 if v.lower().startswith("v") else 1, v.lower()),
                )
            except Exception:
                vols = []
            if not vols:
                vols = [f"v{i:02d}" for i in range(1, 13)] + ["z01", "x01"]
            with _MASSIVE_FTP_LOCK:
                _MASSIVE_FTP_VOLUMES = vols
            volumes = vols

        for vol in volumes:
            candidate = f"/{vol}/{sid}"
            try:
                ftp.cwd(candidate)
                found = candidate
                break
            except ftplib.error_perm:
                continue
    except Exception:
        return None
    finally:
        if ftp is not None:
            try:
                ftp.quit()
            except Exception:
                try:
                    ftp.close()
                except Exception:
                    pass

    with _MASSIVE_FTP_LOCK:
        _MASSIVE_STUDY_DIR_CACHE[sid] = found
    return found


def _index_massive_ftp_peak_files(study_id: str) -> dict[str, tuple[str, int | None]]:
    """Index all public `.mzML`/`.mzXML` files under `/vXX/<study_id>/peak/` once per study."""
    sid = study_id.upper()
    with _MASSIVE_FTP_LOCK:
        if sid in _MASSIVE_PEAK_INDEX_CACHE:
            return _MASSIVE_PEAK_INDEX_CACHE[sid]

    base_dir = _resolve_massive_ftp_study_dir(sid)
    if not base_dir:
        with _MASSIVE_FTP_LOCK:
            _MASSIVE_PEAK_INDEX_CACHE[sid] = {}
        return {}

    index: dict[str, tuple[str, int | None]] = {}
    ftp: _ReuseFTP_TLS | None = None
    try:
        ftp = _open_massive_ftps(timeout=30)
        queue: list[tuple[str, int]] = [(f"{base_dir}/peak", 0), (f"{base_dir}/ccms_peak", 0)]
        visited = 0
        while queue and visited < 80:
            cur_dir, depth = queue.pop(0)
            visited += 1
            used_mlsd = False
            try:
                entries = list(ftp.mlsd(cur_dir))
                used_mlsd = True
                for name, facts in entries:
                    if name in (".", ".."):
                        continue
                    full_path = f"{cur_dir.rstrip('/')}/{name.lstrip('/')}"
                    ftype = str(facts.get("type", "")).lower()
                    if ftype == "dir":
                        if depth < 4:
                            queue.append((full_path, depth + 1))
                        continue
                    low = name.lower()
                    if low.endswith(_MS_EXT_PRIORITY):
                        sz_raw = facts.get("size")
                        sz = int(sz_raw) if sz_raw and str(sz_raw).isdigit() else None
                        stem_k = _strip_ms_ext(name)
                        prev = index.get(stem_k)
                        if prev is None or _ms_ext_rank(name) < _ms_ext_rank(prev[0]):
                            index[stem_k] = (full_path, sz)
            except Exception:
                used_mlsd = False

            if not used_mlsd:
                try:
                    raw_items = ftp.nlst(cur_dir)
                except Exception:
                    continue
                for item in raw_items:
                    norm = f"/{item.lstrip('/')}"
                    name = Path(norm).name
                    if name in (".", ".."):
                        continue
                    low = name.lower()
                    if low.endswith(_MS_EXT_PRIORITY):
                        stem_k = _strip_ms_ext(name)
                        prev = index.get(stem_k)
                        if prev is None or _ms_ext_rank(name) < _ms_ext_rank(prev[0]):
                            index[stem_k] = (norm, None)
                    elif depth < 4 and not low.endswith(_NON_DIR_EXTS):
                        queue.append((norm, depth + 1))
    except Exception:
        pass
    finally:
        if ftp is not None:
            try:
                ftp.quit()
            except Exception:
                try:
                    ftp.close()
                except Exception:
                    pass

    with _MASSIVE_FTP_LOCK:
        _MASSIVE_PEAK_INDEX_CACHE[sid] = index
    return index


def _download_via_massive_ftp(
    study_id: str,
    rel_path: str,
    out_f: Path,
    max_file_mb: float,
) -> tuple[str, Path | None]:
    """Stream one MassIVE file from `massive-ftp.ucsd.edu/vXX/MSV.../peak/` via explicit FTPS.

    Resolves both `.mzML` and `.mzXML` files by stem across `peak/` subdirectories so ReDU
    `ccms_peak/.../*.mzML` entries map cleanly to public FTPS files without HTTP 429 limits.
    Returns `("ok", path)`, `("too_large", None)`, or `("fallback", None)`.
    """
    peak_index = _index_massive_ftp_peak_files(study_id)
    stem_k = _strip_ms_ext(Path(rel_path).name)
    hit = peak_index.get(stem_k)
    if hit is None:
        return "fallback", None

    remote_path, known_size = hit
    max_bytes = int(max_file_mb * 1024 * 1024)
    target_out = out_f.parent / Path(remote_path).name
    if target_out.exists() and target_out.stat().st_size > 0:
        return "ok", target_out
    if known_size is not None and known_size > max_bytes:
        print(
            f"  [dl-ftps] skip {target_out.name}: {known_size / (1024 * 1024):.1f} MB > {max_file_mb:.0f} MB cap",
            flush=True,
        )
        return "too_large", None

    part = target_out.with_suffix(target_out.suffix + ".part")

    with _MASSIVE_FTP_SEM:
        for attempt in range(3):
            ftp: _ReuseFTP_TLS | None = None
            try:
                ftp = _open_massive_ftps(timeout=60)
                ftp.voidcmd("TYPE I")

                remote_size = known_size
                if remote_size is None:
                    try:
                        sz = ftp.size(remote_path)
                        if sz is not None:
                            remote_size = int(sz)
                    except ftplib.error_perm:
                        pass

                if remote_size is not None and remote_size > max_bytes:
                    print(
                        f"  [dl-ftps] skip {target_out.name}: {remote_size / (1024 * 1024):.1f} MB > {max_file_mb:.0f} MB cap",
                        flush=True,
                    )
                    return "too_large", None

                written = 0
                with open(part, "wb") as dst:
                    with ftp.transfercmd(f"RETR {remote_path}") as conn:
                        while True:
                            chunk = conn.recv(262144)
                            if not chunk:
                                break
                            written += len(chunk)
                            if written > max_bytes:
                                raise _DownloadSizeExceeded()
                            dst.write(chunk)
                try:
                    ftp.voidresp()
                except Exception:
                    # SFTPGo / FTPS servers may close TLS data channel without strict close_notify.
                    if remote_size is not None and written != remote_size:
                        raise

                if remote_size is not None and written != remote_size:
                    raise OSError(f"Incomplete FTPS transfer: {written} != {remote_size} bytes")

                part.replace(target_out)
                return "ok", target_out
            except _DownloadSizeExceeded:
                part.unlink(missing_ok=True)
                print(
                    f"  [dl-ftps] abort {target_out.name}: exceeded {max_file_mb:.0f} MB streaming cap",
                    flush=True,
                )
                return "too_large", None
            except Exception as exc:
                part.unlink(missing_ok=True)
                if attempt + 1 < 3:
                    time.sleep(1.5 * (2**attempt) + random.uniform(0.0, 1.0))
                else:
                    print(
                        f"  [dl-ftps] fallback {target_out.name}: {type(exc).__name__}: {exc}",
                        flush=True,
                    )
            finally:
                if ftp is not None:
                    try:
                        ftp.quit()
                    except Exception:
                        try:
                            ftp.close()
                        except Exception:
                            pass
    return "fallback", None


def _parse_s3_uri(uri: str) -> tuple[str, str]:
    if not uri.startswith("s3://"):
        raise ValueError(f"Invalid S3 URI: {uri}")
    body = uri[5:]
    bucket, _, key = body.partition("/")
    return bucket, key.rstrip("/")


def s3_object_exists(s3_uri: str) -> bool:
    """Return True if an S3 object exists (uses boto3 when available, else aws cli)."""
    bucket, key = _parse_s3_uri(s3_uri)
    try:
        import boto3  # type: ignore[import-not-found]
        from botocore.exceptions import ClientError  # type: ignore[import-not-found]

        try:
            boto3.client("s3").head_object(Bucket=bucket, Key=key)
            return True
        except ClientError:
            return False
    except ImportError:
        res = subprocess.run(
            ["aws", "s3api", "head-object", "--bucket", bucket, "--key", key],
            capture_output=True,
            text=True,
        )
        return res.returncode == 0


def s3_download_file(s3_uri: str, local_path: Path) -> Path:
    """Download a single S3 object to local_path."""
    local_path.parent.mkdir(parents=True, exist_ok=True)
    bucket, key = _parse_s3_uri(s3_uri)
    try:
        import boto3  # type: ignore[import-not-found]

        boto3.client("s3").download_file(bucket, key, str(local_path))
    except ImportError:
        subprocess.run(["aws", "s3", "cp", s3_uri, str(local_path)], check=True)
    return local_path


def s3_upload_file(local_path: Path, s3_uri: str) -> str:
    """Upload a single local file to S3."""
    bucket, key = _parse_s3_uri(s3_uri)
    try:
        import boto3  # type: ignore[import-not-found]

        boto3.client("s3").upload_file(str(local_path), bucket, key)
    except ImportError:
        subprocess.run(["aws", "s3", "cp", str(local_path), s3_uri], check=True)
    return s3_uri


def s3_upload_dir(local_dir: Path, s3_prefix: str) -> str:
    """Upload all files inside local_dir to an S3 prefix."""
    prefix = s3_prefix.rstrip("/")
    try:
        import boto3  # type: ignore[import-not-found]

        bucket, base_key = _parse_s3_uri(prefix)
        client = boto3.client("s3")
        for fpath in sorted(local_dir.rglob("*")):
            if not fpath.is_file():
                continue
            rel = fpath.relative_to(local_dir).as_posix()
            key = f"{base_key}/{rel}" if base_key else rel
            client.upload_file(str(fpath), bucket, key)
    except ImportError:
        subprocess.run(["aws", "s3", "sync", str(local_dir), prefix], check=True)
    return prefix


def list_corpus_summaries(corpus_location: str) -> list[dict[str, object]]:
    """Load every `<unit_id>/summary.json` from an s3:// corpus prefix or local directory."""
    summaries: list[dict[str, object]] = []
    if corpus_location.startswith("s3://"):
        import boto3  # type: ignore[import-not-found]

        bucket, base_key = _parse_s3_uri(corpus_location)
        prefix = f"{base_key}/" if base_key else ""
        client = boto3.client("s3")
        paginator = client.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
            for obj in page.get("Contents", []):
                key = str(obj["Key"])
                if not key.endswith("/summary.json") or "/_logs/" in key:
                    continue
                body = client.get_object(Bucket=bucket, Key=key)["Body"].read().decode("utf-8", errors="ignore")
                try:
                    rec = json.loads(body)
                    if isinstance(rec, dict):
                        rec.setdefault("unit_id", key.rsplit("/", 2)[-2])
                        summaries.append(rec)
                except Exception:
                    continue
        return sorted(summaries, key=lambda r: str(r.get("unit_id", "")))

    root = Path(corpus_location)
    if not root.exists():
        return []
    for p in sorted(root.glob("*/summary.json")):
        try:
            rec = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(rec, dict):
                rec.setdefault("unit_id", p.parent.name)
                summaries.append(rec)
        except Exception:
            continue
    return summaries


def _quick_probe_mzml(mzml_path: Path) -> tuple[bool, bool]:
    """Inspect the first 25 spectra of a local mzML/mzXML to detect (is_profile, has_ms1_spectra)."""
    import gzip

    opener = gzip.open if mzml_path.suffix.lower() == ".gz" else open
    is_mzxml = mzml_path.name.lower().endswith((".mzxml", ".mzxml.gz"))
    is_profile = False
    saw_mode = False
    has_ms1 = False
    seen = 0
    try:
        with opener(mzml_path, "rb") as fh:
            for _, elem in etree.iterparse(fh, events=("end",)):
                if is_mzxml:
                    if elem.tag.endswith("}scan") or elem.tag == "scan":
                        ms_level = elem.attrib.get("msLevel", "1")
                        if ms_level == "1":
                            has_ms1 = True
                        if not saw_mode and "centroided" in elem.attrib:
                            is_profile = elem.attrib.get("centroided", "").strip().lower() in ("0", "false")
                            saw_mode = True
                        elem.clear()
                        seen += 1
                        if has_ms1 and saw_mode:
                            break
                        if seen >= 25:
                            break
                elif elem.tag.endswith("}spectrum") or elem.tag == "spectrum":
                    ms_level = None
                    for child in elem:
                        if child.tag.endswith("}cvParam") or child.tag == "cvParam":
                            acc = child.attrib.get("accession")
                            if acc == "MS:1000511":
                                ms_level = child.attrib.get("value")
                            elif acc == "MS:1000579":
                                ms_level = "1"
                            elif not saw_mode and acc == "MS:1000128":
                                is_profile = True
                                saw_mode = True
                            elif not saw_mode and acc == "MS:1000127":
                                is_profile = False
                                saw_mode = True
                    if ms_level == "1":
                        has_ms1 = True
                    elem.clear()
                    seen += 1
                    if has_ms1 and saw_mode:
                        break
                    if seen >= 25:
                        break
    except Exception:
        return False, False
    return is_profile, has_ms1


def _download_run_file(
    run_meta: RunMetadata,
    dest_dir: Path,
    max_file_mb: float,
) -> Path | None:
    """Download one mzML file with MassIVE FTP acceleration, 429 backoff, and streaming byte cap."""
    url = run_meta.download_url
    if not url:
        return None
    out_f = dest_dir / run_meta.filename
    if out_f.exists() and out_f.stat().st_size > 0:
        return out_f

    if url.startswith("s3://"):
        return s3_download_file(url, out_f)

    # Prefer official anonymous bulk FTP (`massive-ftp.ucsd.edu`) for MassIVE studies to avoid
    # ProteoSAFe web-servlet HTTP 429 rate-limiting and to check file sizes before streaming.
    massive_spec = _parse_massive_file_spec(url)
    if massive_spec is not None:
        m_study, m_rel = massive_spec
        ftp_status, ftp_path = _download_via_massive_ftp(m_study, m_rel, out_f, max_file_mb)
        if ftp_status == "ok":
            return ftp_path
        if ftp_status == "too_large":
            return None

    max_bytes = int(max_file_mb * 1024 * 1024)
    part = out_f.with_suffix(out_f.suffix + ".part")
    use_proxy = bool(os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy"))
    parsed = urllib.parse.urlsplit(url)
    use_ipv4_https = parsed.scheme == "https" and not use_proxy
    is_massive_http = "massive.ucsd.edu" in (parsed.hostname or "").lower()

    for attempt in range(5):
        conn: _IPv4HTTPSConnection | None = None
        retry_after_sec: float | None = None
        if is_massive_http:
            _MASSIVE_HTTP_SEM.acquire()
        try:
            if use_ipv4_https:
                host = parsed.hostname or ""
                port = parsed.port or 443
                path = parsed.path or "/"
                if parsed.query:
                    path = f"{path}?{parsed.query}"
                conn = _IPv4HTTPSConnection(host, port, timeout=60, context=_SSL_CTX)
                conn.request("GET", path, headers={"Host": host, "User-Agent": _USER_AGENT, "Accept": "*/*"})
                resp = conn.getresponse()
                if resp.status in (301, 302, 303, 307, 308) and resp.getheader("Location"):
                    loc = urllib.parse.urljoin(url, resp.getheader("Location") or "")
                    conn.close()
                    conn = None
                    parsed = urllib.parse.urlsplit(loc)
                    url = loc
                    use_ipv4_https = parsed.scheme == "https" and not use_proxy
                    continue
                if resp.status in (400, 401, 403, 404, 410):
                    return None
                if resp.status in (429, 503):
                    ra = resp.getheader("Retry-After")
                    if ra and ra.strip().isdigit():
                        retry_after_sec = float(min(max(int(ra.strip()), 5), 90))
                    else:
                        retry_after_sec = min(60.0, 5.0 * (2**attempt) + random.uniform(1.0, 5.0))
                    print(
                        f"  [dl] HTTP {resp.status} on {host} for {run_meta.filename}; backing off {retry_after_sec:.1f}s",
                        flush=True,
                    )
                    raise OSError(f"HTTP {resp.status}")
                if resp.status >= 400:
                    raise OSError(f"HTTP {resp.status}")
                cl = resp.getheader("Content-Length")
                reader = resp
            else:
                req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
                reader = urllib.request.urlopen(req, timeout=90)
                cl = reader.headers.get("Content-Length")

            try:
                if cl and int(cl) > max_bytes:
                    print(
                        f"  [dl] skip {run_meta.filename}: {int(cl) / (1024 * 1024):.1f} MB > {max_file_mb:.0f} MB cap",
                        flush=True,
                    )
                    return None
                written = 0
                with open(part, "wb") as dst:
                    while True:
                        chunk = reader.read(1024 * 1024)
                        if not chunk:
                            break
                        written += len(chunk)
                        if written > max_bytes:
                            print(
                                f"  [dl] abort {run_meta.filename}: exceeded {max_file_mb:.0f} MB streaming cap",
                                flush=True,
                            )
                            dst.close()
                            part.unlink(missing_ok=True)
                            return None
                        dst.write(chunk)
            finally:
                reader.close()
                if conn is not None:
                    conn.close()
            part.replace(out_f)
            return out_f
        except Exception:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
            part.unlink(missing_ok=True)
            if attempt + 1 < 5:
                sleep_s = retry_after_sec if retry_after_sec is not None else (2.0 * (2**attempt))
                time.sleep(sleep_s)
        finally:
            if is_massive_http:
                _MASSIVE_HTTP_SEM.release()
    return None


def _select_capped_runs(runs_meta: list[RunMetadata], max_runs: int) -> list[RunMetadata]:
    """When capping a large study for pilot runs, retain QCs + dilutions + blanks + biologicals."""
    if len(runs_meta) <= max_runs:
        return list(runs_meta)
    dils = [r for r in runs_meta if r.role == InjectionRole.DILUTION_QC]
    qcs = [r for r in runs_meta if r.role == InjectionRole.POOLED_QC]
    blks = [r for r in runs_meta if r.role == InjectionRole.BLANK]
    bios = [r for r in runs_meta if r.role not in (InjectionRole.DILUTION_QC, InjectionRole.POOLED_QC, InjectionRole.BLANK)]

    chosen: list[RunMetadata] = []
    chosen.extend(dils[: min(len(dils), max_runs // 4)])
    rem = max_runs - len(chosen)
    if rem > 0 and qcs:
        take = min(len(qcs), max(4, rem // 3))
        chosen.extend(qcs[:take])
    rem = max_runs - len(chosen)
    if rem > 0 and blks:
        chosen.extend(blks[: min(2, rem)])
    rem = max_runs - len(chosen)
    if rem > 0 and bios:
        chosen.extend(bios[:rem])
    return chosen[:max_runs]


def process_study_assay(
    runs_meta: list[RunMetadata],
    *,
    work_dir: Path | str = "/tmp/chromafm_corpus_work",
    s3_corpus_prefix: str | None = None,
    local_corpus_dir: Path | str | None = None,
    max_runs: int | None = None,
    min_runs: int = 3,
    max_file_mb: float = 150.0,
    allow_profile: bool = True,
    workers: int = 4,
    download_workers: int = 3,
    min_dqs: float = 0.40,
    skip_existing: bool = True,
    keep_raw: bool = False,
) -> dict[str, object]:
    """Stream one (study_id, assay_id) cohort: download -> Phase 1 -> S3/local export -> cleanup."""
    if not runs_meta:
        return {"status": "empty"}

    study_id = runs_meta[0].study_id
    assay_id = runs_meta[0].assay_id
    repository = runs_meta[0].repository
    unit_id = f"{study_id}__{assay_id}"

    # 1. Idempotent resume check
    if skip_existing and s3_corpus_prefix:
        marker = f"{s3_corpus_prefix.rstrip('/')}/{unit_id}/summary.json"
        if s3_object_exists(marker):
            return {"unit_id": unit_id, "status": "skipped_exists", "s3_prefix": f"{s3_corpus_prefix.rstrip('/')}/{unit_id}"}
    if skip_existing and local_corpus_dir:
        local_marker = Path(local_corpus_dir) / unit_id / "summary.json"
        if local_marker.exists():
            return {"unit_id": unit_id, "status": "skipped_exists", "output_dir": str(local_marker.parent)}

    # 2. Pre-download file-size guard
    known_sizes = [r.file_size_mb for r in runs_meta if r.file_size_mb is not None]
    if known_sizes and float(pd.Series(known_sizes).median()) > max_file_mb:
        return {
            "unit_id": unit_id,
            "status": "skipped_too_large",
            "median_file_size_mb": float(pd.Series(known_sizes).median()),
        }

    selected = _select_capped_runs(runs_meta, max_runs) if max_runs is not None else list(runs_meta)
    if len(selected) < min_runs:
        return {"unit_id": unit_id, "status": "skipped_too_few_runs", "n_runs": len(selected)}

    wroot = Path(work_dir)
    raw_dir = wroot / "tmp_raw" / unit_id
    out_dir = Path(local_corpus_dir) / unit_id if local_corpus_dir else (wroot / "tmp_out" / unit_id)
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    try:
        first_url = (selected[0].download_url or "").lower()
        if first_url.endswith(".zip"):
            # Archive-bundled study (e.g. Metabolomics Workbench *_Rawfiles.zip): download once & unpack .mzMLs.
            zip_cap_mb = min(max_file_mb * max(1, len(selected)), 3000.0)
            zip_meta = RunMetadata(
                run_id=f"{study_id}_raw",
                study_id=study_id,
                assay_id=assay_id,
                repository=repository,
                filename=f"{study_id}_Rawfiles.zip",
                download_url=selected[0].download_url,
            )
            print(f"  [dl] fetching study archive {zip_meta.filename} (cap={zip_cap_mb:.0f} MB) ...", flush=True)
            zip_path = _download_run_file(zip_meta, raw_dir, max_file_mb=zip_cap_mb)
            if zip_path is None:
                return {"unit_id": unit_id, "status": "skipped_download_or_size_limit"}
            wanted = {r.filename.lower() for r in selected} | {f"{r.run_id.lower()}.mzml" for r in selected} | {f"{r.run_id.lower()}.mzxml" for r in selected}
            downloaded: list[Path] = []
            try:
                with zipfile.ZipFile(zip_path, "r") as zf:
                    mzml_members = [m for m in zf.namelist() if m.lower().endswith(_MS_EXT_PRIORITY) and not m.endswith("/")]
                    matched = [m for m in mzml_members if Path(m).name.lower() in wanted]
                    if len(matched) >= min_runs:
                        pool_members = matched
                    else:
                        # Filter by assay polarity when unpacking a multi-analysis MW ZIP archive.
                        pol = (selected[0].modality.polarity or "").lower()
                        if pol == "positive":
                            pol_m = [m for m in mzml_members if "pos" in m.lower() and "neg" not in m.lower()]
                        elif pol == "negative":
                            pol_m = [m for m in mzml_members if "neg" in m.lower() and "pos" not in m.lower()]
                        else:
                            pol_m = []
                        pool_members = pol_m if len(pol_m) >= min_runs else mzml_members
                    chosen_members = pool_members[: len(selected)]
                    for member in chosen_members:
                        out_f = raw_dir / Path(member).name
                        with zf.open(member) as src, open(out_f, "wb") as dst:
                            shutil.copyfileobj(src, dst)
                        downloaded.append(out_f)
            finally:
                zip_path.unlink(missing_ok=True)
            if len(downloaded) < min_runs:
                return {"unit_id": unit_id, "status": "skipped_no_mzml_in_zip", "n_downloaded": len(downloaded)}
            is_profile, has_ms1 = _quick_probe_mzml(downloaded[0])
            if not has_ms1:
                return {"unit_id": unit_id, "status": "skipped_no_ms1_spectra"}
            if is_profile and not allow_profile:
                return {"unit_id": unit_id, "status": "skipped_profile_mode"}
        else:
            # Probe first file to check MS1 presence, profile-mode policy & size before downloading whole cohort.
            print(f"  [dl] probing 1/{len(selected)}: {selected[0].filename} ...", flush=True)
            first_file = _download_run_file(selected[0], raw_dir, max_file_mb=max_file_mb)
            if first_file is None:
                return {"unit_id": unit_id, "status": "skipped_download_or_size_limit"}
            is_profile, has_ms1 = _quick_probe_mzml(first_file)
            probe_mb = first_file.stat().st_size / (1024 * 1024)
            print(
                f"  [dl] probe ok: {first_file.name} ({probe_mb:.1f} MB, {'profile' if is_profile else 'centroided'}, ms1={has_ms1})",
                flush=True,
            )
            if not has_ms1:
                return {"unit_id": unit_id, "status": "skipped_no_ms1_spectra", "probe_mb": round(probe_mb, 1)}
            if is_profile and not allow_profile:
                return {"unit_id": unit_id, "status": "skipped_profile_mode", "probe_mb": round(probe_mb, 1)}

            downloaded = [first_file]
            remaining = selected[1:]
            if remaining:
                with ThreadPoolExecutor(max_workers=max(1, download_workers)) as pool:
                    results = list(pool.map(lambda r: _download_run_file(r, raw_dir, max_file_mb), remaining))
                downloaded.extend(p for p in results if p is not None)

            if len(downloaded) < min_runs:
                return {"unit_id": unit_id, "status": "failed_incomplete_download", "n_downloaded": len(downloaded)}

        dl_sec = round(time.perf_counter() - t0, 2)
        tot_mb = sum(p.stat().st_size for p in downloaded) / (1024 * 1024)
        print(f"  [dl] ready: {len(downloaded)}/{len(selected)} files ({tot_mb:.1f} MB in {dl_sec:.1f}s)", flush=True)

        # Lazy import avoids circular extractor <-> corpus imports under multiprocessing spawn.
        from chromafm.extractor.pipeline import extract_directory

        # Build lookup map filename / run_id -> RunMetadata so Phase 1 enriches & exports runs_metadata.parquet.
        meta_lookup: dict[str, RunMetadata] = {}
        for rm in selected:
            meta_lookup[rm.filename] = rm
            meta_lookup[rm.run_id] = rm

        ext, paths = extract_directory(
            raw_dir,
            out_dir,
            study_id=study_id,
            assay_id=assay_id,
            repository=repository,
            catalog_metadata=meta_lookup,
            min_dqs=min_dqs,
            max_workers=workers,
            write_csv=s3_corpus_prefix is None,
            write_html=s3_corpus_prefix is None,
            patch_float16=s3_corpus_prefix is not None,
        )

        # Inject corpus provenance into summary.json
        summary_data = json.loads(paths["summary"].read_text(encoding="utf-8"))
        summary_data["unit_id"] = unit_id
        summary_data["assay_id"] = assay_id
        summary_data["repository"] = repository
        summary_data["was_profile"] = is_profile
        summary_data["timings_sec"]["download"] = dl_sec
        paths["summary"].write_text(json.dumps(summary_data, indent=2), encoding="utf-8")

        s3_dst = None
        if s3_corpus_prefix:
            s3_dst = s3_upload_dir(out_dir, f"{s3_corpus_prefix.rstrip('/')}/{unit_id}")

        return {
            "unit_id": unit_id,
            "status": "ok",
            "n_runs": len(ext.result.sample_ids),
            "n_features": len(ext.result.features),
            "n_paired_ms2": len(ext.paired_ms2),
            "was_profile": is_profile,
            "download_sec": dl_sec,
            "extract_sec": ext.timings_sec.get("wall_total", ext.timings_sec["total"]),
            "s3_prefix": s3_dst,
        }
    except Exception as exc:
        return {"unit_id": unit_id, "status": "error", "error": f"{type(exc).__name__}: {exc}"}
    finally:
        if not keep_raw:
            shutil.rmtree(raw_dir, ignore_errors=True)
        if s3_corpus_prefix and local_corpus_dir is None:
            shutil.rmtree(out_dir, ignore_errors=True)


_PERMANENT_SKIP_STATUSES = frozenset(
    {
        "skipped_profile_mode",
        "skipped_no_ms1_spectra",
        "skipped_no_mzml_in_zip",
        "skipped_too_few_runs",
        "oom_or_crash",
    }
)


def _list_s3_done_and_skipped(s3_corpus_prefix: str) -> tuple[set[str], set[str]]:
    """List already-extracted (`<unit>/summary.json`) and permanently skipped (`_skipped/<unit>.json`) units in one pass."""
    import boto3  # type: ignore[import-not-found]

    bucket, base_key = _parse_s3_uri(s3_corpus_prefix)
    prefix = f"{base_key}/" if base_key else ""
    client = boto3.client("s3")
    paginator = client.get_paginator("list_objects_v2")
    done: set[str] = set()
    skipped: set[str] = set()
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            key = str(obj["Key"])
            rel = key[len(prefix) :] if prefix and key.startswith(prefix) else key
            if rel.startswith("_skipped/") and rel.endswith(".json"):
                skipped.add(rel[len("_skipped/") : -len(".json")])
            elif rel.endswith("/summary.json") and not rel.startswith("_"):
                done.add(rel[: -len("/summary.json")])
    return done, skipped


def _isolated_study_worker(
    runs_meta: list[RunMetadata],
    kwargs: dict[str, object],
    result_file: str,
) -> None:
    """Top-level picklable entrypoint executing one study assay in an isolated child process."""
    # Raise child OOM score so Linux cgroup OOM-killer always targets the child and never PID 1.
    try:
        Path("/proc/self/oom_score_adj").write_text("500", encoding="utf-8")
    except OSError:
        pass
    rec = process_study_assay(runs_meta, **kwargs)  # type: ignore[arg-type]
    Path(result_file).write_text(json.dumps(rec), encoding="utf-8")


def _run_study_in_subprocess(
    runs_meta: list[RunMetadata],
    *,
    unit_id: str,
    work_dir: Path,
    kwargs: dict[str, object],
) -> dict[str, object]:
    """Run one study extraction in a spawned child process so an OOM never kills the whole shard."""
    res_path = work_dir / f"_res_{unit_id}.json"
    res_path.unlink(missing_ok=True)
    ctx = mp.get_context("spawn")
    proc = ctx.Process(target=_isolated_study_worker, args=(runs_meta, kwargs, str(res_path)))
    proc.start()
    proc.join()

    try:
        if proc.exitcode == 0 and res_path.exists():
            return json.loads(res_path.read_text(encoding="utf-8"))
        # Child process was killed (e.g. Linux OOM killer exitcode == -9): clean temp dirs & continue shard!
        shutil.rmtree(work_dir / "tmp_raw" / unit_id, ignore_errors=True)
        shutil.rmtree(work_dir / "tmp_out" / unit_id, ignore_errors=True)
        return {
            "unit_id": unit_id,
            "status": "oom_or_crash",
            "exitcode": int(proc.exitcode) if proc.exitcode is not None else -1,
        }
    finally:
        res_path.unlink(missing_ok=True)


def process_catalog_shard(
    runs_catalog_path: str | Path,
    *,
    s3_corpus_prefix: str | None = None,
    local_corpus_dir: Path | str | None = None,
    work_dir: Path | str = "/tmp/chromafm_corpus_work",
    shard_index: int = 0,
    num_shards: int = 1,
    max_units: int | None = None,
    max_runs_per_unit: int | None = None,
    unit_filter: str | None = None,
    max_file_mb: float = 150.0,
    allow_profile: bool = True,
    workers: int = 4,
    download_workers: int = 3,
    skip_existing: bool = True,
    isolate_studies: bool = True,
) -> list[dict[str, object]]:
    """Process one deterministic shard of (study_id, assay_id) units from a runs.parquet catalog."""
    wroot = Path(work_dir)
    wroot.mkdir(parents=True, exist_ok=True)

    cat_str = str(runs_catalog_path)
    if cat_str.startswith("s3://"):
        local_cat = wroot / "runs_catalog.parquet"
        s3_download_file(cat_str, local_cat)
        df = pd.read_parquet(local_cat)
    else:
        df = pd.read_parquet(cat_str)

    # Pre-filter DataFrame by unit_filter before instantiating RunMetadata objects (saves >1 GiB parent RAM).
    if "download_url" in df.columns:
        df = df[df["download_url"].notna() & (df["download_url"].astype(str).str.len() > 0)]
    if unit_filter and "study_id" in df.columns and "assay_id" in df.columns:
        uid_series = df["study_id"].astype(str) + "__" + df["assay_id"].astype(str)
        df = df[uid_series.str.lower().str.contains(unit_filter.lower(), regex=False, na=False)]

    # Fast single-pass S3 inventory removes done + permanently skipped units BEFORE sharding!
    done_units: set[str] = set()
    skipped_units: set[str] = set()
    if skip_existing and s3_corpus_prefix:
        try:
            done_units, skipped_units = _list_s3_done_and_skipped(s3_corpus_prefix)
            print(
                f"[shard {shard_index}/{num_shards}] S3 inventory: {len(done_units)} done, "
                f"{len(skipped_units)} permanently skipped.",
                flush=True,
            )
        except Exception as exc:
            print(f"[shard {shard_index}/{num_shards}] S3 pre-list fallback ({exc})", flush=True)

    all_runs = dataframe_to_runs(df)
    del df
    grouped: dict[tuple[str, str], list[RunMetadata]] = {}
    for r in all_runs:
        if not r.download_url:
            continue
        uid = f"{r.study_id}__{r.assay_id}"
        if unit_filter and unit_filter.lower() not in uid.lower():
            continue
        if uid in done_units or uid in skipped_units:
            continue
        grouped.setdefault((r.study_id, r.assay_id), []).append(r)
    del all_runs
    gc.collect()

    # Prioritize compact known-size studies first (smallest median_file_size_mb first, unknown last).
    def _unit_sort_key(item: tuple[tuple[str, str], list[RunMetadata]]) -> tuple[float, str, str]:
        (sid, aid), rlist = item
        sizes = [r.file_size_mb for r in rlist if r.file_size_mb is not None]
        med_sz = float(pd.Series(sizes).median()) if sizes else 1e9
        return (med_sz, sid, aid)

    units = sorted(grouped.items(), key=_unit_sort_key)
    shard_units = [u for idx, u in enumerate(units) if idx % max(num_shards, 1) == shard_index]
    print(
        f"[shard {shard_index}/{num_shards}] {len(shard_units)} fresh units assigned "
        f"(out of {len(units)} remaining matching catalog units).",
        flush=True,
    )

    filter_tag = f"{re.sub(r'[^A-Za-z0-9]+', '_', unit_filter).strip('_')}_" if unit_filter else ""
    ledger_path = wroot / f"shard_{filter_tag}{shard_index:03d}_ledger.jsonl"
    results: list[dict[str, object]] = []
    succeeded_new = 0

    for u_idx, ((sid, aid), r_list) in enumerate(shard_units, start=1):
        if max_units is not None and succeeded_new >= max_units:
            break
        unit_id = f"{sid}__{aid}"
        # Fast idempotency check in parent handles concurrent shards finishing the same unit.
        if skip_existing and s3_corpus_prefix:
            marker = f"{s3_corpus_prefix.rstrip('/')}/{unit_id}/summary.json"
            if s3_object_exists(marker):
                rec: dict[str, object] = {
                    "unit_id": unit_id,
                    "status": "skipped_exists",
                    "s3_prefix": f"{s3_corpus_prefix.rstrip('/')}/{unit_id}",
                }
                results.append(rec)
                continue
        if skip_existing and local_corpus_dir:
            local_marker = Path(local_corpus_dir) / unit_id / "summary.json"
            if local_marker.exists():
                rec = {"unit_id": unit_id, "status": "skipped_exists", "output_dir": str(local_marker.parent)}
                results.append(rec)
                continue

        print(f"[shard {shard_index}/{num_shards}] ({u_idx}/{len(shard_units)}) Processing {unit_id} ({len(r_list)} runs)...", flush=True)
        study_kwargs: dict[str, object] = {
            "work_dir": str(wroot),
            "s3_corpus_prefix": s3_corpus_prefix,
            "local_corpus_dir": str(local_corpus_dir) if local_corpus_dir is not None else None,
            "max_runs": max_runs_per_unit,
            "max_file_mb": max_file_mb,
            "allow_profile": allow_profile,
            "workers": workers,
            "download_workers": download_workers,
            "skip_existing": skip_existing,
        }
        if isolate_studies:
            rec = _run_study_in_subprocess(r_list, unit_id=unit_id, work_dir=wroot, kwargs=study_kwargs)
        else:
            rec = process_study_assay(r_list, **study_kwargs)  # type: ignore[arg-type]
        results.append(rec)
        st = str(rec.get("status") or "")
        if st == "ok":
            succeeded_new += 1
        elif s3_corpus_prefix and st in _PERMANENT_SKIP_STATUSES:
            # Record permanent skip in S3 so future waves never waste time or OOM on this unit again.
            try:
                sk_file = wroot / f"_skip_{unit_id}.json"
                sk_file.write_text(json.dumps(rec), encoding="utf-8")
                s3_upload_file(sk_file, f"{s3_corpus_prefix.rstrip('/')}/_skipped/{unit_id}.json")
                sk_file.unlink(missing_ok=True)
            except Exception:
                pass
        print(f"  -> {json.dumps(rec)}", flush=True)
        with open(ledger_path, "a", encoding="utf-8") as lf:
            lf.write(json.dumps(rec) + "\n")
        if s3_corpus_prefix and ledger_path.exists():
            try:
                s3_upload_file(ledger_path, f"{s3_corpus_prefix.rstrip('/')}/_ledgers/{ledger_path.name}")
            except Exception:
                pass

    return results
