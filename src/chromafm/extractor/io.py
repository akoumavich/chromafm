"""Fast centroided mzML ingestion, PSI-MS header parsing, and injection role detection."""

from __future__ import annotations

import base64
import gzip
import io
import re
import zlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from lxml import etree

from chromafm.corpus.schema import InjectionRole

# Token-bounded regex patterns for automatic injection role detection from filenames.
# Require explicit `dil`/`dilution` (or explicit ratio/pct markers) so `QC1_002`
# (QC level 1, injection #002) is classified as POOLED_QC, not 1/2 dilution.
_DILUTION_FRAC_RE = re.compile(
    r"(?:^|[_\-\s.])(?:dil(?:ution)?[_\-\s.]*(?:1[_\-/to]+(?P<denom>\d+)|(?P<pct>\d{1,2})pct|(?P<dec>0\.\d+)x?)"
    r"|qc[_\-\s.]*(?:1(?:to|/)(?P<qc_denom>\d+)|(?P<qc_pct>\d{1,2})pct|(?P<qc_dec>0\.\d+)x?))(?:$|[_\-\s.])",
    re.IGNORECASE,
)
_DILUTION_X_RE = re.compile(
    r"(?:^|[_\-\s.])(?P<num>\d+(?:\.\d+)?)x[_\-\s.]*(?:dil|qc|pool)",
    re.IGNORECASE,
)
_DILUTION_PCT_RE = re.compile(
    r"(?:^|[_\-\s.])(?:dil(?:ution)?[_\-\s.]*(?P<dil_pct>100|\d{1,2}(?:\.\d+)?)(?:%|pct)?"
    r"|(?:qc|pool)[_\-\s.]*(?P<qc_pct>100|\d{1,2}(?:\.\d+)?)(?:%|pct))(?:$|[_\-\s.])",
    re.IGNORECASE,
)
_REF_STD_RE = re.compile(
    r"(?:^|[_\-\s.])(?:srm[_\-\s]?1950|nist[_\-\s]?1950|nist|std[_\-]?\d*|standard|istd|calmix|calibrant|sst|tune"
    r"|(?:\d+[_\-]?)?mix[_\-]?\d*|(?:std|ref|check)[_\-]?mix\d*)(?:$|[_\-\s.])",
    re.IGNORECASE,
)
_BLANK_RE = re.compile(
    r"(?:^|[_\-\s.])(?:blank|blanc|blk|wash|proc[_\-]?blk|extraction[_\-]?blk|process[_\-]?blk|method[_\-]?blk)(?:$|[_\-\s.\d])"
    r"|^(?:solvent|meoh|acn|h2o|water|pbs)(?:[_\-\s.\-]*(?:pos|neg|rp|hilic|qc)?[_\-\s.\-]*\d*)?$",
    re.IGNORECASE,
)
_POOLED_QC_RE = re.compile(
    r"(?:^|[_\-\s.])(?:pooled?[_\-]?qc|pool(?:ed)?|pqc|sqc|qc)(?:$|[_\-\s.\d])",
    re.IGNORECASE,
)
_TECH_REP_RE = re.compile(
    r"(?:^|[_\-\s.])(?:tech[_\-]?rep|replicate|rep)(?:$|[_\-\s.\d])",
    re.IGNORECASE,
)


@dataclass
class MS2Spectrum:
    """Lightweight representation of an embedded DDA MS2 scan."""

    scan_idx: int
    rt_sec: float
    precursor_mz: float
    mz: np.ndarray  # float64
    intensity: np.ndarray  # float32
    collision_energy: float | None = None


@dataclass
class MS1Run:
    """Compact CSR-style representation of all centroided MS1 scans in a single LC-MS run."""

    run_id: str
    scan_rts_sec: np.ndarray  # shape (S,), strictly ascending
    scan_offsets: np.ndarray  # shape (S + 1,), int64 CSR offsets
    mz: np.ndarray  # shape (M,), float64, sorted ascending within each scan
    intensity: np.ndarray  # shape (M,), float32, positive
    filepath: Path | None = None
    polarity: str = "unknown"  # positive | negative | unknown
    instrument_model: str = "unknown"
    mass_analyzer: str = "unknown"  # orbitrap | qtof | timstof | fticr | unknown
    start_timestamp: datetime | None = None
    injection_order: int | None = None
    role: InjectionRole = InjectionRole.BIOLOGICAL
    dilution_factor: float | None = None
    was_profile: bool = False
    ms2_spectra: list[MS2Spectrum] = field(default_factory=list)

    @property
    def n_scans(self) -> int:
        return int(self.scan_rts_sec.shape[0])

    @property
    def n_centroids(self) -> int:
        return int(self.mz.shape[0])

    @property
    def rt_range(self) -> tuple[float, float]:
        if self.n_scans == 0:
            return (0.0, 0.0)
        return (float(self.scan_rts_sec[0]), float(self.scan_rts_sec[-1]))

    def scan_slice(self, scan_idx: int) -> tuple[np.ndarray, np.ndarray]:
        """Return (mz, intensity) views for a single MS1 scan."""
        start = int(self.scan_offsets[scan_idx])
        end = int(self.scan_offsets[scan_idx + 1])
        return self.mz[start:end], self.intensity[start:end]


def infer_injection_role(filename: str) -> tuple[InjectionRole, float | None]:
    """Infer injection role and optional dilution factor directly from a run filename or role hint."""
    # Only strip directory prefix when input looks like a filesystem path (never split free text like "MeOH/ACN/H2O").
    stem = Path(filename).name if (" " not in filename.strip()) else filename.strip()
    for suffix in (".gz", ".mzml", ".mzxml", ".raw"):
        if stem.lower().endswith(suffix):
            stem = stem[: -len(suffix)]

    # Check dilution patterns first (more specific than generic QC).
    m = _DILUTION_FRAC_RE.search(stem)
    if m:
        denom_s = m.group("denom") or m.group("qc_denom")
        if denom_s:
            denom = float(denom_s)
            if denom > 0:
                return InjectionRole.DILUTION_QC, 1.0 / denom
        pct_s = m.group("pct") or m.group("qc_pct")
        if pct_s:
            return InjectionRole.DILUTION_QC, float(pct_s) / 100.0
        dec_s = m.group("dec") or m.group("qc_dec")
        if dec_s:
            return InjectionRole.DILUTION_QC, float(dec_s)

    m = _DILUTION_X_RE.search(stem)
    if m:
        val = float(m.group("num"))
        if 0.0 < val <= 1.0:
            return InjectionRole.DILUTION_QC, val
        if val > 1.0:
            return InjectionRole.DILUTION_QC, 1.0 / val

    m = _DILUTION_PCT_RE.search(stem)
    if m:
        pct_s = m.group("dil_pct") or m.group("qc_pct")
        if pct_s:
            pct_val = float(pct_s)
            if pct_val <= 0.0:
                return InjectionRole.BLANK, 0.0
            return InjectionRole.DILUTION_QC, pct_val / 100.0

    if _REF_STD_RE.search(stem):
        return InjectionRole.REFERENCE_STANDARD, None
    if _BLANK_RE.search(stem):
        return InjectionRole.BLANK, None
    if _POOLED_QC_RE.search(stem):
        return InjectionRole.POOLED_QC, None
    if _TECH_REP_RE.search(stem):
        return InjectionRole.TECHNICAL_REPLICATE, None
    return InjectionRole.BIOLOGICAL, None


def infer_mass_analyzer(instrument_model: str, analyzer_cv_names: list[str] | None = None) -> str:
    """Map PSI-MS instrument model / analyzer strings to a canonical mass analyzer tag."""
    text = " ".join([instrument_model, *(analyzer_cv_names or [])]).lower()
    if any(k in text for k in ("orbitrap", "q exactive", "exploris", "astral", "lumos", "fusion", "velos")):
        return "orbitrap"
    if any(k in text for k in ("timstof", "tims-tof")):
        return "timstof"
    if any(k in text for k in ("ft-icr", "fticr", "solarix", "fourier transform ion cyclotron")):
        return "fticr"
    if any(k in text for k in ("tof", "synapt", "xevo", "tripletof", "impact", "maXis".lower(), "6545", "6550", "6530")):
        return "qtof"
    return "unknown"


def _local_tag(tag: str) -> str:
    """Fast local XML tag extraction without QName object overhead."""
    if "}" in tag:
        return tag.rsplit("}", 1)[1]
    return tag


def _decode_binary_array(
    b64_text: str | None,
    cv_accessions: set[str],
) -> np.ndarray:
    """Decode one mzML <binaryDataArray> payload into a 1D numpy float64 array."""
    if not b64_text:
        return np.empty(0, dtype=np.float64)
    raw = base64.b64decode(b64_text)
    if not raw:
        return np.empty(0, dtype=np.float64)

    if "MS:1000574" in cv_accessions:  # zlib compression
        raw = zlib.decompress(raw)
    elif any(
        acc in cv_accessions
        for acc in ("MS:1002312", "MS:1002313", "MS:1002314", "MS:1002746", "MS:1002747", "MS:1002748")
    ):
        # Optional MS-Numpress support if pynumpress is installed.
        if any(acc in cv_accessions for acc in ("MS:1002746", "MS:1002747", "MS:1002748")):
            raw = zlib.decompress(raw)
        try:
            import pynumpress  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "Encountered MS-Numpress compressed mzML array; install `pynumpress` to decode it."
            ) from exc
        buf = np.frombuffer(raw, dtype=np.uint8)
        if "MS:1002312" in cv_accessions or "MS:1002746" in cv_accessions:
            return np.asarray(pynumpress.decode_linear(buf), dtype=np.float64)
        if "MS:1002313" in cv_accessions or "MS:1002747" in cv_accessions:
            return np.asarray(pynumpress.decode_pic(buf), dtype=np.float64)
        return np.asarray(pynumpress.decode_slof(buf), dtype=np.float64)

    if "MS:1000523" in cv_accessions:
        dtype = np.dtype("<f8")
    elif "MS:1000521" in cv_accessions:
        dtype = np.dtype("<f4")
    elif "MS:1000522" in cv_accessions:
        dtype = np.dtype("<i8")
    elif "MS:1000519" in cv_accessions:
        dtype = np.dtype("<i4")
    else:
        dtype = np.dtype("<f8")
    return np.frombuffer(raw, dtype=dtype).astype(np.float64, copy=False)


def _collect_cv_params(
    elem: etree._Element,
    param_groups: dict[str, list[tuple[str, str, str, str]]],
) -> list[tuple[str, str, str, str]]:
    """Return direct child cvParams (acc, name, value, unit) including referenceableParamGroupRef."""
    params: list[tuple[str, str, str, str]] = []
    for child in elem:
        ctag = _local_tag(child.tag)
        if ctag == "cvParam":
            a = child.attrib
            params.append(
                (
                    a.get("accession", ""),
                    a.get("name", ""),
                    a.get("value", ""),
                    a.get("unitName", "") or a.get("unitAccession", ""),
                )
            )
        elif ctag == "referenceableParamGroupRef":
            ref = child.attrib.get("ref", "")
            if ref in param_groups:
                params.extend(param_groups[ref])
    return params


def _centroid_profile_scan(
    mz: np.ndarray,
    intensity: np.ndarray,
    min_intensity: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast vectorized 3-point intensity-weighted centroider for profile-mode MS spectra."""
    n = mz.size
    if n < 3:
        return mz, intensity

    # Estimate per-scan thermal/baseline floor from lower 30% of positive profile points
    # so flat profile noise ripples don't generate thousands of spurious centroids.
    pos = intensity[intensity > 0.0]
    if pos.size >= 20:
        q30 = float(np.percentile(pos, 30.0))
        scan_floor = max(min_intensity, 2.5 * q30)
    else:
        scan_floor = min_intensity

    # Strict local maxima above scan_floor.
    mid = intensity[1:-1]
    left = intensity[:-2]
    right = intensity[2:]
    is_peak = (mid > left) & (mid >= right) & (mid > scan_floor)
    idx = np.flatnonzero(is_peak) + 1
    if idx.size == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float32)

    i_l = intensity[idx - 1].astype(np.float64)
    i_c = intensity[idx].astype(np.float64)
    i_r = intensity[idx + 1].astype(np.float64)
    dm_l = (mz[idx] - mz[idx - 1]) <= 0.05
    dm_r = (mz[idx + 1] - mz[idx]) <= 0.05
    w_l = np.where(dm_l, i_l, 0.0)
    w_r = np.where(dm_r, i_r, 0.0)
    w_sum = w_l + i_c + w_r
    c_mz = (w_l * mz[idx - 1] + i_c * mz[idx] + w_r * mz[idx + 1]) / np.maximum(w_sum, 1e-12)
    c_int = i_c.astype(np.float32)
    return c_mz, c_int


_ISO_DUR_RE = re.compile(
    r"^P(?:T(?:(?P<h>\d+(?:\.\d+)?)H)?(?:(?P<m>\d+(?:\.\d+)?)M)?(?:(?P<s>\d+(?:\.\d+)?)S)?)$",
    re.IGNORECASE,
)


def _parse_mzxml_rt_sec(rt_str: str | None) -> float:
    """Parse mzXML ISO-8601 duration (`PT123.45S`, `PT2M5.1S`) or plain float into seconds."""
    if not rt_str:
        return 0.0
    s = rt_str.strip()
    m = _ISO_DUR_RE.match(s)
    if m:
        h = float(m.group("h") or 0.0)
        mins = float(m.group("m") or 0.0)
        sec = float(m.group("s") or 0.0)
        return h * 3600.0 + mins * 60.0 + sec
    try:
        return float(s)
    except ValueError:
        return 0.0


def read_mzxml(
    path: Path | str,
    *,
    load_ms2: bool = True,
    min_intensity: float = 0.0,
) -> MS1Run:
    """Fast single-pass streaming reader for mzXML / mzXML.gz into a CSR-backed MS1Run."""
    p = Path(path)
    role, dilution = infer_injection_role(p.name)

    instrument_parts: list[str] = []
    analyzer_parts: list[str] = []
    scan_rts: list[float] = []
    mz_chunks: list[np.ndarray] = []
    int_chunks: list[np.ndarray] = []
    ms2_spectra: list[MS2Spectrum] = []
    polarity = "unknown"
    was_profile = False
    spec_counter = 0

    opener = gzip.open if p.suffix.lower() == ".gz" else open
    with opener(p, "rb") as fh:
        context = etree.iterparse(fh, events=("end",))
        for _, elem in context:
            tag = _local_tag(elem.tag)
            if tag == "msModel":
                val = elem.attrib.get("value", "").strip()
                if val:
                    instrument_parts.append(val)
            elif tag == "msMassAnalyzer":
                val = elem.attrib.get("value", "").strip()
                if val:
                    analyzer_parts.append(val)
            elif tag == "scan":
                ms_level = int(elem.attrib.get("msLevel", "1") or "1")
                if polarity == "unknown":
                    pol_raw = elem.attrib.get("polarity", "").strip().lower()
                    if pol_raw in ("+", "pos", "positive"):
                        polarity = "positive"
                    elif pol_raw in ("-", "neg", "negative"):
                        polarity = "negative"

                if ms_level == 1 or (load_ms2 and ms_level == 2):
                    rt_sec = _parse_mzxml_rt_sec(elem.attrib.get("retentionTime"))
                    is_profile = elem.attrib.get("centroided", "").strip().lower() in ("0", "false")
                    ce_raw = elem.attrib.get("collisionEnergy")
                    ce = float(ce_raw) if ce_raw else None

                    peaks_elem = None
                    prec_mz: float | None = None
                    for child in elem:
                        ctag = _local_tag(child.tag)
                        if ctag == "peaks":
                            peaks_elem = child
                        elif ctag == "precursorMz" and child.text:
                            try:
                                prec_mz = float(child.text.strip())
                            except ValueError:
                                pass

                    mz_np = np.empty(0, dtype=np.float64)
                    int_np = np.empty(0, dtype=np.float32)
                    if peaks_elem is not None and peaks_elem.text:
                        b64 = peaks_elem.text.strip()
                        if b64:
                            raw = base64.b64decode(b64)
                            comp = peaks_elem.attrib.get("compressionType", "none").lower()
                            if comp == "zlib":
                                raw = zlib.decompress(raw)
                            prec = int(peaks_elem.attrib.get("precision", "32") or "32")
                            bo = peaks_elem.attrib.get("byteOrder", "network").lower()
                            endian = "<" if bo == "little" else ">"
                            dtype = np.dtype(f"{endian}f8" if prec == 64 else f"{endian}f4")
                            vals = np.frombuffer(raw, dtype=dtype)
                            if vals.size >= 2:
                                pair_n = (vals.size // 2) * 2
                                mz_np = vals[:pair_n:2].astype(np.float64, copy=False)
                                int_np = vals[1:pair_n:2].astype(np.float32, copy=False)

                    if mz_np.size > 0:
                        if mz_np.size > 1 and np.any(mz_np[1:] < mz_np[:-1]):
                            order = np.argsort(mz_np)
                            mz_np = mz_np[order]
                            int_np = int_np[order]

                        if not is_profile and ms_level == 1 and mz_np.size >= 4000:
                            dmz = np.diff(mz_np)
                            if float(np.mean(dmz < 0.015)) > 0.65:
                                is_profile = True

                        if is_profile:
                            was_profile = True
                            mz_np, int_np = _centroid_profile_scan(mz_np, int_np, min_intensity=min_intensity)
                        else:
                            keep = (int_np > min_intensity) & (mz_np > 0.0) & np.isfinite(mz_np) & np.isfinite(int_np)
                            mz_np = mz_np[keep]
                            int_np = int_np[keep]

                    if ms_level == 1:
                        scan_rts.append(rt_sec)
                        mz_chunks.append(np.ascontiguousarray(mz_np, dtype=np.float64))
                        int_chunks.append(np.ascontiguousarray(int_np, dtype=np.float32))
                    elif load_ms2 and ms_level == 2 and prec_mz is not None and mz_np.size > 0:
                        ms2_spectra.append(
                            MS2Spectrum(
                                scan_idx=spec_counter,
                                rt_sec=rt_sec,
                                precursor_mz=prec_mz,
                                mz=np.ascontiguousarray(mz_np, dtype=np.float64),
                                intensity=np.ascontiguousarray(int_np, dtype=np.float32),
                                collision_energy=ce,
                            )
                        )
                    spec_counter += 1

                # Clear processed scan while preserving parent scan's own child elements.
                elem.clear()

    instrument_model = instrument_parts[0] if instrument_parts else "unknown"
    mass_analyzer = infer_mass_analyzer(instrument_model, analyzer_parts)

    run_id = p.name
    for suffix in (".gz", ".mzxml", ".mzXML", ".mzml", ".mzML"):
        if run_id.endswith(suffix):
            run_id = run_id[: -len(suffix)]

    if not scan_rts:
        return MS1Run(
            run_id=run_id,
            filepath=p,
            scan_rts_sec=np.empty(0, dtype=np.float64),
            scan_offsets=np.zeros(1, dtype=np.int64),
            mz=np.empty(0, dtype=np.float64),
            intensity=np.empty(0, dtype=np.float32),
            polarity=polarity,
            instrument_model=instrument_model,
            mass_analyzer=mass_analyzer,
            role=role,
            dilution_factor=dilution,
            was_profile=was_profile,
            ms2_spectra=ms2_spectra,
        )

    rts = np.asarray(scan_rts, dtype=np.float64)
    if rts.size > 1 and np.any(rts[1:] < rts[:-1]):
        order = np.argsort(rts, kind="mergesort")
        rts = rts[order]
        mz_chunks = [mz_chunks[i] for i in order]
        int_chunks = [int_chunks[i] for i in order]

    lengths = np.fromiter((c.size for c in mz_chunks), dtype=np.int64, count=len(mz_chunks))
    offsets = np.empty(lengths.size + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(lengths, out=offsets[1:])
    mz_flat = np.concatenate(mz_chunks) if offsets[-1] > 0 else np.empty(0, dtype=np.float64)
    int_flat = np.concatenate(int_chunks) if offsets[-1] > 0 else np.empty(0, dtype=np.float32)

    return MS1Run(
        run_id=run_id,
        filepath=p,
        scan_rts_sec=rts,
        scan_offsets=offsets,
        mz=mz_flat,
        intensity=int_flat,
        polarity=polarity,
        instrument_model=instrument_model,
        mass_analyzer=mass_analyzer,
        role=role,
        dilution_factor=dilution,
        was_profile=was_profile,
        ms2_spectra=ms2_spectra,
    )


def read_mzml(
    path: Path | str,
    *,
    load_ms2: bool = True,
    min_intensity: float = 0.0,
) -> MS1Run:
    """Fast single-pass streaming reader for mzML / mzML.gz (and mzXML / mzXML.gz) into MS1Run."""
    p = Path(path)
    low_name = p.name.lower()
    if low_name.endswith((".mzxml", ".mzxml.gz")):
        return read_mzxml(p, load_ms2=load_ms2, min_intensity=min_intensity)
    role, dilution = infer_injection_role(p.name)

    instrument_parts: list[str] = []
    analyzer_parts: list[str] = []
    start_ts: datetime | None = None
    param_groups: dict[str, list[tuple[str, str, str, str]]] = {}

    scan_rts: list[float] = []
    mz_chunks: list[np.ndarray] = []
    int_chunks: list[np.ndarray] = []
    ms2_spectra: list[MS2Spectrum] = []
    polarity = "unknown"
    was_profile = False
    spec_counter = 0

    opener = gzip.open if p.suffix.lower() == ".gz" else open
    with opener(p, "rb") as fh:
        context = etree.iterparse(fh, events=("start", "end"))
        for event, elem in context:
            tag = _local_tag(elem.tag)

            if event == "start":
                if tag == "run":
                    ts_str = elem.attrib.get("startTimeStamp")
                    if ts_str:
                        try:
                            start_ts = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
                        except ValueError:
                            start_ts = None
                continue

            # event == "end"
            if tag == "referenceableParamGroup":
                gid = elem.attrib.get("id", "")
                if gid:
                    gparams: list[tuple[str, str, str, str]] = []
                    for child in elem:
                        if _local_tag(child.tag) == "cvParam":
                            a = child.attrib
                            gparams.append(
                                (
                                    a.get("accession", ""),
                                    a.get("name", ""),
                                    a.get("value", ""),
                                    a.get("unitName", "") or a.get("unitAccession", ""),
                                )
                            )
                    param_groups[gid] = gparams
                elem.clear()
            elif tag == "instrumentConfiguration":
                for sub in elem.iter():
                    if _local_tag(sub.tag) == "cvParam":
                        acc = sub.attrib.get("accession", "")
                        name = sub.attrib.get("name", "")
                        if acc in {"MS:1000484", "MS:1000084", "MS:1000079"}:
                            analyzer_parts.append(name)
                        elif name and any(
                            kw in name.lower()
                            for kw in (
                                "orbitrap",
                                "exactive",
                                "exploris",
                                "astral",
                                "timstof",
                                "synapt",
                                "xevo",
                                "tripletof",
                                "q-tof",
                                "qtof",
                                "tof",
                                "thermo",
                                "waters",
                                "bruker",
                                "agilent",
                                "sciex",
                                "shimadzu",
                            )
                        ):
                            instrument_parts.append(name)
                elem.clear()
            elif tag == "spectrum":
                spec_idx = spec_counter
                spec_counter += 1

                ms_level = 1
                is_profile_spec = False
                for acc, _name, val, _unit in _collect_cv_params(elem, param_groups):
                    if acc == "MS:1000511" and val:
                        ms_level = int(float(val))
                    elif acc == "MS:1000128":
                        is_profile_spec = True
                        was_profile = True
                    elif acc == "MS:1000130" and polarity == "unknown":
                        polarity = "positive"
                    elif acc == "MS:1000129" and polarity == "unknown":
                        polarity = "negative"

                if ms_level == 1 or (ms_level == 2 and load_ms2):
                    rt_sec: float | None = None
                    prec_mz: float | None = None
                    ce: float | None = None
                    mz_np: np.ndarray | None = None
                    int_np: np.ndarray | None = None

                    for child in elem:
                        ctag = _local_tag(child.tag)
                        if ctag == "scanList":
                            for sc in child:
                                if _local_tag(sc.tag) == "scan":
                                    for acc, _name, val, unit in _collect_cv_params(sc, param_groups):
                                        if acc == "MS:1000016" and val:
                                            rt_val = float(val)
                                            u_low = unit.lower()
                                            if "minute" in u_low or "uo:0000031" in u_low:
                                                rt_sec = rt_val * 60.0
                                            elif "milli" in u_low or "uo:0000028" in u_low:
                                                rt_sec = rt_val * 1e-3
                                            else:
                                                rt_sec = rt_val
                                            break
                                    break
                        elif ctag == "precursorList" and ms_level == 2:
                            for prec in child:
                                if _local_tag(prec.tag) == "precursor":
                                    for psub in prec:
                                        ptag = _local_tag(psub.tag)
                                        if ptag == "selectedIonList":
                                            for si in psub:
                                                for acc, _n, val, _u in _collect_cv_params(si, param_groups):
                                                    if acc == "MS:1000744" and val:
                                                        prec_mz = float(val)
                                                        break
                                                break
                                        elif ptag == "activation":
                                            for acc, _n, val, _u in _collect_cv_params(psub, param_groups):
                                                if acc == "MS:1000045" and val:
                                                    ce = float(val)
                                                    break
                                    break
                        elif ctag == "binaryDataArrayList":
                            for bda in child:
                                if _local_tag(bda.tag) != "binaryDataArray":
                                    continue
                                bparams = _collect_cv_params(bda, param_groups)
                                accs = {p_[0] for p_ in bparams}
                                is_mz = "MS:1000514" in accs
                                is_int = "MS:1000515" in accs
                                if not (is_mz or is_int):
                                    continue
                                bin_text: str | None = None
                                for bsub in bda:
                                    if _local_tag(bsub.tag) == "binary":
                                        bin_text = bsub.text
                                        break
                                decoded = _decode_binary_array(bin_text, accs)
                                if is_mz:
                                    mz_np = decoded
                                else:
                                    int_np = decoded.astype(np.float32, copy=False)

                    if rt_sec is not None and np.isfinite(rt_sec) and mz_np is not None and int_np is not None:
                        n_pts = min(mz_np.size, int_np.size)
                        mz_np = mz_np[:n_pts]
                        int_np = int_np[:n_pts]
                        mask = (
                            np.isfinite(mz_np)
                            & np.isfinite(int_np)
                            & (int_np > min_intensity)
                            & (mz_np > 0.0)
                        )
                        if not np.all(mask):
                            mz_np = mz_np[mask]
                            int_np = int_np[mask]
                        if mz_np.size > 1 and np.any(mz_np[1:] < mz_np[:-1]):
                            order = np.argsort(mz_np, kind="mergesort")
                            mz_np = mz_np[order]
                            int_np = int_np[order]
                        if not is_profile_spec and ms_level == 1 and mz_np.size >= 4000:
                            # Detect mislabeled profile scans (missing MS:1000128): >65% of adjacent points <0.015 Da apart.
                            if float(np.mean(np.diff(mz_np) < 0.015)) > 0.65:
                                is_profile_spec = True
                                was_profile = True
                        if is_profile_spec and mz_np.size >= 3:
                            mz_np, int_np = _centroid_profile_scan(mz_np, int_np, min_intensity=min_intensity)

                        if ms_level == 1:
                            scan_rts.append(rt_sec)
                            mz_chunks.append(mz_np)
                            int_chunks.append(int_np)
                        elif ms_level == 2 and mz_np.size > 0 and prec_mz is not None and np.isfinite(prec_mz):
                            ms2_spectra.append(
                                MS2Spectrum(
                                    scan_idx=spec_idx,
                                    rt_sec=rt_sec,
                                    precursor_mz=prec_mz,
                                    mz=mz_np,
                                    intensity=int_np,
                                    collision_energy=ce,
                                )
                            )

                # Free spectrum subtree immediately to keep peak RAM tiny on multi-GB files.
                elem.clear()
                while elem.getprevious() is not None:
                    del elem.getparent()[0]

    instrument_model = instrument_parts[0] if instrument_parts else "unknown"
    mass_analyzer = infer_mass_analyzer(instrument_model, analyzer_parts)

    if not scan_rts:
        return MS1Run(
            run_id=p.stem.replace(".mzML", "").replace(".mzml", ""),
            filepath=p,
            scan_rts_sec=np.empty(0, dtype=np.float64),
            scan_offsets=np.zeros(1, dtype=np.int64),
            mz=np.empty(0, dtype=np.float64),
            intensity=np.empty(0, dtype=np.float32),
            polarity=polarity,
            instrument_model=instrument_model,
            mass_analyzer=mass_analyzer,
            start_timestamp=start_ts,
            role=role,
            dilution_factor=dilution,
            ms2_spectra=ms2_spectra,
        )

    rts = np.asarray(scan_rts, dtype=np.float64)
    # Guarantee monotonic RT order even on malformed files.
    if rts.size > 1 and np.any(rts[1:] < rts[:-1]):
        order = np.argsort(rts, kind="mergesort")
        rts = rts[order]
        mz_chunks = [mz_chunks[i] for i in order]
        int_chunks = [int_chunks[i] for i in order]

    lengths = np.fromiter((c.size for c in mz_chunks), dtype=np.int64, count=len(mz_chunks))
    offsets = np.empty(lengths.size + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(lengths, out=offsets[1:])

    mz_flat = np.concatenate(mz_chunks) if offsets[-1] > 0 else np.empty(0, dtype=np.float64)
    int_flat = np.concatenate(int_chunks) if offsets[-1] > 0 else np.empty(0, dtype=np.float32)

    run_id = p.name
    for suffix in (".gz", ".mzml", ".mzML"):
        if run_id.endswith(suffix):
            run_id = run_id[: -len(suffix)]

    return MS1Run(
        run_id=run_id,
        filepath=p,
        scan_rts_sec=rts,
        scan_offsets=offsets,
        mz=mz_flat,
        intensity=int_flat,
        polarity=polarity,
        instrument_model=instrument_model,
        mass_analyzer=mass_analyzer,
        start_timestamp=start_ts,
        role=role,
        dilution_factor=dilution,
        was_profile=was_profile,
        ms2_spectra=ms2_spectra,
    )


def _read_mzml_worker(args: tuple[Path, bool, float]) -> MS1Run:
    path, load_ms2, min_intensity = args
    return read_mzml(path, load_ms2=load_ms2, min_intensity=min_intensity)


def load_study(
    input_dir: Path | str,
    *,
    load_ms2: bool = True,
    min_intensity: float = 0.0,
    max_workers: int = 4,
) -> list[MS1Run]:
    """Discover and load all mzML / mzML.gz runs in a directory (auto-centroiding profile scans)."""
    root = Path(input_dir)
    if not root.exists():
        raise FileNotFoundError(f"Study directory not found: {root}")

    files = sorted(
        p
        for p in root.iterdir()
        if p.is_file()
        and p.name.lower().endswith((".mzml", ".mzml.gz", ".mzxml", ".mzxml.gz"))
    )
    if not files:
        raise ValueError(f"No .mzML/.mzXML files found in {root}")

    if len(files) == 1 or max_workers <= 1:
        runs = [read_mzml(f, load_ms2=load_ms2, min_intensity=min_intensity) for f in files]
    else:
        tasks = [(f, load_ms2, min_intensity) for f in files]
        with ProcessPoolExecutor(max_workers=min(max_workers, len(files))) as pool:
            runs = list(pool.map(_read_mzml_worker, tasks))

    # Sort runs by acquisition timestamp if all runs have one, otherwise by filename.
    if all(r.start_timestamp is not None for r in runs):
        runs.sort(key=lambda r: (r.start_timestamp, r.run_id))  # type: ignore[arg-type]
    else:
        runs.sort(key=lambda r: r.run_id)

    for order_idx, run in enumerate(runs):
        run.injection_order = order_idx
    return runs


def write_mzml(run: MS1Run, output_path: Path | str, *, compress: bool = True) -> Path:
    """Write an MS1Run (including optional MS2 spectra) to a valid standard mzML file.

    Useful for synthetic ground-truth benchmarking and round-trip I/O verification.
    """
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    def _encode_array(arr: np.ndarray) -> str:
        raw = arr.tobytes()
        if compress:
            raw = zlib.compress(raw, level=1)
        return base64.b64encode(raw).decode("ascii")

    comp_acc = "MS:1000574" if compress else "MS:1000576"
    comp_name = "zlib compression" if compress else "no compression"
    pol_acc = "MS:1000130" if run.polarity != "negative" else "MS:1000129"
    pol_name = "positive scan" if run.polarity != "negative" else "negative scan"
    analyzer_acc, analyzer_name = {
        "orbitrap": ("MS:1000484", "orbitrap"),
        "qtof": ("MS:1000084", "time-of-flight"),
        "timstof": ("MS:1000084", "time-of-flight"),
        "fticr": ("MS:1000079", "fourier transform ion cyclotron resonance mass spectrometer"),
    }.get(run.mass_analyzer, ("MS:1000484", "orbitrap"))

    ts_attr = (
        f' startTimeStamp="{run.start_timestamp.isoformat()}"' if run.start_timestamp else ""
    )
    total_specs = run.n_scans + len(run.ms2_spectra)

    inst_acc = {
        "orbitrap": "MS:1003028",  # Orbitrap Exploris 480
        "qtof": "MS:1002791",  # 6545 Q-TOF LC/MS
        "timstof": "MS:1003005",  # timsTOF Pro
        "fticr": "MS:1001548",  # solariX
    }.get(run.mass_analyzer, "MS:1003028")
    lines: list[str] = [
        '<?xml version="1.0" encoding="utf-8"?>',
        '<mzML xmlns="http://psi.hupo.org/ms/mzml" version="1.1.0">',
        '  <cvList count="2">',
        '    <cv id="MS" fullName="Proteomics Standards Initiative Mass Spectrometry Ontology" URI="https://raw.githubusercontent.com/HUPO-PSI/psi-ms-CV/master/psi-ms.obo"/>',
        '    <cv id="UO" fullName="Unit Ontology" URI="http://obo.cvs.sourceforge.net/obo/obo/ontology/phenotype/unit.obo"/>',
        "  </cvList>",
        '  <instrumentConfigurationList count="1">',
        '    <instrumentConfiguration id="IC1">',
        f'      <cvParam cvRef="MS" accession="{inst_acc}" name="{run.instrument_model}"/>',
        '      <componentList count="1">',
        '        <analyzer order="1">',
        f'          <cvParam cvRef="MS" accession="{analyzer_acc}" name="{analyzer_name}"/>',
        "        </analyzer>",
        "      </componentList>",
        "    </instrumentConfiguration>",
        "  </instrumentConfigurationList>",
        f'  <run id="{run.run_id}" defaultInstrumentConfigurationRef="IC1"{ts_attr}>',
        f'    <spectrumList count="{total_specs}">',
    ]

    spec_idx = 0
    for s in range(run.n_scans):
        mz_s, int_s = run.scan_slice(s)
        mz_b64 = _encode_array(np.asarray(mz_s, dtype="<f8"))
        int_b64 = _encode_array(np.asarray(int_s, dtype="<f4"))
        rt_s = float(run.scan_rts_sec[s])
        lines.extend(
            [
                f'      <spectrum index="{spec_idx}" id="scan={spec_idx + 1}" defaultArrayLength="{mz_s.size}">',
                '        <cvParam cvRef="MS" accession="MS:1000511" name="ms level" value="1"/>',
                '        <cvParam cvRef="MS" accession="MS:1000127" name="centroid spectrum"/>',
                f'        <cvParam cvRef="MS" accession="{pol_acc}" name="{pol_name}"/>',
                '        <scanList count="1">',
                "          <scan>",
                f'            <cvParam cvRef="MS" accession="MS:1000016" name="scan start time" value="{rt_s:.6f}" unitCvRef="UO" unitAccession="UO:0000010" unitName="second"/>',
                "          </scan>",
                "        </scanList>",
                '        <binaryDataArrayList count="2">',
                f'          <binaryDataArray encodedLength="{len(mz_b64)}">',
                '            <cvParam cvRef="MS" accession="MS:1000523" name="64-bit float"/>',
                f'            <cvParam cvRef="MS" accession="{comp_acc}" name="{comp_name}"/>',
                '            <cvParam cvRef="MS" accession="MS:1000514" name="m/z array" unitCvRef="MS" unitAccession="MS:1000040" unitName="m/z"/>',
                f"            <binary>{mz_b64}</binary>",
                "          </binaryDataArray>",
                f'          <binaryDataArray encodedLength="{len(int_b64)}">',
                '            <cvParam cvRef="MS" accession="MS:1000521" name="32-bit float"/>',
                f'            <cvParam cvRef="MS" accession="{comp_acc}" name="{comp_name}"/>',
                '            <cvParam cvRef="MS" accession="MS:1000515" name="intensity array" unitCvRef="MS" unitAccession="MS:1000131" unitName="number of detector counts"/>',
                f"            <binary>{int_b64}</binary>",
                "          </binaryDataArray>",
                "        </binaryDataArrayList>",
                "      </spectrum>",
            ]
        )
        spec_idx += 1

    for ms2 in run.ms2_spectra:
        mz_b64 = _encode_array(np.asarray(ms2.mz, dtype="<f8"))
        int_b64 = _encode_array(np.asarray(ms2.intensity, dtype="<f4"))
        ce_line = (
            f'              <cvParam cvRef="MS" accession="MS:1000045" name="collision energy" value="{ms2.collision_energy:.2f}"/>'
            if ms2.collision_energy is not None
            else ""
        )
        lines.extend(
            [
                f'      <spectrum index="{spec_idx}" id="scan={spec_idx + 1}" defaultArrayLength="{ms2.mz.size}">',
                '        <cvParam cvRef="MS" accession="MS:1000511" name="ms level" value="2"/>',
                '        <cvParam cvRef="MS" accession="MS:1000127" name="centroid spectrum"/>',
                f'        <cvParam cvRef="MS" accession="{pol_acc}" name="{pol_name}"/>',
                '        <scanList count="1">',
                "          <scan>",
                f'            <cvParam cvRef="MS" accession="MS:1000016" name="scan start time" value="{ms2.rt_sec:.6f}" unitCvRef="UO" unitAccession="UO:0000010" unitName="second"/>',
                "          </scan>",
                "        </scanList>",
                '        <precursorList count="1">',
                "          <precursor>",
                '            <selectedIonList count="1">',
                "              <selectedIon>",
                f'                <cvParam cvRef="MS" accession="MS:1000744" name="selected ion m/z" value="{ms2.precursor_mz:.6f}"/>',
                "              </selectedIon>",
                "            </selectedIonList>",
                "            <activation>",
                *( [ce_line] if ce_line else [] ),
                "            </activation>",
                "          </precursor>",
                "        </precursorList>",
                '        <binaryDataArrayList count="2">',
                f'          <binaryDataArray encodedLength="{len(mz_b64)}">',
                '            <cvParam cvRef="MS" accession="MS:1000523" name="64-bit float"/>',
                f'            <cvParam cvRef="MS" accession="{comp_acc}" name="{comp_name}"/>',
                '            <cvParam cvRef="MS" accession="MS:1000514" name="m/z array" unitCvRef="MS" unitAccession="MS:1000040" unitName="m/z"/>',
                f"            <binary>{mz_b64}</binary>",
                "          </binaryDataArray>",
                f'          <binaryDataArray encodedLength="{len(int_b64)}">',
                '            <cvParam cvRef="MS" accession="MS:1000521" name="32-bit float"/>',
                f'            <cvParam cvRef="MS" accession="{comp_acc}" name="{comp_name}"/>',
                '            <cvParam cvRef="MS" accession="MS:1000515" name="intensity array" unitCvRef="MS" unitAccession="MS:1000131" unitName="number of detector counts"/>',
                f"            <binary>{int_b64}</binary>",
                "          </binaryDataArray>",
                "        </binaryDataArrayList>",
                "      </spectrum>",
            ]
        )
        spec_idx += 1

    lines.extend(["    </spectrumList>", "  </run>", "</mzML>"])
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def _looks_like_profile_scan(mz: np.ndarray, intensity: np.ndarray) -> bool:
    """Fast heuristic detecting profile-mode scans (zero-padded baseline or dense uniform m/z grid)."""
    n = mz.size
    if n < 500:
        return False
    # Zero-intensity padding is a definitive signature of profile spectra in mzML/Parquet exports.
    if float(np.mean(intensity <= 0.0)) > 0.05:
        return True
    if n >= 3000:
        dmz = np.diff(mz)
        if dmz.size > 0 and float(np.mean(dmz < 0.005)) > 0.35:
            return True
    return False


def _parse_iso_timestamp(ts: Any) -> datetime | None:
    if ts is None:
        return None
    s = str(ts).strip()
    if not s or s.lower() in {"nan", "none", "nat", "-infinity", "infinity"}:
        return None
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        return None


def read_parquet_run(
    source: Path | str | bytes | io.BytesIO,
    *,
    run_id: str | None = None,
    load_ms2: bool = True,
    min_intensity: float = 0.0,
    is_profile_hint: bool | None = None,
    polarity: str = "unknown",
    instrument_model: str = "unknown",
    mass_analyzer: str = "unknown",
    start_timestamp: datetime | str | None = None,
    role: InjectionRole | None = None,
    dilution_factor: float | None = None,
) -> MS1Run:
    """Read a ZSTD Parquet LC-MS run (`corpus-v0.4.0` v0.1.0 or v0.2.0 schema) directly into an MS1Run.

    Supports both:
      - `subset-v0.1.0` schema (MS1-only, no `ms_level` column)
      - `subset-v0.2.0` schema (MS1 + DDA/DIA MS2 with `ms_level`, `precursor_mz`, `precursor_charge`)

    Automatically centroids profile-mode scans via `_centroid_profile_scan`, removes zero/negative
    intensities, sorts centroids by ascending m/z, and orders MS1 scans by ascending `rt_s`.
    """
    import pyarrow.parquet as pq

    filepath: Path | None = None
    if isinstance(source, (bytes, bytearray)):
        pf = pq.ParquetFile(io.BytesIO(source))
    elif isinstance(source, io.BytesIO):
        source.seek(0)
        pf = pq.ParquetFile(source)
    else:
        filepath = Path(source)
        pf = pq.ParquetFile(filepath)

    avail = set(pf.schema_arrow.names)
    cols = [c for c in ("scan_id", "ms_level", "precursor_mz", "rt_s", "rt", "rt_unit", "mz_array", "intensity_array") if c in avail]
    table = pf.read(columns=cols)

    n_rows = table.num_rows
    if n_rows == 0:
        rid = run_id or (filepath.stem if filepath is not None else "empty_run")
        inferred_role, inferred_dil = infer_injection_role(rid)
        return MS1Run(
            run_id=rid,
            filepath=filepath,
            scan_rts_sec=np.empty(0, dtype=np.float64),
            scan_offsets=np.zeros(1, dtype=np.int64),
            mz=np.empty(0, dtype=np.float64),
            intensity=np.empty(0, dtype=np.float32),
            polarity=polarity,
            instrument_model=instrument_model,
            mass_analyzer=mass_analyzer,
            start_timestamp=start_timestamp if isinstance(start_timestamp, datetime) else _parse_iso_timestamp(start_timestamp),
            role=role or inferred_role,
            dilution_factor=dilution_factor if dilution_factor is not None else inferred_dil,
        )

    scan_ids = table["scan_id"].to_numpy(zero_copy_only=False) if "scan_id" in avail else np.arange(1, n_rows + 1, dtype=np.int32)
    ms_levels = table["ms_level"].to_numpy(zero_copy_only=False) if "ms_level" in avail else np.ones(n_rows, dtype=np.uint8)
    prec_mzs = table["precursor_mz"].to_numpy(zero_copy_only=False) if "precursor_mz" in avail else None

    if "rt_s" in avail:
        rt_sec = np.asarray(table["rt_s"].to_numpy(zero_copy_only=False), dtype=np.float64)
    elif "rt" in avail:
        rt_sec = np.asarray(table["rt"].to_numpy(zero_copy_only=False), dtype=np.float64)
        if "rt_unit" in avail:
            units = table["rt_unit"].to_pylist()
            if units and any(str(u).lower().startswith("min") for u in units[:5]):
                rt_sec = rt_sec * 60.0
    else:
        rt_sec = np.arange(n_rows, dtype=np.float64)

    mz_list_arr = table["mz_array"].combine_chunks()
    int_list_arr = table["intensity_array"].combine_chunks()
    mz_all_vals = np.asarray(mz_list_arr.values.to_numpy(zero_copy_only=False), dtype=np.float64)
    int_all_vals = np.asarray(int_list_arr.values.to_numpy(zero_copy_only=False), dtype=np.float32)
    mz_offs = np.asarray(mz_list_arr.offsets.to_numpy(zero_copy_only=False), dtype=np.int64)
    int_offs = np.asarray(int_list_arr.offsets.to_numpy(zero_copy_only=False), dtype=np.int64)

    rts_list: list[float] = []
    mz_chunks: list[np.ndarray] = []
    int_chunks: list[np.ndarray] = []
    ms2_spectra: list[MS2Spectrum] = []
    was_profile = bool(is_profile_hint) if is_profile_hint is not None else False
    profile_checked = is_profile_hint is not None

    for i in range(n_rows):
        lvl = int(ms_levels[i])
        if lvl != 1 and (not load_ms2 or lvl != 2):
            continue
        rt_i = float(rt_sec[i])
        if not np.isfinite(rt_i):
            continue

        m0, m1 = int(mz_offs[i]), int(mz_offs[i + 1])
        i0, i1 = int(int_offs[i]), int(int_offs[i + 1])
        n_pts = min(m1 - m0, i1 - i0)
        if n_pts <= 0:
            if lvl == 1:
                rts_list.append(rt_i)
                mz_chunks.append(np.empty(0, dtype=np.float64))
                int_chunks.append(np.empty(0, dtype=np.float32))
            continue

        mz_arr = mz_all_vals[m0 : m0 + n_pts]
        int_arr = int_all_vals[i0 : i0 + n_pts]

        if n_pts > 1 and np.any(mz_arr[1:] < mz_arr[:-1]):
            ord_idx = np.argsort(mz_arr, kind="mergesort")
            mz_arr = mz_arr[ord_idx]
            int_arr = int_arr[ord_idx]

        if lvl == 1:
            if not profile_checked and mz_arr.size >= 500:
                was_profile = _looks_like_profile_scan(mz_arr, int_arr)
                profile_checked = True
            use_prof = was_profile or (is_profile_hint is None and _looks_like_profile_scan(mz_arr, int_arr))
            if use_prof:
                was_profile = True
                mz_arr, int_arr = _centroid_profile_scan(mz_arr, int_arr, min_intensity=min_intensity)
            keep = np.isfinite(mz_arr) & np.isfinite(int_arr) & (int_arr > min_intensity) & (mz_arr > 0.0)
            mz_arr = mz_arr[keep]
            int_arr = int_arr[keep]
            rts_list.append(rt_i)
            mz_chunks.append(mz_arr)
            int_chunks.append(int_arr)
        elif lvl == 2 and load_ms2:
            pmz = float(prec_mzs[i]) if prec_mzs is not None else float("nan")
            if not np.isfinite(pmz) or pmz <= 0.0:
                continue
            if _looks_like_profile_scan(mz_arr, int_arr):
                mz_arr, int_arr = _centroid_profile_scan(mz_arr, int_arr, min_intensity=0.0)
            keep = np.isfinite(mz_arr) & np.isfinite(int_arr) & (int_arr > 0.0) & (mz_arr > 0.0)
            if bool(np.any(keep)):
                ms2_spectra.append(
                    MS2Spectrum(
                        scan_idx=int(scan_ids[i]),
                        rt_sec=rt_i,
                        precursor_mz=pmz,
                        mz=mz_arr[keep],
                        intensity=int_arr[keep],
                    )
                )

    rts = np.asarray(rts_list, dtype=np.float64)
    if rts.size > 1 and np.any(np.diff(rts) < 0.0):
        order = np.argsort(rts, kind="mergesort")
        rts = rts[order]
        mz_chunks = [mz_chunks[i] for i in order]
        int_chunks = [int_chunks[i] for i in order]

    lengths = np.fromiter((c.size for c in mz_chunks), dtype=np.int64, count=len(mz_chunks))
    offsets = np.empty(lengths.size + 1, dtype=np.int64)
    offsets[0] = 0
    if lengths.size > 0:
        np.cumsum(lengths, out=offsets[1:])
    mz_flat = np.concatenate(mz_chunks) if offsets[-1] > 0 else np.empty(0, dtype=np.float64)
    int_flat = np.concatenate(int_chunks) if offsets[-1] > 0 else np.empty(0, dtype=np.float32)

    rid = run_id
    if not rid:
        rid = filepath.name if filepath is not None else "parquet_run"
        for suffix in (".parquet", ".gz", ".mzml", ".mzML", ".mzxml", ".mzXML"):
            if rid.endswith(suffix):
                rid = rid[: -len(suffix)]

    inferred_role, inferred_dil = infer_injection_role(rid)
    pol_norm = polarity.lower().strip()
    if pol_norm in ("pos", "positive", "+"):
        pol_norm = "positive"
    elif pol_norm in ("neg", "negative", "-"):
        pol_norm = "negative"
    else:
        pol_norm = "unknown"

    an_norm = mass_analyzer.lower().strip()
    if an_norm == "tof":
        an_norm = "qtof"
    if an_norm == "unknown" and instrument_model != "unknown":
        an_norm = infer_mass_analyzer(instrument_model)

    return MS1Run(
        run_id=rid,
        filepath=filepath,
        scan_rts_sec=rts,
        scan_offsets=offsets,
        mz=mz_flat,
        intensity=int_flat,
        polarity=pol_norm,
        instrument_model=instrument_model,
        mass_analyzer=an_norm,
        start_timestamp=start_timestamp if isinstance(start_timestamp, datetime) else _parse_iso_timestamp(start_timestamp),
        role=role or inferred_role,
        dilution_factor=dilution_factor if dilution_factor is not None else inferred_dil,
        was_profile=was_profile,
        ms2_spectra=ms2_spectra,
    )


def write_parquet_run(
    run: MS1Run,
    output_path: Path | str,
    *,
    robust_key: str | None = None,
    row_group_size: int = 2000,
) -> Path:
    """Write an MS1Run (+ optional MS2 spectra) in the exact `corpus-v0.4.0` v0.2.0 ZSTD Parquet schema."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    rkey = robust_key or f"{run.run_id}.mzML"

    rows_rt: list[float] = []
    rows_lvl: list[int] = []
    rows_pmz: list[float] = []
    rows_pchg: list[int] = []
    rows_mz: list[np.ndarray] = []
    rows_int: list[np.ndarray] = []

    for s in range(run.n_scans):
        mz_s, int_s = run.scan_slice(s)
        rows_rt.append(float(run.scan_rts_sec[s]))
        rows_lvl.append(1)
        rows_pmz.append(float("nan"))
        rows_pchg.append(0)
        rows_mz.append(np.asarray(mz_s, dtype=np.float64))
        rows_int.append(np.asarray(int_s, dtype=np.float64))

    for ms2 in run.ms2_spectra:
        rows_rt.append(float(ms2.rt_sec))
        rows_lvl.append(2)
        rows_pmz.append(float(ms2.precursor_mz))
        rows_pchg.append(0)
        rows_mz.append(np.asarray(ms2.mz, dtype=np.float64))
        rows_int.append(np.asarray(ms2.intensity, dtype=np.float64))

    order = np.argsort(np.asarray(rows_rt, dtype=np.float64), kind="mergesort")
    n = len(order)
    rt_s_arr = [rows_rt[i] for i in order]
    mz_list = [rows_mz[i] for i in order]
    int_list = [rows_int[i] for i in order]
    tic_arr = [float(np.sum(a)) if a.size > 0 else 0.0 for a in int_list]
    n_peaks_arr = [int(a.size) for a in mz_list]

    schema = pa.schema(
        [
            ("robust_key", pa.string()),
            ("scan_id", pa.int32()),
            ("ms_level", pa.uint8()),
            ("precursor_mz", pa.float64()),
            ("precursor_charge", pa.int16()),
            ("rt", pa.float64()),
            ("rt_unit", pa.string()),
            ("rt_s", pa.float64()),
            ("tic", pa.float64()),
            ("mz_array", pa.list_(pa.float64())),
            ("intensity_array", pa.list_(pa.float64())),
            ("n_peaks", pa.int32()),
        ]
    )
    table = pa.table(
        {
            "robust_key": pa.array([rkey] * n, type=pa.string()),
            "scan_id": pa.array(np.arange(1, n + 1, dtype=np.int32), type=pa.int32()),
            "ms_level": pa.array([rows_lvl[i] for i in order], type=pa.uint8()),
            "precursor_mz": pa.array([rows_pmz[i] for i in order], type=pa.float64()),
            "precursor_charge": pa.array([rows_pchg[i] for i in order], type=pa.int16()),
            "rt": pa.array(rt_s_arr, type=pa.float64()),
            "rt_unit": pa.array(["second"] * n, type=pa.string()),
            "rt_s": pa.array(rt_s_arr, type=pa.float64()),
            "tic": pa.array(tic_arr, type=pa.float64()),
            "mz_array": pa.array(mz_list, type=pa.list_(pa.float64())),
            "intensity_array": pa.array(int_list, type=pa.list_(pa.float64())),
            "n_peaks": pa.array(n_peaks_arr, type=pa.int32()),
        },
        schema=schema,
    )
    pq.write_table(table, out, compression="zstd", row_group_size=row_group_size)
    return out
