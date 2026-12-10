"""Study-level S3/local dataset, strict study-level splitting, and study-aware batch sampling.

GUARDRAIL: Samples are NEVER split randomly across train/val/test. Entire studies (`study_id`)
are partitioned atomically so validation and test metrics always evaluate zero-shot cross-study
generalization.
"""

from __future__ import annotations

import gc
import hashlib
import json
import multiprocessing as mp
import os
import random
import shutil
import tempfile
from collections import OrderedDict, defaultdict
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, Sampler

from chromafm.corpus.schema import InjectionRole
from chromafm.corpus.worker import _parse_s3_uri, s3_download_file, s3_object_exists
from chromafm.extractor.io import infer_injection_role
from chromafm.model.tokenizer import SampleFeatureTokens, tokenize_extracted_assay
from chromafm.model.twin_eval import canonicalize_tissue_matrix, is_same_matrix_pair, load_run_tissue_map

_TRAIN_ARTIFACTS = ("features.parquet", "eic_patches.npz", "runs_metadata.parquet", "ms2_embeddings.parquet")


def load_alignment_cluster_map(
    corpus_location: str,
    *,
    allowed_studies: set[str] | None = None,
    cache_dir: Path | str = "/tmp/chromafm_train_cache",
) -> dict[tuple[str, str], int]:
    """Load `cross_study_alignment_pairs.parquet` and assign union-find chemical cluster IDs.

    STRICT GUARDRAIL: When `allowed_studies` is set (e.g. train split), drops any pair touching a
    held-out validation/test study so zero cross-split leakage occurs.
    """
    if corpus_location.startswith("s3://"):
        uri = f"{corpus_location.rstrip('/')}/cross_study_alignment_pairs.parquet"
        if not s3_object_exists(uri):
            return {}
        p = Path(cache_dir) / "cross_study_alignment_pairs.parquet"
        s3_download_file(uri, p)
    else:
        p = Path(corpus_location) / "cross_study_alignment_pairs.parquet"
        if not p.exists():
            return {}

    df = pd.read_parquet(p)
    if df.empty:
        return {}
    if allowed_studies is not None:
        df = df[df["study_a"].isin(allowed_studies) & df["study_b"].isin(allowed_studies)]
        if df.empty:
            return {}

    parent: dict[tuple[str, str], tuple[str, str]] = {}

    def _find(x: tuple[str, str]) -> tuple[str, str]:
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    def _union(a: tuple[str, str], b: tuple[str, str]) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    nodes: set[tuple[str, str]] = set()
    for row in df.itertuples(index=False):
        na = (str(row.unit_a), str(row.feature_a))
        nb = (str(row.unit_b), str(row.feature_b))
        nodes.add(na)
        nodes.add(nb)
        _union(na, nb)

    root_to_cid: dict[tuple[str, str], int] = {}
    out: dict[tuple[str, str], int] = {}
    for nd in sorted(nodes):
        rt = _find(nd)
        if rt not in root_to_cid:
            root_to_cid[rt] = len(root_to_cid)
        out[nd] = root_to_cid[rt]
    return out


def split_studies_strict(
    study_ids: list[str],
    *,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    seed: int = 42,
) -> dict[str, set[str]]:
    """Deterministically partition unique study_ids into disjoint train / val / test sets."""
    unique_ids = sorted(set(study_ids))
    if not unique_ids:
        return {"train": set(), "val": set(), "test": set()}

    # Deterministic hash shuffle so adding a new study minimally perturbs existing assignments
    ranked = sorted(
        unique_ids,
        key=lambda sid: hashlib.sha256(f"{seed}:{sid}".encode()).hexdigest(),
    )
    n = len(ranked)
    if n == 1:
        return {"train": set(ranked), "val": set(), "test": set()}
    if n == 2:
        return {"train": {ranked[0]}, "val": {ranked[1]}, "test": set()}

    n_test = max(1, int(round(n * test_frac))) if test_frac > 0 else 0
    n_val = max(1, int(round(n * val_frac))) if val_frac > 0 else 0
    while n_train := (n - n_val - n_test):
        if n_train >= 1:
            break
        if n_test > 0:
            n_test -= 1
        elif n_val > 0:
            n_val -= 1

    test_set = set(ranked[:n_test])
    val_set = set(ranked[n_test : n_test + n_val])
    train_set = set(ranked[n_test + n_val :])
    return {"train": train_set, "val": val_set, "test": test_set}


def sync_corpus_for_training(
    corpus_location: str,
    cache_dir: Path | str = "/tmp/chromafm_train_cache",
) -> list[Path]:
    """Return local assay directories ready for streaming tokenization without filling local disk.

    For S3 corpora, writes lightweight `_s3_manifest.json` pointers + downloads only tiny
    `runs_metadata.parquet` files (~15 KB each). Giant raw artifacts (`eic_patches.npz`,
    `features.parquet`, `ms2_embeddings.parquet`) are streamed per-assay on demand during
    token-shard construction and deleted immediately after compact `.pt` shard creation (~14x less disk!).
    """
    if not corpus_location.startswith("s3://"):
        root = Path(corpus_location)
        if not root.exists():
            return []
        found = {p.parent for p in root.glob("*/features.parquet")} | {
            p.parent for p in root.glob("*/_s3_manifest.json")
        }
        return sorted(found)

    import boto3  # type: ignore[import-not-found]

    bucket, base_key = _parse_s3_uri(corpus_location)
    prefix = f"{base_key}/" if base_key else ""
    client = boto3.client("s3")
    paginator = client.get_paginator("list_objects_v2")

    unit_keys: dict[str, dict[str, tuple[str, int]]] = defaultdict(dict)
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            key = str(obj["Key"])
            if "/_logs/" in key or "/_ledgers/" in key or "/_skipped/" in key:
                continue
            fname = key.rsplit("/", 1)[-1]
            if fname in _TRAIN_ARTIFACTS:
                unit_id = key.rsplit("/", 2)[-2]
                unit_keys[unit_id][fname] = (f"s3://{bucket}/{key}", int(obj.get("Size", 0)))

    croot = Path(cache_dir)
    croot.mkdir(parents=True, exist_ok=True)
    local_dirs: list[Path] = []
    meta_dl_tasks: list[tuple[str, Path]] = []
    for unit_id in sorted(unit_keys):
        files = unit_keys[unit_id]
        if "features.parquet" not in files:
            continue
        udir = croot / unit_id
        udir.mkdir(parents=True, exist_ok=True)
        manifest = {fname: {"uri": uri, "size": remote_sz} for fname, (uri, remote_sz) in files.items()}
        (udir / "_s3_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        # Eagerly sync only the tiny runs_metadata.parquet (~15 KB) for visualization & ontology lookups.
        if "runs_metadata.parquet" in files:
            uri, remote_sz = files["runs_metadata.parquet"]
            dst = udir / "runs_metadata.parquet"
            if not dst.exists() or dst.stat().st_size == 0 or (remote_sz > 0 and dst.stat().st_size != remote_sz):
                meta_dl_tasks.append((uri, dst))
        local_dirs.append(udir)
    if meta_dl_tasks:
        n_thr = min(16, len(meta_dl_tasks))
        with ThreadPoolExecutor(max_workers=n_thr) as pool:
            list(pool.map(lambda pair: s3_download_file(pair[0], pair[1]), meta_dl_tasks))
    return local_dirs


@dataclass(frozen=True)
class RunIndexEntry:
    """Lightweight metadata handle for a single run (holds zero feature arrays in RAM)."""

    run_id: str
    study_id: str
    assay_id: str
    unit_id: str
    biospecimen_id: str | None
    role: str
    phenotype_label: str | None
    cache_path: Path | None = None
    local_idx: int = 0
    n_tokens: int = 0
    matrix_id: str = ""


def _pack_assay_shard_v4(toks: list[SampleFeatureTokens]) -> dict[str, object]:
    """Pack an entire assay's runs into a deduplicated v4 shard (~10x smaller than per-run storage).

    Deduplicates assay-level feature metadata (`feature_ids`, `mz`, `kmd`, `dqs_score`, `isotope_features`)
    and 1024-d `DreaMS` MS2 embeddings into a single shared assay bank, while quantizing normalized
    [0, 1] EIC patches to uint8 (2x smaller than float16, <0.2% error).
    """
    if not toks:
        return {"format": "chromafm_shard_v4", "ms2_dim": 0, "iso_dim": 0, "runs": []}

    fid_to_idx: dict[str, int] = {}
    bank_fids: list[str] = []
    bank_mz: list[float] = []
    bank_kmd: list[float] = []
    bank_dqs: list[float] = []
    bank_iso: list[np.ndarray] = []
    ms2_vecs: list[np.ndarray] = []
    feat_to_ms2_list: list[int] = []
    ms2_dim = 0
    iso_dim = 0

    for tok in toks:
        if tok.isotope_features is not None and tok.isotope_features.ndim == 2:
            iso_dim = int(tok.isotope_features.shape[1])
            break
    for tok in toks:
        if tok.paired_ms2_embeddings is not None and tok.paired_ms2_embeddings.ndim == 2:
            ms2_dim = int(tok.paired_ms2_embeddings.shape[1])
            break

    runs_out: list[dict[str, object]] = []
    for tok in toks:
        m = int(tok.mz.shape[0])
        fids = tok.feature_ids if tok.feature_ids is not None else [f"F{j}" for j in range(m)]
        feat_idx = np.empty(m, dtype=np.int32)
        for j in range(m):
            fid = str(fids[j])
            b_idx = fid_to_idx.get(fid)
            if b_idx is None:
                b_idx = len(bank_fids)
                fid_to_idx[fid] = b_idx
                bank_fids.append(fid)
                bank_mz.append(float(tok.mz[j]))
                bank_kmd.append(float(tok.kmd[j]) if tok.kmd is not None else 0.0)
                bank_dqs.append(float(tok.dqs_score[j]))
                if iso_dim > 0:
                    if tok.isotope_features is not None:
                        bank_iso.append(tok.isotope_features[j].astype(np.float16, copy=False))
                    else:
                        bank_iso.append(np.zeros(iso_dim, dtype=np.float16))
                ms2_row = -1
                if (
                    ms2_dim > 0
                    and tok.paired_ms2_embeddings is not None
                    and tok.paired_ms2_mask is not None
                    and bool(tok.paired_ms2_mask[j])
                ):
                    ms2_row = len(ms2_vecs)
                    ms2_vecs.append(tok.paired_ms2_embeddings[j].astype(np.float16, copy=False))
                feat_to_ms2_list.append(ms2_row)
            feat_idx[j] = b_idx

        eic_u8: np.ndarray | None = None
        if tok.eic_patches is not None:
            eic_u8 = np.rint(np.clip(tok.eic_patches, 0.0, 1.0) * 255.0).astype(np.uint8)

        runs_out.append(
            {
                "run_id": tok.run_id,
                "study_id": tok.study_id,
                "assay_id": tok.assay_id,
                "unit_id": tok.unit_id,
                "feat_idx": feat_idx,
                "relative_rt": tok.relative_rt.astype(np.float16),
                "normalized_abundance": tok.normalized_abundance.astype(np.float16),
                "intensity_rank": (
                    tok.intensity_rank.astype(np.float16)
                    if tok.intensity_rank is not None
                    else np.full(m, 0.5, dtype=np.float16)
                ),
                "eic_patches_u8": eic_u8,
                "modality_ids": tok.modality_ids,
                "biospecimen_id": tok.biospecimen_id,
                "role": tok.role,
                "phenotype_label": tok.phenotype_label,
            }
        )

    ms2_bank = np.stack(ms2_vecs, axis=0).astype(np.float16) if ms2_vecs else None
    iso_bank = np.stack(bank_iso, axis=0).astype(np.float16) if bank_iso else None
    return {
        "format": "chromafm_shard_v4",
        "ms2_dim": ms2_dim,
        "iso_dim": iso_dim,
        "feature_ids": bank_fids,
        "mz": np.asarray(bank_mz, dtype=np.float32),
        "kmd": np.asarray(bank_kmd, dtype=np.float16),
        "dqs_score": np.asarray(bank_dqs, dtype=np.float16),
        "isotope_features": iso_bank,
        "ms2_bank": ms2_bank,
        "feat_to_ms2": np.asarray(feat_to_ms2_list, dtype=np.int32),
        "runs": runs_out,
    }


def _unpack_shard_item(shard_obj: object, local_idx: int) -> SampleFeatureTokens:
    """Unpack one run from either a v4 deduplicated assay-bank shard or a legacy v3 list shard."""
    if isinstance(shard_obj, list):
        return _unpack_token_compact(shard_obj[local_idx])

    assert isinstance(shard_obj, dict)
    rec = shard_obj["runs"][local_idx]  # type: ignore[index]
    fidx = np.asarray(rec["feat_idx"], dtype=np.int32)
    bank_fids: list[str] = shard_obj["feature_ids"]  # type: ignore[assignment]
    sel_fids = [bank_fids[int(i)] for i in fidx.tolist()]

    mz = np.asarray(shard_obj["mz"], dtype=np.float32)[fidx]
    kmd = np.asarray(shard_obj["kmd"], dtype=np.float32)[fidx]
    dqs = np.asarray(shard_obj["dqs_score"], dtype=np.float32)[fidx]
    iso_bank = shard_obj.get("isotope_features")
    iso = np.asarray(iso_bank[fidx], dtype=np.float32) if iso_bank is not None else None

    eic_u8 = rec.get("eic_patches_u8")
    eic = (np.asarray(eic_u8, dtype=np.float32) / 255.0) if eic_u8 is not None else None

    ms2_idx: np.ndarray | None = None
    ms2_vals: np.ndarray | None = None
    ms2_bank = shard_obj.get("ms2_bank")
    if ms2_bank is not None:
        feat_to_ms2 = np.asarray(shard_obj["feat_to_ms2"], dtype=np.int32)
        rows = feat_to_ms2[fidx]
        nz = np.flatnonzero(rows >= 0)
        if nz.size > 0:
            ms2_idx = nz.astype(np.int32)
            ms2_vals = np.asarray(ms2_bank[rows[nz]], dtype=np.float16)

    irank_raw = rec.get("intensity_rank")
    irank = (
        np.asarray(irank_raw, dtype=np.float32)
        if irank_raw is not None
        else np.full(mz.shape[0], 0.5, dtype=np.float32)
    )

    return SampleFeatureTokens(
        run_id=str(rec["run_id"]),
        study_id=str(rec["study_id"]),
        assay_id=str(rec["assay_id"]),
        unit_id=str(rec["unit_id"]),
        feature_ids=sel_fids,
        mz=mz,
        kmd=kmd,
        relative_rt=np.asarray(rec["relative_rt"], dtype=np.float32),
        normalized_abundance=np.asarray(rec["normalized_abundance"], dtype=np.float32),
        intensity_rank=irank,
        dqs_score=dqs,
        eic_patches=eic,
        isotope_features=iso,
        paired_ms2_embeddings=None,
        paired_ms2_mask=None,
        ms2_sparse_idx=ms2_idx,
        ms2_sparse_vals=ms2_vals,
        modality_ids=rec.get("modality_ids"),  # type: ignore[arg-type]
        biospecimen_id=rec.get("biospecimen_id"),  # type: ignore[arg-type]
        role=str(rec.get("role") or "biological"),
        phenotype_label=rec.get("phenotype_label"),  # type: ignore[arg-type]
    )


def _extract_meta_records_from_shard(shard_obj: object) -> list[dict[str, object]]:
    """Build lightweight `.meta.json` index rows from either a v4 or legacy v3 shard."""
    meta_records: list[dict[str, object]] = []
    if isinstance(shard_obj, dict) and shard_obj.get("format") == "chromafm_shard_v4":
        ms2_d = int(shard_obj.get("ms2_dim", 0) or 0)
        iso_d = int(shard_obj.get("iso_dim", 0) or 0)
        mz_arr = shard_obj.get("mz")
        mz_sig = (
            f"{len(mz_arr)}:" + ",".join(f"{float(v):.4f}" for v in np.asarray(mz_arr)[:8])
            if mz_arr is not None
            else ""
        )
        for loc_i, rec in enumerate(shard_obj.get("runs", [])):  # type: ignore[arg-type]
            meta_records.append(
                {
                    "loc_i": loc_i,
                    "run_id": str(rec["run_id"]),
                    "study_id": str(rec["study_id"]),
                    "assay_id": str(rec["assay_id"]),
                    "unit_id": str(rec["unit_id"]),
                    "biospecimen_id": rec.get("biospecimen_id"),
                    "role": str(rec.get("role") or "biological"),
                    "phenotype_label": rec.get("phenotype_label"),
                    "ms2_dim": ms2_d,
                    "iso_dim": iso_d,
                    "mz_sig": mz_sig,
                }
            )
        return meta_records

    for loc_i, rec in enumerate(shard_obj):  # type: ignore[arg-type]
        iso_arr = rec.get("isotope_features")
        iso_d = (
            int(iso_arr.shape[1])
            if (iso_arr is not None and hasattr(iso_arr, "shape") and len(iso_arr.shape) == 2)
            else 0
        )
        mz_r = rec.get("mz")
        mz_sig = (
            f"{len(mz_r)}:" + ",".join(f"{float(v):.4f}" for v in np.asarray(mz_r)[:8])
            if mz_r is not None
            else ""
        )
        meta_records.append(
            {
                "loc_i": loc_i,
                "run_id": str(rec["run_id"]),
                "study_id": str(rec["study_id"]),
                "assay_id": str(rec["assay_id"]),
                "unit_id": str(rec["unit_id"]),
                "biospecimen_id": rec.get("biospecimen_id"),
                "role": str(rec.get("role") or "biological"),
                "phenotype_label": rec.get("phenotype_label"),
                "ms2_dim": int(rec.get("ms2_dim", 0) or 0),
                "iso_dim": iso_d,
                "mz_sig": mz_sig,
            }
        )
    return meta_records


def _pack_token_compact(tok: SampleFeatureTokens) -> dict[str, object]:
    """Pack SampleFeatureTokens into a compact float16 + sparse-MS2 dict (~200 KB/run)."""
    ms2_idx: np.ndarray | None = None
    ms2_vals: np.ndarray | None = None
    ms2_dim = 0
    if tok.paired_ms2_embeddings is not None and tok.paired_ms2_mask is not None:
        ms2_dim = int(tok.paired_ms2_embeddings.shape[1])
        nz = np.flatnonzero(tok.paired_ms2_mask)
        if nz.size > 0:
            ms2_idx = nz.astype(np.int32)
            ms2_vals = tok.paired_ms2_embeddings[nz].astype(np.float16)
    return {
        "run_id": tok.run_id,
        "study_id": tok.study_id,
        "assay_id": tok.assay_id,
        "unit_id": tok.unit_id,
        "feature_ids": tok.feature_ids,
        "mz": tok.mz.astype(np.float32),
        "kmd": tok.kmd.astype(np.float16) if tok.kmd is not None else None,
        "relative_rt": tok.relative_rt.astype(np.float16),
        "normalized_abundance": tok.normalized_abundance.astype(np.float16),
        "intensity_rank": tok.intensity_rank.astype(np.float16) if tok.intensity_rank is not None else None,
        "dqs_score": tok.dqs_score.astype(np.float16),
        "eic_patches": tok.eic_patches.astype(np.float16) if tok.eic_patches is not None else None,
        "isotope_features": tok.isotope_features.astype(np.float16) if tok.isotope_features is not None else None,
        "ms2_idx": ms2_idx,
        "ms2_vals": ms2_vals,
        "ms2_dim": ms2_dim,
        "modality_ids": tok.modality_ids,
        "biospecimen_id": tok.biospecimen_id,
        "role": tok.role,
        "phenotype_label": tok.phenotype_label,
    }


def _unpack_token_compact(d: dict[str, object]) -> SampleFeatureTokens:
    mz = np.asarray(d["mz"], dtype=np.float32)
    ms2_idx = np.asarray(d["ms2_idx"], dtype=np.int32) if d.get("ms2_idx") is not None else None
    ms2_vals = np.asarray(d["ms2_vals"], dtype=np.float16) if d.get("ms2_vals") is not None else None
    return SampleFeatureTokens(
        run_id=str(d["run_id"]),
        study_id=str(d["study_id"]),
        assay_id=str(d["assay_id"]),
        unit_id=str(d["unit_id"]),
        feature_ids=d.get("feature_ids"),  # type: ignore[arg-type]
        mz=mz,
        kmd=np.asarray(d["kmd"], dtype=np.float32) if d.get("kmd") is not None else None,
        relative_rt=np.asarray(d["relative_rt"], dtype=np.float32),
        normalized_abundance=np.asarray(d["normalized_abundance"], dtype=np.float32),
        intensity_rank=(
            np.asarray(d["intensity_rank"], dtype=np.float32)
            if d.get("intensity_rank") is not None
            else np.full(mz.shape[0], 0.5, dtype=np.float32)
        ),
        dqs_score=np.asarray(d["dqs_score"], dtype=np.float32),
        eic_patches=np.asarray(d["eic_patches"], dtype=np.float32) if d.get("eic_patches") is not None else None,
        isotope_features=np.asarray(d["isotope_features"], dtype=np.float32) if d.get("isotope_features") is not None else None,
        paired_ms2_embeddings=None,
        paired_ms2_mask=None,
        ms2_sparse_idx=ms2_idx,
        ms2_sparse_vals=ms2_vals,
        modality_ids=d.get("modality_ids"),  # type: ignore[arg-type]
        biospecimen_id=d.get("biospecimen_id"),  # type: ignore[arg-type]
        role=str(d.get("role") or "biological"),
        phenotype_label=d.get("phenotype_label"),  # type: ignore[arg-type]
    )


class ChromaFMDataset(Dataset[SampleFeatureTokens]):
    """In-memory tokenized dataset of LC-MS1 runs with strict study-level metadata indexing."""

    def __init__(self, samples: list[SampleFeatureTokens]) -> None:
        self.samples = list(samples)
        self.index_entries = [
            RunIndexEntry(
                run_id=s.run_id,
                study_id=s.study_id,
                assay_id=s.assay_id,
                unit_id=s.unit_id or f"{s.study_id}__{s.assay_id}",
                biospecimen_id=s.biospecimen_id,
                role=s.role,
                phenotype_label=s.phenotype_label,
                local_idx=i,
                n_tokens=int(s.mz.shape[0]),
                matrix_id=canonicalize_tissue_matrix(None, s.assay_id),
            )
            for i, s in enumerate(self.samples)
        ]
        self._build_vocab()

    def _build_vocab(self) -> None:
        self.study_to_int: dict[str, int] = {}
        self.assay_to_int: dict[str, int] = {}
        self.bio_to_int: dict[tuple[str, str], int] = {}
        self.pheno_to_int: dict[tuple[str, str], int] = {}
        self.matrix_to_int: dict[str, int] = {"": 0}
        self.run_matrix_int: dict[tuple[str, str], int] = {}

        for e in self.index_entries:
            if e.study_id not in self.study_to_int:
                self.study_to_int[e.study_id] = len(self.study_to_int)
            akey = f"{e.study_id}__{e.assay_id}"
            if akey not in self.assay_to_int:
                self.assay_to_int[akey] = len(self.assay_to_int)
            if e.biospecimen_id:
                bkey = (e.study_id, e.biospecimen_id)
                if bkey not in self.bio_to_int:
                    self.bio_to_int[bkey] = len(self.bio_to_int)
            if e.phenotype_label:
                pkey = (e.study_id, e.phenotype_label.lower())
                if pkey not in self.pheno_to_int:
                    self.pheno_to_int[pkey] = len(self.pheno_to_int)
            m_tag = e.matrix_id or ""
            if m_tag not in self.matrix_to_int:
                self.matrix_to_int[m_tag] = len(self.matrix_to_int)
            self.run_matrix_int[(e.unit_id, e.run_id)] = self.matrix_to_int[m_tag]

    @classmethod
    def from_assay_dirs(
        cls,
        assay_dirs: list[Path],
        *,
        allowed_studies: set[str] | None = None,
        max_tokens: int = 1024,
        min_dqs: float = 0.35,
    ) -> ChromaFMDataset:
        all_samples: list[SampleFeatureTokens] = []
        for adir in assay_dirs:
            study_guess = adir.name.split("__", 1)[0]
            if allowed_studies is not None and study_guess not in allowed_studies:
                continue
            toks = tokenize_extracted_assay(adir, max_tokens=max_tokens, min_dqs=min_dqs)
            if allowed_studies is not None:
                toks = [t for t in toks if t.study_id in allowed_studies]
            all_samples.extend(toks)
        return cls(all_samples)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> SampleFeatureTokens:
        return self.samples[idx]

    @property
    def ms2_embed_dim(self) -> int:
        for s in self.samples:
            if s.paired_ms2_embeddings is not None and s.paired_ms2_embeddings.ndim == 2:
                return int(s.paired_ms2_embeddings.shape[1])
        return 1024

    @property
    def iso_feature_dim(self) -> int:
        for s in self.samples:
            if s.isotope_features is not None and s.isotope_features.ndim == 2:
                return int(s.isotope_features.shape[1])
        return 12


def _manifest_sig(adir: Path) -> str:
    """Compute a compact S3 content signature from `_s3_manifest.json` (detects new DreaMS embeddings)."""
    mp_path = adir / "_s3_manifest.json"
    if not mp_path.exists():
        return ""
    try:
        m = json.loads(mp_path.read_text(encoding="utf-8"))
        f_sz = int((m.get("features.parquet") or {}).get("size", 0))
        e_sz = int((m.get("eic_patches.npz") or {}).get("size", 0))
        ms2_sz = int((m.get("ms2_embeddings.parquet") or {}).get("size", 0))
        return f"f{f_sz}:e{e_sz}:m{ms2_sz}:v5"
    except Exception:
        return ""


def _build_token_shard_worker(
    args: tuple[str, str, str, int, float, bool, str],
) -> None:
    """Worker-safe helper to stream one assay from S3 (if needed), tokenize to `.pt`, and purge raw files."""
    adir_s, shard_s, meta_s, max_tokens, min_dqs, deduplicate_compounds, s3_sig = args
    adir = Path(adir_s)
    shard_p = Path(shard_s)
    meta_p = Path(meta_s)
    manifest_p = adir / "_s3_manifest.json"

    tmp_stage: Path | None = None
    try:
        if manifest_p.exists():
            manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
            tmp_stage = Path(tempfile.mkdtemp(prefix=f"cfm_{adir.name[:24]}_"))
            stage_unit = tmp_stage / adir.name
            stage_unit.mkdir(parents=True, exist_ok=True)
            for fname, info in manifest.items():
                dst = stage_unit / fname
                local_existing = adir / fname
                expected_sz = int(info.get("size", 0) or 0)
                if (
                    local_existing.exists()
                    and local_existing.stat().st_size > 0
                    and (expected_sz == 0 or local_existing.stat().st_size == expected_sz)
                ):
                    shutil.copy2(local_existing, dst)
                else:
                    s3_download_file(str(info["uri"]), dst)
            src_dir = stage_unit
        elif (adir / "features.parquet").exists():
            src_dir = adir
        else:
            return

        toks = tokenize_extracted_assay(
            src_dir,
            max_tokens=max_tokens,
            min_dqs=min_dqs,
            deduplicate_compounds=deduplicate_compounds,
        )
        shard_v4 = _pack_assay_shard_v4(toks)
        tmp_shard = shard_p.with_name(f"{shard_p.name}.tmp.{os.getpid()}")
        try:
            torch.save(shard_v4, tmp_shard)
            os.replace(tmp_shard, shard_p)
        except BaseException:
            tmp_shard.unlink(missing_ok=True)
            raise
        meta_records = _extract_meta_records_from_shard(shard_v4)
        meta_p.write_text(json.dumps({"s3_sig": s3_sig, "records": meta_records}), encoding="utf-8")

        # Clean up any legacy raw files left inside cache_dir/<unit_id> to keep disk footprint tiny!
        if manifest_p.exists():
            for heavy in ("features.parquet", "eic_patches.npz", "ms2_embeddings.parquet"):
                (adir / heavy).unlink(missing_ok=True)
    finally:
        if tmp_stage is not None:
            shutil.rmtree(tmp_stage, ignore_errors=True)


class DiskBackedChromaFMDataset(ChromaFMDataset):
    """Scalable LRU-cached disk-backed dataset supporting 50k-500k+ runs in < 2 GiB RAM.

    Pre-tokenizes each extracted assay once into a compact float16 + sparse-MS2 `.pt` shard
    and streams assays lazily on demand through a bounded LRU cache.
    """

    def __init__(
        self,
        index_entries: list[RunIndexEntry],
        *,
        ms2_dim: int = 1024,
        iso_dim: int = 12,
        max_cached_assays: int = 160,
    ) -> None:
        self.samples = []
        self.index_entries = list(index_entries)
        self._ms2_dim = ms2_dim
        self._iso_dim = iso_dim
        self._max_cached = max(4, max_cached_assays)
        self._lru: OrderedDict[Path, object] = OrderedDict()
        self._build_vocab()

    @classmethod
    def from_assay_dirs(
        cls,
        assay_dirs: list[Path],
        *,
        allowed_studies: set[str] | None = None,
        max_tokens: int = 1024,
        min_dqs: float = 0.35,
        deduplicate_compounds: bool = True,
        token_cache_dir: Path | str = "/tmp/chromafm_token_shards",
        max_cached_assays: int = 160,
    ) -> DiskBackedChromaFMDataset:
        troot = Path(token_cache_dir)
        troot.mkdir(parents=True, exist_ok=True)
        entries: list[RunIndexEntry] = []
        detected_ms2_dim = 0
        detected_iso_dim = 12 if deduplicate_compounds else 8
        mode_tag = "cmpdv3" if deduplicate_compounds else "ionv3"

        selected_dirs = [
            adir
            for adir in assay_dirs
            if allowed_studies is None or adir.name.split("__", 1)[0] in allowed_studies
        ]
        tissue_map = load_run_tissue_map(selected_dirs)

        # Build any missing/stale shards in parallel across CPU cores (spawn context is CUDA-safe).
        build_jobs: list[tuple[str, str, str, int, float, bool, str]] = []
        shard_pairs: list[tuple[Path, Path, Path, str]] = []
        for adir in selected_dirs:
            stem = f"{adir.name}_m{max_tokens}_d{int(round(min_dqs * 100))}_{mode_tag}_v4"
            shard_p = troot / f"{stem}.pt"
            meta_p = troot / f"{stem}.meta.json"
            s3_sig = _manifest_sig(adir)
            needs_build = not shard_p.exists()
            if not needs_build and s3_sig:
                cached_sig = ""
                if meta_p.exists():
                    try:
                        raw_m = json.loads(meta_p.read_text(encoding="utf-8"))
                        if isinstance(raw_m, dict):
                            cached_sig = str(raw_m.get("s3_sig") or "")
                    except Exception:
                        cached_sig = ""
                if cached_sig != s3_sig:
                    needs_build = True
            elif not needs_build:
                src_mtime = max(
                    (p.stat().st_mtime for p in (adir / "features.parquet", adir / "ms2_embeddings.parquet") if p.exists()),
                    default=0.0,
                )
                if shard_p.stat().st_mtime < src_mtime:
                    needs_build = True
            if needs_build:
                build_jobs.append((str(adir), str(shard_p), str(meta_p), max_tokens, min_dqs, deduplicate_compounds, s3_sig))
            shard_pairs.append((adir, shard_p, meta_p, s3_sig))

        if build_jobs:
            n_proc = min(12, len(build_jobs), max(1, (os.cpu_count() or 2) // 2))
            if n_proc >= 2 and len(build_jobs) >= 4:
                print(
                    f"  [dataset] streaming & tokenizing {len(build_jobs)} new/updated assays "
                    f"({n_proc} CPU workers, low-disk mode)...",
                    flush=True,
                )
                ctx = mp.get_context("spawn")
                with ProcessPoolExecutor(max_workers=n_proc, mp_context=ctx) as pool:
                    list(pool.map(_build_token_shard_worker, build_jobs))
            else:
                for job in build_jobs:
                    _build_token_shard_worker(job)

        seen_assay_content: set[tuple[str, tuple[str, ...], str]] = set()
        # Track (study_id, run_tuple) -> (shard_path, meta_path, s3_sig, feat_sig) so if a second assay
        # shares the exact same run_ids, we ALWAYS compare exact m/z signatures (backfilling legacy meta.json once!).
        seen_by_runs: dict[tuple[str, tuple[str, ...]], tuple[Path, Path, str, str]] = {}
        n_dup_assays_skipped = 0

        def _ensure_mz_sig(
            mrecs: list[dict[str, object]], sp: Path, mp: Path, sig_s3: str
        ) -> str:
            existing = str(mrecs[0].get("mz_sig") or "")
            if existing:
                return existing
            if sp.exists():
                try:
                    sh_obj = torch.load(sp, map_location="cpu", weights_only=False)
                    new_mrecs = _extract_meta_records_from_shard(sh_obj)
                    del sh_obj
                    if new_mrecs:
                        mp.write_text(json.dumps({"s3_sig": sig_s3, "records": new_mrecs}), encoding="utf-8")
                        return str(new_mrecs[0].get("mz_sig") or "")
                except Exception:
                    pass
            return sig_s3.split(":", 1)[0] if sig_s3 else ""

        for idx_a, (adir, shard_p, meta_p, s3_sig) in enumerate(shard_pairs, start=1):
            if not shard_p.exists():
                continue
            meta_records: list[dict[str, object]] | None = None
            if meta_p.exists() and meta_p.stat().st_mtime >= shard_p.stat().st_mtime:
                raw_m = json.loads(meta_p.read_text(encoding="utf-8"))
                meta_records = raw_m["records"] if isinstance(raw_m, dict) and "records" in raw_m else raw_m
            if meta_records is None:
                packed = torch.load(shard_p, map_location="cpu", weights_only=False)
                meta_records = _extract_meta_records_from_shard(packed)
                meta_p.write_text(json.dumps({"s3_sig": s3_sig, "records": meta_records}), encoding="utf-8")
                del packed

            # Deduplicate identical extractions under different assay IDs of the same study
            # (e.g. MW ST002109__AN003450/3451 or MTBLS11996 NEG/POS pointing to identical raw files).
            # Always checks exact m/z signature when two assays share identical run_ids so genuine
            # POS vs NEG assays with coincidentally matching basenames are NEVER dropped!
            if meta_records:
                study_0 = str(meta_records[0]["study_id"])
                run_tuple = tuple(sorted(str(mrec["run_id"]) for mrec in meta_records))
                if len(run_tuple) >= 2:
                    run_key = (study_0, run_tuple)
                    feat_sig = str(meta_records[0].get("mz_sig") or "")
                    if run_key in seen_by_runs:
                        prev_sp, prev_mp, prev_s3, prev_sig = seen_by_runs[run_key]
                        if not prev_sig:
                            prev_raw = json.loads(prev_mp.read_text(encoding="utf-8")) if prev_mp.exists() else {}
                            prev_mrecs = prev_raw["records"] if isinstance(prev_raw, dict) and "records" in prev_raw else []
                            prev_sig = _ensure_mz_sig(prev_mrecs, prev_sp, prev_mp, prev_s3) if prev_mrecs else ""
                            seen_by_runs[run_key] = (prev_sp, prev_mp, prev_s3, prev_sig)
                            if prev_sig:
                                seen_assay_content.add((study_0, run_tuple, prev_sig))
                        if not feat_sig:
                            feat_sig = _ensure_mz_sig(meta_records, shard_p, meta_p, s3_sig)
                        if feat_sig and (study_0, run_tuple, feat_sig) in seen_assay_content:
                            n_dup_assays_skipped += 1
                            continue
                        if feat_sig:
                            seen_assay_content.add((study_0, run_tuple, feat_sig))
                    else:
                        seen_by_runs[run_key] = (shard_p, meta_p, s3_sig, feat_sig)
                        if feat_sig:
                            seen_assay_content.add((study_0, run_tuple, feat_sig))

            for mrec in meta_records:
                sid = str(mrec["study_id"])
                if allowed_studies is not None and sid not in allowed_studies:
                    continue
                md = int(mrec.get("ms2_dim", 0) or 0)
                if md > 0:
                    detected_ms2_dim = md
                iso_d = int(mrec.get("iso_dim", 0) or 0)
                if iso_d > 0:
                    detected_iso_dim = iso_d
                raw_role = str(mrec.get("role") or "biological")
                run_id_str = str(mrec["run_id"])
                if raw_role == "pooled_qc":
                    # Re-check legacy cached shards so synthetic standard cocktails (e.g. QC_6mix)
                    # or dilution/blank runs never poison L5a pooled-QC invariance or evaluation,
                    # while preserving genuine pooled QCs spiked with an internal standard (`PooledQC*_istd_mix`).
                    low_rid = run_id_str.lower()
                    is_explicit_pooled = ("pooledqc" in low_rid or "pooled_qc" in low_rid) and ("dilut" not in low_rid)
                    if not is_explicit_pooled:
                        inferred_role, _ = infer_injection_role(run_id_str)
                        if inferred_role in (
                            InjectionRole.REFERENCE_STANDARD,
                            InjectionRole.DILUTION_QC,
                            InjectionRole.BLANK,
                        ):
                            raw_role = inferred_role.value
                mz_sig_str = str(mrec.get("mz_sig") or "")
                n_tok_est = max_tokens
                if ":" in mz_sig_str:
                    head_tok = mz_sig_str.split(":", 1)[0]
                    if head_tok.isdigit():
                        n_tok_est = min(int(head_tok), max_tokens)
                uid_str = str(mrec["unit_id"])
                aid_str = str(mrec["assay_id"])
                mat_str = canonicalize_tissue_matrix(tissue_map.get((uid_str, run_id_str)), aid_str)
                entries.append(
                    RunIndexEntry(
                        run_id=run_id_str,
                        study_id=sid,
                        assay_id=aid_str,
                        unit_id=uid_str,
                        biospecimen_id=mrec.get("biospecimen_id"),  # type: ignore[arg-type]
                        role=raw_role,
                        phenotype_label=mrec.get("phenotype_label"),  # type: ignore[arg-type]
                        cache_path=shard_p,
                        local_idx=int(mrec["loc_i"]),
                        n_tokens=n_tok_est,
                        matrix_id=mat_str,
                    )
                )
            if idx_a % 30 == 0 or idx_a == len(shard_pairs):
                gc.collect()
                dup_note = f", dedup_skipped={n_dup_assays_skipped}" if n_dup_assays_skipped else ""
                print(
                    f"  [dataset] indexed {idx_a}/{len(shard_pairs)} assays ({len(entries)} runs, mode={mode_tag}{dup_note})",
                    flush=True,
                )

        return cls(
            entries,
            ms2_dim=detected_ms2_dim or 1024,
            iso_dim=detected_iso_dim,
            max_cached_assays=max_cached_assays,
        )

    def __len__(self) -> int:
        return len(self.index_entries)

    def __getitem__(self, idx: int) -> SampleFeatureTokens:
        entry = self.index_entries[idx]
        assert entry.cache_path is not None
        shard_obj = self._lru.get(entry.cache_path)
        if shard_obj is None:
            shard_obj = torch.load(entry.cache_path, map_location="cpu", weights_only=False)
            self._lru[entry.cache_path] = shard_obj
            if len(self._lru) > self._max_cached:
                self._lru.popitem(last=False)
        else:
            self._lru.move_to_end(entry.cache_path)
        tok = _unpack_shard_item(shard_obj, entry.local_idx)
        tok.role = entry.role
        return tok

    @property
    def ms2_embed_dim(self) -> int:
        return self._ms2_dim

    @property
    def iso_feature_dim(self) -> int:
        return self._iso_dim


class StudyAwareBatchSampler(Sampler[list[int]]):
    """Sample mini-batches containing 2-4 distinct studies with multiple runs per study.

    Ensures every mini-batch naturally activates:
      - L4 Multi-Method Twin CLIP (same biospecimen across different assays in the same study),
      - L5a Pooled-QC dispersion minimization + L5b GRL study erasure (>=2 distinct studies),
      - L6 Strictly within-study phenotype contrast (multiple runs from the same assay).
    """

    def __init__(
        self,
        dataset: ChromaFMDataset,
        *,
        studies_per_batch: int = 2,
        samples_per_study: int = 8,
        batches_per_epoch: int | None = None,
        seed: int = 42,
        full_token_threshold: int = 0,
    ) -> None:
        self.dataset = dataset
        self.studies_per_batch = max(1, studies_per_batch)
        self.samples_per_study = max(2, samples_per_study)
        self.seed = seed
        self._epoch = 0
        self.full_token_threshold = max(0, int(full_token_threshold))

        self.by_study: dict[str, list[int]] = defaultdict(list)
        self.by_study_assay: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
        self.twins_by_study: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
        self.qcs_by_study_assay: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
        for idx, s in enumerate(dataset.index_entries):
            self.by_study[s.study_id].append(idx)
            self.by_study_assay[s.study_id][s.assay_id].append(idx)
            if s.biospecimen_id:
                self.twins_by_study[s.study_id][s.biospecimen_id].append(idx)
            if s.role == "pooled_qc":
                self.qcs_by_study_assay[s.study_id][s.assay_id].append(idx)
        # Keep only true multi-assay twin groups per study AND pre-index shared (assay1, assay2) pairs
        # (preferring cross-polarity POS <-> NEG pairs) so L4 gets dense 4-pair matched twin batches!
        self.twin_assay_pairs_by_study: dict[str, list[tuple[bool, str, str, list[tuple[list[int], list[int]]]]]] = {}
        for sid in list(self.twins_by_study):
            valid_grps = {
                bid: idxs
                for bid, idxs in self.twins_by_study[sid].items()
                if len({dataset.index_entries[i].assay_id for i in idxs}) >= 2
            }
            self.twins_by_study[sid] = valid_grps
            if not valid_grps:
                continue
            pair_map: dict[tuple[str, str], list[tuple[list[int], list[int]]]] = defaultdict(list)
            for idxs in valid_grps.values():
                by_a: dict[str, list[int]] = defaultdict(list)
                for i in idxs:
                    by_a[dataset.index_entries[i].assay_id].append(i)
                a_keys = sorted(by_a.keys())
                for ii in range(len(a_keys)):
                    for jj in range(ii + 1, len(a_keys)):
                        # Strictly enforce SAME biological matrix for technical twin pairs (never pair CSF<->Plasma!)
                        ia_list = by_a[a_keys[ii]]
                        ib_list = by_a[a_keys[jj]]
                        ma = dataset.index_entries[ia_list[0]].matrix_id
                        ib_same = [j for j in ib_list if is_same_matrix_pair(ma, dataset.index_entries[j].matrix_id)]
                        if ib_same:
                            pair_map[(a_keys[ii], a_keys[jj])].append((ia_list, ib_same))
            pair_list: list[tuple[bool, str, str, list[tuple[list[int], list[int]]]]] = []
            for (a1, a2), bios_list in pair_map.items():
                if len(bios_list) >= 2:
                    l1, l2 = a1.lower(), a2.lower()
                    is_xpol = (("pos" in l1 and "neg" in l2) or ("neg" in l1 and "pos" in l2))
                    pair_list.append((is_xpol, a1, a2, bios_list))
            if pair_list:
                self.twin_assay_pairs_by_study[sid] = pair_list

        # Keep only genuine Pooled-QC pools: >=2 QCs AND (when assay has >=10 runs) <=45% QCs so
        # mislabeled all-"pool" biological/dilution studies (e.g. 44/44 QCs) never poison L5a!
        for sid in list(self.qcs_by_study_assay):
            clean_qc: dict[str, list[int]] = {}
            for aid, idxs in self.qcs_by_study_assay[sid].items():
                n_tot = len(self.by_study_assay[sid][aid])
                if len(idxs) >= 2 and (n_tot < 10 or len(idxs) <= 0.45 * n_tot):
                    clean_qc[aid] = idxs
            if clean_qc:
                self.qcs_by_study_assay[sid] = clean_qc
            else:
                del self.qcs_by_study_assay[sid]

        self.study_keys = sorted(self.by_study.keys())
        self.twin_study_keys = sorted(self.twin_assay_pairs_by_study.keys())
        self.qc_study_keys = sorted(self.qcs_by_study_assay.keys())
        batch_sz = max(1, min(self.studies_per_batch, len(self.study_keys)) * self.samples_per_study)
        self._n_batches = batches_per_epoch or max(1, len(dataset) // batch_sz)

        # Length-bucketed study pools so full-length studies batch together (unlocking 100% hardware
        # FlashAttention-2 with attn_mask=None) and short studies batch into fast half-length buckets!
        self._buckets: list[tuple[list[str], list[str], list[str]]] = []
        self._bucket_weights: list[float] = []
        if self.full_token_threshold > 0 and len(self.study_keys) >= max(8, self.studies_per_batch * 2):
            half_thr = max(16, self.full_token_threshold // 2)
            b_full: list[str] = []
            b_mid: list[str] = []
            b_short: list[str] = []
            for sid in self.study_keys:
                toks_s = [dataset.index_entries[i].n_tokens for i in self.by_study[sid]]
                min_t = min(toks_s) if toks_s else self.full_token_threshold
                max_t = max(toks_s) if toks_s else self.full_token_threshold
                if min_t >= self.full_token_threshold:
                    b_full.append(sid)
                elif max_t <= half_thr:
                    b_short.append(sid)
                else:
                    b_mid.append(sid)
            twin_set = set(self.twin_study_keys)
            qc_set = set(self.qc_study_keys)
            for grp in (b_full, b_mid, b_short):
                if len(grp) >= self.studies_per_batch:
                    self._buckets.append(
                        (
                            grp,
                            [s for s in grp if s in twin_set],
                            [s for s in grp if s in qc_set],
                        )
                    )
                    self._bucket_weights.append(float(len(grp)))
            # Keep every study reachable: if a small bucket couldn't form a batch, merge it into mid/full.
            covered = {s for grp, _, _ in self._buckets for s in grp}
            uncovered = [s for s in self.study_keys if s not in covered]
            if uncovered and self._buckets:
                g0, t0, q0 = self._buckets[0]
                g0.extend(uncovered)
                t0.extend(s for s in uncovered if s in twin_set)
                q0.extend(s for s in uncovered if s in qc_set)
                self._bucket_weights[0] = float(len(g0))

    def set_epoch(self, epoch: int) -> None:
        self._epoch = epoch

    def __len__(self) -> int:
        return self._n_batches

    def __iter__(self) -> Iterator[list[int]]:
        rng = random.Random(self.seed + self._epoch)
        if not self.study_keys:
            return
        k_studies = min(self.studies_per_batch, len(self.study_keys))

        for _ in range(self._n_batches):
            if self._buckets:
                b_idx = rng.choices(range(len(self._buckets)), weights=self._bucket_weights, k=1)[0]
                pool_studies, pool_twins, pool_qcs = self._buckets[b_idx]
            else:
                pool_studies, pool_twins, pool_qcs = self.study_keys, self.twin_study_keys, self.qc_study_keys

            chosen_studies: list[str] = []
            # Sample 1 dense same-matrix twin study (30% of batches -> avoids 10x memorization of ~45 twin studies)
            # and 1 clean QC study (60% of batches) so L4/L5a fire reliably without starving L3/L6 diversity!
            if k_studies >= 2 and pool_twins and rng.random() < 0.30:
                chosen_studies.append(rng.choice(pool_twins))
            if k_studies >= 3 and pool_qcs and rng.random() < 0.60:
                qc_cands = [s for s in pool_qcs if s not in chosen_studies]
                if qc_cands:
                    chosen_studies.append(rng.choice(qc_cands))
            rem_s = k_studies - len(chosen_studies)
            if rem_s > 0:
                other_s = [s for s in pool_studies if s not in chosen_studies]
                if len(other_s) >= rem_s:
                    chosen_studies.extend(rng.sample(other_s, k=rem_s))
                else:
                    chosen_studies.extend(other_s)
            rng.shuffle(chosen_studies)

            batch: list[int] = []
            for sid in chosen_studies:
                pool = self.by_study[sid]
                picked: list[int] = []
                # 1. For twin studies, pack up to samples_per_study//2 (=4) matched pairs from ONE shared
                #    assay pair (preferring POS <-> NEG 75% of the time) -> dense 6-way within-study L4 + exact CORAL!
                pair_options = self.twin_assay_pairs_by_study.get(sid)
                if pair_options and self.samples_per_study >= 4:
                    xpol_opts = [opt for opt in pair_options if opt[0]]
                    if xpol_opts and rng.random() < 0.75:
                        _, _a1, _a2, bios_list = rng.choice(xpol_opts)
                    else:
                        _, _a1, _a2, bios_list = rng.choice(pair_options)
                    max_pairs = self.samples_per_study // 2
                    chosen_bios = rng.sample(bios_list, k=min(max_pairs, len(bios_list)))
                    for idxs_a, idxs_b in chosen_bios:
                        picked.append(rng.choice(idxs_a))
                        picked.append(rng.choice(idxs_b))
                elif self.twins_by_study.get(sid) and self.samples_per_study >= 4:
                    twin_groups = list(self.twins_by_study[sid].values())
                    rng.shuffle(twin_groups)
                    for grp in twin_groups[: max(1, self.samples_per_study // 4)]:
                        by_a: dict[str, list[int]] = defaultdict(list)
                        for idx_g in grp:
                            by_a[self.dataset.index_entries[idx_g].assay_id].append(idx_g)
                        if len(by_a) >= 2:
                            a1, a2 = rng.sample(list(by_a.keys()), 2)
                            picked.append(rng.choice(by_a[a1]))
                            picked.append(rng.choice(by_a[a2]))
                        if len(picked) >= self.samples_per_study // 2:
                            break
                # 2. Explicitly include 2 same-assay Pooled QC replicates when available so L5a fires reliably
                qc_assays = self.qcs_by_study_assay.get(sid)
                if qc_assays and (self.samples_per_study - len(picked)) >= 2:
                    qc_aid = rng.choice(list(qc_assays.keys()))
                    qc_avail = [i for i in qc_assays[qc_aid] if i not in picked]
                    if len(qc_avail) >= 2:
                        picked.extend(rng.sample(qc_avail, k=2))
                # 3. Fill remaining slots; on multi-assay studies focus 50% on a single assay to boost L6/L7 density
                rem = self.samples_per_study - len(picked)
                if rem > 0:
                    picked_set = set(picked)
                    avail: list[int] | None = None
                    assays_map = self.by_study_assay.get(sid, {})
                    if len(assays_map) >= 2 and rem >= 3 and rng.random() < 0.5:
                        dense_assays = [
                            [i for i in idxs if i not in picked_set]
                            for idxs in assays_map.values()
                        ]
                        dense_assays = [a_pool for a_pool in dense_assays if len(a_pool) >= rem]
                        if dense_assays:
                            avail = rng.choice(dense_assays)
                    if avail is None:
                        avail = [i for i in pool if i not in picked_set]
                    if len(avail) >= rem:
                        picked.extend(rng.sample(avail, k=rem))
                    elif avail:
                        picked.extend(avail)
                        extra = self.samples_per_study - len(picked)
                        if extra > 0:
                            picked.extend(rng.choices(pool, k=extra))
                    else:
                        picked.extend(rng.choices(pool, k=rem))
                batch.extend(picked[: self.samples_per_study])
            yield batch


def make_collate_fn(
    dataset: ChromaFMDataset,
    *,
    mask_ratio: float = 0.15,
    unmasked_prob: float = 0.5,
    ms2_embed_dim: int = 1024,
    alignment_cluster_map: dict[tuple[str, str], int] | None = None,
    training: bool = True,
    fixed_max_m: int | None = None,
    bucket_m_sizes: tuple[int, ...] | None = None,
    truncate_m: int | None = None,
):
    """Build a fast PyTorch DataLoader collate_fn with sparse MS2 transfer and 8-aligned seq_len."""
    # Cache per-(unit_id, run_id) alignment cluster ID arrays so string dict lookups happen ONCE.
    align_cache: dict[tuple[str, str], torch.Tensor] = {}
    sorted_buckets = tuple(sorted(bucket_m_sizes)) if bucket_m_sizes else ()
    trunc_cap = int(truncate_m) if (truncate_m is not None and truncate_m > 0) else None

    def _collate(batch: list[SampleFeatureTokens]) -> dict[str, torch.Tensor]:
        b = len(batch)
        raw_max_m = max(
            max((min(int(s.mz.shape[0]), trunc_cap) if trunc_cap is not None else int(s.mz.shape[0])) for s in batch),
            1,
        )
        if sorted_buckets:
            picked_m = sorted_buckets[-1]
            for bm in sorted_buckets:
                if raw_max_m <= bm:
                    picked_m = bm
                    break
            raw_max_m = max(raw_max_m, picked_m)
        elif fixed_max_m is not None:
            raw_max_m = max(raw_max_m, int(fixed_max_m))
        # Pad max_m so (max_m + 2) is a multiple of 8 for optimal CUDA Flash/Memory-Efficient SDPA alignment.
        rem = (raw_max_m + 2) % 8
        max_m = raw_max_m if rem == 0 else raw_max_m + (8 - rem)

        mz = torch.zeros((b, max_m), dtype=torch.float32)
        kmd = torch.zeros((b, max_m), dtype=torch.float32)
        rel_rt = torch.zeros((b, max_m), dtype=torch.float32)
        abund = torch.zeros((b, max_m), dtype=torch.float32)
        int_rank = torch.full((b, max_m), 0.5, dtype=torch.float32)
        dqs = torch.zeros((b, max_m), dtype=torch.float32)
        iso_dim = int(getattr(dataset, "iso_feature_dim", 12))
        for s_chk in batch:
            if s_chk.isotope_features is not None and s_chk.isotope_features.ndim == 2:
                iso_dim = int(s_chk.isotope_features.shape[1])
                break
        eic = torch.zeros((b, max_m, 32), dtype=torch.float32)
        iso = torch.zeros((b, max_m, iso_dim), dtype=torch.float32)
        token_mask = torch.zeros((b, max_m), dtype=torch.bool)
        abund_mask = torch.zeros((b, max_m), dtype=torch.bool)
        align_cids = torch.full((b, max_m), -1, dtype=torch.long)

        # Sparse MS2 buffers: avoids allocating/transferring dense (B, M, 1024) zero-filled tensors!
        ms2_b_parts: list[torch.Tensor] = []
        ms2_t_parts: list[torch.Tensor] = []
        ms2_v_parts: list[torch.Tensor] = []

        analyzer_id = torch.zeros(b, dtype=torch.long)
        polarity_id = torch.zeros(b, dtype=torch.long)
        chrom_id = torch.zeros(b, dtype=torch.long)
        study_ids = torch.full((b,), -1, dtype=torch.long)
        assay_ids = torch.full((b,), -1, dtype=torch.long)
        bio_ids = torch.full((b,), -1, dtype=torch.long)
        pheno_ids = torch.full((b,), -1, dtype=torch.long)
        matrix_ids = torch.zeros(b, dtype=torch.long)
        is_qc = torch.zeros(b, dtype=torch.bool)

        for i, s in enumerate(batch):
            m_full = int(s.mz.shape[0])
            m = min(m_full, trunc_cap) if trunc_cap is not None else m_full
            mz[i, :m] = torch.from_numpy(s.mz[:m].astype(np.float32, copy=False))
            if s.kmd is not None:
                kmd[i, :m] = torch.from_numpy(s.kmd[:m].astype(np.float32, copy=False))
            rel_rt[i, :m] = torch.from_numpy(s.relative_rt[:m].astype(np.float32, copy=False))
            abund[i, :m] = torch.from_numpy(s.normalized_abundance[:m].astype(np.float32, copy=False))
            if s.intensity_rank is not None and s.intensity_rank.shape[0] >= m:
                int_rank[i, :m] = torch.from_numpy(s.intensity_rank[:m].astype(np.float32, copy=False))
            dqs[i, :m] = torch.from_numpy(s.dqs_score[:m].astype(np.float32, copy=False))
            if s.eic_patches is not None and s.eic_patches.ndim == 2 and s.eic_patches.shape[0] >= m and s.eic_patches.shape[1] == 32:
                eic[i, :m] = torch.from_numpy(s.eic_patches[:m].astype(np.float32, copy=False))
            if s.isotope_features is not None and s.isotope_features.ndim == 2 and s.isotope_features.shape[0] >= m and s.isotope_features.shape[1] == iso_dim:
                iso[i, :m] = torch.from_numpy(s.isotope_features[:m].astype(np.float32, copy=False))
            token_mask[i, :m] = True

            if training and mask_ratio > 0.0 and m > 0:
                # Leave `unmasked_prob` (default 50%) of training runs completely unmasked so L4/L5a/L5b/L6
                # train directly on exact inference-mode inputs (eliminates masked vs unmasked shift!).
                force_mask = (i == b - 1) and (not bool(abund_mask.any()))
                if force_mask or unmasked_prob <= 0.0 or float(torch.rand(1).item()) >= unmasked_prob:
                    rand = torch.rand(m) < mask_ratio
                    if not bool(rand.any()):
                        rand[torch.randint(0, m, (1,)).item()] = True
                    abund_mask[i, :m] = rand

            if s.ms2_sparse_idx is not None and s.ms2_sparse_vals is not None and s.ms2_sparse_idx.size > 0:
                if int(s.ms2_sparse_vals.shape[1]) == ms2_embed_dim:
                    t_idx = torch.from_numpy(s.ms2_sparse_idx.astype(np.int64, copy=False))
                    vals_t = torch.from_numpy(s.ms2_sparse_vals.astype(np.float16, copy=False))
                    if m < m_full:
                        keep_ms2 = t_idx < m
                        t_idx = t_idx[keep_ms2]
                        vals_t = vals_t[keep_ms2]
                    if t_idx.numel() > 0:
                        ms2_b_parts.append(torch.full((t_idx.numel(),), i, dtype=torch.long))
                        ms2_t_parts.append(t_idx)
                        ms2_v_parts.append(vals_t)
            elif s.paired_ms2_embeddings is not None and s.paired_ms2_mask is not None:
                if int(s.paired_ms2_embeddings.shape[1]) == ms2_embed_dim:
                    nz = np.flatnonzero(s.paired_ms2_mask[:m])
                    if nz.size > 0:
                        t_idx = torch.from_numpy(nz.astype(np.int64, copy=False))
                        ms2_b_parts.append(torch.full((t_idx.numel(),), i, dtype=torch.long))
                        ms2_t_parts.append(t_idx)
                        ms2_v_parts.append(torch.from_numpy(s.paired_ms2_embeddings[nz].astype(np.float16, copy=False)))

            if alignment_cluster_map and s.feature_ids:
                uid = s.unit_id or f"{s.study_id}__{s.assay_id}"
                ckey = (uid, s.run_id)
                cached = align_cache.get(ckey)
                if cached is None or cached.numel() != m:
                    arr = np.fromiter(
                        (alignment_cluster_map.get((uid, fid), -1) for fid in s.feature_ids[:m]),
                        dtype=np.int64,
                        count=m,
                    )
                    cached = torch.from_numpy(arr)
                    align_cache[ckey] = cached
                align_cids[i, :m] = cached

            mods = s.modality_ids or {}
            analyzer_id[i] = int(mods.get("analyzer", 0))
            polarity_id[i] = int(mods.get("polarity", 0))
            chrom_id[i] = int(mods.get("chromatography", 0))
            study_ids[i] = dataset.study_to_int.get(s.study_id, -1)
            assay_ids[i] = dataset.assay_to_int.get(f"{s.study_id}__{s.assay_id}", -1)
            if s.biospecimen_id:
                bio_ids[i] = dataset.bio_to_int.get((s.study_id, s.biospecimen_id), -1)
            if s.phenotype_label:
                pheno_ids[i] = dataset.pheno_to_int.get((s.study_id, s.phenotype_label.lower()), -1)
            uid_m = s.unit_id or f"{s.study_id}__{s.assay_id}"
            matrix_ids[i] = dataset.run_matrix_int.get((uid_m, s.run_id), 0)
            is_qc[i] = s.role == "pooled_qc"

        if ms2_b_parts:
            ms2_batch_idx = torch.cat(ms2_b_parts, dim=0)
            ms2_tok_idx = torch.cat(ms2_t_parts, dim=0)
            ms2_target_vals = torch.cat(ms2_v_parts, dim=0)
        else:
            ms2_batch_idx = torch.empty((0,), dtype=torch.long)
            ms2_tok_idx = torch.empty((0,), dtype=torch.long)
            ms2_target_vals = torch.empty((0, ms2_embed_dim), dtype=torch.float16)

        return {
            "mz": mz,
            "kmd": kmd,
            "relative_rt": rel_rt,
            "abundance": abund,
            "intensity_rank": int_rank,
            "dqs": dqs,
            "eic_patches": eic,
            "iso_features": iso,
            "token_mask": token_mask,
            "abundance_mask": abund_mask,
            "align_cluster_ids": align_cids,
            "ms2_batch_idx": ms2_batch_idx,
            "ms2_tok_idx": ms2_tok_idx,
            "ms2_target_vals": ms2_target_vals,
            "analyzer_id": analyzer_id,
            "polarity_id": polarity_id,
            "chrom_id": chrom_id,
            "study_int_ids": study_ids,
            "assay_int_ids": assay_ids,
            "biospecimen_int_ids": bio_ids,
            "phenotype_int_ids": pheno_ids,
            "matrix_int_ids": matrix_ids,
            "is_pooled_qc": is_qc,
        }

    return _collate
