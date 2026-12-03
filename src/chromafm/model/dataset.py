"""Study-level S3/local dataset, strict study-level splitting, and study-aware batch sampling.

GUARDRAIL: Samples are NEVER split randomly across train/val/test. Entire studies (`study_id`)
are partitioned atomically so validation and test metrics always evaluate zero-shot cross-study
generalization.
"""

from __future__ import annotations

import hashlib
import random
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, Sampler

from chromafm.corpus.worker import _parse_s3_uri, s3_download_file, s3_object_exists
from chromafm.model.tokenizer import SampleFeatureTokens, tokenize_extracted_assay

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
    """Return local assay directories ready for tokenization, syncing compact artifacts from S3 if needed."""
    if not corpus_location.startswith("s3://"):
        root = Path(corpus_location)
        if not root.exists():
            return []
        return sorted(p.parent for p in root.glob("*/features.parquet"))

    import boto3  # type: ignore[import-not-found]

    bucket, base_key = _parse_s3_uri(corpus_location)
    prefix = f"{base_key}/" if base_key else ""
    client = boto3.client("s3")
    paginator = client.get_paginator("list_objects_v2")

    unit_keys: dict[str, dict[str, tuple[str, int]]] = defaultdict(dict)
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            key = str(obj["Key"])
            if "/_logs/" in key or "/_ledgers/" in key:
                continue
            fname = key.rsplit("/", 1)[-1]
            if fname in _TRAIN_ARTIFACTS:
                unit_id = key.rsplit("/", 2)[-2]
                unit_keys[unit_id][fname] = (f"s3://{bucket}/{key}", int(obj.get("Size", 0)))

    croot = Path(cache_dir)
    croot.mkdir(parents=True, exist_ok=True)
    local_dirs: list[Path] = []
    for unit_id in sorted(unit_keys):
        files = unit_keys[unit_id]
        if "features.parquet" not in files:
            continue
        udir = croot / unit_id
        udir.mkdir(parents=True, exist_ok=True)
        for fname, (uri, remote_sz) in files.items():
            dst = udir / fname
            if not dst.exists() or dst.stat().st_size == 0 or (remote_sz > 0 and dst.stat().st_size != remote_sz):
                s3_download_file(uri, dst)
        local_dirs.append(udir)
    return local_dirs


class ChromaFMDataset(Dataset[SampleFeatureTokens]):
    """In-memory tokenized dataset of LC-MS1 runs with strict study-level metadata indexing."""

    def __init__(self, samples: list[SampleFeatureTokens]) -> None:
        self.samples = list(samples)
        self.study_to_int: dict[str, int] = {}
        self.assay_to_int: dict[str, int] = {}
        self.bio_to_int: dict[tuple[str, str], int] = {}
        self.pheno_to_int: dict[tuple[str, str], int] = {}

        for s in self.samples:
            if s.study_id not in self.study_to_int:
                self.study_to_int[s.study_id] = len(self.study_to_int)
            akey = f"{s.study_id}__{s.assay_id}"
            if akey not in self.assay_to_int:
                self.assay_to_int[akey] = len(self.assay_to_int)
            if s.biospecimen_id:
                bkey = (s.study_id, s.biospecimen_id)
                if bkey not in self.bio_to_int:
                    self.bio_to_int[bkey] = len(self.bio_to_int)
            if s.phenotype_label:
                pkey = (s.study_id, s.phenotype_label.lower())
                if pkey not in self.pheno_to_int:
                    self.pheno_to_int[pkey] = len(self.pheno_to_int)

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
    ) -> None:
        self.dataset = dataset
        self.studies_per_batch = max(1, studies_per_batch)
        self.samples_per_study = max(2, samples_per_study)
        self.seed = seed
        self._epoch = 0

        self.by_study: dict[str, list[int]] = defaultdict(list)
        self.twins_by_study: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
        for idx, s in enumerate(dataset.samples):
            self.by_study[s.study_id].append(idx)
            if s.biospecimen_id:
                self.twins_by_study[s.study_id][s.biospecimen_id].append(idx)
        # Keep only true multi-assay twin groups per study
        for sid in list(self.twins_by_study):
            self.twins_by_study[sid] = {
                bid: idxs
                for bid, idxs in self.twins_by_study[sid].items()
                if len({dataset.samples[i].assay_id for i in idxs}) >= 2
            }

        self.study_keys = sorted(self.by_study.keys())
        batch_sz = max(1, min(self.studies_per_batch, len(self.study_keys)) * self.samples_per_study)
        self._n_batches = batches_per_epoch or max(1, len(dataset) // batch_sz)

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
            chosen_studies = rng.sample(self.study_keys, k=k_studies)
            batch: list[int] = []
            for sid in chosen_studies:
                pool = self.by_study[sid]
                picked: list[int] = []
                # Prefer including 1-2 multi-method twin pairs when available in this study
                twin_groups = list(self.twins_by_study.get(sid, {}).values())
                if twin_groups and self.samples_per_study >= 4:
                    rng.shuffle(twin_groups)
                    for grp in twin_groups[: max(1, self.samples_per_study // 4)]:
                        picked.extend(grp[:2])
                        if len(picked) >= self.samples_per_study // 2:
                            break
                rem = self.samples_per_study - len(picked)
                if rem > 0:
                    avail = [i for i in pool if i not in picked]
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
    ms2_embed_dim: int = 1024,
    alignment_cluster_map: dict[tuple[str, str], int] | None = None,
    training: bool = True,
):
    """Build a PyTorch DataLoader collate_fn producing padded continuous-physics batch tensors."""

    def _collate(batch: list[SampleFeatureTokens]) -> dict[str, torch.Tensor]:
        b = len(batch)
        max_m = max(int(s.mz.shape[0]) for s in batch)
        max_m = max(max_m, 1)

        mz = torch.zeros((b, max_m), dtype=torch.float32)
        kmd = torch.zeros((b, max_m), dtype=torch.float32)
        rel_rt = torch.zeros((b, max_m), dtype=torch.float32)
        abund = torch.zeros((b, max_m), dtype=torch.float32)
        dqs = torch.zeros((b, max_m), dtype=torch.float32)
        eic = torch.zeros((b, max_m, 32), dtype=torch.float32)
        iso = torch.zeros((b, max_m, 8), dtype=torch.float32)
        token_mask = torch.zeros((b, max_m), dtype=torch.bool)
        abund_mask = torch.zeros((b, max_m), dtype=torch.bool)
        align_cids = torch.full((b, max_m), -1, dtype=torch.long)

        target_ms2 = torch.zeros((b, max_m, ms2_embed_dim), dtype=torch.float32)
        ms2_mask = torch.zeros((b, max_m), dtype=torch.bool)

        analyzer_id = torch.zeros(b, dtype=torch.long)
        polarity_id = torch.zeros(b, dtype=torch.long)
        chrom_id = torch.zeros(b, dtype=torch.long)
        study_ids = torch.full((b,), -1, dtype=torch.long)
        assay_ids = torch.full((b,), -1, dtype=torch.long)
        bio_ids = torch.full((b,), -1, dtype=torch.long)
        pheno_ids = torch.full((b,), -1, dtype=torch.long)
        is_qc = torch.zeros(b, dtype=torch.bool)

        for i, s in enumerate(batch):
            m = int(s.mz.shape[0])
            mz[i, :m] = torch.from_numpy(s.mz.astype(np.float32, copy=False))
            if s.kmd is not None:
                kmd[i, :m] = torch.from_numpy(s.kmd.astype(np.float32, copy=False))
            rel_rt[i, :m] = torch.from_numpy(s.relative_rt.astype(np.float32, copy=False))
            abund[i, :m] = torch.from_numpy(s.normalized_abundance.astype(np.float32, copy=False))
            dqs[i, :m] = torch.from_numpy(s.dqs_score.astype(np.float32, copy=False))
            if s.eic_patches is not None and s.eic_patches.shape == (m, 32):
                eic[i, :m] = torch.from_numpy(s.eic_patches.astype(np.float32, copy=False))
            if s.isotope_features is not None and s.isotope_features.shape == (m, 8):
                iso[i, :m] = torch.from_numpy(s.isotope_features.astype(np.float32, copy=False))
            token_mask[i, :m] = True

            if training and mask_ratio > 0.0 and m > 0:
                rand = torch.rand(m) < mask_ratio
                if not bool(rand.any()):
                    rand[torch.randint(0, m, (1,)).item()] = True
                abund_mask[i, :m] = rand

            if s.paired_ms2_embeddings is not None and s.paired_ms2_mask is not None:
                d_in = int(s.paired_ms2_embeddings.shape[1])
                if d_in == ms2_embed_dim:
                    target_ms2[i, :m] = torch.from_numpy(s.paired_ms2_embeddings.astype(np.float32, copy=False))
                    ms2_mask[i, :m] = torch.from_numpy(s.paired_ms2_mask.astype(bool, copy=False))

            if alignment_cluster_map and s.feature_ids:
                uid = s.unit_id or f"{s.study_id}__{s.assay_id}"
                for j_tok, fid in enumerate(s.feature_ids[:m]):
                    cid = alignment_cluster_map.get((uid, fid))
                    if cid is not None:
                        align_cids[i, j_tok] = cid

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
            is_qc[i] = s.role == "pooled_qc"

        return {
            "mz": mz,
            "kmd": kmd,
            "relative_rt": rel_rt,
            "abundance": abund,
            "dqs": dqs,
            "eic_patches": eic,
            "iso_features": iso,
            "token_mask": token_mask,
            "abundance_mask": abund_mask,
            "align_cluster_ids": align_cids,
            "target_ms2": target_ms2,
            "paired_ms2_mask": ms2_mask,
            "analyzer_id": analyzer_id,
            "polarity_id": polarity_id,
            "chrom_id": chrom_id,
            "study_int_ids": study_ids,
            "assay_int_ids": assay_ids,
            "biospecimen_int_ids": bio_ids,
            "phenotype_int_ids": pheno_ids,
            "is_pooled_qc": is_qc,
        }

    return _collate
